"""
Compiled closest-hit search for TracerEngine.ray_tracer(backend='warp'), with NVIDIA Warp
(https://github.com/NVIDIA/warp), on the CPU or a CUDA GPU.

One kernel thread per ray walks the Kd tree (accel_tree.KdTree) front to back and intersects
the flat and quadric surfaces of its leaves, keeping the nearest hit (ties: the lowest surface index, as in
the sequential NumPy loop). The arithmetic follows the NumPy geometry managers step by step,
in float64 and without fused multiply-adds, so the hits are bitwise those of the NumPy path.
Only the closest-hit search moves to the kernel: optics, sources and the ray tree are
unchanged, and get the same rays in the same order.

The kernel reproduces the base surfaces (the plane, and the quadrics of tracer.quadric with
the get_ABC() formulas of the library) and the clips of tracer.clipping. A geometry manager is
compiled if it uses these as they are: a class that redefines how it is intersected (other than
by its clips), or a clip of another type, is intersected by its NumPy geometry manager, against
every ray, and merged with the kernel's result in surface order.
"""
import numpy as N
import warp as wp

from tracer.geometry_manager import GeometryManager
from tracer.flat_surface import FlatGeometryManager
from tracer.quadric import QuadricGM
from tracer.sphere_surface import SphericalGM
from tracer.cylinder import InfiniteCylinder
from tracer.cone import InfiniteCone
from tracer.paraboloid import Paraboloid, ParabolicCylinder
from tracer.ellipsoid import Ellipsoid
from tracer.quadratic_surface import FlatQuadricSurfaceGM
from tracer import clipping as CL
from tracer.boundary_shape import BoundaryBox, BoundarySphere, BoundaryCylinder, BoundaryPlane

wp.config.quiet = True
# Without contraction, a*b + c rounds a*b first, as NumPy does (CUDA fuses by default).
wp.set_module_options({'fuse_fp': False})

UNSUPPORTED, PLANE = -1, 0
# Quadrics: kind >= SPHERE, one per get_ABC() formula
SPHERE, CYLINDER, CONE, PARABOLOID, PARABOLIC_CYLINDER, ELLIPSOID, FLAT_QUADRIC = 10, 11, 12, 13, 14, 15, 16
EPS = float(N.finfo(float).eps)
# Clips (tracer.clipping); the B_ kinds are Bounds, by bounding shape
C_RECT, C_DISC, C_SLAB, C_POLYGON, C_TRIANGLE, C_HEXAGON, C_SECTOR, B_BOX, B_SPHERE, B_CYLINDER, B_PLANE = range(11)
# Clip flags: Hole (inverted), strict boundary, Slab low and high limits, Sector wider than pi
F_HOLE, F_STRICT, F_LOW, F_HIGH, F_WIDE = 1, 2, 4, 8, 16
STACK = 64 # Kd traversal stack; KdTree depths are far below this
prm8 = wp.types.vector(length=8, dtype=wp.float64)
vec5i = wp.types.vector(length=5, dtype=wp.int32)
stack_i = wp.types.vector(length=STACK, dtype=wp.int32)
stack_f = wp.types.vector(length=STACK, dtype=wp.float64)

@wp.struct
class Surfaces:
	rot: wp.array(dtype=wp.mat33d) # surface frame rotation (columns: local axes)
	pos: wp.array(dtype=wp.vec3d) # surface frame origin
	kind: wp.array(dtype=wp.int32) # base surface: PLANE, a quadric kind, UNSUPPORTED: not tested here
	prm: wp.array(dtype=prm8) # base surface parameters (see _encode_base)
	tol: wp.array(dtype=wp.vec3d) # QuadricGM._prm_tol, _root_rtol**2; _normal_flip_tol
	clip_ptr: wp.array(dtype=wp.int32) # clips of surface s: clip_*[clip_ptr[s]:clip_ptr[s+1]]
	clip_info: wp.array(dtype=vec5i) # kind, flags, frame (Transformed, -1: none), i0, i1 (see _encode_clip)
	clip_prm: wp.array(dtype=prm8)
	frame_rot: wp.array(dtype=wp.mat33d) # Transformed rotations; Bounds: inverse of the shape frame
	frame_off: wp.array(dtype=wp.vec3d)
	edges: wp.array(dtype=wp.vec4d) # polygon edges x0, y0, x1, y1, ordered as in clipping.in_polygon()

@wp.struct
class KdArrays:
	always: wp.array(dtype=wp.int32) # surfaces tested by every ray
	flag: wp.array(dtype=wp.int32) # split axis, 3: leaf
	split: wp.array(dtype=wp.float64)
	child: wp.array(dtype=wp.int32) # first child; the second is child + 1
	leaf_ptr: wp.array(dtype=wp.int32)
	leaf_surfs: wp.array(dtype=wp.int32)
	bmin: wp.vec3d
	bmax: wp.vec3d

@wp.func
def nan_max(a: wp.float64, b: wp.float64) -> wp.float64:
	# N.maximum: NaN propagates
	if a != a or b != b:
		return a + b
	if a > b:
		return a
	return b

@wp.func
def nan_min(a: wp.float64, b: wp.float64) -> wp.float64:
	if a != a or b != b:
		return a + b
	if a < b:
		return a
	return b

@wp.func
def in_polygon(sc: Surfaces, e0: int, e1: int, x: wp.float64, y: wp.float64) -> bool:
	# clipping.in_polygon(), edge by edge
	inside = bool(False)
	on_edge = bool(False)
	for k in range(e0, e1):
		e = sc.edges[k]
		x0 = e[0]
		y0 = e[1]
		x1 = e[2]
		y1 = e[3]
		if y0 != y1:
			straddle = (y0 > y) != (y1 > y)
			x_cross = x0 + (y - y0)*(x1 - x0)/(y1 - y0)
			if straddle and x < x_cross:
				inside = not inside
		if (x1 - x0)*(y - y0) - (y1 - y0)*(x - x0) == wp.float64(0.):
			if x >= wp.min(x0, x1) and x <= wp.max(x0, x1) and y >= y0 and y <= y1:
				on_edge = True
	return inside or on_edge

@wp.func
def le(a: wp.float64, b: wp.float64, strict: bool) -> bool:
	if strict:
		return a < b
	return a <= b

@wp.func
def in_clip(sc: Surfaces, s: int, c: int, x0: wp.float64, y0: wp.float64, z0: wp.float64) -> bool:
	# Clip.inside() of clip c of surface s at the local point (x0, y0, z0), same operations
	info = sc.clip_info[c]
	kind = info[0]
	flags = info[1]
	p = sc.clip_prm[c]
	strict = (flags & F_STRICT) != 0
	x = x0
	y = y0
	z = z0
	if info[2] >= 0: # Transformed: rotation (p + offset)
		Rf = sc.frame_rot[info[2]]
		of = sc.frame_off[info[2]]
		px = x0 + of[0]
		py = y0 + of[1]
		pz = z0 + of[2]
		x = Rf[0, 0]*px + Rf[0, 1]*py + Rf[0, 2]*pz
		y = Rf[1, 0]*px + Rf[1, 1]*py + Rf[1, 2]*pz
		z = Rf[2, 0]*px + Rf[2, 1]*py + Rf[2, 2]*pz
	inside = bool(True)
	if kind == C_RECT: # half width, half height, cx, cy
		inside = le(wp.abs(x - p[2]), p[0], strict) and le(wp.abs(y - p[3]), p[1], strict)
	elif kind == C_DISC: # radius**2, cx, cy
		dx = x - p[1]
		dy = y - p[2]
		inside = le(dx*dx + dy*dy, p[0], strict)
	elif kind == C_SLAB: # axis (i0), low, high
		v = x
		if info[3] == 1:
			v = y
		elif info[3] == 2:
			v = z
		if (flags & F_LOW) != 0:
			inside = le(p[0], v, strict)
		if inside and (flags & F_HIGH) != 0:
			inside = le(v, p[1], strict)
	elif kind == C_POLYGON: # edges[i0:i1]
		inside = in_polygon(sc, info[3], info[4], x, y)
	elif kind == C_TRIANGLE: # u, w, u.w, u.u, w.w, denominator
		pu = x*p[0] + y*p[1]
		pw = x*p[2] + y*p[3]
		b0 = (p[4]*pw - p[6]*pu)/p[7]
		b1 = (p[4]*pu - p[5]*pw)/p[7]
		inside = b0 >= wp.float64(0.) and b1 >= wp.float64(0.) and b0 + b1 <= wp.float64(1.)
	elif kind == C_HEXAGON: # apothem, radius, tan(pi/6)
		ax = wp.abs(x)
		inside = ax <= p[0] and wp.abs(y) <= p[1] - p[2]*ax
	elif kind == C_SECTOR: # cos, sin of phi_min, cos, sin of phi_max
		from_min = p[0]*y - p[1]*x
		to_max = x*p[3] - y*p[2]
		if (flags & F_WIDE) != 0:
			inside = not (from_min < wp.float64(0.) and to_max < wp.float64(0.))
		else:
			inside = from_min >= wp.float64(0.) and to_max >= wp.float64(0.)
	else: # Bounds: global coordinates, as GeometryManager.to_global()
		R = sc.rot[s]
		o = sc.pos[s]
		gx = R[0, 0]*x + R[0, 1]*y + R[0, 2]*z + o[0]
		gy = R[1, 0]*x + R[1, 1]*y + R[1, 2]*z + o[1]
		gz = R[2, 0]*x + R[2, 1]*y + R[2, 2]*z + o[2]
		if kind == B_BOX: # min point, max point
			inside = gx >= p[0] and gx <= p[3] and gy >= p[1] and gy <= p[4] and gz >= p[2] and gz <= p[5]
		elif kind == B_SPHERE: # centre, radius**2
			dx = gx - p[0]
			dy = gy - p[1]
			dz = gz - p[2]
			inside = p[3] >= dx*dx + dy*dy + dz*dz
		else: # cylinder (radius**2) or plane: shape frame inverse M (i0) in frame_rot, frame_off
			M = sc.frame_rot[info[3]]
			m = sc.frame_off[info[3]]
			if kind == B_CYLINDER:
				lx = M[0, 0]*gx + M[0, 1]*gy + M[0, 2]*gz + m[0]
				ly = M[1, 0]*gx + M[1, 1]*gy + M[1, 2]*gz + m[1]
				inside = lx*lx + ly*ly <= p[0]
			else:
				inside = M[2, 0]*gx + M[2, 1]*gy + M[2, 2]*gz + m[2] >= wp.float64(0.)
	if (flags & F_HOLE) != 0:
		inside = not inside
	return inside

@wp.func
def in_clips(sc: Surfaces, s: int, x: wp.float64, y: wp.float64, z: wp.float64) -> bool:
	# clipping.inside_all()
	for c in range(sc.clip_ptr[s], sc.clip_ptr[s + 1]):
		if not in_clip(sc, s, c, x, y, z):
			return False
	return True

@wp.func
def flat_hit(sc: Surfaces, s: int, v: wp.vec3d, d: wp.vec3d) -> wp.float64:
	# FlatGeometryManager and FiniteFlatGM._intersect_local, local rays
	inf = wp.float64(wp.inf)
	if not (wp.abs(d[2]) > wp.float64(1e-7)):
		return inf
	t = -v[2]/d[2]
	if t < wp.float64(1e-7) or t != t:
		return inf
	if in_clips(sc, s, v[0] + t*d[0], v[1] + t*d[1], wp.float64(0.)):
		return t
	return inf

@wp.func
def quadric_abc(kind: int, p: prm8, v: wp.vec3d, d: wp.vec3d) -> wp.vec3d:
	# get_ABC() of each family, operation by operation (x**2 is x*x in NumPy)
	A = wp.float64(0.)
	B = wp.float64(0.)
	C = wp.float64(0.)
	if kind == SPHERE: # p: R**2
		A = d[0]*d[0] + d[1]*d[1] + d[2]*d[2]
		B = wp.float64(2.)*(d[0]*v[0] + d[1]*v[1] + d[2]*v[2])
		C = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] - p[0]
	elif kind == CYLINDER: # p: R**2
		A = d[0]*d[0] + d[1]*d[1]
		B = wp.float64(2.)*(d[0]*v[0] + d[1]*v[1])
		C = v[0]*v[0] + v[1]*v[1] - p[0]
	elif kind == CONE: # p: c, c**2, a
		cd = p[0]*d[2]
		A = d[0]*d[0] + d[1]*d[1] - cd*cd
		B = wp.float64(2.)*(v[0]*d[0] + v[1]*d[1] - p[1]*(v[2] - p[2])*d[2])
		cz = p[0]*(v[2] - p[2])
		C = v[0]*v[0] + v[1]*v[1] - cz*cz
	elif kind == PARABOLOID: # p: a, b, 2a, 2b
		A = p[0]*(d[0]*d[0]) + p[1]*(d[1]*d[1])
		B = p[2]*d[0]*v[0] + p[3]*d[1]*v[1] - d[2]
		C = p[0]*(v[0]*v[0]) + p[1]*(v[1]*v[1]) - v[2]
	elif kind == PARABOLIC_CYLINDER: # p: a, 2a
		A = p[0]*(d[0]*d[0])
		B = p[1]*d[0]*v[0] - d[2]
		C = p[0]*(v[0]*v[0]) - v[2]
	elif kind == ELLIPSOID: # p: a, b, c, 2a, 2b, 2c
		A = p[0]*(d[0]*d[0]) + p[1]*(d[1]*d[1]) + p[2]*(d[2]*d[2])
		B = p[3]*d[0]*v[0] + p[4]*d[1]*v[1] + p[5]*d[2]*v[2]
		C = p[0]*(v[0]*v[0]) + p[1]*(v[1]*v[1]) + p[2]*(v[2]*v[2]) - wp.float64(1.)
	elif kind == FLAT_QUADRIC: # p: a, b, c, d, e, f, 2a, 2b
		A = p[0]*(d[0]*d[0]) + p[1]*(d[1]*d[1]) + p[2]*d[0]*d[1]
		B = p[6]*d[0]*v[0] + p[7]*d[1]*v[1] + p[2]*(v[0]*d[1] + v[1]*d[0]) + p[3]*d[0] + p[4]*d[1] - d[2]
		C = p[0]*(v[0]*v[0]) + p[1]*(v[1]*v[1]) + p[2]*v[0]*v[1] + p[3]*v[0] + p[4]*v[1] + p[5] - v[2]
	return wp.vec3d(A, B, C)

@wp.func
def quadric_normal(kind: int, p: prm8, x: wp.vec3d) -> wp.vec3d:
	# _normals_local() of each family
	if kind == CYLINDER:
		return wp.vec3d(x[0], x[1], wp.float64(0.))
	elif kind == CONE:
		if x[2] == p[2]: # apex
			return wp.vec3d(wp.float64(0.), wp.float64(0.), wp.float64(-1.))
		return wp.vec3d(wp.float64(2.)*x[0], wp.float64(2.)*x[1], wp.float64(-2.)*(x[2] - p[2])*p[1])
	elif kind == PARABOLOID:
		return wp.vec3d(wp.float64(2.)*x[0]*p[0], wp.float64(2.)*x[1]*p[1], wp.float64(-1.))
	elif kind == PARABOLIC_CYLINDER:
		return wp.vec3d(wp.float64(2.)*x[0]*p[0], wp.float64(0.), wp.float64(-1.))
	elif kind == ELLIPSOID:
		return wp.vec3d(wp.float64(2.)*x[0]*p[0], wp.float64(2.)*x[1]*p[1], wp.float64(2.)*x[2]*p[2])
	elif kind == FLAT_QUADRIC:
		return wp.vec3d(wp.float64(2.)*x[0]*p[0] + p[2]*x[1] + p[3], wp.float64(2.)*x[1]*p[1] + p[2]*x[0] + p[4],
			wp.float64(-1.))
	return x # SPHERE

@wp.func
def dot3(a: wp.vec3d, b: wp.vec3d) -> wp.float64:
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] # left to right, as QuadricGM's dot

@wp.func
def quadric_valid(sc: Surfaces, s: int, kind: int, p: prm8, v: wp.vec3d, d: wp.vec3d, t: wp.float64) -> bool:
	# Beyond _prm_tol, kept by the clips (_inside_local)
	if not (t > sc.tol[s][0]):
		return False
	return in_clips(sc, s, v[0] + d[0]*t, v[1] + d[1]*t, v[2] + d[2]*t)

@wp.func
def well_conditioned(sc: Surfaces, s: int, kind: int, p: prm8, v: wp.vec3d, d: wp.vec3d, t: wp.float64) -> bool:
	# QuadricGM._well_conditioned()
	pts = wp.vec3d(v[0] + d[0]*t, v[1] + d[1]*t, v[2] + d[2]*t)
	dd = dot3(d, d)
	n = quadric_normal(kind, p, pts)
	e = wp.float64(EPS)*(wp.float64(1.) + wp.sqrt(dot3(v, v)/dd)/wp.abs(t))
	lhs = e*e*dot3(n, n)*dd
	nd = dot3(n, d)
	return lhs <= sc.tol[s][1]*(nd*nd)

@wp.func
def quadric_hit(sc: Surfaces, s: int, kind: int, v: wp.vec3d, d: wp.vec3d) -> wp.float64:
	# QuadricGM._intersect_local
	inf = wp.float64(wp.inf)
	p = sc.prm[s]
	abc = quadric_abc(kind, p, v, d)
	A = abc[0]
	B = abc[1]
	C = abc[2]
	delta = B*B - wp.float64(4.)*A*C
	if not (delta >= wp.float64(0.)):
		return inf
	nan = wp.float64(wp.nan)
	h0 = nan
	h1 = nan
	if A == wp.float64(0.):
		if B != wp.float64(0.):
			h0 = -C/B
			h1 = h0
	elif B == wp.float64(0.):
		root = wp.sqrt(-C/A)
		h0 = -root
		h1 = root
	else:
		sgn = wp.float64(1.)
		if B < wp.float64(0.):
			sgn = wp.float64(-1.)
		q = wp.float64(-0.5)*(B + sgn*wp.sqrt(delta))
		h0 = q/A
		h1 = C/q
	# The second candidate if valid and well conditioned, otherwise the first (as the NumPy
	# loop, where an ill-conditioned second candidate is no longer valid when the first is checked).
	if quadric_valid(sc, s, kind, p, v, d, h1):
		if well_conditioned(sc, s, kind, p, v, d, h1):
			return h1
	if quadric_valid(sc, s, kind, p, v, d, h0):
		if well_conditioned(sc, s, kind, p, v, d, h0):
			return h0
	return inf

@wp.func
def surface_hit(sc: Surfaces, s: int, o: wp.vec3d, d: wp.vec3d) -> wp.float64:
	# GeometryManager._to_local (summed as _mul_transposed), then the surface's _intersect_local
	kind = sc.kind[s]
	if kind == UNSUPPORTED:
		return wp.float64(wp.inf)
	R = sc.rot[s]
	q = o - sc.pos[s]
	vl = wp.vec3d(R[0, 0]*q[0] + R[1, 0]*q[1] + R[2, 0]*q[2], R[0, 1]*q[0] + R[1, 1]*q[1] + R[2, 1]*q[2],
		R[0, 2]*q[0] + R[1, 2]*q[1] + R[2, 2]*q[2])
	dl = wp.vec3d(R[0, 0]*d[0] + R[1, 0]*d[1] + R[2, 0]*d[2], R[0, 1]*d[0] + R[1, 1]*d[1] + R[2, 1]*d[2],
		R[0, 2]*d[0] + R[1, 2]*d[1] + R[2, 2]*d[2])
	if kind != PLANE:
		return quadric_hit(sc, s, kind, vl, dl)
	return flat_hit(sc, s, vl, dl)

@wp.func
def hit_normal(sc: Surfaces, s: int, o: wp.vec3d, d: wp.vec3d, t: wp.float64) -> wp.vec3d:
	# Unit normal at the hit, facing the incoming ray, in global coordinates, with the operations of
	# FlatGeometryManager.get_normals or GeometryManager.get_normals (sums in their fixed order).
	R = sc.rot[s]
	if sc.kind[s] == PLANE:
		z = wp.vec3d(R[0, 2], R[1, 2], R[2, 2])
		if z[0]*d[0] + z[1]*d[1] + z[2]*d[2] > wp.float64(0.):
			return -z
		return z
	q = o - sc.pos[s]
	vl = wp.vec3d(R[0, 0]*q[0] + R[1, 0]*q[1] + R[2, 0]*q[2], R[0, 1]*q[0] + R[1, 1]*q[1] + R[2, 1]*q[2],
		R[0, 2]*q[0] + R[1, 2]*q[1] + R[2, 2]*q[2])
	dl = wp.vec3d(R[0, 0]*d[0] + R[1, 0]*d[1] + R[2, 0]*d[2], R[0, 1]*d[0] + R[1, 1]*d[1] + R[2, 1]*d[2],
		R[0, 2]*d[0] + R[1, 2]*d[1] + R[2, 2]*d[2])
	x = wp.vec3d(vl[0] + t*dl[0], vl[1] + t*dl[1], vl[2] + t*dl[2])
	n = quadric_normal(sc.kind[s], sc.prm[s], x)
	l = wp.sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2])
	n = wp.vec3d(n[0]/l, n[1]/l, n[2]/l)
	if n[0]*dl[0] + n[1]*dl[1] + n[2]*dl[2] > sc.tol[s][2]:
		n = -n
	return wp.vec3d(R[0, 0]*n[0] + R[0, 1]*n[1] + R[0, 2]*n[2], R[1, 0]*n[0] + R[1, 1]*n[1] + R[1, 2]*n[2],
		R[2, 0]*n[0] + R[2, 1]*n[1] + R[2, 2]*n[2])

@wp.kernel
def closest_hit(orig: wp.array(dtype=wp.vec3d), dirs: wp.array(dtype=wp.vec3d), sc: Surfaces, kd: KdArrays,
		want_normals: int, out_surf: wp.array(dtype=wp.int32), out_t: wp.array(dtype=wp.float64),
		out_n: wp.array(dtype=wp.vec3d), any_box: wp.array(dtype=wp.int32)):
	r = wp.tid()
	o = orig[r]
	d = dirs[r]
	best_t = wp.float64(wp.inf)
	best_s = wp.int32(-1)
	for k in range(kd.always.shape[0]):
		s = kd.always[k]
		t = surface_hit(sc, s, o, d)
		if t < best_t or (t == best_t and s < best_s):
			best_t = t
			best_s = s
	inv = wp.vec3d(wp.float64(1.)/d[0], wp.float64(1.)/d[1], wp.float64(1.)/d[2])
	# Root box, as KdTree.intersect_bounds()
	t_min = wp.float64(0.)
	t_max = wp.float64(wp.inf)
	for i in range(3):
		lo = kd.bmin[i]
		hi = kd.bmax[i]
		if d[i] < wp.float64(0.):
			lo = kd.bmax[i]
			hi = kd.bmin[i]
		a = (lo - o[i])*inv[i]
		b = (hi - o[i])*inv[i]
		if a > b:
			tmp = a
			a = b
			b = tmp
		t_min = nan_max(t_min, a)
		t_max = nan_min(t_max, b)
	if t_max > wp.float64(0.) and not (t_min > t_max):
		if any_box[0] == 0:
			any_box[0] = 1 # benign race: every writer writes 1
		st_node = stack_i()
		sp = int(0)
		node = int(0)
		st_min = stack_f()
		st_max = stack_f()
		# Front to back, same branch rules as KdTree.traversal()
		while True:
			if best_t < t_min: # this cell starts beyond the best hit (ties still visited)
				# The others are checked one by one: a ray in a split plane (0*inf: nan) leaves the
				# stack unsorted by entry distance.
				if sp == 0:
					break
				sp -= 1
				node = st_node[sp]
				t_min = st_min[sp]
				t_max = st_max[sp]
				continue
			f = kd.flag[node]
			if f != 3:
				sp_pos = kd.split[node]
				pos_a = o[f]
				t_plane = (sp_pos - pos_a)*inv[f]
				c1 = kd.child[node]
				c2 = c1 + 1
				if not ((pos_a < sp_pos) or (pos_a == sp_pos and d[f] <= wp.float64(0.))):
					c1 = c1 + 1
					c2 = c2 - 1
				if t_plane > t_max or t_plane <= wp.float64(0.):
					node = c1
				elif t_plane < t_min:
					node = c2
				else:
					st_node[sp] = c2
					st_min[sp] = t_plane
					st_max[sp] = t_max
					sp += 1
					node = c1
					t_max = t_plane
			else:
				for k in range(kd.leaf_ptr[node], kd.leaf_ptr[node + 1]):
					s = kd.leaf_surfs[k]
					t = surface_hit(sc, s, o, d)
					if t < best_t or (t == best_t and s < best_s):
						best_t = t
						best_s = s
				if sp == 0:
					break
				sp -= 1
				node = st_node[sp]
				t_min = st_min[sp]
				t_max = st_max[sp]
	out_surf[r] = best_s
	out_t[r] = best_t
	if want_normals != 0:
		if best_s >= 0:
			out_n[r] = hit_normal(sc, best_s, o, d, best_t)
		else:
			out_n[r] = wp.vec3d(wp.float64(0.), wp.float64(0.), wp.float64(0.))

def _encode_base(gm):
	"""
	Base surface of a geometry manager as (kind, prm (8), tol (3)), with the values the NumPy code
	computes, or None if it is not one the kernel reproduces: the class must be intersected by
	FlatGeometryManager or QuadricGM as they are (its clips aside), with a get_ABC() and
	_normals_local() of the library.
	"""
	t = type(gm)
	prm = N.zeros(8)
	if t.find_intersections is not GeometryManager.find_intersections or t._to_local is not GeometryManager._to_local:
		return None
	if t._intersect_local is FlatGeometryManager._intersect_local:
		if t._in_aperture is not FlatGeometryManager._in_aperture or t.get_normals is not FlatGeometryManager.get_normals:
			return None
		return PLANE, prm, (0., 0., 0.)
	if t._intersect_local is not QuadricGM._intersect_local or t._inside_local is not QuadricGM._inside_local \
			or t._well_conditioned is not QuadricGM._well_conditioned or t.get_normals is not GeometryManager.get_normals:
		return None
	for base, kind, values in QUADRICS:
		if t.get_ABC is base.get_ABC and t._normals_local is base._normals_local:
			v = values(gm)
			prm[:len(v)] = v
			return kind, prm, (gm._prm_tol, gm._root_rtol**2, gm._normal_flip_tol)
	return None

# Quadric kinds: base class (its get_ABC() and _normals_local()), kind, parameters (same expressions)
QUADRICS = [
	(SphericalGM, SPHERE, lambda gm: (gm.get_radius()**2,)),
	(InfiniteCylinder, CYLINDER, lambda gm: (gm._R**2,)),
	(InfiniteCone, CONE, lambda gm: (gm.c, gm.c**2, gm.a)),
	(Paraboloid, PARABOLOID, lambda gm: (gm.a, gm.b, 2*gm.a, 2*gm.b)),
	(ParabolicCylinder, PARABOLIC_CYLINDER, lambda gm: (gm.a, 2*gm.a)),
	(Ellipsoid, ELLIPSOID, lambda gm: (gm.a, gm.b, gm.c, 2*gm.a, 2*gm.b, 2*gm.c)),
	(FlatQuadricSurfaceGM, FLAT_QUADRIC, lambda gm: (gm.a, gm.b, gm.c, gm.d, gm.e, gm.f, 2.*gm.a, 2.*gm.b)),
]

class _Unsupported(Exception):
	pass

def _encode_clip(clip, frame, out, flags=0, transform=-1):
	"""
	Append the record(s) (kind, flags, transform, i0, i1, prm (8)) of a clip to out, a dict of lists:
	records, frames (rotation, offset), edges. frame: the surface frame (for Bounds). Exact types
	only: a Clip subclass may redefine inside(). Raises _Unsupported otherwise.
	"""
	t = type(clip)
	prm = N.zeros(8)
	i0 = i1 = 0
	strict = F_STRICT if getattr(clip, 'strict', False) else 0
	def frame_index(R, o):
		out['frames'].append((N.asarray(R, dtype=float)[:3,:3], N.asarray(o, dtype=float)[:3]))
		return len(out['frames']) - 1
	if t is CL.Hole:
		return _encode_clip(clip.region, frame, out, flags ^ F_HOLE, transform)
	if t is CL.Transformed:
		if transform >= 0:
			raise _Unsupported('nested Transformed clips')
		return _encode_clip(clip.region, frame, out, flags, frame_index(clip.rotation, clip.offset))
	if t is CL.Rectangle:
		kind = C_RECT
		c = (0., 0.) if clip.center is None else clip.center
		prm[:4] = clip.half_width, clip.half_height, c[0], c[1]
	elif t is CL.Disc:
		kind = C_DISC
		c = (0., 0.) if clip.center is None else clip.center
		prm[:3] = clip.radius**2, c[0], c[1]
	elif t is CL.Slab:
		kind = C_SLAB
		i0 = clip.axis
		if clip.low is not None:
			flags |= F_LOW
			prm[0] = clip.low
		if clip.high is not None:
			flags |= F_HIGH
			prm[1] = clip.high
	elif t is CL.Polygon:
		kind = C_POLYGON
		i0 = len(out['edges'])
		out['edges'].extend(clip.edges())
		i1 = len(out['edges'])
	elif t is CL.Triangle:
		kind = C_TRIANGLE
		uw, uu, ww, denom = clip.constants()
		prm[:] = clip.u[0], clip.u[1], clip.w[0], clip.w[1], uw, uu, ww, denom
	elif t is CL.Hexagon:
		kind = C_HEXAGON
		apothem, slope = clip.constants()
		prm[:3] = apothem, clip.radius, slope
	elif t is CL.Sector:
		kind = C_SECTOR
		c0, s0, c1, s1, wide = clip.constants()
		prm[:4] = c0, s0, c1, s1
		if wide:
			flags |= F_WIDE
	elif t is CL.Bounds:
		shape = clip.shape
		st = type(shape)
		if st not in (BoundaryBox, BoundarySphere, BoundaryCylinder, BoundaryPlane):
			raise _Unsupported('bounding shape %s' % st.__name__)
		shape.transform_frame(frame) # as Bounds.inside(), with the surface frame
		if st is BoundaryBox:
			kind = B_BOX
			prm[:6] = N.r_[shape._minpoint, shape._maxpoint]
		elif st is BoundarySphere:
			kind = B_SPHERE
			prm[:4] = shape._temp_loc[0], shape._temp_loc[1], shape._temp_loc[2], shape._radius**2
		else:
			M = N.linalg.inv(shape._temp_frame)
			kind = B_CYLINDER if st is BoundaryCylinder else B_PLANE
			i0 = frame_index(M[:3,:3], M[:3,3])
			if st is BoundaryCylinder:
				prm[0] = shape._R**2
	else:
		raise _Unsupported('clip %s' % t.__name__)
	out['records'].append(((kind, flags | strict, transform, i0, i1), prm))

def _encode(gm, frame):
	"""
	(kind, prm, tol, clip records, frames, edges) of a geometry manager placed at frame, or None if
	the kernel does not reproduce it (see _encode_base, _encode_clip).
	"""
	base = _encode_base(gm)
	if base is None:
		return None
	out = {'records': [], 'frames': [], 'edges': []}
	try:
		for clip in gm.get_clips():
			_encode_clip(clip, frame, out)
	except _Unsupported:
		return None
	return base + (out,)

def default_device():
	return 'cuda:0' if wp.is_cuda_available() else 'cpu'

class WarpClosestHit:
	"""
	Closest hits of ray bundles in an assembly's surfaces, with its Kd tree, on one device.
	Built for one trace: surface frames and apertures are read once, at construction.
	"""
	def __init__(self, surfaces, kd_tree, device=None):
		"""
		Arguments:
		surfaces - the assembly's surfaces, in engine order.
		kd_tree - the accel_tree.KdTree built for these surfaces.
		device - Warp device: 'cpu', 'cuda', 'cuda:0', ... Default: the first GPU if any.
		"""
		self.device = default_device() if device is None else device
		self._surfaces, self._kd_tree, self._cpu = surfaces, kd_tree, None
		n = len(surfaces)
		kinds = N.full(n, UNSUPPORTED, dtype=N.int32)
		prms, tols = N.zeros((n, 8)), N.zeros((n, 3))
		clip_ptr = N.zeros(n+1, dtype=N.int32)
		info, cprm, frot, foff, edges = [], [], [], [], []
		for s, surf in enumerate(surfaces):
			enc = _encode(surf.get_geometry_manager(), surf._temp_frame)
			if enc is not None:
				kinds[s], prms[s], tols[s], out = enc
				nf, ne = len(frot), len(edges)
				for (kind, flags, tr, i0, i1), p in out['records']:
					if tr >= 0:
						tr += nf
					if kind in (B_CYLINDER, B_PLANE):
						i0 += nf
					elif kind == C_POLYGON:
						i0, i1 = i0 + ne, i1 + ne
					info.append((kind, flags, tr, i0, i1))
					cprm.append(p)
				frot.extend(R for R, _ in out['frames'])
				foff.extend(o for _, o in out['frames'])
				edges.extend(out['edges'])
			clip_ptr[s+1] = len(info)
		self.kinds = kinds
		self.unsupported = N.flatnonzero(kinds == UNSUPPORTED)

		F = N.array([s._temp_frame for s in surfaces]).reshape(n, 4, 4)
		A = lambda x, dt, shape=None: wp.array(N.ascontiguousarray(x).reshape(shape) if shape else N.ascontiguousarray(x),
			dtype=dt, device=self.device)
		sc = Surfaces()
		sc.rot = A(F[:,:3,:3], wp.mat33d)
		sc.pos = A(F[:,:3,3], wp.vec3d)
		sc.kind = A(kinds, wp.int32)
		sc.prm = A(prms, prm8)
		sc.tol = A(tols, wp.vec3d)
		sc.clip_ptr = A(clip_ptr, wp.int32)
		sc.clip_info = A(N.array(info, dtype=N.int32), vec5i, (-1, 5))
		sc.clip_prm = A(N.array(cprm, dtype=float), prm8, (-1, 8))
		sc.frame_rot = A(N.array(frot, dtype=float), wp.mat33d, (-1, 3, 3))
		sc.frame_off = A(N.array(foff, dtype=float), wp.vec3d, (-1, 3))
		sc.edges = A(N.array(edges, dtype=float), wp.vec4d, (-1, 4))
		kd = KdArrays()
		kd.always = A(kd_tree.always_relevant.astype(N.int32), wp.int32)
		kd.flag = A(kd_tree.node_flag.astype(N.int32), wp.int32)
		kd.split = A(kd_tree.node_split.astype(float), wp.float64)
		kd.child = A(kd_tree.node_child.astype(N.int32), wp.int32)
		kd.leaf_ptr = A(kd_tree.leaf_ptr.astype(N.int32), wp.int32)
		kd.leaf_surfs = A(kd_tree.leaf_surfs.astype(N.int32), wp.int32)
		kd.bmin = wp.vec3d(*map(float, kd_tree.minpoint))
		kd.bmax = wp.vec3d(*map(float, kd_tree.maxpoint))
		self._sc, self._kd = sc, kd
		self._has_always = kd_tree.always_relevant.size > 0

	# Below this many rays, a GPU launch (and its copies) costs more than the CPU kernel
	SMALL = 20000

	def for_rays(self, n):
		"""
		This search, or for fewer than SMALL rays on a GPU, its twin on the CPU (built once): the
		kernel gives the same hits on every device, and small calls are faster on the CPU.
		"""
		if n >= self.SMALL or self.device == 'cpu':
			return self
		if self._cpu is None:
			self._cpu = WarpClosestHit(self._surfaces, self._kd_tree, 'cpu')
		return self._cpu

	def closest_hit(self, bundle, normals=False):
		"""
		Nearest hit of each ray among the supported surfaces.

		Returns:
		surf - int array (nrays): index of the surface hit, -1 if none.
		t - float array (nrays): parametric distance to it (inf if none).
		any_inter - False if no ray enters the Kd tree and no surface is always tested
			(KdTree.traversal()'s first output).
		and if normals: a 3 by nrays array of the unit normals at the hits, facing the incoming rays,
			as the surfaces' get_normals() return them (zero for rays that hit nothing).
		"""
		n = bundle.get_num_rays()
		if n == 0:
			res = N.full(0, -1, dtype=int), N.zeros(0), self._has_always
			return res + (N.zeros((3, 0)),) if normals else res
		dev = self.device
		from tracer.array_module import xp_of
		if xp_of(bundle.get_vertices()) is not N:
			return self._closest_hit_device(bundle, normals)
		o = wp.array(N.ascontiguousarray(bundle.get_vertices().T), dtype=wp.vec3d, device=dev)
		d = wp.array(N.ascontiguousarray(bundle.get_directions().T), dtype=wp.vec3d, device=dev)
		out_s = wp.empty(n, dtype=wp.int32, device=dev)
		out_t = wp.empty(n, dtype=wp.float64, device=dev)
		out_n = wp.empty(n if normals else 1, dtype=wp.vec3d, device=dev)
		any_box = wp.zeros(1, dtype=wp.int32, device=dev)
		wp.launch(closest_hit, dim=n, inputs=[o, d, self._sc, self._kd, int(normals)],
			outputs=[out_s, out_t, out_n, any_box], device=dev)
		res = out_s.numpy().astype(int), out_t.numpy(), bool(any_box.numpy()[0]) or self._has_always
		return res + (out_n.numpy().T,) if normals else res

	def _closest_hit_device(self, bundle, normals):
		"""
		closest_hit() of a bundle whose arrays are on the GPU (CuPy, on this search's device): read
		in place, and the outputs are CuPy arrays (surf, t, normals) without leaving the GPU.
		"""
		import cupy
		if not str(self.device).startswith('cuda'):
			raise ValueError('Rays on the GPU need a search on the GPU, not %s' % self.device)
		n = bundle.get_num_rays()
		o = cupy.ascontiguousarray(bundle.get_vertices().T)
		d = cupy.ascontiguousarray(bundle.get_directions().T)
		out_s = cupy.empty(n, dtype=cupy.int32)
		out_t = cupy.empty(n, dtype=cupy.float64)
		out_n = cupy.empty((n if normals else 1, 3), dtype=cupy.float64)
		any_box = cupy.zeros(1, dtype=cupy.int32)
		cupy.cuda.get_current_stream().synchronize() # the inputs are written (Warp has its own stream)
		wp.launch(closest_hit, dim=n, inputs=[wp.from_dlpack(o, dtype=wp.vec3d), wp.from_dlpack(d, dtype=wp.vec3d),
			self._sc, self._kd, int(normals)], outputs=[wp.from_dlpack(out_s), wp.from_dlpack(out_t),
			wp.from_dlpack(out_n, dtype=wp.vec3d), wp.from_dlpack(any_box)], device=self.device)
		wp.synchronize_device(self.device)
		res = out_s.astype(int), out_t, bool(any_box.get()[0]) or self._has_always
		return res + (out_n.T,) if normals else res
