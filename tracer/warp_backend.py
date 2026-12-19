"""
Compiled closest-hit search for TracerEngine.ray_tracer(backend='warp'), with NVIDIA Warp
(https://github.com/NVIDIA/warp), on the CPU or a CUDA GPU.

One kernel thread per ray walks the Kd tree (accel_tree.KdTree) front to back and intersects
the flat and quadric surfaces of its leaves, keeping the nearest hit (ties: the lowest surface index, as in
the sequential NumPy loop). The arithmetic follows the NumPy geometry managers step by step,
in float64 and without fused multiply-adds, so the hits are bitwise those of the NumPy path.
Only the closest-hit search moves to the kernel: optics, sources and the ray tree are
unchanged, and get the same rays in the same order.

Surfaces of other types (subclasses that redefine their geometry, quadrics clipped other than
by an axis-aligned box: angular ranges, hexagons, bounding volumes) are intersected by their
NumPy geometry managers, against every ray, and merged with the
kernel's result in surface order.
"""
import numpy as N
import warp as wp

from tracer.flat_surface import FlatGeometryManager, FiniteFlatGM, RectPlateGM, RoundPlateGM, \
	StraightCutRoundPlateGM, PerforatedRectPlateGM, ExtrudedRectPlateGM
from tracer.triangular_face import TriangularFace
from tracer.polygon import FlatSimplePolygonGM, PerforatedPolygonGM
from tracer.sphere_surface import SphericalGM, HemisphereGM, SphericalRectFacet
from tracer.cylinder import InfiniteCylinder, FiniteCylinder, RectCutCylinder
from tracer.cone import InfiniteCone, FiniteCone, RectCutCone, ConicalFrustum, RectCutConicalFrustum
from tracer.paraboloid import Paraboloid, ParabolicDishGM, RectangularParabolicDishGM, ParabolicCylinder, \
	ParabolicTroughGM
from tracer.ellipsoid import Ellipsoid, EllipsoidGM

wp.config.quiet = True
# Without contraction, a*b + c rounds a*b first, as NumPy does (CUDA fuses by default).
wp.set_module_options({'fuse_fp': False})

UNSUPPORTED, PLANE, RECT, ROUND, TRIANGLE, POLYGON = -1, 0, 1, 2, 3, 4
# Quadrics: kind >= SPHERE, one per get_ABC() formula
SPHERE, CYLINDER, CONE, PARABOLOID, PARABOLIC_CYLINDER, ELLIPSOID = 10, 11, 12, 13, 14, 15
EPS = float(N.finfo(float).eps)
EXCL_CIRCLE, EXCL_RECT = 0, 1
STACK = 64 # Kd traversal stack; KdTree depths are far below this
prm8 = wp.types.vector(length=8, dtype=wp.float64)
stack_i = wp.types.vector(length=STACK, dtype=wp.int32)
stack_f = wp.types.vector(length=STACK, dtype=wp.float64)

@wp.struct
class Surfaces:
	rot: wp.array(dtype=wp.mat33d) # surface frame rotation (columns: local axes)
	pos: wp.array(dtype=wp.vec3d) # surface frame origin
	kind: wp.array(dtype=wp.int32) # aperture kind, UNSUPPORTED: not tested here
	prm: wp.array(dtype=prm8) # aperture parameters (see _encode)
	poly_ptr: wp.array(dtype=wp.int32) # polygon edges of surface s: edges[poly_ptr[s]:poly_ptr[s+1]]
	edges: wp.array(dtype=wp.vec4d) # x0, y0, x1, y1, ordered as in polygon.in_polygon()
	excl_ptr: wp.array(dtype=wp.int32) # holes of surface s: excl[excl_ptr[s]:excl_ptr[s+1]]
	excl_kind: wp.array(dtype=wp.int32)
	excl: wp.array(dtype=wp.vec4d) # circle: cx, cy, r**2; rectangle: cx, cy, half width, half height
	# Quadrics: candidates kept within clip (x min, x max, y min, ..., z max; infinite: no test)
	# if has_clip; tol: QuadricGM._prm_tol, _root_rtol**2, _normal_flip_tol
	clip: wp.array(dtype=prm8)
	has_clip: wp.array(dtype=wp.int32)
	tol: wp.array(dtype=wp.vec3d)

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
def in_polygon(sc: Surfaces, s: int, x: wp.float64, y: wp.float64) -> bool:
	# polygon.in_polygon(), edge by edge
	inside = bool(False)
	on_edge = bool(False)
	for k in range(sc.poly_ptr[s], sc.poly_ptr[s + 1]):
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
def in_aperture(sc: Surfaces, s: int, x: wp.float64, y: wp.float64) -> bool:
	kind = sc.kind[s]
	p = sc.prm[s]
	inside = bool(True)
	if kind == RECT: # RectPlateGM
		inside = wp.abs(x) <= p[0] and wp.abs(y) <= p[1]
	elif kind == ROUND: # RoundPlateGM, StraightCutRoundPlateGM
		r2 = x*x + y*y
		inside = r2 <= p[0]
		if p[2] != wp.float64(0.):
			inside = inside and r2 >= p[1]
		if p[3] != wp.float64(0.):
			inside = inside and x <= p[4]
	elif kind == TRIANGLE: # TriangularFace
		pu = x*p[0] + y*p[1]
		pw = x*p[2] + y*p[3]
		b0 = (p[4]*pw - p[6]*pu)/p[7]
		b1 = (p[4]*pu - p[5]*pw)/p[7]
		inside = b0 >= wp.float64(0.) and b1 >= wp.float64(0.) and b0 + b1 <= wp.float64(1.)
	elif kind == POLYGON: # FlatSimplePolygonGM
		inside = in_polygon(sc, s, x, y)
	if inside:
		for k in range(sc.excl_ptr[s], sc.excl_ptr[s + 1]):
			e = sc.excl[k]
			if sc.excl_kind[k] == EXCL_CIRCLE: # perforations
				dx = x - e[0]
				dy = y - e[1]
				if not (dx*dx + dy*dy >= e[2]):
					inside = False
			else: # ExtrudedRectPlateGM
				if wp.abs(x - e[0]) < e[2] and wp.abs(y - e[1]) < e[3]:
					inside = False
	return inside

@wp.func
def flat_hit(sc: Surfaces, s: int, v: wp.vec3d, d: wp.vec3d) -> wp.float64:
	# FlatGeometryManager and FiniteFlatGM._intersect_local, local rays
	inf = wp.float64(wp.inf)
	if not (wp.abs(d[2]) > wp.float64(1e-7)):
		return inf
	t = -v[2]/d[2]
	if t < wp.float64(1e-7) or t != t:
		return inf
	if in_aperture(sc, s, v[0] + t*d[0], v[1] + t*d[1]):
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
	return x # SPHERE

@wp.func
def dot3(a: wp.vec3d, b: wp.vec3d) -> wp.float64:
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] # left to right, as QuadricGM's dot

@wp.func
def quadric_valid(sc: Surfaces, s: int, kind: int, p: prm8, v: wp.vec3d, d: wp.vec3d, t: wp.float64) -> bool:
	# Beyond _prm_tol, inside the clip box (_inside_local)
	if not (t > sc.tol[s][0]):
		return False
	if sc.has_clip[s] != 0:
		c = sc.clip[s]
		for i in range(3):
			x = v[i] + d[i]*t
			lo = c[2*i]
			hi = c[2*i + 1]
			if lo != -wp.float64(wp.inf) and not (x >= lo):
				return False
			if hi != wp.float64(wp.inf) and not (x <= hi):
				return False
	return True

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
	if kind >= SPHERE:
		return quadric_hit(sc, s, kind, vl, dl)
	return flat_hit(sc, s, vl, dl)

@wp.func
def hit_normal(sc: Surfaces, s: int, o: wp.vec3d, d: wp.vec3d, t: wp.float64) -> wp.vec3d:
	# Unit normal at the hit, facing the incoming ray, in global coordinates, with the operations of
	# FlatGeometryManager.get_normals or GeometryManager.get_normals (sums in their fixed order).
	R = sc.rot[s]
	if sc.kind[s] < SPHERE:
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

def _encode(gm):
	"""
	Aperture of a geometry manager as (kind, prm (8), polygon edges, holes (kind, vec4) list),
	with the same floating-point values the NumPy code compares with. Exact types only: a
	subclass may redefine the aperture, so it is UNSUPPORTED (intersected by NumPy).
	"""
	prm = N.zeros(8)
	edges, holes = [], []
	cls = type(gm)
	if cls in (FlatGeometryManager, FiniteFlatGM):
		kind = PLANE
	elif cls in (RectPlateGM, PerforatedRectPlateGM, ExtrudedRectPlateGM):
		kind = RECT
		prm[:2] = gm._half_dims[0,0], gm._half_dims[1,0]
	elif cls in (RoundPlateGM, StraightCutRoundPlateGM):
		kind = ROUND
		prm[0] = gm._Re**2
		if gm._Ri is not None:
			prm[1:3] = gm._Ri**2, 1.
		if cls is StraightCutRoundPlateGM and gm.x_cut is not None:
			prm[3:5] = 1., gm.x_cut
	elif cls is TriangularFace:
		kind = TRIANGLE
		u, w = gm._verts[:2,0], gm._verts[:2,1]
		uw = N.dot(u, w)
		uu, ww = N.dot(u, u), N.dot(w, w)
		prm[:] = u[0], u[1], w[0], w[1], uw, uu, ww, uw**2 - uu*ww
	elif cls in (FlatSimplePolygonGM, PerforatedPolygonGM):
		kind = POLYGON
		profile = N.asarray(gm.profile, dtype=float)[:2]
		ax, ay = profile[0], profile[1]
		bx, by = N.roll(ax, -1), N.roll(ay, -1)
		for k in range(profile.shape[1]):
			x0, y0, x1, y1 = ax[k], ay[k], bx[k], by[k]
			if (y0 > y1) or (y0 == y1 and x0 > x1):
				x0, y0, x1, y1 = x1, y1, x0, y0
			edges.append((x0, y0, x1, y1))
	else:
		return UNSUPPORTED, prm, edges, holes
	if cls in (PerforatedRectPlateGM, PerforatedPolygonGM):
		radii = N.ravel(gm.extr_radii)
		for (cx, cy), r2 in zip(N.asarray(gm.extr_centers)[:,:2], radii**2):
			holes.append((EXCL_CIRCLE, (cx, cy, r2, 0.)))
	elif cls is ExtrudedRectPlateGM:
		cx, cy = N.ravel(gm.extr_center)[:2]
		holes.append((EXCL_RECT, (cx, cy, gm.extr_half_dims[0,0], gm.extr_half_dims[1,0])))
	return kind, prm, edges, holes

def _encode_quadric(gm):
	"""
	Quadric as (kind, prm (8), clip (8), has_clip, (prm_tol, root_rtol**2)), with the values the
	NumPy code computes (same expressions); None if not supported (exact types only).
	"""
	cls = type(gm)
	prm = N.zeros(8)
	inf = N.inf
	box = [-inf, inf, -inf, inf, -inf, inf] # x min, x max, y min, y max, z min, z max
	def sym(axis, half): # |coord| <= half
		box[2*axis], box[2*axis+1] = -half, half
	has_clip = True
	if cls in (SphericalGM, HemisphereGM, SphericalRectFacet):
		kind = SPHERE
		prm[0] = gm.get_radius()**2
		if cls is SphericalGM:
			has_clip = False
		else:
			box[5] = 0 # z <= 0
			if cls is SphericalRectFacet:
				sym(0, gm.lx/2.)
				sym(1, gm.ly/2.)
	elif cls in (InfiniteCylinder, FiniteCylinder, RectCutCylinder):
		kind = CYLINDER
		prm[0] = gm._R**2
		if cls is InfiniteCylinder:
			has_clip = False
		else:
			if gm._ang_range[0] > 0. or gm._ang_range[1] < 2.*N.pi:
				return None # angular range: arctan2 is not reproduced
			sym(2, gm._half_h)
			if cls is RectCutCylinder:
				sym(0, gm.half_dims[0])
				sym(1, gm.half_dims[1])
	elif cls in (InfiniteCone, FiniteCone, RectCutCone, ConicalFrustum, RectCutConicalFrustum):
		kind = CONE
		prm[:3] = gm.c, gm.c**2, gm.a
		if cls is InfiniteCone:
			has_clip = False
		elif cls in (FiniteCone, RectCutCone):
			box[4], box[5] = 0, gm.h
		else:
			box[4], box[5] = gm.zmin, gm.zmax
		if cls in (RectCutCone, RectCutConicalFrustum):
			sym(0, gm.half_dims[0])
			sym(1, gm.half_dims[1])
	elif cls in (Paraboloid, ParabolicDishGM, RectangularParabolicDishGM):
		kind = PARABOLOID
		prm[:4] = gm.a, gm.b, 2*gm.a, 2*gm.b
		if cls is Paraboloid:
			has_clip = False
		elif cls is ParabolicDishGM:
			box[4], box[5] = 0, gm._h
		else:
			if gm._off_axis_normal is not None:
				return None # rectangle in a rotated frame
			sym(0, gm._w)
			sym(1, gm._h)
	elif cls in (ParabolicCylinder, ParabolicTroughGM):
		kind = PARABOLIC_CYLINDER
		prm[:2] = gm.a, 2*gm.a
		if cls is ParabolicCylinder:
			has_clip = False
		else:
			sym(1, gm._l/2.)
			box[4], box[5] = 0., gm._h
	elif cls in (Ellipsoid, EllipsoidGM):
		kind = ELLIPSOID
		prm[:6] = gm.a, gm.b, gm.c, 2*gm.a, 2*gm.b, 2*gm.c
		has_clip = cls is EllipsoidGM and gm.truncated
		if has_clip:
			for axis, lim in enumerate((gm.xlim, gm.ylim, gm.zlim)):
				box[2*axis], box[2*axis+1] = lim[0], lim[1]
	else:
		return None
	clip = N.zeros(8)
	clip[:6] = box
	return kind, prm, clip, int(has_clip), (gm._prm_tol, gm._root_rtol**2, gm._normal_flip_tol)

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
		n = len(surfaces)
		kinds = N.full(n, UNSUPPORTED, dtype=N.int32)
		prms = N.zeros((n, 8))
		poly_ptr, excl_ptr = N.zeros(n+1, dtype=N.int32), N.zeros(n+1, dtype=N.int32)
		edges, excl, excl_kind = [], [], []
		clips, has_clip, tols = N.zeros((n, 8)), N.zeros(n, dtype=N.int32), N.zeros((n, 3))
		for s, surf in enumerate(surfaces):
			gm = surf.get_geometry_manager()
			kinds[s], prms[s], e, h = _encode(gm)
			if kinds[s] == UNSUPPORTED:
				quadric = _encode_quadric(gm)
				if quadric is not None:
					kinds[s], prms[s], clips[s], has_clip[s], tols[s] = quadric
			edges.extend(e)
			excl.extend(v for _, v in h)
			excl_kind.extend(k for k, _ in h)
			poly_ptr[s+1], excl_ptr[s+1] = len(edges), len(excl)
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
		sc.poly_ptr = A(poly_ptr, wp.int32)
		sc.edges = A(N.array(edges, dtype=float), wp.vec4d, (-1, 4))
		sc.excl_ptr = A(excl_ptr, wp.int32)
		sc.excl_kind = A(N.array(excl_kind, dtype=N.int32), wp.int32)
		sc.excl = A(N.array(excl, dtype=float), wp.vec4d, (-1, 4))
		sc.clip = A(clips, prm8)
		sc.has_clip = A(has_clip, wp.int32)
		sc.tol = A(tols, wp.vec3d)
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
