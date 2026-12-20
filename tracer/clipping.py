"""
Clipping of surfaces.

A geometry manager is a base surface (a plane, or a quadric: sphere, cylinder, cone, paraboloid,
parabolic cylinder, ellipsoid, z = f(x, y) quadric) and a sequence of clips. A hit is on the surface
if every clip keeps it. Clips are regions of the surface's local frame (or of the scene, for Bounds);
Hole(region) keeps the hits outside the region.

Each geometry class builds its clips from its own parameters (its _clips() method); clipped(gm, ...)
adds clips to any geometry:

	clipped(Paraboloid(a, b), Hexagon(R), Hole(Disc(r)))

Each clip is evaluated by inside(x, y, z, gm) with NumPy, and by the Warp kernel
(tracer.warp_backend) with the same operations in the same order, so that the compiled closest-hit
search finds the same hits, bitwise. x, y, z are the local coordinates of the hits (arrays of any
shape; z is 0 for flat surfaces), gm the geometry manager (for its working frame, see Bounds).

Boundaries: points on the boundary of a region are inside it unless strict=True. A hole is usually
strict, so that its boundary stays on the surface.
"""
import numpy as N
from tracer.array_module import xp_of, to_numpy

class Clip(object):
	"""Base class: a region of the surface's local frame that keeps the hits inside it."""
	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		raise NotImplementedError

	def __repr__(self):
		args = ', '.join('%s=%r' % kv for kv in vars(self).items())
		return '%s(%s)' % (type(self).__name__, args)

def _le(a, b, strict):
	return a < b if strict else a <= b

class Rectangle(Clip):
	"""
	|x - cx| <= half_width and |y - cy| <= half_height.
	center - (cx, cy), default the origin.
	"""
	def __init__(self, half_width, half_height, center=None, strict=False):
		self.half_width = float(half_width)
		self.half_height = float(half_height)
		self.center = None if center is None else (float(center[0]), float(center[1]))
		self.strict = bool(strict)

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		if self.center is not None:
			x, y = x - self.center[0], y - self.center[1]
		return _le(xp.abs(x), self.half_width, self.strict) & _le(xp.abs(y), self.half_height, self.strict)

class Disc(Clip):
	"""(x - cx)**2 + (y - cy)**2 <= radius**2. center - (cx, cy), default the origin."""
	def __init__(self, radius, center=None, strict=False):
		self.radius = float(radius)
		self.center = None if center is None else (float(center[0]), float(center[1]))
		self.strict = bool(strict)

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		if self.center is not None:
			x, y = x - self.center[0], y - self.center[1]
		return _le(x**2 + y**2, self.radius**2, self.strict)

class Slab(Clip):
	"""low <= coordinate <= high along a local axis (0, 1, 2: x, y, z); None: no limit on that side."""
	def __init__(self, axis, low=None, high=None, strict=False):
		self.axis = int(axis)
		self.low = None if low is None else float(low)
		self.high = None if high is None else float(high)
		self.strict = bool(strict)

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		c = (x, y, z)[self.axis]
		keep = xp.ones(N.shape(c), dtype=bool)
		if self.low is not None:
			keep &= _le(self.low, c, self.strict)
		if self.high is not None:
			keep &= _le(c, self.high, self.strict)
		return keep

class Polygon(Clip):
	"""Inside a simple polygon (vertices: 2 by m, in sequence, either orientation), boundary included."""
	def __init__(self, vertices):
		self.vertices = N.asarray(vertices, dtype=float)[:2]

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		return in_polygon(self.vertices, x, y)

	def edges(self):
		"""Edges (x0, y0, x1, y1), each ordered as in_polygon() orders it."""
		ax, ay = self.vertices
		bx, by = N.roll(ax, -1), N.roll(ay, -1)
		out = []
		for k in range(self.vertices.shape[1]):
			x0, y0, x1, y1 = ax[k], ay[k], bx[k], by[k]
			if (y0 > y1) or (y0 == y1 and x0 > x1):
				x0, y0, x1, y1 = x1, y1, x0, y0
			out.append((x0, y0, x1, y1))
		return out

def in_polygon(profile, x, y):
	"""
	Points (x, y arrays) inside a simple polygon or on its boundary.

	profile - (2, m) vertices in sequence (either orientation; closed or not).
	Even-odd crossing rule with half-open edges ((a_y > y) != (b_y > y)), plus the points
	exactly on an edge (zero cross product within the edge's box). The same arithmetic, edge by
	edge, can be reproduced exactly in compiled kernels.
	"""
	xp = xp_of(x, y)
	x, y = xp.asarray(x, dtype=float), xp.asarray(y, dtype=float)
	ax, ay = profile[0], profile[1]
	bx, by = N.roll(ax, -1), N.roll(ay, -1) # the vertices: NumPy
	inside = xp.zeros(xp.broadcast(x, y).shape, dtype=bool)
	on_edge = xp.zeros_like(inside)
	for k in range(profile.shape[1]):
		x0, y0, x1, y1 = ax[k], ay[k], bx[k], by[k]
		if (y0 > y1) or (y0 == y1 and x0 > x1): # same arithmetic for an edge in either direction
			x0, y0, x1, y1 = x1, y1, x0, y0
		if y0 != y1:
			straddle = (y0 > y) != (y1 > y)
			x_cross = x0 + (y - y0)*(x1 - x0)/(y1 - y0)
			inside ^= straddle & (x < x_cross)
		on_edge |= ((x1 - x0)*(y - y0) - (y1 - y0)*(x - x0) == 0.) & \
			(x >= min(x0, x1)) & (x <= max(x0, x1)) & (y >= y0) & (y <= y1)
	return inside | on_edge

class Triangle(Clip):
	"""
	Inside the triangle of the origin and the vertices u, w (2D), its boundary included: barycentric
	coordinates of the point relative to u and w.
	"""
	def __init__(self, u, w):
		self.u = N.array(u, dtype=float)[:2]
		self.w = N.array(w, dtype=float)[:2]

	def constants(self):
		u, w = self.u, self.w
		uw = N.dot(u, w)
		uu, ww = N.dot(u, u), N.dot(w, w)
		return uw, uu, ww, uw**2 - uu*ww

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		u, w = self.u, self.w
		uw, uu, ww, denom = self.constants()
		pu = x*u[0] + y*u[1]
		pw = x*w[0] + y*w[1]
		b0 = (uw*pw - ww*pu)/denom
		b1 = (uw*pu - uu*pw)/denom
		return (b0 >= 0) & (b1 >= 0) & (b0 + b1 <= 1.)

class Hexagon(Clip):
	"""Regular hexagon of circumradius radius, centred on the origin, two sides parallel to y."""
	def __init__(self, radius):
		self.radius = float(radius)

	def constants(self):
		return N.sqrt(3)*self.radius/2., N.tan(N.pi/6.)

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		apothem, slope = self.constants()
		abs_x = xp.abs(x)
		abs_y = xp.abs(y)
		return (abs_x <= apothem) & (abs_y <= self.radius - slope*abs_x)

class Sector(Clip):
	"""
	Azimuth (angle of (x, y) from the local x axis, counterclockwise, in [0, 2 pi)) between
	phi_min and phi_max (0 <= phi_min < phi_max <= 2 pi), edges included. Tested with the signs of
	cross products with the edge directions, without computing angles: exact operations, the same
	with NumPy and compiled code.
	"""
	def __init__(self, phi_min, phi_max):
		if not 0. <= phi_min < phi_max <= 2.*N.pi:
			raise ValueError('Sector needs 0 <= phi_min < phi_max <= 2 pi, got %r, %r' % (phi_min, phi_max))
		self.phi_min = float(phi_min)
		self.phi_max = float(phi_max)

	def constants(self):
		"""Edge directions (cos, sin) and whether the sector is wider than pi."""
		return N.cos(self.phi_min), N.sin(self.phi_min), N.cos(self.phi_max), N.sin(self.phi_max), \
			self.phi_max - self.phi_min > N.pi

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		c0, s0, c1, s1, wide = self.constants()
		from_min = c0*y - s0*x # cross(edge min, p): >= 0 counterclockwise of the min edge
		to_max = x*s1 - y*c1 # cross(p, edge max): >= 0 clockwise of the max edge
		if wide: # outside: strictly within the complementary sector, narrower than pi
			return ~((from_min < 0.) & (to_max < 0.))
		return (from_min >= 0.) & (to_max >= 0.)

class Hole(Clip):
	"""Keeps the hits outside region (a clip)."""
	def __init__(self, region):
		self.region = region

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		return ~self.region.inside(x, y, z, gm)

class Transformed(Clip):
	"""
	region evaluated in another frame: at the points rotation (p + offset), p the local coordinates.
	rotation - 3 by 3; offset - 3 (summed in a fixed order, as the compiled code).
	"""
	def __init__(self, region, rotation, offset):
		self.region = region
		self.rotation = N.array(rotation, dtype=float)[:3,:3]
		self.offset = N.array(offset, dtype=float).reshape(3)

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		R, o = self.rotation, self.offset
		px, py, pz = x + o[0], y + o[1], z + o[2]
		return self.region.inside(R[0,0]*px + R[0,1]*py + R[0,2]*pz, R[1,0]*px + R[1,1]*py + R[1,2]*pz,
			R[2,0]*px + R[2,1]*py + R[2,2]*pz, gm)

class Bounds(Clip):
	"""
	Inside a bounding volume (tracer.boundary_shape: BoundaryBox, BoundarySphere, BoundaryCylinder,
	BoundaryPlane) given in the surface's local frame: the volume is moved with the surface's working
	frame, and the hits are tested in global coordinates (see GeometryManager.to_global()).
	"""
	def __init__(self, shape):
		self.shape = shape

	def inside(self, x, y, z, gm=None):
		xp = xp_of(x, y, z)
		self.shape.transform_frame(gm._working_frame)
		# boundary shapes test NumPy points: on the CPU
		x, y, z = (to_numpy(a) for a in (x, y, z))
		g = gm.to_global(N.stack(N.broadcast_arrays(x, y, z)).reshape(3, -1))
		return xp.asarray(self.shape.in_bounds(g.T).reshape(N.shape(x)))

def inside_all(clips, x, y, z, gm=None):
	"""Hits kept by every clip (boolean array of the shape of x)."""
	xp = xp_of(x, y, z)
	keep = xp.ones(N.shape(x), dtype=bool)
	for c in clips:
		keep &= c.inside(x, y, z, gm)
	return keep

def clipped(gm, *clips):
	"""
	A copy of the geometry manager gm with these clips added to its own (all must keep a hit).
	Example: clipped(Paraboloid(a, b), Hexagon(R), Hole(Disc(r))).
	"""
	import copy
	new = copy.copy(gm)
	new.added_clips = tuple(getattr(gm, 'added_clips', ())) + tuple(clips)
	return new
