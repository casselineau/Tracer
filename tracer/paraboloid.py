# Implements a circular paraboloid surface
#
# References:
# [1] http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter4.htm
# [2] http://en.wikipedia.org/wiki/Parabola

import numpy as N
from tracer.array_module import xp_of
from tracer.clipping import Slab, Rectangle, Hexagon, Transformed
from .quadric import QuadricGM
from .geometry_manager import resolution_pair
from .spatial_geometry import rotx, roty, rotz
from . import area_sampling

class Paraboloid(QuadricGM):
	"""Implements the geometry of a circular paraboloid surface"""
	def __init__(self, a=1., b=None):
		"""			   
		Arguments: 
		a, b - describe the paraboloid as z = (x/a)**2 + (y/b)**2
			(sorry, legacy)
		
		Private attributes:																  
		a, b - describe the paraboloid as z = a*x**2 + b*y**2
		""" 
		if b is None:
			b = a

		QuadricGM.__init__(self)
		self.a = 1./(a**2)
		self.b = 1./(b**2)

	def _cover_radius(self):
		"""Radius of a disc of the xy plane covering the surface (None: unbounded)."""
		return None

	def _covering(self):
		R = self._cover_radius()
		if R is None:
			return None
		a, b = self.a, self.b
		return area_sampling.polar_map(0., R, lambda x, y, xp: a*x**2 + b*y**2,
			lambda x, y, xp: xp.sqrt(1. + (2.*a*x)**2 + (2.*b*y)**2), key=(a, b))

	def _graph_points(self, xy, xp):
		x, y = xy
		return xp.vstack((x, y, self.a*x**2 + self.b*y**2))

	def _aperture_graph(self, vertices):
		"""The dish (of revolution) over a convex aperture: exact area and sampling (area_sampling.PolygonGraph)."""
		key = N.asarray(vertices, dtype=float).tobytes() + N.float64(self.a).tobytes()
		if getattr(self, '_graph_cache', (None,))[0] != key:
			self._graph_cache = (key, area_sampling.PolygonGraph(vertices, 4.*self.a**2))
		return self._graph_cache[1]

	def _polygon_sample(self, n, xp, vertices):
		graph = self._aperture_graph(vertices)
		points = self._graph_points(graph.sample(xp, n), xp)
		return points, self._unit_normals(points), graph.area()
		
	def get_ABC(self, v, d):
		"""
		Determines the variables forming the relevant quadric equation, [1],
		for the local rays.
		"""
		A = self.a*d[0]**2 + self.b*d[1]**2
		B = 2*self.a*d[0]*v[0] + 2*self.b*d[1]*v[1] - d[2]
		C = self.a*v[0]**2 + self.b*v[1]**2 - v[2]
		return A, B, C
		
	def _normals_local(self, hits, d):
		"""Normal to the paraboloid at the local hit points (partial derivatives)."""
		xp = xp_of(hits)
		return xp.vstack((2*hits[0]*self.a, 2*hits[1]*self.b, -xp.ones(hits.shape[1])))

class ParabolicDishGM(Paraboloid):
	"""
	A paraboloid that marks rays outside its diameter as missing. The
	parameters for the paraboloid's equation are determined from the focal
	length.
	"""
	def __init__(self, diameter, focal_length):
		"""
		Arguments:
		diameter - of the circular aperture created by cutting the paraboloid
			with a plane parallel to the xy plane.
		focal_length - distance of the focal point from the origin.
		"""
		par_param = 2.*N.sqrt(focal_length) # [2]
		Paraboloid.__init__(self, par_param, par_param)
		self._R = float(diameter/2.) # For the mesh
		self._h = float((diameter/2./par_param)**2)
	
	def _clips(self):
		"""Below the plane cutting the circular aperture."""
		return (Slab(2, 0., self._h),)

	def _cover_radius(self):
		return self._R

	def _sample_parent(self, n, xp=N):
		"""
		The dish (paraboloid of revolution within the aperture radius): radius by inversion of the
		area within it, azimuth uniform (direct, no rejection).
		"""
		F, inverse = area_sampling.paraboloid_radial(self.a)
		r = inverse(xp.random.uniform(size=n)*F(self._R), xp)
		phi = xp.random.uniform(0., 2.*N.pi, n)
		points = self._graph_points(xp.vstack((r*xp.cos(phi), r*xp.sin(phi))), xp)
		return points, self._unit_normals(points), 2.*N.pi*F(self._R)

	def area(self):
		if self._clipping_is(ParabolicDishGM):
			return 2.*N.pi*area_sampling.paraboloid_radial(self.a)[0](self._R)
		return Paraboloid.area(self)
	
	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates. Uses polar
		bins, i.e. the points are equally distributed by angle and radius,
		not by x,y.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**2) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		rs, angs = self._bins(resolution)

		x = N.outer(rs, N.cos(angs))
		y = N.outer(rs, N.sin(angs))
		z = self.a*x**2 + self.b*y**2
		return x, y, z

		
	def get_fluxmap(self, eners, local_coords, resolution):
		'''
		Cylindrical mesh based fluxmap for the dish.
		'''
		rads = N.sqrt(N.sum(local_coords[:2]**2., axis=0))
		angs = N.arctan2(local_coords[1], local_coords[0])
		angs[angs<0.] = angs[angs<0.]+2.*N.pi
		r, ang = self._bins(resolution)
		eners = N.histogram2d(rads, angs, bins=[r, ang], weights=eners)[0]
		return N.hstack(eners)/self.cell_areas(resolution)

	def cell_areas(self, resolution):
		"""Areas of the cells of get_fluxmap(resolution), in the same order."""
		r, ang = self._bins(resolution)
		# Area of z = a r^2 over [r0, r1] x dang: dang [(1 + 4a^2 r^2)^(3/2)]_r0^r1 / (12 a^2).
		ring = ((4.*self.a**2*r[1:]**2+1.)**1.5 - (4.*self.a**2*r[:-1]**2+1.)**1.5)/(12.*self.a**2)
		return N.hstack(N.outer(ring, N.diff(ang)))

	resolution_axes = ('radius', 'angle')

	def _bins(self, resolution):
		"""
		Radius and angle bin edges of mesh() and get_fluxmap(): a number of bins along both
		(default 40) or a pair (radial bins, angular bins).
		"""
		n_r, n_a = self.axis_nodes(resolution)
		return n_r.edges(0., self._R), n_a.edges(0., 2.*N.pi)
		
class HexagonalParabolicDishGM(Paraboloid):
	"""
	A paraboloid that marks rays outside a regular hexagon perimeter as
	missing. The parameters for the paraboloid's equation are determined
	from the focal length. The hexagon is oriented with two parallel to the
	Y axis.
	"""	
	def __init__(self, diameter, focal_length):
		"""
		Arguments:
		diameter - of the circle bounding the regular hexagonal aperture of the
			dish.
		focal_length - distance of the focal point from the origin.
		"""
		par_param = 2*N.sqrt(focal_length) # [2]
		Paraboloid.__init__(self, par_param, par_param)
		self._R = diameter/2.
	
	_prm_tol = 0.

	def _clips(self):
		"""The hexagonal aperture."""
		return (Hexagon(self._R),)

	def _cover_radius(self):
		return self._R

	def _hexagon(self):
		R = self._R
		ap = N.sqrt(3)*R/2.
		return N.array([[0., ap, ap, 0., -ap, -ap], [R, R/2., -R/2., -R, -R/2., R/2.]])

	def _sample_parent(self, n, xp=N):
		"""The dish over the hexagon, exactly without rejection (area_sampling.PolygonGraph)."""
		return self._polygon_sample(n, xp, self._hexagon())

	def area(self):
		if self._clipping_is(HexagonalParabolicDishGM):
			return self._aperture_graph(self._hexagon()).area()
		return Paraboloid.area(self)

	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates. Polar grid: the angles
		divide each of the six sectors between hexagon corners (at 30 + k*60 degrees)
		evenly, and the radius at each angle runs from the centre to the hexagon edge.

		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		if resolution is None:
			resolution = 40
		resolution = max(int(resolution), 6)
		per_sector = max(int(N.ceil(resolution/6.)), 1)
		angs = N.linspace(N.pi/6., N.pi/6. + 2.*N.pi, 6*per_sector + 1)
		apothem = N.sqrt(3.)*self._R/2.
		local = N.mod(angs + N.pi/6., N.pi/3.) - N.pi/6. # angle to the normal of the nearest side
		r_edge = apothem/N.cos(local)
		ts = N.linspace(0., 1., resolution + 1)
		x = N.outer(ts, r_edge*N.cos(angs))
		y = N.outer(ts, r_edge*N.sin(angs))
		z = self.a*x**2 + self.b*y**2
		return x, y, z

class RectangularParabolicDishGM(Paraboloid):
	"""
	A paraboloid that marks rays outside a rectangle perimeter as missing i.e.
	the dish has a rectangular aperture. The parameters for the paraboloid's
	equations are determined from the focal length. The sides of the rectangle
	are oriented parallel to the X, Y axes.
	If there is an off axis normal given, the "focal length" is adjusted to place the surface
	at a distance of the focus equal to the focal_length argument given instead of using it directly for the paraboloid focal_length.
	"""
	def __init__(self, width, height, focal_length, off_axis_normal=None):
		self._off_axis_normal = off_axis_normal
		if self._off_axis_normal is not None:
			d = focal_length
			theta_n = N.arccos(off_axis_normal[2])
			theta_r = 2.*theta_n
			r = d*N.sin(theta_r)
			zc = d*(1.-N.cos(theta_r))/2. # cone and parabola intersection.
			focal_length = d*N.cos(theta_r)+zc

			phi = N.arctan2(off_axis_normal[1], off_axis_normal[0]) # phi angle between the pont pof the parabola and the center.
			xc, yc = -r*N.cos(phi), -r*N.sin(phi)
			self._rect_center = -N.array([xc, yc, zc])
			rect_rot = N.dot(roty(-theta_n), rotz(-phi))[:3,:3]
			self._rect_rot = N.dot(rotz(phi)[:3,:3], rect_rot) # rotation that positions the off_normal as z in the frame of reference of the paraboloidal surface.


		self._w, self._h = width/2., height/2.
		self._half_dims = N.c_[[width, height]]/2

		par_param = 2.*N.sqrt(focal_length)
		Paraboloid.__init__(self, par_param, par_param)

	def _clips(self):
		"""
		The rectangular aperture; off axis, in the rectangle's frame (centered on the off-axis
		section and normal to the off-axis normal).
		"""
		rect = Rectangle(self._w, self._h)
		if self._off_axis_normal is not None:
			rect = Transformed(rect, self._rect_rot, self._rect_center)
		return (rect,)

	def _cover_radius(self):
		return None if self._off_axis_normal is not None else float(N.hypot(self._w, self._h))

	def _rectangle(self):
		w, h = self._w, self._h
		return N.array([[-w, w, w, -w], [-h, -h, h, h]])

	def _sample_parent(self, n, xp=N):
		"""On axis: the dish over the rectangle, exactly without rejection (area_sampling.PolygonGraph)."""
		if self._off_axis_normal is not None:
			raise NotImplementedError('Area sampling of off-axis rectangular dishes is not implemented')
		return self._polygon_sample(n, xp, self._rectangle())

	def area(self):
		if self._off_axis_normal is None and self._clipping_is(RectangularParabolicDishGM):
			return self._aperture_graph(self._rectangle()).area()
		return Paraboloid.area(self)

	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**2) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		if resolution == None:
			resolution = 40
		points = N.ceil(resolution*self._half_dims.reshape(-1)*2)
		points[points < 2] = 2 # At least the edges of the range.
		xs = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], int(points[0]))
		ys = N.linspace(-self._half_dims[1,0], self._half_dims[1,0], int(points[1]))

		x, y = N.broadcast_arrays(xs[:,None], ys)

		if self._off_axis_normal is not None:
			shape = x.shape
			locs = N.array([N.hstack(x), N.hstack(y)])
			locs = N.dot(self._rect_rot[:2,:2], locs)
			x = N.reshape(locs[0], shape)-self._rect_center[0]
			y = N.reshape(locs[1], shape)-self._rect_center[1]
	
		z = self.a*x**2 + self.b*y**2
		
		return x, y, z
	
class ParabolicCylinder(QuadricGM):
	"""Implements the geometry of a circular paraboloid surface"""
	def __init__(self, a=1.):
		"""			   
		Arguments: 
		a - describe the paraboloid as z = (x/a)**2
			(sorry, legacy)
		
		Private attributes:																  
		a - describe the paraboloid as z = a*x**2 
		""" 

		QuadricGM.__init__(self)
		self.a = 1./(a**2)

		
	def get_ABC(self, v, d):
		"""
		Determines the variables forming the relevant quadric equation, [1],
		for the local rays.
		"""
		A = self.a*d[0]**2
		B = 2*self.a*d[0]*v[0] - d[2]
		C = self.a*v[0]**2 - v[2]
		return A, B, C
		
	def _normals_local(self, hits, d):
		"""Normal to the parabolic cylinder at the local hit points (partial derivatives)."""
		xp = xp_of(hits)
		return xp.vstack((2*hits[0]*self.a, xp.zeros(hits.shape[1]), -xp.ones(hits.shape[1])))

class ParabolicTroughGM(ParabolicCylinder):
	"""
	A paraboloid that marks rays outside its diameter as missing. The
	parameters for the paraboloid's equation are determined from the focal
	length.
	"""
	def __init__(self, aperture, focal_length, length):
		"""
		Arguments:
		diameter - of the circular aperture created by cutting the paraboloid
			with a plane parallel to the xy plane.
		focal_length - distance of the focal point from the origin.
		"""
		par_param = 2.*N.sqrt(focal_length) # [2]
		ParabolicCylinder.__init__(self, par_param)
		self._l = length
		self._w = float(aperture) # For the mesh
		self._h = float((aperture/2./par_param)**2)
	
	def _clips(self):
		"""Within the trough length and below the aperture plane."""
		return (Slab(1, -self._l/2., self._l/2.), Slab(2, 0., self._h))

	def _covering(self):
		X, a = self._w/2., self.a
		return area_sampling.rectangle_map(-X, X, -self._l/2., self._l/2., lambda x, y, xp: a*x**2,
			lambda x, y, xp: xp.sqrt(1. + (2.*a*x)**2), key=(a,))

	def _arc(self, x, xp=N):
		"""Arc length of the parabola z = a x**2 from 0 to x."""
		k = 2.*self.a
		if k == 0.:
			return x
		return (x*xp.sqrt(1. + (k*x)**2) + xp.arcsinh(k*x)/k)/2.

	def _sample_parent(self, n, xp=N):
		"""
		The trough: x by inversion of the closed-form arc length (Newton steps to rounding, as the
		inverse has no closed form: with k x = sinh(v) the arc length is (sinh(2 v)/2 + v)/(2 k), a
		Kepler-type equation), y uniform along the length. Exact, no rejection.
		"""
		X = self._w/2.
		S = float(self._arc(X))
		target = xp.random.uniform(-S, S, n)
		x = area_sampling.newton_inverse(xp, lambda x: self._arc(x, xp), lambda x: xp.sqrt(1. + (2.*self.a*x)**2),
			target, xp.full(n, -X), xp.full(n, X), xp.clip(target, -X, X), X)
		y = xp.random.uniform(-self._l/2., self._l/2., n)
		points = xp.vstack((x, y, self.a*x**2))
		return points, self._unit_normals(points), 2.*S*self._l

	def area(self):
		if self._clipping_is(ParabolicTroughGM):
			return 2.*float(self._arc(self._w/2.))*self._l
		return ParabolicCylinder.area(self)
	
	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates. Uses polar
		bins, i.e. the points are equally distributed by angle and radius,
		not by x,y.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**2) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		if resolution is None:
			#resolution = 2*N.pi*self._R / 40
			resolution = 40
		# Generate a cylindrical mesh using cylindrical coordinates ncentered on the focal line
		ws = N.linspace(-self._w/2., self._w/2., resolution+1)
		ls = N.linspace(-self._l/2., self._l/2., resolution+1)
		x, y = N.meshgrid(ws, ls)
		z = self.a*x**2
		return x, y, z

