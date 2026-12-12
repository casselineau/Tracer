# Implements a circular paraboloid surface
#
# References:
# [1] http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter4.htm
# [2] http://en.wikipedia.org/wiki/Parabola

import numpy as N
from .quadric import QuadricGM
from .spatial_geometry import rotx, roty, rotz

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
		return N.vstack((2*hits[0]*self.a, 2*hits[1]*self.b, -N.ones(hits.shape[1])))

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
	
	def _inside_local(self, coords):
		"""Only intersections below the plane cutting the circular aperture."""
		return (coords[:,2] <= self._h) & (coords[:,2] >= 0)
	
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
			resolution = 40
		resolution = int(resolution)
		# Generate a circular-edge mesh using polar coordinates.
		r_end = self._R*(1+1./resolution)
		rs = N.r_[0:r_end:self._R/resolution]
		# Make the circumferential points at the requested resolution.
		ang_end = 2*N.pi*(1.+1./resolution)
		angs = N.r_[0:ang_end:2*N.pi/resolution][:resolution+1]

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
		if resolution is None:
			resolution = 40
		resolution = int(resolution)

		# Generate a circular-edge mesh using polar coordinates.
		r_end = self._R*(1.+1./resolution)
		r = N.r_[0:r_end:self._R/resolution]

		# Make the circumferential points at the requested resolution.
		ang_end = 2.*N.pi*(1+1./resolution)
		ang = N.r_[0:ang_end:2*N.pi/resolution][:resolution+1]
		
		eners = N.histogram2d(rads, angs, bins=[r, ang], weights=eners)[0]
		rs = N.tile(r,(len(ang)-1,1)).T
		dangs = N.repeat(N.vstack(ang[1:]-ang[:-1]), len(r)-1, axis=1)
		# Area of z = a r^2 over [r0, r1] x dang: dang [(1 + 4a^2 r^2)^(3/2)]_r0^r1 / (12 a^2).
		areas = dangs*((4.*self.a**2*rs[1:]**2+1.)**(3./2.)-(4.*self.a**2*rs[:-1]**2+1.)**(3./2.))/(12.*self.a**2)
		flux = eners/areas
		return N.hstack(flux)
		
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

	def _inside_local(self, coords):
		"""Only intersections inside the hexagonal aperture."""
		abs_x = N.abs(coords[:,0])
		abs_y = N.abs(coords[:,1])
		return (abs_x <= N.sqrt(3)*self._R/2.) & (abs_y <= self._R - N.tan(N.pi/6.)*abs_x)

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

	def _inside_local(self, coords):
		"""Only intersections inside the rectangular aperture."""
		if self._off_axis_normal is not None:
			# Rectangle frame: centered on the off-axis section and normal to the off-axis normal.
			coords = N.matmul(self._rect_rot, coords + N.vstack(self._rect_center))
		return (N.abs(coords[:,0]) <= self._w) & (N.abs(coords[:,1]) <= self._h)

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
		return N.vstack((2*hits[0]*self.a, N.zeros(hits.shape[1]), -N.ones(hits.shape[1])))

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
	
	def _inside_local(self, coords):
		"""Only intersections within the trough length and below the aperture plane."""
		return (N.abs(coords[:,1]) <= self._l/2.) & (coords[:,2] <= self._h) & (coords[:,2] >= 0.)
	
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

