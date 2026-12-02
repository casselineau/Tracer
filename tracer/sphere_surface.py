# Implements spherical surface 
#
# References:
# [1] http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter1.htm

import numpy as N
from .quadric import QuadricGM

class SphericalGM(QuadricGM):
	"""
	Implements the geometry of a spherical surface below the xy plane (so 
	that rays going down the Z axis hit). To be used as a base class for
	spherical surfaces that select different hit-points. Otherwise, this is a
	closed sphere.
	"""
	def __init__(self, radius=1.):
		"""
		Arguments:  
		radius - Set as the sphere's radius.
		
		Private attributes:
		_rad - radius of the sphere, a float. 
		"""
		QuadricGM.__init__(self)
		self.set_radius(radius)

	def get_radius(self):
		return self._rad
	
	def set_radius(self, rad):
		if rad <= 0:
			raise ValueError("Radius must be positive")
		self._rad = rad
	 
	def _normals_local(self, hits, d):
		"""Normal to the sphere at the local hit points: the radial direction."""
		return hits
	# Ray handling protocol:
	def get_ABC(self, v, d):
		"""
		Coefficients of the quadric equation of the intersection of the local
		rays with the sphere centered on the local origin, [1]
		"""
		A = (d**2).sum(axis=0)
		B = 2.*(d*v).sum(axis=0)
		C = (v**2).sum(axis=0) - self.get_radius()**2
		return A, B, C

	def mesh(self, resolution):
		"""
		Represent the surface as a mesh in local coordinates. Uses spherical-
		coordinates bins, i.e. the points are equally distributed by two angles,
		not by x,y.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**3) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		if resolution == None:
			resolution=40.
		#rng = N.pi + 1./(resolution)
		#theta, phi = N.ogrid[
		#	0:rng:1./(resolution),
		#	0:2*rng:1./(resolution)]
		
		theta = N.vstack(N.linspace(0., N.pi, resolution+1))
		phi = N.linspace(0., 2.*N.pi, resolution*2+1)
		
		x = self._rad * N.sin(theta) * N.cos(phi)
		y = self._rad * N.sin(theta) * N.sin(phi)
		z = N.tile(self._rad * N.cos(theta), (1, x.shape[1]))
		x, y, z = N.around(x, decimals=6), N.around(y, decimals=6), N.around(z, decimals=6)
		return x, y, z
		
	def get_fluxmap(self, eners, local_coords, resolution):
		'''
		Polar mesh for spherical surfaces
		'''

		ths_bin = N.linspace(0., N.pi, resolution+1)
		phis_bin = N.linspace(0., 2.*N.pi, resolution*2+1)
		ths = N.arccos(local_coords[2]/self._rad)
		phis = N.arctan2(local_coords[1], local_coords[0])
		phis[phis<0.] += 2.*N.pi
		eners = N.histogram2d(ths, phis, bins=[ths_bin, phis_bin], weights=eners)[0]
		ths_bin = N.vstack(ths_bin)
		dphi = phis_bin[1:]-phis_bin[:-1]
		areas = self._rad**2.*dphi*(N.cos(ths_bin[:-1])-N.cos(ths_bin[1:]))
		flux = eners/areas
		return N.hstack(flux)

class HemisphereGM(SphericalGM):
	"""
	Trims the SphericalGM by only selecting intersection points in the lower
	hemisphere (z < 0).
	"""
	def _inside_local(self, coords):
		"""Only intersections in the lower hemisphere (local z <= 0)."""
		return coords[:,2] <= 0
	
	def mesh(self, resolution):
		"""
		Represent the surface as a mesh in local coordinates. Uses spherical-
		coordinates bins, i.e. the points are equally distributed by two angles,
		not by x,y.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**3) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		if resolution == None:
			resolution=40.
		rng = N.pi + 1./(resolution)
		theta, phi = N.ogrid[
			N.pi/2:rng:1./(resolution),
			0:2*rng:1./(resolution)]

		x = self._rad * N.sin(theta) * N.cos(phi)
		y = self._rad * N.sin(theta) * N.sin(phi)
		z = N.tile(self._rad * N.cos(theta), (1, x.shape[1]))
		
		return x, y, z

class CutSphereGM(SphericalGM):
	"""
	Trims the SphericalGM by only selecting intersection points inside a
	bounding volume. This GM still can't supply a mesh of itself.
	"""
	def __init__(self, radius=1., bounding_volume=None):
		"""
		Arguments:
		radius - of the sphere to cut.
		bunding_volume - an instance BoundaryShape subclass (see 
			``boundary_shape.py``)
		"""
		SphericalGM.__init__(self, radius)
		self._bound = bounding_volume
	
	def find_intersections(self, frame, ray_bundle):
		if self._bound is not None:
			self._bound.transform_frame(frame)
		return SphericalGM.find_intersections(self, frame, ray_bundle)
	
	def _inside_local(self, coords):
		"""
		Only intersections inside the bounding volume, which is defined in
		global coordinates.
		"""
		if self._bound is None:
			return N.ones((2, coords.shape[2]), dtype=bool)
		glob = self._to_global(coords) # 2 by 3 by k
		return self._bound.in_bounds(glob.transpose(0,2,1).reshape(-1,3)).reshape(2,-1)

class SphericalRectFacet(SphericalGM):
	'''
	A rectangular section of a spherical surface.
	'''

	def __init__(self, radius, lx, ly):
		SphericalGM.__init__(self, radius)
		self.lx = lx
		self.ly = ly

	def _inside_local(self, coords):
		"""Lower hemisphere intersections inside the lx by ly rectangle."""
		return (coords[:,2] <= 0) & (N.abs(coords[:,0]) <= self.lx/2.) & (N.abs(coords[:,1]) <= self.ly/2.)

	def mesh(self, resolution):
		"""
		Represent the surface as a mesh in local coordinates. Uses spherical-
		coordinates bins, i.e. the points are equally distributed by two angles,
		not by x,y.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**3) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""

		if resolution is None:
			resolution = 40.
		if resolution<2:
			resolution = 2
		#x = N.r_[-self.lx/2.: self.lx/2.+self.lx/resolution: self.lx/resolution]
		#y = N.r_[-self.ly/2.: self.ly/2.+self.ly/resolution: self.ly/resolution]
		xs = N.linspace(-self.lx/2, self.lx/2, resolution)
		ys = N.linspace(-self.ly/2, self.ly/2, resolution)
		x, y = N.broadcast_arrays(xs[:,None], ys)

		z = -N.sqrt(self._rad**2.-x**2.-y**2.)

		return x, y, z

