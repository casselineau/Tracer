# Implements spherical surface 
#
# References:
# [1] http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter1.htm

import numpy as N
from .quadric import QuadricGM
from .geometry_manager import resolution_pair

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

	def _sample_parent(self, n):
		phis = N.random.uniform(0., 2.*N.pi, n)
		cos_ths = N.random.uniform(-1., 1., n)
		sin_ths = N.sqrt(1. - cos_ths**2)
		normals = N.vstack((sin_ths*N.cos(phis), sin_ths*N.sin(phis), cos_ths))
		return self._rad*normals, normals, 4.*N.pi*self._rad**2

	def area(self):
		if self._inside_local is None:
			return 4.*N.pi*self._rad**2
		return QuadricGM.area(self)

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
		theta, phi = self._bins(resolution)
		theta = N.vstack(theta)

		x = self._rad * N.sin(theta) * N.cos(phi)
		y = self._rad * N.sin(theta) * N.sin(phi)
		z = N.tile(self._rad * N.cos(theta), (1, x.shape[1]))
		x, y, z = N.around(x, decimals=6), N.around(y, decimals=6), N.around(z, decimals=6)
		return x, y, z
		
	def get_fluxmap(self, eners, local_coords, resolution):
		'''
		Polar mesh for spherical surfaces
		'''
		ths_bin, phis_bin = self._bins(resolution)
		ths = N.arccos(local_coords[2]/self._rad)
		phis = N.arctan2(local_coords[1], local_coords[0])
		phis[phis<0.] += 2.*N.pi
		eners = N.histogram2d(ths, phis, bins=[ths_bin, phis_bin], weights=eners)[0]
		return N.hstack(eners)/self.cell_areas(resolution)

	def cell_areas(self, resolution):
		"""Areas of the cells of get_fluxmap(resolution), in the same order."""
		ths_bin, phis_bin = self._bins(resolution)
		return N.hstack(self._rad**2*N.outer(N.cos(ths_bin[:-1]) - N.cos(ths_bin[1:]), N.diff(phis_bin)))

	resolution_axes = ('theta', 'phi')

	def _bins(self, resolution):
		"""
		Polar (theta, from +z) and azimuth (phi) bin edges of the mesh and fluxmap: a number r
		gives r x 2r bins (default 40), a pair (n_theta, n_phi) is used as it is.
		"""
		n_t, n_p = self.axis_nodes(resolution)
		return n_t.edges(0., N.pi), n_p.edges(0., 2.*N.pi)

	node_defaults = dict(factors=(1, 2))

class HemisphereGM(SphericalGM):
	"""
	Trims the SphericalGM by only selecting intersection points in the lower
	hemisphere (z < 0).
	"""
	resolution_axes = None # its mesh() takes one number

	def _inside_local(self, coords):
		"""Only intersections in the lower hemisphere (local z <= 0)."""
		return coords[:,2] <= 0

	def area(self):
		return 2.*N.pi*self._rad**2
	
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
	bounding volume. Its mesh (get_scene_graph) is the sphere mesh trimmed to the
	bounding volume, which needs the surface's global frame.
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
	
	def _on_surface(self, points):
		raise NotImplementedError("CutSphereGM area sampling needs the global frame of its bounding volume")

	def _inside_local(self, coords):
		"""
		Only intersections inside the bounding volume, which is defined in
		global coordinates.
		"""
		if self._bound is None:
			return N.ones((2, coords.shape[2]), dtype=bool)
		glob = self._to_global(coords) # 2 by 3 by k
		return self._bound.in_bounds(glob.transpose(0,2,1).reshape(-1,3)).reshape(2,-1)

	def get_scene_graph(self, resolution=None, frame=None):
		"""
		Sphere mesh trimmed to the bounding volume. Mesh points outside the volume are
		set to NaN (their faces are not drawn); those next to a kept point are first
		moved along the mesh line onto the volume's surface, so the cut edge is smooth.

		Arguments:
		resolution - as in SphericalGM.mesh()
		frame - the 4x4 global frame of the surface. The bounding volume is defined in
			global coordinates, so the frame is needed to place the mesh. If None, the
			frame of the latest find_intersections() is used, or the identity.
		"""
		theta, phi = self._bins(resolution)
		TH, PH = N.meshgrid(theta, phi, indexing='ij')
		if self._bound is None:
			return self._sph_points(TH, PH)
		if frame is None:
			frame = getattr(self, '_working_frame', N.eye(4))
		self._bound.transform_frame(frame)

		def inside(th, ph):
			loc = N.vstack(self._sph_points(th.ravel(), ph.ravel()))
			glob = N.dot(frame[:3,:3], loc) + frame[:3,3][:,None]
			return self._bound.in_bounds(glob.T).reshape(th.shape)

		keep = inside(TH, PH)
		th_out, ph_out = TH.copy(), PH.copy()
		moved = N.zeros_like(keep)
		# Move each dropped point next to a kept one onto the boundary, by bisection
		# between the two (in the theta, phi parameters).
		for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
			nb = N.roll(keep, -step, axis=axis)
			th_nb, ph_nb = N.roll(TH, -step, axis=axis), N.roll(PH, -step, axis=axis)
			edge = ~keep & nb & ~moved
			if axis == 0: # no wrap-around between the poles
				if step == 1:
					edge[-1] = False
				else:
					edge[0] = False
			if not edge.any():
				continue
			lo_t, lo_p = th_nb[edge], ph_nb[edge] # inside
			hi_t, hi_p = TH[edge], PH[edge] # outside
			for _ in range(30):
				mt, mp = (lo_t + hi_t)/2., (lo_p + hi_p)/2.
				ins = inside(mt, mp)
				lo_t, lo_p = N.where(ins, mt, lo_t), N.where(ins, mp, lo_p)
				hi_t, hi_p = N.where(ins, hi_t, mt), N.where(ins, hi_p, mp)
			th_out[edge], ph_out[edge] = lo_t, lo_p
			moved |= edge
		x, y, z = self._sph_points(th_out, ph_out)
		drop = ~(keep | moved)
		for a in (x, y, z):
			a[drop] = N.nan
		return x, y, z

	def _sph_points(self, th, ph):
		return (self._rad*N.sin(th)*N.cos(ph), self._rad*N.sin(th)*N.sin(ph), self._rad*N.cos(th))

class SphericalRectFacet(SphericalGM):
	'''
	A rectangular section of a spherical surface.
	'''

	resolution_axes = None # its mesh() takes one number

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
			resolution = 40
		if resolution<2:
			resolution = 2
		#x = N.r_[-self.lx/2.: self.lx/2.+self.lx/resolution: self.lx/resolution]
		#y = N.r_[-self.ly/2.: self.ly/2.+self.ly/resolution: self.ly/resolution]
		xs = N.linspace(-self.lx/2, self.lx/2, resolution)
		ys = N.linspace(-self.ly/2, self.ly/2, resolution)
		x, y = N.broadcast_arrays(xs[:,None], ys)

		z = -N.sqrt(self._rad**2.-x**2.-y**2.)

		return x, y, z

