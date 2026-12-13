# A geometry manager for a flat surface with a triangular boundary. It's not
# much different than the GMs in the flat_surface module, but it's important
# enough for the case of a triangulated surface, that it gets its own module.
# 
# References:
# [1] http://en.wikipedia.org/wiki/Barycentric_coordinates_(mathematics)
# [2] http://softsurfer.com/Archive/algorithm_0105/algorithm_0105.htm

import numpy as np
from .flat_surface import FiniteFlatGM

class TriangularFace(FiniteFlatGM):
	"""
	Trim the infinite flat surface with a triangle. The triangle is formed by
	the origin, and two user-defined points on the XY plane. the plane normal
	is selected to for a right-handed system with the two points in the order
	they were given.
	"""
	
	def __init__(self, verts):
		"""
		Arguments:
		verts - a 3x2 array, each column a triangle vertex, in CCW order from
			the origin, on the XY plane. The 3rd vertex is the origin.
		"""
		FiniteFlatGM.__init__(self)
		self.set_vertices(verts)
	
	def set_vertices(self, verts):
		"""
		replace the defined vertices with new ones.
		"""
		self._verts = verts
	
	def _in_aperture(self, x, y):
		"""
		Hits inside the triangle, using barycentric coordinates [1, 2] of the
		local hit points with respect to the two user vertices (the third
		vertex is the origin).
		"""
		u, w = self._verts[:2,0], self._verts[:2,1]
		uw = np.dot(u, w)
		uu, ww = np.dot(u, u), np.dot(w, w)
		pu = x*u[0] + y*u[1]
		pw = x*w[0] + y*w[1]
		denom = uw**2 - uu*ww
		b0 = (uw*pw - ww*pu)/denom
		b1 = (uw*pu - uu*pw)/denom
		return (b0 >= 0) & (b1 >= 0) & (b0 + b1 <= 1.)

		
	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates. For the
		triangular face this means twice the head vertex, and each of the other
		two vertices are returned in mesh form.
		
		Arguments:
		resolution - in points per edge (so the number of points 
			returned is O(resolution**2) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		if resolution==None:
			resolution=10
		if resolution < 2:
			raise ValueError('Resolution must be >= 2')
		
		alpha, beta = np.meshgrid(
			np.linspace(0, 1, resolution), # parameter along two edges
			np.linspace(0, 1, resolution)) # parameter between points on edges
		
		x, y, z = alpha*self._verts[:,1,None,None]*(1 - beta) + \
			alpha*self._verts[:,0,None,None]*beta
		
		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):
		"""
		Flux on the faces of mesh(resolution), in the same order: rows of the mesh go from
		the second vertex to the first (beta), columns from the origin to the opposite edge
		(alpha), so a hit at s*v0 + t*v1 has alpha = s + t and beta = s/(s + t). The face
		[a0, a1] x [b0, b1] has area A (a1**2 - a0**2)(b1 - b0), A the triangle's area.
		"""
		if resolution is None:
			resolution = 10 # as mesh()
		resolution = int(resolution)
		v0, v1 = self._verts[:2,0], self._verts[:2,1]
		s, t = np.linalg.solve(np.column_stack((v0, v1)), np.asarray(local_coords)[:2])
		alpha = np.clip(s + t, 0., 1.)
		beta = np.clip(np.divide(s, s + t, out=np.zeros_like(s), where=(s + t) > 0.), 0., 1.)
		edges = np.linspace(0., 1., resolution)
		eners = np.histogram2d(beta, alpha, bins=[edges, edges], weights=eners)[0]
		return np.hstack(eners)/self.cell_areas(resolution)

	def cell_areas(self, resolution):
		"""Areas of the cells of get_fluxmap(resolution), in the same order."""
		if resolution is None:
			resolution = 10 # as mesh()
		edges = np.linspace(0., 1., int(resolution))
		v0, v1 = self._verts[:2,0], self._verts[:2,1]
		A = abs(v0[0]*v1[1] - v0[1]*v1[0])/2.
		return np.hstack(A*np.outer(np.diff(edges), np.diff(edges**2)))
