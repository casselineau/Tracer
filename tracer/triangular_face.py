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
