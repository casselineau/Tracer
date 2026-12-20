import numpy as N
from tracer.array_module import xp_of
from tracer.clipping import Rectangle
from .quadric import QuadricGM

class FlatQuadricSurfaceGM(QuadricGM):
	"""Implements the geometry of an infinite "flat" quadratic surface. "Flat" refers to the fact that this surface will have only one solution in the local z plane."""
	def __init__(self, a=1., b=1., c=1., d=0., e=0., f=0.):
		"""			   
		Arguments: 
		a, b, c, d, e, f: z = ax**2 + by**2 + cxy + dx + ey + f
		
		""" 
		QuadricGM.__init__(self)
		self.a = a
		self.b = b
		self.c = c
		self.d = d
		self.e = e
		self.f = f

	def _normals_local(self, hits, d):
		"""Normal to the surface at the local hit points (partial derivatives)."""
		xp = xp_of(hits)
		return xp.vstack((2.*hits[0]*self.a + self.c*hits[1] + self.d,
			2.*hits[1]*self.b + self.c*hits[0] + self.e, -xp.ones(hits.shape[1])))
 
	
	def get_ABC(self, v, d):
		"""
		Determines the variables forming the relevant quadric equation, [1],
		for the local rays.
		"""
		A = self.a*d[0]**2 + self.b*d[1]**2 + self.c*d[0]*d[1]
		B = 2.*self.a*d[0]*v[0] + 2.*self.b*d[1]*v[1] + self.c*(v[0]*d[1]+v[1]*d[0]) + self.d*d[0] + self.e*d[1] - d[2]
		C = self.a*v[0]**2 + self.b*v[1]**2 + self.c*v[0]*v[1] + self.d*v[0] + self.e*v[1] + self.f - v[2]
		return A, B, C


class RectFlatQuadricSurfaceGM(FlatQuadricSurfaceGM):
	"""
	A quadratic surface with rectangular frame.
	"""
	def __init__(self, width, height, a=1., b=1., c=1., d=1., e=1., f=1.):
		FlatQuadricSurfaceGM.__init__(self, a, b, c, d, e, f)
		self._half_dims = N.c_[[width, height]]/2.
		self._w, self._h = width/2., height/2.

	def _clips(self):
		"""The rectangular frame."""
		return (Rectangle(self._w, self._h),)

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
		z = self.a*x**2 + self.b*y**2 + self.c*x*y + self.d*x +self.e*y + self.f
		#print(">>> heliostat", x, y, z)
		return x, y, z
