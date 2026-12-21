import numpy as N
from tracer.array_module import xp_of
from tracer.clipping import Rectangle
from .quadric import QuadricGM
from . import area_sampling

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

	def _graph(self):
		"""
		Exact area and sampling over the rectangle. The gradient is affine, grad z = M p + g with
		M = [[2a, c], [c, 2b]], g = (d, e): for a regular M, the area element sqrt(1 + |grad z|**2)
		is, in q = grad z, the measure of area_sampling.PolygonGraph (kappa = 1) over the image
		parallelogram, divided by |det M|; for M of rank one, area_sampling.RankOneGraph; a plane
		for M = 0. All in closed form, sampled without rejection.
		"""
		key = (self.a, self.b, self.c, self.d, self.e, self._w, self._h)
		if getattr(self, '_graph_cache', (None,))[0] == key:
			return self._graph_cache[1]
		M = N.array([[2.*self.a, self.c], [self.c, 2.*self.b]])
		g = N.r_[self.d, self.e]
		corners = N.array([[-self._w, self._w, self._w, -self._w], [-self._h, -self._h, self._h, self._h]])
		det = M[0,0]*M[1,1] - M[0,1]*M[1,0]
		poly = area_sampling.PolygonGraph(N.dot(M, corners) + g[:,None], 1.) if det != 0. else None
		if poly is not None and poly.condition < 1e3:
			graph = ('regular', poly, M, g, abs(det))
		elif poly is not None:
			# Cancellation in the closed form (gradient nearly singular, or far from 0 over the
			# rectangle): area by Gauss-Legendre to rounding (analytic integrand); sampling by exact
			# rejection on the element, from the rank-one surface of the main gradient direction or
			# uniform on the rectangle, whichever keeps more.
			area = area_sampling.gauss_legendre_area(self._element, [(-self._w, self._w,
				lambda x: N.full(x.shape, -self._h), lambda x: N.full(x.shape, self._h))])
			lam, vec = N.linalg.eigh(M)
			k = N.argmax(N.abs(lam))
			e2, l2 = vec[:,1-k], lam[1-k]
			g2 = N.dot(e2, g)
			s2 = N.abs(N.dot(e2, corners)).max()
			excess = max((l2*s2 + g2)**2, (l2*s2 - g2)**2) - g2**2
			rank_one = area_sampling.RankOneGraph(self._w, self._h, lam[k], vec[:,k], g)
			top_r = N.sqrt(1. + max(excess, 0.)/(1. + g2**2)) # element ratio bound
			top_u = max(self._element(sx*self._w, sy*self._h) for sx in (-1., 1.) for sy in (-1., 1.))
			if area/(top_r*rank_one.area()) >= area/(top_u*4.*self._w*self._h):
				graph = ('nearly rank one', rank_one, top_r, area)
			else:
				graph = ('far', None, top_u, area)
		elif N.any(M != 0.):
			lam, vec = N.linalg.eigh(M)
			k = N.argmax(N.abs(lam))
			graph = ('rank one', area_sampling.RankOneGraph(self._w, self._h, lam[k], vec[:,k], g))
		else:
			graph = ('plane', 4.*self._w*self._h*N.sqrt(1. + N.dot(g, g)))
		self._graph_cache = (key, graph)
		return graph

	def _covering(self):
		a, b, c, d, e, f = self.a, self.b, self.c, self.d, self.e, self.f
		return area_sampling.rectangle_map(-self._w, self._w, -self._h, self._h,
			lambda x, y, xp: a*x**2 + b*y**2 + c*x*y + d*x + e*y + f,
			lambda x, y, xp: self._element(x, y), key=(a, b, c, d, e, f))

	def _element(self, x, y):
		"""Area element of the graph z(x, y): sqrt(1 + z_x**2 + z_y**2)."""
		return (1. + (2.*self.a*x + self.c*y + self.d)**2 + (2.*self.b*y + self.c*x + self.e)**2)**.5

	def _exact_area(self):
		graph = self._graph()
		if graph[0] == 'regular':
			return graph[1].area()/graph[4]
		if graph[0] == 'rank one':
			return graph[1].area()
		if graph[0] in ('nearly rank one', 'far'):
			return graph[3] # Gauss-Legendre to rounding (analytic integrand)
		return graph[1]

	def _sample_parent(self, n, xp=N):
		"""The surface over the rectangle, exactly without rejection (see _graph)."""
		graph = self._graph()
		if graph[0] == 'regular':
			_, poly, M, g, _ = graph
			q = poly.sample(xp, n)
			Minv = N.linalg.inv(M)
			q0, q1 = q[0] - g[0], q[1] - g[1]
			x, y = Minv[0,0]*q0 + Minv[0,1]*q1, Minv[1,0]*q0 + Minv[1,1]*q1
		elif graph[0] == 'rank one':
			x, y = graph[1].sample(xp, n)
		elif graph[0] == 'nearly rank one':
			_, rank_one, top, _ = graph
			e1 = lambda p: rank_one.element(xp, p)
			x, y = area_sampling.by_area_element(xp, n, lambda m, xp: rank_one.sample(xp, m),
				lambda p: self._element(p[0], p[1])/e1(p), top)
		elif graph[0] == 'far': # |grad z|**2 is convex: its maximum at a corner
			w, h = self._w, self._h
			x, y = area_sampling.by_area_element(xp, n, lambda m, xp: xp.vstack((xp.random.uniform(-w, w, m),
				xp.random.uniform(-h, h, m))), lambda p: self._element(p[0], p[1]), graph[2])
		else:
			x, y = xp.random.uniform(-self._w, self._w, n), xp.random.uniform(-self._h, self._h, n)
		x, y = xp.clip(x, -self._w, self._w), xp.clip(y, -self._h, self._h)
		points = xp.vstack((x, y, self.a*x**2 + self.b*y**2 + self.c*x*y + self.d*x + self.e*y + self.f))
		return points, self._unit_normals(points), self._exact_area()

	def area(self):
		if self._clipping_is(RectFlatQuadricSurfaceGM):
			return self._exact_area()
		return FlatQuadricSurfaceGM.area(self)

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
