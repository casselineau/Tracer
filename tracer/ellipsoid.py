import numpy as N
from tracer.array_module import xp_of
from tracer.clipping import Slab
from .quadric import QuadricGM
from .spatial_geometry import rotx, roty, rotz
from . import area_sampling
from .geometry_manager import GeometryManager

class Ellipsoid(QuadricGM):
	"""Implements the geometry of a circular paraboloid surface"""
	def __init__(self, a, b, c):
		"""			   
		Arguments: 
		a, b, c - describe the hyperboloid (x/a)**2 + (y/b)**2 + (z/c)**2 = 1
		
		Private attributes:																  
		a, b - describe the paraboloid as a*x**2 + b*y**2 +c*z**2 - 1 = 0
		""" 

		QuadricGM.__init__(self)
		self.a = 1./(a**2)
		self.b = 1./(b**2)
		self.c = 1./(c**2)
		
	def get_ABC(self, v, d):
		"""
		Determines the variables forming the relevant quadric equation, [1],
		for the local rays.
		"""
		A = self.a*d[0]**2 + self.b*d[1]**2 + self.c*d[2]**2
		B = 2*self.a*d[0]*v[0] + 2*self.b*d[1]*v[1] + 2*self.c*d[2]*v[2]
		C = self.a*v[0]**2 + self.b*v[1]**2 + self.c*v[2]**2 - 1
		return A, B, C
		
	def _normals_local(self, hits, d):
		"""Normal to the ellipsoid at the local hit points (partial derivatives)."""
		xp = xp_of(hits)
		return xp.vstack((2*hits[0]*self.a, 2*hits[1]*self.b, 2*hits[2]*self.c))
		
	def _semi_axes(self):
		return 1./N.sqrt(self.a), 1./N.sqrt(self.b), 1./N.sqrt(self.c)

	@staticmethod
	def _band_element(xp, P, Q, S, u, phi):
		"""
		Area element of (P s cos(phi), Q s sin(phi), S u), s = sqrt(1 - u**2), in du dphi:
		sqrt(s**2 S**2 (Q**2 cos**2 + P**2 sin**2) + P**2 Q**2 u**2), analytic and positive.
		"""
		return xp.sqrt((1. - u**2)*S**2*((Q*xp.cos(phi))**2 + (P*xp.sin(phi))**2) + (P*Q*u)**2)

	def _cover_band(self):
		"""(k, i, j, P, Q, S, u0, u1): the band of axis k to cover (whole: z from -1 to 1)."""
		A, B, C = self._semi_axes()
		return 2, 0, 1, A, B, C, -1., 1.

	def _covering(self):
		"""
		The band: u0 + (u1 - u0) u along its axis k, phi = 2 pi v (see _band_element).
		"""
		k, i, j, P, Q, S, u0, u1 = self._cover_band()
		def point(u, v, xp):
			t, phi = u0 + (u1 - u0)*u, 2.*N.pi*v
			s = xp.sqrt(xp.maximum(1. - t**2, 0.))
			out = xp.empty((3, u.shape[0]))
			out[i], out[j], out[k] = P*s*xp.cos(phi), Q*s*xp.sin(phi), S*t
			return out
		jac = lambda u, v, xp: 2.*N.pi*(u1 - u0)*self._band_element(xp, P, Q, S, u0 + (u1 - u0)*u, 2.*N.pi*v)
		inverse = lambda p, xp: ((xp.clip(p[k]/S, -1., 1.) - u0)/(u1 - u0), area_sampling.angle01(xp, p[j]/Q, p[i]/P))
		return area_sampling.Parametrisation(point, jac, inverse, ('ellipsoid', k, P, Q, S, u0, u1))

	def _sample_parent(self, n, xp=N):
		"""
		The whole ellipsoid: uniform directions u mapped to (A ux, B uy, C uz), kept with a
		probability proportional to the area element of the map, ABC |(ux/A, uy/B, uz/C)| (exact;
		at least min/max of the semi-axes kept).
		"""
		A, B, C = self._semi_axes()
		axes = xp.asarray(N.r_[A, B, C])[:,None]
		def draw(m, xp):
			u = xp.random.normal(size=(3, m))
			return u/xp.sqrt(xp.sum(u**2, axis=0))
		u = area_sampling.by_area_element(xp, n, draw, lambda u: xp.sqrt(xp.sum((u/axes)**2, axis=0)), 1./min(A, B, C))
		points = axes*u
		return points, self._unit_normals(points), area_sampling.ellipsoid_area(A, B, C)

	def area(self):
		if not self.get_clips() and type(self)._inside_local is QuadricGM._inside_local:
			return area_sampling.ellipsoid_area(*self._semi_axes())
		return GeometryManager.area(self)

class EllipsoidGM(Ellipsoid):
	def __init__(self, a, b, c, xlim=None, ylim=None, zlim=None):
		'''
		Arguments:
		a, b, c - semi axes along x, y and z. (think of it as radii along each axes)
		xlim, ylim, zlim - lists of minimum and maximum value used to truncate the ellipsoid along specific axes. intersectiosn beyond the limots are ignored.	
		'''
		Ellipsoid.__init__(self, a, b, c)
		# Truncated if any limit is given; missing limits are the full ellipsoid extent.
		self.truncated = any(lim is not None for lim in (xlim, ylim, zlim))
		self.xlim, self.ylim, self.zlim = [lim if lim is not None else [-s, s]
			for lim, s in ((xlim, a), (ylim, b), (zlim, c))]

	_prm_tol = 1e-7

	def _clips(self):
		"""Within the truncation limits (if any)."""
		if not self.truncated:
			return ()
		return tuple(Slab(axis, lim[0], lim[1]) for axis, lim in enumerate((self.xlim, self.ylim, self.zlim)) if lim is not None)

	def _bands(self):
		"""(axis, u0, u1) of each truncating limit: the kept band lim/semi-axis of [-1, 1]."""
		out = []
		for k, (lim, S) in enumerate(zip((self.xlim, self.ylim, self.zlim), self._semi_axes())):
			u0, u1 = max(lim[0]/S, -1.), min(lim[1]/S, 1.)
			if u0 > -1. or u1 < 1.:
				out.append((k, u0, u1))
		return out

	def _band(self):
		"""The band to sample (the narrowest), with the semi-axes (P, Q, S) of its parametrisation."""
		bands = self._bands()
		if not bands:
			return None
		k, u0, u1 = min(bands, key=lambda b: b[2] - b[1])
		if u1 <= u0:
			raise ValueError('EllipsoidGM: empty truncation')
		axes = self._semi_axes()
		i, j = [m for m in range(3) if m != k]
		return k, i, j, axes[i], axes[j], axes[k], u0, u1

	def _cover_band(self):
		band = self._band() if self.truncated else None
		return Ellipsoid._cover_band(self) if band is None else band

	def _band_area(self):
		"""
		Area of the band: Gauss-Legendre in u, periodic trapezoid in phi (both exponentially
		convergent for this analytic integrand), orders doubled until two agree to rounding.
		"""
		band = self._band()
		cache = getattr(self, '_band_area_cache', None)
		if cache is not None and cache[0] == band:
			return cache[1]
		_, _, _, P, Q, S, u0, u1 = band
		def integral(order):
			t, w = N.polynomial.legendre.leggauss(order)
			u = (u0 + u1)/2. + (u1 - u0)/2.*t
			phi = N.arange(2*order)*N.pi/order
			return (u1 - u0)/2.*N.pi/order*N.sum(w[:,None]*self._band_element(N, P, Q, S, u[:,None], phi[None,:]))
		order, previous = 16, integral(16)
		while order < 4096:
			order *= 2
			current = integral(order)
			if abs(current - previous) <= 1e-14*abs(current):
				break
			previous = current
		self._band_area_cache = (band, current)
		return current

	def _sample_parent(self, n, xp=N):
		"""
		Truncated: the (narrowest) band, u uniform on it and phi uniform, exact rejection on the area
		element (other truncations by their clips); whole: see Ellipsoid.
		"""
		band = self._band() if self.truncated else None
		if band is None:
			return Ellipsoid._sample_parent(self, n, xp=xp)
		k, i, j, P, Q, S, u0, u1 = band
		u2 = [u0**2, u1**2] + ([0.] if u0 < 0. < u1 else [])
		top = max(N.sqrt((1. - v)*S**2*max(P, Q)**2 + (P*Q)**2*v) for v in u2)
		draw = lambda m, xp: xp.vstack((xp.random.uniform(u0, u1, m), xp.random.uniform(0., 2.*N.pi, m)))
		u, phi = area_sampling.by_area_element(xp, n, draw, lambda p: self._band_element(xp, P, Q, S, p[0], p[1]), top)
		s = xp.sqrt(1. - u**2)
		points = xp.empty((3, n))
		points[i], points[j], points[k] = P*s*xp.cos(phi), Q*s*xp.sin(phi), S*u
		return points, self._unit_normals(points), self._band_area()

	def area(self):
		"""Exact when at most one axis truncates (the band); otherwise estimated (see GeometryManager)."""
		if self._clipping_is(EllipsoidGM) and len(self._bands()) <= 1:
			return self._band_area() if self._bands() else area_sampling.ellipsoid_area(*self._semi_axes())
		return GeometryManager.area(self)
		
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
			
		# Phi is declared for all points and then clipped to remove potential x or y truncation
		phi = N.linspace(0., 2.*N.pi, 4*resolution)
		# Theta is directly declared within correct z bounds.
		if self.truncated:
			thmin, thmax = N.arccos(self.zlim[0]*N.sqrt(self.c)), N.arccos(self.zlim[1]*N.sqrt(self.c))
		else:
			thmin, thmax = 0., N.pi
		theta = N.linspace(thmin, thmax, 2*resolution)
		TH, PH = N.meshgrid(theta, phi)
		xs = 1./N.sqrt(self.a)*N.sin(TH)*N.cos(PH)
		ys = 1./N.sqrt(self.b)*N.sin(TH)*N.sin(PH)
		zs = 1./N.sqrt(self.c)*N.cos(TH)
		
		'''
		# find xs beyond xlims
		xlow, xhigh = xs<self.xlim[0], xs>self.xlim[1]
		# remove them
		xbad = N.logical_or(xlow, xhigh)
		# add points to finish the shape on the truncating planes

		if xlow.any():
			n = N.sum(xlow)
			xs.append(N.ones(n)*self.xlim[0])
			zadd = N.linspace(0., 2.*N.pi, n)
			yadd = 1.-
			ys.append()
			zs.append(zadd)

		# find ys beyond xlims
		ylow, yhigh = ys<self.ylim[0], ys>self.ylim[1]
		ybad = N.logical_or(ylow, yhigh)

		bad = N.logical_and(xbad, ybad)
		xs, ys, zs = xs[~bad], ys[~bad], zs[~bad]
		'''		
		return xs, ys, zs
