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
