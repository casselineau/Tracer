import numpy as N
from .quadric import QuadricGM
from .spatial_geometry import rotx, roty, rotz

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
		return N.vstack((2*hits[0]*self.a, 2*hits[1]*self.b, 2*hits[2]*self.c))
		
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

	def _inside_local(self, coords):
		"""Only intersections within the truncation limits (if any)."""
		inside = N.ones((2, coords.shape[2]), dtype=bool)
		if self.truncated:
			for axis, lim in enumerate((self.xlim, self.ylim, self.zlim)):
				if lim is not None:
					inside &= (coords[:,axis] >= lim[0]) & (coords[:,axis] <= lim[1])
		return inside
		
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
