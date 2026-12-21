"""Vectorised direction helpers for backward tracing."""
import numpy as N
from tracer.array_module import xp_of, device_copy

def basis(normals):
	"""
	Orthonormal tangent vectors t1, t2 (3 by n each) completing the unit normals (3 by n)
	into right-handed frames (Duff et al., JCGT 2017).
	"""
	xp = xp_of(normals)
	nx, ny, nz = normals
	s = xp.where(nz >= 0., 1., -1.)
	a = -1./(s + nz)
	b = nx*ny*a
	t1 = xp.vstack((1. + s*nx**2*a, s*b, -s*nx))
	t2 = xp.vstack((b, s + ny**2*a, -ny))
	return t1, t2

def from_local(cos_th, phi, normals):
	"""Unit directions at polar cosine cos_th and azimuth phi about the unit normals (3 by n)."""
	xp = xp_of(cos_th, phi, normals)
	sin_th = xp.sqrt(xp.clip(1. - cos_th**2, 0., None))
	t1, t2 = basis(normals)
	return t1*(sin_th*xp.cos(phi)) + t2*(sin_th*xp.sin(phi)) + normals*cos_th

def cosine_hemisphere(normals, ang_range=N.pi/2.):
	"""Directions about the normals with a density proportional to cos(theta), theta <= ang_range."""
	xp = xp_of(normals)
	n = normals.shape[1]
	sin_th = N.sin(ang_range)*xp.sqrt(xp.random.uniform(size=n))
	return from_local(xp.sqrt(1. - sin_th**2), xp.random.uniform(0., 2.*N.pi, n), normals)

def cosine_pdf(cos_th, ang_range=N.pi/2.):
	"""Solid-angle pdf of cosine_hemisphere() for directions at cos_th to the normals."""
	xp = xp_of(cos_th)
	inside = (cos_th > 0.) & (cos_th >= N.cos(ang_range))
	return xp.where(inside, cos_th/(N.pi*N.sin(ang_range)**2), 0.)

class CosineTable(object):
	"""
	Tabulated distribution of u = cos(theta) on [u_min, 1], with a density proportional to
	weight(u) taken piecewise constant on n cells (exactly what sample() draws, so that pdf()
	is the exact density of the samples, as multiple importance sampling needs).
	"""
	def __init__(self, weight, u_min=0., n=2048):
		self.u = N.linspace(u_min, 1., n+1)
		w = N.clip(N.asarray(weight(self.u), dtype=float), 0., None)
		self.du = N.diff(self.u)
		self.cells = 0.5*(w[1:] + w[:-1])*self.du
		self.total = self.cells.sum() # integral of weight over [u_min, 1]
		if not self.total > 0.:
			raise ValueError('The angular profile integrates to zero')
		self.cdf = N.hstack(([0.], N.cumsum(self.cells)))/self.total
		self.u_min = u_min

	def sample(self, n, xp=N, u=None):
		"""n values of u = cos(theta); u - given uniform draws in [0, 1) (default: drawn)."""
		on = lambda name: device_copy(self, name, getattr(self, name), xp)
		return xp.interp(xp.random.uniform(size=n) if u is None else u, on('cdf'), on('u'))

	def pdf(self, u):
		"""Density of the samples at u (per unit u), zero outside [u_min, 1]."""
		xp = xp_of(u)
		on = lambda name: device_copy(self, name, getattr(self, name), xp)
		u = xp.asarray(u, dtype=float)
		idx = xp.clip(xp.searchsorted(on('u'), u, side='right') - 1, 0, len(self.cells) - 1)
		dens = on('cells')[idx]/on('du')[idx]/self.total
		return xp.where((u >= self.u_min) & (u <= 1.), dens, 0.)
