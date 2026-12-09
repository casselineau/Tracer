"""
Backward view of optics: what backward tracing needs to know about an optics, beyond calling it.

Each optics is seen through an adapter (adapter_for()). An adapter gives, for backward rays
arriving with directions d on hits with normals n (facing the incoming rays, as
geometry.get_normals()):

- adjoint_ratio(d, w, n): factor correcting the weight the optics gave to its outgoing direction w
  for backward rays. Optics weight rays with their incident direction; for backward rays the
  physical incident direction is the outgoing one (see tracer.backward.wrappers).
- f_cos(d, w, n): adjoint BSDF times |cos(w, n)| of the non-delta part, for a direction w
  towards a light (next-event estimation). Zero for delta parts (specular, refraction).
- pdf(d, w, n): solid-angle density with which the optics samples w (non-delta part).
- sampled_delta(d, w, n): which of the outgoing directions w came from a delta part.
- nee: False if the optics has no non-delta part (no next-event estimation there).

Spectral optics: prepare(rays, selector) is called first with the incoming rays; f_cos then
returns values per node of the rays' grid and ray (n_wl, n) for polychromatic rays, and
adjoint_ratio(d, w, n, outg) factors on the outgoing bundle's grid.

Optics without an adapter are treated as delta (no next-event estimation, weight unchanged):
safe for any optics, only less efficient for non-delta ones. New optics (e.g. BRDFs) join by
registering an adapter: register(optics_class, adapter_class).
"""
import warnings
import numpy as N
from tracer import optics_callables as oc

_registry = []

def register(optics_class, adapter_class):
	"""Use adapter_class(optics, adjoint) for optics of exactly this class."""
	_registry.insert(0, (optics_class, adapter_class))

def adapter_for(optics, adjoint=True):
	for cls, adapter in _registry:
		if type(optics) is cls:
			return adapter(optics, adjoint)
	return DeltaAdapter(optics, adjoint)

def _reflection(d, n):
	return d - 2.*N.sum(d*n, axis=0)*n

class DeltaAdapter(object):
	"""Optics with delta parts only, or unknown: no next-event estimation."""
	nee = False

	def __init__(self, optics, adjoint=True):
		self.optics = optics
		self.adjoint = adjoint
		# Absorptance or reflectance varying with the incidence angle (AngularVariation): the
		# outgoing weight is corrected to the physical incident (backward outgoing) direction.
		self._angular = adjoint and isinstance(optics, oc.AngularVariation) and optics._ang_var is not None

	def prepare(self, rays, selector):
		"""Incoming rays of the next calls (for wavelength-dependent optics)."""
		pass

	def adjoint_ratio(self, d, w, n, outg=None):
		if not self._angular:
			return 1.
		old = self.optics.reflected_fraction(d, n)
		new = self.optics.reflected_fraction(w, n)
		return N.where(old > 0., new/N.where(old > 0., old, 1.), 0.)

	def sampled_delta(self, d, w, n):
		return N.ones(d.shape[1], dtype=bool)

class LambertianAdapter(DeltaAdapter):
	"""Lambertian reflection within ang_range of the normal."""
	nee = True

	def _rho(self, d, w, n):
		return self.optics.reflected_fraction(w if self.adjoint else d, n)

	def _diffuse(self, d, n):
		"""Fraction of the hits reflected by the non-delta part."""
		return 1.

	def pdf(self, d, w, n):
		R = self.optics._ang_range
		c = N.sum(w*n, axis=0)
		inside = (c > 0.) & (c >= N.cos(R))
		return N.where(inside, c/(N.pi*N.sin(R)**2), 0.)*self._diffuse(d, n)

	def f_cos(self, d, w, n):
		return self._rho(d, w, n)*self.pdf(d, w, n)

	def sampled_delta(self, d, w, n):
		return N.zeros(d.shape[1], dtype=bool)

class SemiLambertianAdapter(LambertianAdapter):
	"""Lambertian for rays incident within angular_range of the normal, specular beyond."""
	def __init__(self, optics, adjoint=True):
		LambertianAdapter.__init__(self, optics, adjoint)
		warnings.warn('SemiLambertian is not reciprocal (the incidence angle decides between diffuse and '
			'specular reflection): backward results differ from forward ones')

	def _diffuse(self, d, n):
		return N.arccos(N.clip(-N.sum(d*n, axis=0), -1., 1.)) <= self.optics._inc_range

	def sampled_delta(self, d, w, n):
		return ~self._diffuse(d, n)

class LambertianSpecularAdapter(LambertianAdapter):
	"""Specular with probability specularity, Lambertian otherwise."""
	def __init__(self, optics, adjoint=True):
		LambertianAdapter.__init__(self, optics, adjoint)
		if N.ndim(optics.specularity) > 0:
			warnings.warn('LambertianSpecular with a specularity table is not reciprocal: backward results '
				'differ from forward ones')

	def _diffuse(self, d, n):
		return 1. - self.optics.get_specularity(d, n)

	def sampled_delta(self, d, w, n):
		return N.sum((w - _reflection(d, n))**2, axis=0) < 1e-18

class SpectralLambertianAdapter(LambertianAdapter):
	"""
	Lambertian reflection with a reflectance table over incidence angle and wavelength
	(Lambertian_directional_axisymmetric_piecewise_spectral): spectral f_cos, and the adjoint
	correction per wavelength. Next-event estimation evaluates the reflectance at the nodes of the
	rays' grid (the optics itself refines the grid with the table's wavelengths).
	"""
	def __init__(self, optics, adjoint=True):
		LambertianAdapter.__init__(self, optics, adjoint)
		table = optics.interpolator.values
		self._angular = adjoint and not N.allclose(table, table[:1])
		self._wl = None

	def prepare(self, rays, selector):
		from tracer import spectral
		if spectral.is_polychromatic(rays):
			self._wl = ('grid', rays.spectral_grid)
		else:
			self._wl = ('mono', rays.get_wavelengths(selector))

	def _reflectance(self, directions, n, wl):
		theta = N.arccos(N.clip(N.abs(N.sum(directions*n, axis=0)), 0., 1.))
		kind, values = wl
		if kind == 'mono':
			return 1. - self.optics._absorptance(theta, values)
		n_wl, n_rays = len(values), len(theta)
		return 1. - self.optics._absorptance(N.tile(theta, n_wl), N.repeat(values, n_rays)).reshape(n_wl, n_rays)

	def _rho(self, d, w, n):
		return self._reflectance(w if self.adjoint else d, n, self._wl)

	def adjoint_ratio(self, d, w, n, outg=None):
		if not self._angular:
			return 1.
		from tracer import spectral
		wl = ('grid', outg.spectral_grid) if spectral.is_polychromatic(outg) else ('mono', outg.get_wavelengths())
		old = self._reflectance(d, n, wl)
		new = self._reflectance(w, n, wl)
		return N.where(old > 0., new/N.where(old > 0., old, 1.), 0.)

for _cls in (oc.Lambertian, oc.Lambertian_IAM, oc.Lambertian_directional_axisymmetric_piecewise):
	register(_cls, LambertianAdapter)
register(oc.SemiLambertian, SemiLambertianAdapter)
for _cls in (oc.LambertianSpecular, oc.LambertianSpecular_IAM, oc.LambertianSpecular_directional_axisymmetric_piecewise,
		oc.Lambertian_piecewise_Specular_directional_axisymmetric_piecewise):
	register(_cls, LambertianSpecularAdapter)
register(oc.Lambertian_directional_axisymmetric_piecewise_spectral, SpectralLambertianAdapter)
