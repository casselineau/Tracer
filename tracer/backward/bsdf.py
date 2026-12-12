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

Reflective optics (optics_callables.Reflector and its presets) are seen through ReflectorAdapter,
which reads their parts (tracer.reflectance): the absorptance model and the distribution. Diffuse,
SpecularDiffuse and SemiDiffuse distributions get next-event estimation; specular ones and BRDFs
without an adapter yet (CookTorranceBRDF, BRDFTable, BSDFTable) are treated as delta.

Optics without an adapter are treated as delta (no next-event estimation, weight unchanged):
safe for any optics, only less efficient for non-delta ones. New optics join by registering an
adapter: register(optics_class, adapter_class) (exact classes: subclasses are not assumed, as they
may change the optics' behaviour).
"""
import warnings
import numpy as N
from tracer import optics_callables as oc
from tracer import reflectance as rf
from tracer import spectral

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
	"""Optics with delta parts only, or unknown: no next-event estimation, weights unchanged."""
	nee = False
	_angular = False

	def __init__(self, optics, adjoint=True):
		self.optics = optics
		self.adjoint = adjoint

	def prepare(self, rays, selector):
		"""Incoming rays of the next calls (for wavelength-dependent optics)."""
		pass

	def adjoint_ratio(self, d, w, n, outg=None):
		return 1.

	def sampled_delta(self, d, w, n):
		return N.ones(d.shape[1], dtype=bool)

class ReflectorAdapter(DeltaAdapter):
	"""
	Reflective optics composed of an absorptance model and a distribution (optics_callables.Reflector).

	- Diffuse (within ang_range of the normal), SpecularDiffuse (diffuse with probability
	  1 - specularity), SemiDiffuse (diffuse for incidence angles within angular_range): next-event
	  estimation on the diffuse part.
	- Specular, BRDFs (no adapter yet): delta.
	- The reflectance (1 - absorptance) is evaluated with the physical incident direction: for
	  backward rays the outgoing one (adjoint). Angle-dependent absorptances (Angular,
	  AngularSpectral, FresnelConductor) make the optics' own weight, computed with the backward
	  incident direction, need the correction adjoint_ratio; wavelength-dependent ones (Spectral,
	  AngularSpectral, FresnelConductor with a material) give spectral f_cos for polychromatic rays.
	- Perturbed normals (SlopeError) on a diffuse distribution: no next-event estimation (the
	  density about the perturbed normal is not known here).
	"""
	def __init__(self, optics, adjoint=True):
		DeltaAdapter.__init__(self, optics, adjoint)
		self.absorptance = optics.absorptance
		self.distribution = dist = optics.distribution
		a = self.absorptance
		kinds = (rf.Diffuse, rf.SpecularDiffuse, rf.SemiDiffuse)
		self.nee = type(dist) in kinds and optics.normals is None
		if type(dist) is rf.SpecularDiffuse and N.ndim(dist.specularity) > 0:
			warnings.warn('LambertianSpecular with a specularity table is not reciprocal: backward results '
				'differ from forward ones')
		if type(dist) is rf.SemiDiffuse:
			warnings.warn('SemiLambertian is not reciprocal (the incidence angle decides between diffuse and '
				'specular reflection): backward results differ from forward ones')
		if isinstance(a, rf.AngularSpectral):
			table = a.interpolator.values
			angular = not N.allclose(table, table[:1])
		else:
			angular = isinstance(a, (rf.Angular, rf.FresnelConductor))
		# Specular reflection keeps the incidence angle: no correction needed.
		self._angular = adjoint and angular and type(dist) in kinds
		self._spectral = isinstance(a, (rf.Spectral, rf.AngularSpectral)) or (
			isinstance(a, rf.FresnelConductor) and hasattr(a.material, 'm'))
		self._wl = None

	# Reflectance ------------------------------------------------------------------------------

	def prepare(self, rays, selector):
		if not self._spectral:
			return
		if spectral.is_polychromatic(rays):
			self._wl = ('grid', rays.spectral_grid)
		else:
			self._wl = ('mono', rays.get_wavelengths(selector))

	@staticmethod
	def _wavelengths_of(outg):
		if spectral.is_polychromatic(outg):
			return ('grid', outg.spectral_grid)
		return ('mono', outg.get_wavelengths())

	def _reflectance(self, directions, n, wl):
		"""
		Reflectance for incident directions: scalar or (n,) for grey or monochromatic rays,
		(len(grid), n) for polychromatic ones (wl: ('grid', grid) or ('mono', wavelengths)).
		"""
		a = self.absorptance
		cos = N.abs(N.sum(directions*n, axis=0))
		if isinstance(a, rf.Constant):
			return 1. - a.a
		if isinstance(a, rf.Angular):
			return a.fraction(cos)
		theta = N.arccos(N.clip(cos, 0., 1.))
		kind, values = wl
		if isinstance(a, rf.AngularSpectral):
			if kind == 'grid':
				return 1. - a.absorptance_grid(theta, values)
			return 1. - a.absorptance(theta, values)
		if isinstance(a, rf.Spectral):
			r = 1. - N.interp(values, a.wavelengths, a.absorptances)
			return r[:,None]*N.ones(len(cos)) if kind == 'grid' else r
		if isinstance(a, rf.FresnelConductor):
			if not self._spectral:
				return a.reflectance(theta)
			if kind == 'grid':
				k = len(values)
				return a.reflectance(N.tile(theta, k), N.repeat(values, len(theta))).reshape(k, len(theta))
			return a.reflectance(theta, values)
		raise TypeError('No backward view of the absorptance %s' % type(a).__name__)

	def _rho(self, d, w, n):
		return self._reflectance(w if self.adjoint else d, n, self._wl)

	def adjoint_ratio(self, d, w, n, outg=None):
		if not self._angular:
			return 1.
		wl = self._wavelengths_of(outg) if (self._spectral and outg is not None) else None
		old = self._reflectance(d, n, wl)
		new = self._reflectance(w, n, wl)
		return N.where(old > 0., new/N.where(old > 0., old, 1.), 0.)

	# Distribution -----------------------------------------------------------------------------

	def _diffuse(self, d, n):
		"""Fraction of the hits reflected by the diffuse part."""
		dist = self.distribution
		if type(dist) is rf.SpecularDiffuse:
			return 1. - dist.get_specularity(d, n)
		if type(dist) is rf.SemiDiffuse:
			return N.arccos(N.clip(-N.sum(d*n, axis=0), -1., 1.)) <= dist.angular_range
		return 1.

	def pdf(self, d, w, n):
		R = self.distribution.ang_range
		c = N.sum(w*n, axis=0)
		inside = (c > 0.) & (c >= N.cos(R))
		return N.where(inside, c/(N.pi*N.sin(R)**2), 0.)*self._diffuse(d, n)

	def f_cos(self, d, w, n):
		return self._rho(d, w, n)*self.pdf(d, w, n)

	def sampled_delta(self, d, w, n):
		dist = self.distribution
		if not self.nee:
			return N.ones(d.shape[1], dtype=bool)
		if type(dist) is rf.SpecularDiffuse:
			return N.sum((w - _reflection(d, n))**2, axis=0) < 1e-18
		if type(dist) is rf.SemiDiffuse:
			return ~self._diffuse(d, n)
		return N.zeros(d.shape[1], dtype=bool)

# Former adapter names (one adapter now reads the parts of all reflective optics).
LambertianAdapter = SemiLambertianAdapter = LambertianSpecularAdapter = SpectralLambertianAdapter = ReflectorAdapter

# The reflective optics and presets of optics_callables whose behaviour is their parts'.
for _name in dir(oc):
	_cls = getattr(oc, _name)
	if isinstance(_cls, type) and issubclass(_cls, oc.Reflector) and _cls.__call__ is oc.Reflector.__call__ \
			and _cls.__module__ == oc.__name__ and not issubclass(_cls, oc.OpticsCallable):
		register(_cls, ReflectorAdapter)
