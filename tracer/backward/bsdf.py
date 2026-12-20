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
returns values per node of the rays' grid and ray (n_wl, n) for hyperspectral rays, and
adjoint_ratio(d, w, n, outg) factors on the outgoing bundle's grid.

Reflective optics (optics_callables.Reflector and its presets) are seen through ReflectorAdapter,
which reads their parts (tracer.reflectance): the absorptance model and the distribution. Diffuse,
SpecularDiffuse and SemiDiffuse distributions and the BRDFs of tracer.brdf (CookTorranceBRDF,
BRDFTable, MERLSampler, BSDFTable) get next-event estimation; specular ones are delta.

Optics without an adapter are treated as delta (no next-event estimation, weight unchanged):
safe for any optics, only less efficient for non-delta ones. New optics join by registering an
adapter: register(optics_class, adapter_class) (exact classes: subclasses are not assumed, as they
may change the optics' behaviour).
"""
import warnings
import numpy as N
from tracer.array_module import xp_of, device_copy
from tracer import optics_callables as oc
from tracer import reflectance as rf
from tracer import spectral
from tracer import brdf
from tracer import dispersion

_registry = []

def register(optics_class, adapter_class):
	"""Use adapter_class(optics, adjoint) for optics of exactly this class."""
	_registry.insert(0, (optics_class, adapter_class))

def adapter_for(optics, adjoint=True):
	if oc.pass_through(optics) is not None: # undeflected: not a scattering event of the path
		return PassThroughAdapter(optics, adjoint)
	if getattr(optics, 'medium', None) is not None: # a volume on the paths (Reflector(medium=)):
		return DeltaAdapter(optics, adjoint) # shadow rays would ignore it
	for cls, adapter in _registry:
		if type(optics) is cls:
			return adapter(optics, adjoint)
	return DeltaAdapter(optics, adjoint)

def _reflection(d, n):
	return d - 2.*N.sum(d*n, axis=0)*n

# BRDFs (tracer.brdf) with value() and pdf(): next-event estimation through them.
BRDFS = (brdf.CookTorranceBRDF, brdf.BRDFTable, brdf.MERLSampler, brdf.BSDFTable)

def reciprocal(dist):
	"""
	True if the BRDF is known to be reciprocal, f(i, o) = f(o, i): its weights then hold for backward
	rays as they are. Otherwise the adapter corrects them (adjoint_ratio), at the cost of evaluating
	the BRDF twice per hit.
	"""
	if type(dist) is brdf.CookTorranceBRDF:
		return not callable(dist.alpha) # alpha(theta_i) is not reciprocal
	if type(dist) is brdf.MERLSampler:
		return True # MERL data: reciprocal by construction (folded by reciprocity)
	if type(dist) is brdf.BSDFTable:
		return reciprocal(dist.reflection) and reciprocal(dist.transmission)
	if type(dist) is brdf.BRDFTable:
		if dist.exact_brdf is not None:
			e = dist.exact_brdf
			return type(e) is brdf.MERLBRDF or (type(e) is brdf.CookTorranceBRDF and reciprocal(e))
		# the interpolated table is reciprocal if it is symmetric in (theta_i, theta_r)
		return len(dist.thetas_i) == len(dist.thetas_r) and N.allclose(dist.thetas_i, dist.thetas_r) \
			and N.allclose(dist.f, N.swapaxes(dist.f, 0, 2), rtol=1e-9, atol=0.)
	return False

def _needs_wavelengths(dist):
	"""The BRDF depends on wavelength (its table, or the exact BRDF function of a table)."""
	if type(dist) is brdf.BSDFTable:
		return _needs_wavelengths(dist.reflection) or _needs_wavelengths(dist.transmission)
	return bool(getattr(dist, 'spectral', False) or getattr(dist, '_exact_spectral', False))

def _local(d, w, n):
	"""Incidence angles of the directions d (as travelled) and the local coordinates of w."""
	t, b, nn, cos_i = rf.local_frames(d, n)
	xp = xp_of(d, w, n)
	return xp.arccos(cos_i), xp.stack([xp.sum(w*t, axis=0), xp.sum(w*b, axis=0), xp.sum(w*nn, axis=0)])

class DeltaAdapter(object):
	"""Optics with delta parts only, or unknown: no next-event estimation, weights unchanged."""
	nee = False
	_angular = False

	def __init__(self, optics, adjoint=True):
		self.optics = optics
		self.adjoint = adjoint

	def on_device(self):
		"""True if the calls of this adapter take arrays on the GPU (rays kept there)."""
		return type(self) is DeltaAdapter

	def prepare(self, rays, selector, geometry=None):
		"""Incoming rays and hit geometry of the next calls (wavelength-dependent, one-sided optics)."""
		pass

	def adjoint_ratio(self, d, w, n, outg=None):
		return 1.

	def sampled_delta(self, d, w, n):
		return xp_of(d).ones(d.shape[1], dtype=bool)

class PassThroughAdapter(DeltaAdapter):
	"""
	Optics letting the rays through undeflected (optics_callables.pass_through): no next-event
	estimation at the surface, which the shadow rays of the earlier scattering see through; the rays
	keep the sampling density and origin of that scattering for the MIS weights (wrappers._finish).
	"""
	passes = True

	def on_device(self):
		return True

class ReflectorAdapter(DeltaAdapter):
	"""
	Reflective optics composed of an absorptance model and a distribution (optics_callables.Reflector).

	- Diffuse (within ang_range of the normal), SpecularDiffuse (diffuse with probability
	  1 - specularity), SemiDiffuse (diffuse for incidence angles within angular_range): next-event
	  estimation on the diffuse part.
	- BRDFs of tracer.brdf (CookTorranceBRDF, BRDFTable, MERLSampler, BSDFTable): next-event
	  estimation with their value() and pdf(). Non-reciprocal ones (CookTorranceBRDF with alpha
	  depending on the incidence angle, tables not symmetric in theta_i and theta_r, exact BRDF
	  functions) get their weights corrected for backward rays: adjoint_ratio = f(w, -d)/f(-d, w).
	- Specular: delta.
	- The reflectance (1 - absorptance) is evaluated with the physical incident direction: for
	  backward rays the outgoing one (adjoint). Angle-dependent absorptances (Angular,
	  AngularSpectral, FresnelConductor) make the optics' own weight, computed with the backward
	  incident direction, need the correction adjoint_ratio; wavelength-dependent ones (Spectral,
	  AngularSpectral, FresnelConductor with a material) give spectral f_cos for hyperspectral rays.
	- Perturbed normals (SlopeError) on a diffuse distribution: no next-event estimation (the
	  density about the perturbed normal is not known here).
	"""
	def __init__(self, optics, adjoint=True):
		DeltaAdapter.__init__(self, optics, adjoint)
		self.absorptance = optics.absorptance
		self.distribution = dist = optics.distribution
		a = self.absorptance
		kinds = (rf.Diffuse, rf.SpecularDiffuse, rf.SemiDiffuse)
		self._brdf = type(dist) in BRDFS
		self.nee = (type(dist) in kinds or self._brdf) and optics.normals is None
		# BRDF weights computed with the backward incident direction need a correction if not reciprocal.
		self._brdf_ratio = adjoint and self._brdf and not reciprocal(dist)
		self._brdf_spectral = self._brdf and _needs_wavelengths(dist)
		# Not reciprocal (the incidence angle decides between diffuse and specular reflection): backward
		# rays are sampled from the physical BRDF instead (adjoint_optics).
		self._adjoint_dist = None
		if adjoint and type(dist) is rf.SpecularDiffuse and N.ndim(dist.specularity) > 0:
			self._adjoint_dist = rf.AdjointSpecularDiffuse(dist)
		elif adjoint and type(dist) is rf.SemiDiffuse:
			self._adjoint_dist = rf.AdjointSemiDiffuse(dist)
		if isinstance(a, rf.AngularSpectral):
			table = a.interpolator.values
			angular = not N.allclose(table, table[:1])
		else:
			angular = isinstance(a, (rf.Angular, rf.FresnelConductor))
		# Specular reflection keeps the incidence angle: no correction needed.
		self._angular = adjoint and angular and (type(dist) in kinds or self._brdf)
		self._a_spectral = isinstance(a, (rf.Spectral, rf.AngularSpectral)) or (
			isinstance(a, rf.FresnelConductor) and hasattr(a.material, 'm'))
		self._spectral = self._a_spectral or self._brdf_spectral
		self._wl = None
		self._front = 1.

	def on_device(self):
		"""The absorptances and distributions of Reflector's GPU path (Reflector.device_parts) run on the GPU."""
		parts = oc.Reflector.device_parts
		return type(self.absorptance) in parts and type(self.distribution) in parts

	# Reflectance ------------------------------------------------------------------------------

	def prepare(self, rays, selector, geometry=None):
		# one-sided reflectors absorb rays arriving from the back: no light reflected there
		self._front = 1.
		if getattr(self.optics, 'one_sided', False) and geometry is not None:
			up = geometry.up() # one direction, or one per hit (surfaces processed together)
			d = rays.get_directions(selector)
			up = xp_of(d).asarray(up)
			self._front = (d*(up[:,None] if up.ndim == 1 else up)).sum(axis=0) <= 0.
		if not self._spectral:
			return
		if spectral.is_hyperspectral(rays):
			self._wl = ('grid', rays.spectral_grid)
		else:
			self._wl = ('mono', rays.get_wavelengths(selector))

	@staticmethod
	def _wavelengths_of(outg):
		if spectral.is_hyperspectral(outg):
			return ('grid', outg.spectral_grid)
		return ('mono', outg.get_wavelengths())

	def _reflectance(self, directions, n, wl):
		"""
		Reflectance for incident directions: scalar or (n,) for grey or monochromatic rays,
		(len(grid), n) for hyperspectral ones (wl: ('grid', grid) or ('mono', wavelengths)).
		"""
		a = self.absorptance
		xp = xp_of(directions, n) # rays on the GPU: there (wavelength grids on the host)
		cos = xp.abs(xp.sum(directions*n, axis=0))
		if isinstance(a, rf.Constant):
			return 1. - a.a
		if isinstance(a, rf.Angular):
			return a.fraction(cos)
		theta = xp.arccos(xp.clip(cos, 0., 1.))
		kind, values = wl
		if isinstance(a, rf.AngularSpectral):
			if kind == 'grid':
				return 1. - a.absorptance_grid(theta, values)
			return 1. - a.absorptance(theta, xp.asarray(values))
		if isinstance(a, rf.Spectral):
			if kind == 'grid':
				r = xp.asarray(1. - N.interp(values, a.wavelengths, a.absorptances))
				return r[:,None]*xp.ones(len(cos))
			return 1. - xp.interp(xp.asarray(values), device_copy(a, 'wl', N.asarray(a.wavelengths, dtype=float), xp),
				device_copy(a, 'a', N.asarray(a.absorptances, dtype=float), xp))
		if isinstance(a, rf.FresnelConductor):
			if not self._a_spectral:
				return a.reflectance(theta)
			if kind == 'grid':
				k = len(values)
				g = xp.asarray(values)
				return a.reflectance(xp.tile(theta, k), xp.repeat(g, len(theta))).reshape(k, len(theta))
			return a.reflectance(theta, xp.asarray(values))
		raise TypeError('No backward view of the absorptance %s' % type(a).__name__)

	def _rho(self, d, w, n):
		if isinstance(self.absorptance, rf.Constant):
			return 1. - self.absorptance.a
		return self._reflectance(w if self.adjoint else d, n, self._wl)

	def adjoint_ratio(self, d, w, n, outg=None):
		if not (self._angular or self._brdf_ratio):
			return 1.
		wl = self._wavelengths_of(outg) if (self._spectral and outg is not None) else None
		ratio = 1.
		if self._angular:
			old = self._reflectance(d, n, wl)
			new = self._reflectance(w, n, wl)
			ratio = xp_of(old, new).where(old > 0., new/xp_of(old).where(old > 0., old, 1.), 0.)
		if self._brdf_ratio:
			old = self._brdf_value(d, w, n, wl)
			new = self._brdf_value(-w, -d, n, wl)
			xp = xp_of(old, new)
			ratio = ratio*xp.where(old > 0., new/xp.where(old > 0., old, 1.), 0.)
		return ratio

	# BRDFs ------------------------------------------------------------------------------------

	def _brdf_value(self, d_in, d_out, n, wl):
		"""BRDF for light travelling along d_in and leaving along d_out (spectral as _reflectance)."""
		theta_i, o = _local(d_in, d_out, n)
		wavelength = None
		if self._brdf_spectral:
			kind, values = wl
			xp = xp_of(o)
			wavelength = xp.asarray(values)[:,None] if kind == 'grid' else xp.asarray(values)
		return self.distribution.value(theta_i, o, wavelength)

	def _brdf_pdf(self, d, w, n):
		theta_i, o = _local(d, w, n)
		wavelength, poly = None, False
		if self._brdf_spectral:
			kind, wavelength = self._wl
			poly = kind == 'grid'
			if not poly:
				wavelength = xp_of(o).asarray(wavelength)
		return self.distribution.pdf(theta_i, o, wavelength, poly)

	# Distribution -----------------------------------------------------------------------------

	def adjoint_optics(self):
		"""Optics to call for backward rays in place of the optics, or None (the optics itself)."""
		if self._adjoint_dist is None:
			return None
		import copy
		o = copy.copy(self.optics)
		o.distribution = self._adjoint_dist
		return o

	def _adjoint_pdf_f(self, d, w, n):
		"""(density of the adjoint sampler, f*|cos| without the reflectance) for directions w."""
		dist = self.distribution
		c = N.sum(w*n, axis=0)*N.where(N.sum(d*n, axis=0) > 0., -1., 1.) # cos on the incident side
		theta_w = N.arccos(N.clip(c, -1., 1.))
		theta_d = rf._angles(d, n)
		up = c > 0.
		if type(dist) is rf.SemiDiffuse:
			R, A = dist.angular_range, dist.ang_range
			inside = up & (theta_w <= R)
			q = self._adjoint_dist.specular_probability(theta_d)
			pdf = N.where(inside, (1. - q)*c/(N.pi*N.sin(R)**2), 0.)
			f = N.where(inside & (theta_d <= A), c/(N.pi*N.sin(A)**2), 0.)
			return pdf, f
		q = self._adjoint_dist.specular_probability(dist.get_specularity(d, n))
		pdf = N.where(up, (1. - q)*c/N.pi, 0.)
		f = N.where(up, (1. - dist.get_specularity(w, n))*c/N.pi, 0.)
		return pdf, f

	def _diffuse(self, d, n):
		"""Fraction of the hits reflected by the diffuse part."""
		dist = self.distribution
		if type(dist) is rf.SpecularDiffuse:
			return 1. - dist.get_specularity(d, n)
		if type(dist) is rf.SemiDiffuse:
			return N.arccos(N.clip(-N.sum(d*n, axis=0), -1., 1.)) <= dist.angular_range
		return 1.

	def pdf(self, d, w, n):
		if self._brdf:
			return self._brdf_pdf(d, w, n)
		if self._adjoint_dist is not None:
			return self._adjoint_pdf_f(d, w, n)[0]
		R = self.distribution.ang_range
		c = N.sum(w*n, axis=0)
		inside = (c > 0.) & (c >= N.cos(R))
		return N.where(inside, c/(N.pi*N.sin(R)**2), 0.)*self._diffuse(d, n)

	def f_cos(self, d, w, n):
		if self._brdf:
			# physical light path: arriving along -w, leaving along -d (forward rays: along d then w)
			f = self._brdf_value(-w, -d, n, self._wl) if self.adjoint else self._brdf_value(d, w, n, self._wl)
			xp = xp_of(w, n)
			return self._rho(d, w, n)*f*xp.abs(xp.sum(w*n, axis=0))*self._front
		if self._adjoint_dist is not None:
			return self._rho(d, w, n)*self._adjoint_pdf_f(d, w, n)[1]*self._front
		return self._rho(d, w, n)*self.pdf(d, w, n)*self._front

	def sampled_delta(self, d, w, n):
		dist = self.distribution
		xp = xp_of(d)
		if not self.nee:
			return xp.ones(d.shape[1], dtype=bool)
		if self._brdf:
			return xp.zeros(d.shape[1], dtype=bool)
		if type(dist) is rf.SpecularDiffuse or self._adjoint_dist is not None:
			return N.sum((w - _reflection(d, n))**2, axis=0) < 1e-18
		if type(dist) is rf.SemiDiffuse:
			return ~self._diffuse(d, n)
		return xp.zeros(d.shape[1], dtype=bool)

class RoughRefractiveAdapter(DeltaAdapter):
	"""
	Rough dielectric interface (optics_callables.RoughRefractiveHomogenous, brdf.RoughDielectricBSDF):
	next-event estimation on both sides.

	Backward rays keep the optics' own weights (radiance reciprocity of the microfacet BSDF,
	f(b->a)/n_a**2 = f(a->b)/n_b**2) and the tally scales radiance by (n_sensor/n)**2 with n the
	index where the light is scored, as for smooth refraction. A shadow ray through the interface
	is scored with the index of the incoming ray (n_a) while its light is in the other medium (n_b):
	f_cos for transmission carries (n_a/n_b)**2 so that it estimates what the sampled paths do.
	Roughness depending on the incidence angle is not reciprocal (warning).
	"""
	nee = True

	def __init__(self, optics, adjoint=True):
		DeltaAdapter.__init__(self, optics, adjoint)
		self.model = optics.model
		self.nee = optics.normals is None
		if callable(self.model.alpha):
			warnings.warn('RoughRefractiveHomogenous with alpha depending on the incidence angle is not '
				'reciprocal: backward results differ from forward ones')
		self._eta = None

	def on_device(self):
		"""Through tracer.refraction.Refractor (one ray per hit), which takes rays kept on the GPU."""
		return getattr(self.optics, 'on_device_rays', lambda h=False: False)()

	def prepare(self, rays, selector, geometry=None):
		self._eta = rays.get_ref_index(selector).real.astype(float)

	def pdf(self, d, w, n):
		theta_i, o = _local(d, w, n)
		return self.model.pdf(theta_i, o, self._eta)

	def f_cos(self, d, w, n):
		theta_i, o = _local(d, w, n)
		xp = xp_of(o)
		f = self.model.value(theta_i, o, self._eta)*xp.abs(o[2])
		eta_o = self.model.other_index(self._eta)
		return xp.where(o[2] < 0., f*(self._eta/eta_o)**2, f)

	def sampled_delta(self, d, w, n):
		xp = xp_of(d)
		return xp.zeros(d.shape[1], dtype=bool) if self.nee else xp.ones(d.shape[1], dtype=bool)

register(oc.RoughRefractiveHomogenous, RoughRefractiveAdapter)

class DispersiveRoughAdapter(RoughRefractiveAdapter):
	"""
	Rough interface between dispersive media (optics_callables.RoughRefractive): as
	RoughRefractiveAdapter with the indices at the rays' wavelengths. For hyperspectral rays, f_cos
	is per node of the grid, with each node's indices, and pdf is the density of the mixture the
	optics samples from (wavelength-independent, so that the MIS weights are scalar).

	The index ratio of f_cos is taken from the incident medium's index n_a (per node for
	hyperspectral rays: the index the tally uses for the shadow ray's light, see Tally.index_factor)
	to the index of the medium the light is in at each node: the tally's (n_sensor/n_a)**2 then
	gives (n_sensor/n_light)**2 per node.
	"""
	def prepare(self, rays, selector, geometry=None):
		self._eta, self._eta_o, side = self.optics.indices(rays, selector)
		self._c = dispersion.node_probabilities(rays.get_spectra(selector), rays.spectral_grid) \
			if spectral.is_hyperspectral(rays) else None

	def pdf(self, d, w, n):
		theta_i, o = _local(d, w, n)
		if self._c is not None:
			return self.optics.mixture_pdf(theta_i, o, self._eta, self._eta_o, self._c)
		return self.model.pdf(theta_i, o, self._eta, self._eta_o)

	def f_cos(self, d, w, n):
		theta_i, o = _local(d, w, n)
		xp = xp_of(o)
		if self._c is not None:
			f = self.optics.node_values(theta_i, o, self._eta, self._eta_o)*xp.abs(o[2])[None,:]
		else:
			f = self.model.value(theta_i, o, self._eta, self._eta_o)*xp.abs(o[2])
		light = xp.where(o[2] < 0., self._eta_o, self._eta)
		return f*(self._eta/light)**2

register(oc.RoughRefractive, DispersiveRoughAdapter)

def RefractorAdapter(optics, adjoint=True):
	"""
	tracer.refraction.Refractor: next-event estimation through a rough interface between clear media
	(the adapters above); delta otherwise (smooth or slope-error interfaces, and media that attenuate
	or scatter, which the shadow rays would ignore).
	"""
	from tracer.refraction import Rough
	volume = any(m.scattering is not None for m in optics.media) or optics.attenuating
	if isinstance(optics.interface, Rough) and not volume:
		return (DispersiveRoughAdapter if optics.dispersive else RoughRefractiveAdapter)(optics, adjoint)
	return DeltaAdapter(optics, adjoint)

from tracer.refraction import Refractor
register(Refractor, RefractorAdapter)

# Former adapter names (one adapter now reads the parts of all reflective optics).
LambertianAdapter = SemiLambertianAdapter = LambertianSpecularAdapter = SpectralLambertianAdapter = ReflectorAdapter

# The reflective optics and presets of optics_callables whose behaviour is their parts'.
for _name in dir(oc):
	_cls = getattr(oc, _name)
	if isinstance(_cls, type) and issubclass(_cls, oc.Reflector) and _cls.__call__ is oc.Reflector.__call__ \
			and _cls.__module__ == oc.__name__ and not issubclass(_cls, oc.OpticsCallable):
		register(_cls, ReflectorAdapter)
