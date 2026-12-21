"""
Media: what fills the space between surfaces, and what it does to the rays crossing it.

A Medium has a refractive index (a number, complex for absorption, or a material with
m(wavelengths)), and optionally an attenuation coefficient and a scattering part. Media are
interned by value: Medium(1.5, attenuation=200.) created twice is the same medium (the same tag).

Rays carry the tag of their medium (ray property medium_tag, -1: untagged; see
RayBundle.set_medium and get_media). At a surface, the medium each incoming ray came through is
resolved (resolve()): from its tag, or for untagged rays once, from its ref_index (and scat_coeff)
as before media existed. The volume of that medium acts on the path the ray travelled to the
surface: scattering may stop it before the surface (scatter()), and the path is attenuated
(attenuate()). Then the surface law acts on the rays that reach it (optics_callables).

Media switch only where rays cross refractive interfaces, which declare the media on their two
sides; volumes are not described as geometry. A ray tagged with a medium a surface does not
border is an error (an inconsistent scene), and so is an untagged ray that the values do not
place on one side.

Tags are indices in this process's registry of media: rays pickled to another process keep
their tags only if that process created the same media in the same order (fork does).
"""
import numpy as N
from tracer.array_module import to_numpy, xp_of
from ray_trace_utils.sampling import Henyey_Greenstein
from tracer import spectral, dispersion, optics

UNTAGGED = -1

class HenyeyGreenstein(object):
	"""
	Scattering of a medium: free paths exponentially distributed with the coefficient coeff
	(1/length), and directions from the Henyey-Greenstein phase function of asymmetry g (-1..1).
	"""
	def __init__(self, coeff, g=0.):
		self.coeff = float(coeff)
		self.g = float(g)
		self._phase = Henyey_Greenstein(self.g)

	def key(self):
		return ('HenyeyGreenstein', self.coeff, self.g)

	def sample(self, n, xp=N):
		"""
		Polar and azimuthal angles (about the incident direction) of n scattered rays; xp: the array
		module (CuPy: drawn on the GPU, with the same inverse CDF).
		"""
		if xp is N:
			return self._phase.sample(n)
		R = xp.random.uniform(size=n)
		s = 2.*R - 1.
		phis = 2.*N.pi*xp.random.uniform(size=n)
		g = self.g
		if g == 0:
			return xp.arccos(s), phis
		return xp.arccos(1./(2*g)*(1. + g**2 - ((1. - g**2)/(1. + g*s))**2)), phis

	def __repr__(self):
		return 'HenyeyGreenstein(%r, g=%r)' % (self.coeff, self.g)

def _value_key(v, depth=0):
	"""A hashable key of a value of a material's state; None if it cannot be keyed by value."""
	if isinstance(v, (bool, int, float, complex, str, bytes, type(None))):
		return v
	if isinstance(v, N.ndarray):
		return ('array', v.dtype.str, v.shape, v.tobytes())
	if isinstance(v, N.generic):
		return v.item()
	if isinstance(v, (tuple, list)):
		keys = tuple(_value_key(x, depth) for x in v)
		return None if any(k is None and x is not None for k, x in zip(keys, v)) else (type(v).__name__, keys)
	if isinstance(v, dict):
		return _value_key(sorted(v.items(), key=lambda kv: repr(kv[0])), depth)
	if depth < 2 and hasattr(v, '__dict__') and not callable(v):
		return _state_key(v, depth + 1)
	return None

def _state_key(obj, depth=0):
	state = getattr(obj, '__dict__', None)
	if state is None:
		return None
	key = _value_key(state, depth)
	return None if key is None else (type(obj), key)

def _index_key(index):
	"""
	Key of a refractive index: numbers by value; materials (m(wavelengths)) by class and state, so that
	equal materials created separately (Glass() on each surface) are the same medium; by identity if
	their state cannot be compared.
	"""
	if dispersion.is_material(index):
		key = _state_key(index)
		return ('material', id(index)) if key is None else ('material', key)
	return ('number', complex(index))

class Medium(object):
	"""
	index - refractive index: a number (complex: the imaginary part is the absorption index k), or a
		material with m(wavelengths) giving complex indices (dispersion, see tracer.dispersion).
	attenuation - None: from the absorption index k, per wavelength, exp(-4 pi k s/lambda) over a
		path s (no attenuation for a real index); a number: a grey coefficient mu, exp(-mu s).
	scattering - None, or HenyeyGreenstein(coeff, g).
	scaling - path lengths are multiplied by it (scaled scenes, coefficients in physical units).
	"""
	_registry = []
	_by_key = {}

	def __new__(cls, index=1., attenuation=None, scattering=None, scaling=1.):
		if attenuation is not None:
			attenuation = float(attenuation)
			if attenuation == 0. and not dispersion.is_material(index) and complex(index).imag == 0.:
				attenuation = None # the same medium: no attenuation either way
		key = (_index_key(index), attenuation, None if scattering is None else scattering.key(), float(scaling))
		medium = cls._by_key.get(key)
		if medium is None:
			medium = object.__new__(cls)
			medium.index, medium.attenuation, medium.scattering, medium.scaling = index, attenuation, scattering, float(scaling)
			medium.tag = len(cls._registry)
			cls._registry.append(medium)
			cls._by_key[key] = medium
		return medium

	def __reduce__(self):
		return (Medium, (self.index, self.attenuation, self.scattering, self.scaling))

	def __repr__(self):
		parts = [repr(self.index)]
		if self.attenuation is not None:
			parts.append('attenuation=%r' % self.attenuation)
		if self.scattering is not None:
			parts.append('scattering=%r' % (self.scattering,))
		if self.scaling != 1.:
			parts.append('scaling=%r' % self.scaling)
		return 'Medium(%s)' % ', '.join(parts)

	@staticmethod
	def of(tag):
		"""The medium of a tag."""
		return Medium._registry[tag]

	@property
	def dispersive(self):
		return dispersion.is_material(self.index)

	def m(self, wavelengths):
		"""Complex refractive indices at the wavelengths (array)."""
		wavelengths = N.asarray(wavelengths, dtype=float)
		if self.dispersive:
			return N.asarray(self.index.m(wavelengths))*N.ones(wavelengths.shape, dtype=complex)
		return N.full(wavelengths.shape, complex(self.index))

	@property
	def attenuates(self):
		"""True if paths in this medium are attenuated (a grey coefficient, or an absorption index)."""
		if self.attenuation is not None:
			return self.attenuation != 0.
		return self.dispersive or complex(self.index).imag != 0.

	@property
	def scat_coeff(self):
		return 0. if self.scattering is None else self.scattering.coeff

	def ref_index(self, rays, selector):
		"""
		ref_index of rays (selector of rays) entering this medium: the index (as given, for a
		number), at the rays' wavelengths for a material; for hyperspectral rays the convention of
		tracer.dispersion.
		"""
		n = len(selector)
		if not self.dispersive:
			return xp_of(selector).full(n, self.index)
		if spectral.is_hyperspectral(rays):
			lam = dispersion.tag_wavelengths(rays.get_spectra(selector), rays.spectral_grid)
			return xp_of(lam).asarray(self.m(to_numpy(lam))) # materials on the host
		xp = xp_of(selector)
		return xp.asarray(self.m(to_numpy(rays.get_wavelengths(selector))))

class RaysMedium(object):
	"""
	The medium the rays are in, whatever it is, with a volume given by the surface (the former opaque
	and periodic optics with an attenuation or scattering of their own): attenuation - grey
	coefficient, or None for the absorption index of the rays' own ref_index (constant over
	wavelength); scattering, scaling - as Medium. Rays keep their medium tag; not interned.
	"""
	tag = -2 # matches no ray
	index = None
	dispersive = False

	def __init__(self, attenuation=None, scattering=None, scaling=1.):
		self.attenuation = None if attenuation is None else float(attenuation)
		self.scattering = scattering
		self.scaling = float(scaling)

	@property
	def scat_coeff(self):
		return 0. if self.scattering is None else self.scattering.coeff

	attenuates = True # possibly, from the rays' own index

	def __repr__(self):
		return 'RaysMedium(attenuation=%r, scattering=%r, scaling=%r)' % (self.attenuation, self.scattering, self.scaling)

def prop(rays, name, selector=None):
	"""Ray property name (of the selected rays), or None if the rays do not carry it."""
	if not rays.has_property(name):
		return None
	try:
		return getattr(rays, 'get_' + name)(selector)
	except (KeyError, AttributeError):
		return None

def tags_of(rays, selector):
	"""Medium tags of the rays (UNTAGGED where none)."""
	t = prop(rays, 'medium_tag', selector)
	return xp_of(selector).full(len(selector), UNTAGGED) if t is None else t

def _legacy_side(media, rays, selector):
	"""
	Side (index in media, two media) of untagged rays from their values, as before media existed:
	the refractive index tells the sides apart if it differs (a ray not in media[0] is in media[1]),
	otherwise the scattering coefficient; ambiguous: ValueError.
	"""
	n = len(selector)
	a, b = media
	poly = spectral.is_hyperspectral(rays)
	if poly:
		grid = rays.spectral_grid
		lam = dispersion.tag_wavelengths(rays.get_spectra(selector), grid)
		ma, mb = a.m(lam), b.m(lam)
	elif a.dispersive or b.dispersive:
		wl = rays.get_wavelengths(selector)
		ma, mb = a.m(wl), b.m(wl)
	else:
		ma, mb = N.full(n, complex(a.index)), N.full(n, complex(b.index))
	if N.any(ma != mb):
		if prop(rays, 'ref_index') is None:
			raise ValueError('Rays without medium tag or ref_index reach a surface between %r and %r: give them a medium '
				'(RayBundle.set_medium)' % (a, b))
		ref = rays.get_ref_index(selector)
		if poly and (a.dispersive or b.dispersive):
			side = N.full(n, -1)
			for lam_t in (lam, N.full(n, grid[0])): # either convention, see tracer.dispersion
				for k, m in enumerate(media):
					side = N.where((side == -1) & N.isclose(ref, m.m(lam_t), rtol=1e-12, atol=0.), k, side)
			if N.any(side == -1):
				raise ValueError('Hyperspectral rays with a ref_index matching neither material (medium) of %r, %r (see '
					'tracer.dispersion for the convention in dispersive media): %s' % (a, b, N.unique(ref[side == -1])[:5]))
			return side
		return N.where(ref == ma, 0, 1)
	if a.scat_coeff != b.scat_coeff and prop(rays, 'scat_coeff') is not None:
		return N.where(N.real(rays.get_scat_coeff(selector)) != a.scat_coeff, 1, 0)
	if a is b:
		return N.zeros(n, dtype=int)
	raise ValueError('Untagged rays reach a surface between %r and %r, which their ref_index and scat_coeff cannot tell '
		'apart: give the rays a medium (RayBundle.set_medium)' % (a, b))

def resolve(media, rays, selector):
	"""
	Index in media (the media a surface borders: two for an interface, one for a surface in a single
	medium) of the medium each ray (selector of rays) came through. Tagged rays: their tag, which
	must be one of media (ValueError otherwise). Untagged rays: by value (see _legacy_side); with a
	single medium, that medium.
	"""
	n = len(selector)
	xp = xp_of(selector) # rays kept on the GPU: their sides there
	if len(media) == 1 and isinstance(media[0], RaysMedium):
		return xp.zeros(n, dtype=int)
	tags = tags_of(rays, selector)
	side = xp.full(n, -1)
	for k, m in enumerate(media):
		side[tags == m.tag] = k
	stray = (tags != UNTAGGED) & (side == -1)
	if stray.any():
		raise ValueError('Rays in %s reach a surface bordering %s only: the scene is inconsistent (see tracer.media)'
			% (', '.join(repr(Medium.of(t)) for t in N.unique(to_numpy(tags[stray]))), ', '.join(repr(m) for m in media)))
	untagged = xp.flatnonzero(side == -1)
	if len(untagged):
		if len(media) == 1:
			side[untagged] = 0
		elif xp is not N: # rays on the GPU: their values read on the host
			sel = to_numpy(selector[untagged])
			side[untagged] = xp.asarray(_legacy_side(media, HostRays(rays), sel))
		else:
			side[untagged] = _legacy_side(media, rays, selector[untagged]) if len(untagged) < n else \
				_legacy_side(media, rays, selector)
	return side

class HostRays(object):
	"""The properties of rays kept on the GPU read as host arrays (get_<property>(selector))."""
	def __init__(self, rays):
		self._rays = rays
		self.spectral_grid = getattr(rays, 'spectral_grid', None)

	def has_property(self, name):
		return self._rays.has_property(name)

	def __getattr__(self, name):
		if not name.startswith('get_'):
			raise AttributeError(name)
		get = getattr(self._rays, name)
		return lambda selector=None: to_numpy(get(selector))

def scatter(media, side, rays, selector, inters, keep_path_lengths=False, xp=N):
	"""
	Scattering before the surface: the rays (selector of rays, in media[side]) travelling from their
	vertices to inters (3 by n) scatter on the way with the probability of their medium.

	Returns scat (n, bool), the scattering points (3 by scat.sum()), the scattered directions and,
	with keep_path_lengths, the path left to the next scattering of the rays that reach the surface
	(physical units; see optics.scattering), or None if no medium scatters. xp - array module of the
	draws and arithmetic (CuPy: on the GPU); the results are NumPy arrays.
	"""
	sx = xp_of(side) # rays kept on the GPU: computed and returned there
	if sx is not N:
		xp = sx
	back = to_numpy if sx is N else (lambda a: a) # results on the rays' module
	coeffs = N.array([m.scat_coeff for m in media])
	if not bool(sx.any(sx.asarray(coeffs)[side] > 0.)) and not keep_path_lengths:
		return sx.zeros(len(selector), dtype=bool), None, None, None
	on = (lambda a: a) if xp is N else xp.asarray
	scaling = on(sx.asarray(N.array([m.scaling for m in media]))[side])
	prev = on(rays.get_vertices(selector))
	lengths = xp.sqrt(xp.sum((on(inters) - prev)**2, axis=0))*scaling
	sigma = on(sx.asarray(coeffs)[side])
	s_c = prop(rays, 'scat_coeff', selector)
	if s_c is not None:
		if xp_of(s_c).iscomplexobj(s_c): # path left to the next scattering, from a periodic boundary
			sigma = sigma + 1j*on(s_c.imag)
	out = optics.scattering(sigma, lengths, keep_path_lengths)
	scat, paths = out[0], out[1]
	to_scatter = back(out[2]) if keep_path_lengths else None
	paths = paths/scaling
	if not scat.any():
		return back(scat), None, None, to_scatter
	d = on(rays.get_directions(selector))
	points = prev[:,scat] + paths[scat]*d[:,scat]
	s_side = side[scat] if sx is not N else side[to_numpy(scat)]
	ths, phis = xp.zeros(len(s_side)), xp.zeros(len(s_side))
	for k, m in enumerate(media): # draws medium by medium, in the surface's order
		these = s_side == k
		if these.any():
			these = on(these)
			ths[these], phis[these] = m.scattering.sample(int(these.sum()), xp)
	from ray_trace_utils.vector_manipulations import rotate_z_to_normal
	dirs = xp.stack([xp.sin(ths)*xp.cos(phis), xp.sin(ths)*xp.sin(phis), xp.cos(ths)]) if xp is not N else \
		N.array([N.sin(ths)*N.cos(phis), N.sin(ths)*N.sin(phis), N.cos(ths)])
	dirs = rotate_z_to_normal(dirs, d[:,scat]) # about the incident directions
	return back(scat), back(points), back(dirs), to_scatter

def attenuate(media, parent_side, previous_bundle, new_bundle, path_ends=None, xp=N):
	"""
	Attenuate new_bundle (in place) along the path from the vertex of each parent ray in
	previous_bundle to path_ends (default: the new vertices), in the medium media[parent_side] of
	the parent. Returns the energy lost by each new ray, and for hyperspectral rays the spectral
	power lost (None otherwise). xp - array module for the transmittances of hyperspectral rays at
	each node (e.g. cupy: computed on the GPU, applied on the host).

	With the optical depth tau of each path, the transmitted energy is E exp(-tau) and the energy
	lost E (1 - exp(-tau)), computed as -E expm1(-tau): accurate to rounding however thin the path
	(E - E exp(-tau) would lose about log10(1/tau) digits).
	"""
	parents = new_bundle.get_parents()
	ax = xp_of(parents) # rays kept on the GPU: computed there
	parent_side = ax.asarray(parent_side)
	prev = previous_bundle.get_vertices(parents)
	ends = new_bundle.get_vertices() if path_ends is None else path_ends
	lengths = ax.sqrt(ax.sum((ends - prev)**2, axis=0))
	scaling = ax.asarray(N.array([m.scaling for m in media]))[parent_side]
	if bool(ax.any(scaling != 1.)):
		lengths = lengths*scaling
	poly = spectral.is_hyperspectral(new_bundle)
	spectra_before = new_bundle.get_spectra() if poly else None
	energy = new_bundle.get_energy()
	grey = ax.asarray(N.array([m.attenuation is not None for m in media]))[parent_side]
	mu = ax.asarray(N.array([0. if m.attenuation is None else m.attenuation for m in media]))[parent_side]
	absorbing = ax.asarray(N.array([m.attenuation is None and not isinstance(m, RaysMedium)
		and (m.dispersive or complex(m.index).imag != 0.) for m in media]))
	rays_k = ax.asarray(N.array([m.attenuation is None and isinstance(m, RaysMedium) for m in media]))[parent_side]
	n = len(parents)
	if rays_k.any():
		# Absorption index of the rays' own ref_index (constant over the wavelengths), as the former
		# Absorbant without coefficients.
		k_own = previous_bundle.get_ref_index(parents[rays_k]).imag
	if poly:
		# As before media: a grey coefficient scales the spectra and the energy alike; an absorption
		# index per wavelength, the energy then being the integral of the new spectra.
		if ax is not N: # rays on the GPU: the transmittances and spectra there
			xp = ax
		back = to_numpy if ax is N else (lambda a: a)
		grid = new_bundle.spectral_grid
		tau = xp.zeros((len(grid), n)) # optical depth of each path at each node
		on = xp.asarray # the host arrays on xp (themselves for NumPy)
		if grey.any():
			tau[:,on(grey)] = on(mu[grey]*lengths[grey])[None,:]
		k_rays = absorbing[parent_side]
		L, g = on(lengths), on(grid)
		if k_rays.any():
			k = on(N.array([N.zeros(len(grid)) if isinstance(m, RaysMedium) else N.imag(m.m(grid))
				for m in media]))[on(parent_side[k_rays])].T # (n_wl, n_k): materials on the host
			tau[:,on(k_rays)] = 4.*N.pi*L[None,on(k_rays)]*k/g[:,None]
		if rays_k.any():
			tau[:,on(rays_k)] = 4.*N.pi*L[None,on(rays_k)]*on(k_own)[None,:]/g[:,None]
			k_rays = k_rays | rays_k
		lost, spectral_lost = energy*0., spectra_before*0.
		if grey.any() or k_rays.any():
			P = spectra_before*back(xp.exp(-tau)) # new array
			spectral_lost = (spectra_before*back(-xp.expm1(-tau))).astype(spectra_before.dtype, copy=False)
			new_bundle.set_spectra(P)
			new_energy = energy.copy()
			if grey.any(): # grey: the energy scaled like the spectra
				tg = mu[grey]*lengths[grey]
				new_energy[grey] = energy[grey]*ax.exp(-tg)
				lost[grey] = -energy[grey]*ax.expm1(-tg)
			if k_rays.all(): # the whole array: the same rounding as the former code
				new_energy = spectral.integrate(P, grid)
				lost = spectral.integrate(spectral_lost, grid)
			elif k_rays.any():
				new_energy[k_rays] = spectral.integrate(P[:,k_rays], grid)
				lost[k_rays] = spectral.integrate(spectral_lost[:,k_rays], grid)
			new_bundle.set_energy(new_energy)
		return lost, spectral_lost
	tau = ax.zeros(n) # optical depth of each path
	if grey.any():
		tau[grey] = mu[grey]*lengths[grey]
	k_rays = absorbing[parent_side]
	if k_rays.any():
		wl = new_bundle.get_wavelengths()[k_rays]
		k = ax.zeros(int(k_rays.sum()))
		for j, m in enumerate(media):
			these = parent_side[k_rays] == j
			if these.any():
				k[these] = ax.asarray(N.imag(m.m(to_numpy(wl[these])))) # material indices on the host
		tau[k_rays] = 4.*N.pi*lengths[k_rays]*k/wl
	if rays_k.any():
		tau[rays_k] = 4.*N.pi*lengths[rays_k]*k_own/new_bundle.get_wavelengths()[rays_k]
	T = ax.exp(-tau)
	new_energy = energy*T
	lost = -energy*ax.expm1(-tau)
	if grey.any() and prop(new_bundle, 'spectra') is not None:
		from tracer.optics_callables import scale_spectra
		scale_spectra(new_bundle, xp_of(T).where(grey, T, 1.))
	new_bundle.set_energy(new_energy)
	return lost, None

def hit_order(selector, parents, keys):
	"""Order putting outgoing rays (their parents, and keys within a hit) in the order of the hits in selector."""
	xp = xp_of(selector, parents, keys)
	pos = xp.empty(int(selector.max()) + 1 if len(selector) else 0, dtype=int)
	pos[selector] = xp.arange(len(selector))
	return xp.lexsort(xp.stack((xp.asarray(keys), pos[parents])))

def tag(bundle, medium):
	"""
	Medium tag of the rays of bundle (in place): medium (a Medium; nothing for a RaysMedium). Only the
	tag: the rays come from the same medium, their ref_index and scat_coeff are kept.
	"""
	if isinstance(medium, Medium) and bundle.get_num_rays():
		if not bundle.has_property('medium_tag'):
			bundle._create_property('medium_tag', None)
		bundle.set_medium_tag(xp_of(bundle.get_vertices()).full(bundle.get_num_rays(), medium.tag, dtype=int))
