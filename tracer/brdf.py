# -*- coding: utf-8 -*-
"""
Bidirectional reflectance distribution functions (BRDF) usable as distributions of a
optics_callables.Reflector (optics presets: optics_callables.CookTorrance and TabulatedBRDF).

Angular convention (local frame of a hit, z along the normal): theta_i incidence angle, theta_r
reflection angle, phi azimuth of the reflected direction relative to the direction towards the
source, so that the specular direction is at phi = pi. Angles in radians.

A distribution samples one outgoing direction per ray and returns a weight, the factor applied to the
ray energy: f*cos(theta_r)/pdf, with pdf the density of the sampled direction per solid angle. Its
expectation is the directional-hemispherical reflectance (DHR); the rest is absorbed.

Wavelengths: rays with one wavelength each are weighted at their wavelength. Polychromatic rays (see
tracer.spectral) get a single direction for their whole spectrum, sampled from a wavelength
independent density, and a weight per node of their wavelength grid, (n_wl, n).
"""
import inspect
import numpy as N
from types import SimpleNamespace
from tracer import optics
from tracer import reflectance as rf

def _gauss_legendre(a, b, n):
	x, w = N.polynomial.legendre.leggauss(n)
	return (b - a)/2.*x + (a + b)/2., (b - a)/2.*w

class CookTorranceBRDF(object):
	"""
	Cook-Torrance microfacet BRDF (Walter et al. 2007, "Microfacet Models for Refraction through Rough
	Surfaces") with a GGX normal distribution, Smith shadowing-masking and unpolarised Fresnel
	reflectance, plus a Lambertian term:

	f = D(h) F(i.h) G2(i, o) / (4 |i.n| |o.n|) + R_lam/pi

	Arguments:
	material - an optical_constants material (m(wavelengths)): wavelength dependent Fresnel term.
	m - instead of material, a (complex) refractive index for all wavelengths.
	alpha - GGX roughness: a number, or a function of the incidence angle theta_i (array -> array).
	R_lam - directional-hemispherical reflectance of the Lambertian term.
	n1 - refractive index of the incident medium.
	G - 'separable' (G1(i) G1(o), as in Walter et al.) or 'height-correlated'
		(1/(1 + Lambda(i) + Lambda(o)), Heitz 2014).

	Sampling: the specular lobe is importance sampled with the distribution of visible normals
	(Heitz 2018, "Sampling the GGX Distribution of Visible Normals"), giving the weight
	F(i.h) G2/G1(i), and the Lambertian lobe with a cosine distribution, weight R_lam; one lobe is
	chosen per ray with probability proportional to its estimated reflectance.
	"""
	wavelengths = None

	def __init__(self, material=None, alpha=0.1, R_lam=0., n1=1., m=None, G='separable'):
		if (material is None) == (m is None):
			raise ValueError('Give either a material or a refractive index m')
		if G not in ('separable', 'height-correlated'):
			raise ValueError("G must be 'separable' or 'height-correlated'")
		self.material = material
		self.m = m
		self.alpha = alpha
		self.R_lam = R_lam
		self.n1 = n1
		self.G = G

	@property
	def spectral(self):
		return self.material is not None

	def alphas(self, theta_i):
		if callable(self.alpha):
			return N.asarray(self.alpha(theta_i), dtype=float)
		return N.full(N.shape(theta_i), float(self.alpha))

	def fresnel(self, cos_h, wavelengths=None):
		"""Unpolarised Fresnel reflectance at cos(i.h), at the given wavelengths (same shape) if spectral."""
		theta = N.arccos(N.clip(cos_h, 0., 1.))
		if self.spectral:
			if wavelengths is None:
				raise ValueError('This Cook-Torrance BRDF depends on wavelength (material): the rays need wavelengths or spectra')
			theta, wavelengths = N.broadcast_arrays(theta, N.asarray(wavelengths, dtype=float))
			m = N.reshape(self.material.m(N.ravel(wavelengths)), theta.shape)
		else:
			m = self.m
		R_p, R_s, theta2 = optics.fresnel_to_attenuating(self.n1, m, theta)
		return (R_p + R_s)/2.

	@staticmethod
	def D(cos_h, alpha):
		"""GGX distribution of microfacet normals."""
		a2 = alpha**2
		d = cos_h**2*(a2 - 1.) + 1.
		return N.where(cos_h > 0., a2/(N.pi*d**2), 0.)

	@staticmethod
	def Lambda(cos_v, alpha):
		cos2 = N.clip(cos_v**2, 1e-300, 1.)
		return (N.sqrt(1. + alpha**2*(1. - cos2)/cos2) - 1.)/2.

	def G1(self, cos_v, alpha):
		return 1./(1. + self.Lambda(cos_v, alpha))

	def G2(self, cos_i, cos_o, alpha):
		if self.G == 'separable':
			return self.G1(cos_i, alpha)*self.G1(cos_o, alpha)
		return 1./(1. + self.Lambda(cos_i, alpha) + self.Lambda(cos_o, alpha))

	def evaluate(self, theta_i, theta_r, phi, wavelength=None):
		"""BRDF value (1/sr), arguments broadcast together (see the module's angular convention)."""
		theta_i, theta_r, phi = N.broadcast_arrays(*[N.asarray(a, dtype=float) for a in (theta_i, theta_r, phi)])
		if wavelength is not None:
			theta_i, theta_r, phi, wavelength = N.broadcast_arrays(theta_i, theta_r, phi, wavelength)
		alpha = self.alphas(theta_i)
		w_i = N.array([N.sin(theta_i), N.zeros(theta_i.shape), N.cos(theta_i)])
		w_o = N.array([N.sin(theta_r)*N.cos(phi), N.sin(theta_r)*N.sin(phi), N.cos(theta_r)])
		h = w_i + w_o
		h = h/N.sqrt(N.sum(h**2, axis=0))
		cos_i, cos_o = w_i[2], w_o[2]
		valid = (cos_i > 0.) & (cos_o > 0.)
		cos_i, cos_o = N.where(valid, cos_i, 1.), N.where(valid, cos_o, 1.)
		spec = self.D(h[2], alpha)*self.fresnel(N.sum(w_i*h, axis=0), wavelength)*self.G2(cos_i, cos_o, alpha)/(4.*cos_i*cos_o)
		return N.where(valid, spec + self.R_lam/N.pi, 0.)

	def DHR(self, theta_i, wavelength=None, n_theta=400, n_phi=400):
		"""Directional-hemispherical reflectance by Gauss-Legendre quadrature (reference values)."""
		th, wth = _gauss_legendre(0., N.pi/2., n_theta)
		ph, wph = _gauss_legendre(0., N.pi, n_phi) # symmetric about the incidence plane
		f = self.evaluate(theta_i, th[:,None], ph[None,:], wavelength)
		return 2.*N.sum(f*(N.cos(th)*N.sin(th)*wth)[:,None]*wph[None,:])

	def sample_visible_normals(self, w_i, alpha, u1, u2):
		"""GGX visible normals (local frame, 3 by n) for the local incoming directions w_i (Heitz 2018)."""
		v = N.array([alpha*w_i[0], alpha*w_i[1], w_i[2]])
		v = v/N.sqrt(N.sum(v**2, axis=0))
		lensq = v[0]**2 + v[1]**2
		ok = lensq > 0.
		inv = N.where(ok, 1./N.sqrt(N.where(ok, lensq, 1.)), 0.)
		T1 = N.array([N.where(ok, -v[1]*inv, 1.), N.where(ok, v[0]*inv, 0.), N.zeros(len(u1))])
		T2 = N.cross(v.T, T1.T).T
		r = N.sqrt(u1)
		phi = 2.*N.pi*u2
		t1, t2 = r*N.cos(phi), r*N.sin(phi)
		s = 0.5*(1. + v[2])
		t2 = (1. - s)*N.sqrt(N.clip(1. - t1**2, 0., None)) + s*t2
		nh = t1*T1 + t2*T2 + N.sqrt(N.clip(1. - t1**2 - t2**2, 0., None))*v
		ne = N.array([alpha*nh[0], alpha*nh[1], N.clip(nh[2], 1e-12, None)])
		return ne/N.sqrt(N.sum(ne**2, axis=0))

	def sample(self, hit, normals):
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = N.arccos(cos_i)
		alpha = self.alphas(theta_i)
		nr = hit.n
		w_i = N.array([N.sin(theta_i), N.zeros(nr), cos_i])
		poly = hit.polychromatic and self.spectral
		lambdas = None if not self.spectral else (hit.grid[:,None] if poly else hit.wavelengths())

		# Lobe selection: probability of the Lambertian lobe ~ R_lam/(R_lam + F(theta_i)), F at the middle of
		# the grid for polychromatic rays (any positive probability is unbiased, this one balances the weights).
		if self.R_lam > 0.:
			F_est = self.fresnel(cos_i, hit.grid[len(hit.grid)//2] if poly else lambdas)
			p_d = self.R_lam/(self.R_lam + F_est)
		else:
			p_d = N.zeros(nr)
		u = N.random.uniform(size=(3, nr))
		diffuse = u[0] < p_d
		spec = ~diffuse

		local = N.empty((3, nr))
		weight = N.zeros((len(hit.grid), nr)) if poly else N.zeros(nr)
		# Specular lobe
		if spec.any():
			h = self.sample_visible_normals(w_i[:,spec], alpha[spec], u[1,spec], u[2,spec])
			cos_ih = N.sum(w_i[:,spec]*h, axis=0)
			w_o = 2.*cos_ih*h - w_i[:,spec]
			local[:,spec] = w_o
			cos_o = w_o[2]
			above = cos_o > 0.
			if self.G == 'separable':
				shadow = self.G1(N.where(above, cos_o, 1.), alpha[spec])
			else:
				L_i, L_o = self.Lambda(cos_i[spec], alpha[spec]), self.Lambda(N.where(above, cos_o, 1.), alpha[spec])
				shadow = (1. + L_i)/(1. + L_i + L_o)
			g = N.where(above, shadow, 0.)/(1. - p_d[spec])
			if poly:
				weight[:,spec] = self.fresnel(cos_ih[None,:], lambdas)*g
			else:
				weight[spec] = self.fresnel(cos_ih, None if lambdas is None else lambdas[spec])*g
		# Lambertian lobe
		if diffuse.any():
			r = N.sqrt(u[1,diffuse])
			phi = 2.*N.pi*u[2,diffuse]
			local[:,diffuse] = N.array([r*N.cos(phi), r*N.sin(phi), N.sqrt(N.clip(1. - r**2, 0., None))])
			weight[...,diffuse] = self.R_lam/p_d[diffuse]
		return rf.to_global(t, b, n, local), weight

def _brdf_function(brdf):
	"""
	(function f(theta_i, theta_r, phi[, wavelength]), spectral flag) of a BRDF given as an object with
	an evaluate method or as a function (spectral if it has a parameter named wavelength).
	"""
	if hasattr(brdf, 'evaluate'):
		return brdf.evaluate, bool(getattr(brdf, 'spectral', False))
	if not callable(brdf):
		raise TypeError('A BRDF must be a function f(theta_i, theta_r, phi[, wavelength]) or have an evaluate method')
	try:
		spectral = 'wavelength' in inspect.signature(brdf).parameters
	except (TypeError, ValueError):
		spectral = False
	return brdf, spectral

def _binary_search(cumulative, target, size):
	"""
	Segment index k in [0, size-2] with cumulative(k) <= target < cumulative(k+1), for each ray.
	cumulative(k) - values (n,) of the increasing cumulative at node k (array k of node indices).
	"""
	lo = N.zeros(len(target), dtype=int)
	hi = N.full(len(target), size - 1, dtype=int)
	for _ in range(int(N.ceil(N.log2(max(size - 1, 1)))) + 1):
		open_ = hi - lo > 1
		if not open_.any():
			break
		mid = (lo + hi)//2
		go = cumulative(mid) <= target
		lo = N.where(open_ & go, mid, lo)
		hi = N.where(open_ & ~go, mid, hi)
	return lo

def _linear_root(r, f0, f1, d):
	"""x in [0, d] with integral_0^x of the linear density (f0 at 0, f1 at d) equal to r."""
	disc = N.clip(f0**2 + 2.*(f1 - f0)/d*r, 0., None)
	den = f0 + N.sqrt(disc)
	x = N.where(den > 0., 2.*r/N.where(den > 0., den, 1.), 0.)
	return N.clip(x, 0., d)

class BRDFTable(object):
	"""
	Isotropic BRDF tabulated on a regular grid (e.g. measurements), interpolated multilinearly, with
	exact sampling of the interpolated table.

	Arguments:
	thetas_i - incidence angles of the table (increasing; constant extrapolation beyond).
	thetas_r - reflection angles, from 0 to pi/2.
	phis - azimuths relative to the direction towards the source (specular at pi): from 0 to 2 pi, or
		from 0 to pi for a BRDF symmetric about the incidence plane.
	brdf - values (1/sr), shape (len(thetas_i), len(thetas_r), len(phis)[, len(wavelengths)]).
	wavelengths - wavelengths of the table (constant extrapolation beyond), None for a grey BRDF.

	Sampling options (all unbiased; they differ in cost and in the spread of the weights):
	interpolation - 'exact': the direction is sampled from the table interpolated at the ray's
		incidence angle (and wavelength for rays with one wavelength each), by blending the
		precomputed cumulative distributions of the neighbouring nodes. 'nodes': one neighbouring node
		is picked at random with the interpolation weight as probability (unbiased on average, but
		each ray follows a node's distribution and weight).
	theta_sampling - 'linear' (default): theta_r sampled from the piecewise linear interpolation of
		its marginal between the nodes (closed-form root), corrected by an importance weight: the
		weights spread slightly (about 0.1% for 2 degree theta_r steps, 1% for 5 degrees), which is
		invisible next to the noise of what a detector records, and it is 20-70% faster.
		'newton': theta_r sampled exactly from its marginal (piecewise linear in theta times cos sin)
		by safeguarded Newton iterations: the weight is exactly the DHR of the (interpolated) table
		for grey rays, useful to check a table or the sampler to rounding (see
		tests/theta_sampling_benchmark.py).
	proxy - polychromatic rays only: the wavelength-independent BRDF directions are sampled from;
		the weight at each wavelength is f(lambda)/f_proxy times the DHR of the proxy.
		'mean': spectral mean of the table (trapezoidal over the table's wavelengths);
		'incident': per ray, the table blended with the share b_l of the ray's energy that each table
			wavelength carries (its spectrum projected on the table's wavelengths as the weights are
			interpolated back onto the ray's grid): each ray's reflected energy, summed over its
			spectrum, is then exactly the DHR of that blended table whatever the direction drawn (never
			above 1 for a table that conserves energy). Rays with identical spectra (e.g. from one source) share one blended table,
			built once and cached (up to incident_cache spectra); when a call has more distinct
			spectra than that (e.g. after coloured bounces), each ray draws one table wavelength l with
			probability b_l DHR_l and samples its table, the weights using the density of the whole
			blend (the same proxy, sampled as a mixture);
		(wavelengths, spectrum): a fixed source spectrum (e.g. that of the only source), blended
			like 'incident' for rays carrying that spectrum, at the cost of 'mean' (rays with other
			spectra, e.g. after coloured reflections, are not bounded);
		{'sources': {id: (wavelengths, spectrum)}, 'eps': 0.1}: source-mean mixture. Each ray (its
			source given by the ray property source_id, see sources.make_polychromatic) is sampled
			from (1 - eps) x the blend with its source's spectrum + eps x the spectral mean, both
			cached, one of the two drawn per ray (weights from the density of the mixture); rays
			without a known source use the mean. eps: a number (0.1 converged best overall in
			tests/proxy_scenarios_benchmark.py, 0.05-0.2 alike), or a function eps(info) per ray of
			info.b (n, L: share of the ray's energy per table wavelength), info.a_s (n, L: its
			source's blend weights), info.a_m (L: the mean's), info.rho (n, L: DHR per table
			wavelength at its incidence), info.bounces and info.energy_ratio (from the ray properties
			bounces and source_energy if a study declares them, else None).
		{'blend': f}: blend weights from a function of the rays (studies): f(info) returns (keys (n,), W
			(m, L)), ray i using the blend of the table's wavelengths with weights W[keys[i]]; info.hit,
			info.table, info.a_m (the spectral mean's weights), info.rho_bar (L: DHR per table
			wavelength averaged over the incidence angles), info.theta_i (n), info.rho_nodes (DHR at
			the theta_i nodes, (Ni, L)). Each distinct row is blended once and kept
			(up to incident_cache rows; beyond, one table wavelength is sampled per ray). One of the two
			blends is drawn per ray and the weights use the density of the mixture;
		array (len(wavelengths),): weights of the table's wavelengths, e.g. one-hot for a single
			wavelength (biased where the proxy is 0 and the BRDF is not).
	exact_brdf - None (the table is the BRDF), or the exact BRDF to trace, the table then serving only
		as the sampling density: each ray's weight is w = f_exact cos sin / p_table. Either an object
		with evaluate(theta_i, theta_r, phi[, wavelength]) (e.g. CookTorranceBRDF, another BRDFTable)
		or a vectorised function f(theta_i, theta_r, phi[, wavelength]) returning the BRDF in 1/sr
		(arguments as for this class: radians, phi from the direction towards the source, wavelength
		in m). It gets wavelengths if it is spectral: an object whose attribute spectral is true, or a
		function with a parameter named wavelength (grid wavelengths for polychromatic rays, the ray's
		own otherwise). Unbiased wherever the table is positive where f_exact is; the table's
		resolution then sets only the spread of the weights ('newton' brings nothing here).
	"""
	def __init__(self, thetas_i, thetas_r, phis, brdf, wavelengths=None, interpolation='exact',
		theta_sampling='linear', proxy='mean', exact_brdf=None, incident_cache=16):
		ti, tr, ph = [N.asarray(a, dtype=float) for a in (thetas_i, thetas_r, phis)]
		f = N.asarray(brdf, dtype=float)
		if f.ndim == 3:
			f = f[..., None]
			wavelengths = None
		if f.shape[:3] != (len(ti), len(tr), len(ph)):
			raise ValueError('brdf shape %s does not match the angles (%i, %i, %i)' % (f.shape, len(ti), len(tr), len(ph)))
		if wavelengths is not None and f.shape[3] != len(wavelengths):
			raise ValueError('brdf has %i wavelengths, %i given' % (f.shape[3], len(wavelengths)))
		if not (N.isclose(tr[0], 0.) and N.isclose(tr[-1], N.pi/2.)):
			raise ValueError('thetas_r must go from 0 to pi/2')
		if not N.isclose(ph[0], 0.):
			raise ValueError('phis must start at 0')
		if N.isclose(ph[-1], N.pi):
			self.mirror = 2.
		elif N.isclose(ph[-1], 2.*N.pi):
			self.mirror = 1.
		else:
			raise ValueError('phis must end at pi (symmetric BRDF) or 2 pi')
		if (f < 0.).any():
			raise ValueError('The BRDF must be positive')
		if interpolation not in ('exact', 'nodes'):
			raise ValueError("interpolation must be 'exact' or 'nodes'")
		if theta_sampling not in ('newton', 'linear'):
			raise ValueError("theta_sampling must be 'newton' or 'linear'")
		if f.shape[3] == 1:
			wavelengths = None
		self.thetas_i, self.thetas_r, self.phis = ti, tr, ph
		self.wavelengths = None if wavelengths is None else N.asarray(wavelengths, dtype=float)
		self.interpolation = interpolation
		self.theta_sampling = theta_sampling
		self.f = N.moveaxis(f, 3, 1) # (Ni, L, Nt, Np)
		self.tables = self._tables(self.f)
		self.exact_brdf = exact_brdf
		self._exact, self._exact_spectral = (None, False) if exact_brdf is None else _brdf_function(exact_brdf)
		self.proxy = proxy
		self.incident_cache = incident_cache
		self._cache = {}
		if self.wavelengths is not None and isinstance(proxy, dict):
			self._init_source_mixture(proxy)
		elif self.wavelengths is not None and not (isinstance(proxy, str) and proxy == 'incident'):
			if isinstance(proxy, str):
				if proxy != 'mean':
					raise ValueError("proxy must be 'mean', 'incident', (wavelengths, spectrum) or weights of the table's wavelengths")
				w = self._trapz_weights(self.wavelengths)
			elif isinstance(proxy, tuple) and len(proxy) == 2:
				sw, ss = [N.asarray(a, dtype=float) for a in proxy]
				w = self._energy_projection(sw).T.dot(ss)
				if not w.max() > 0.:
					raise ValueError('The proxy spectrum is 0 over the wavelengths of the table')
				w = w + 1e-3*w.max() # positive where the BRDF is
			else:
				w = N.asarray(proxy, dtype=float)
				if w.shape != self.wavelengths.shape or (w < 0.).any() or not w.sum() > 0.:
					raise ValueError('proxy weights must be positive, one per wavelength of the table')
			w = w/w.sum()
			self.proxy_tables = self._tables(N.einsum('l,iltp->itp', w, self.f)[:,None])

	@classmethod
	def from_model(cls, model, thetas_i, thetas_r, phis, wavelengths=None, exact_weights=False, **kwargs):
		"""
		Tabulate a BRDF on the grid given: model - an object with evaluate(theta_i, theta_r, phi[,
		wavelength]) (e.g. CookTorranceBRDF) or a vectorised function f(theta_i, theta_r, phi[,
		wavelength]) (see exact_brdf). exact_weights - if True, the table is used only to sample
		directions and the weights are computed from the model itself (exact_brdf=model): the result is
		that of the model, the grid setting only the noise.
		"""
		if exact_weights:
			kwargs['exact_brdf'] = model
		func = _brdf_function(model)[0]
		TI, TR, PH = N.meshgrid(thetas_i, thetas_r, phis, indexing='ij')
		if wavelengths is None:
			f = func(TI, TR, PH)
		else:
			wl = N.asarray(wavelengths, dtype=float)
			f = func(TI[...,None], TR[...,None], PH[...,None], wl[None,None,None,:])
		return cls(thetas_i, thetas_r, phis, f, wavelengths, **kwargs)

	@classmethod
	def from_columns(cls, theta_i, theta_r, phi, brdf, wavelength=None, degrees=False, **kwargs):
		"""
		Table from columns of a full regular grid of measurements (any order): one row per
		(theta_i, theta_r, phi[, wavelength]) point. degrees - angles in degrees.
		"""
		cols = [N.asarray(c, dtype=float) for c in (theta_i, theta_r, phi)]
		if degrees:
			cols = [N.radians(c) for c in cols]
		if wavelength is not None:
			cols.append(N.asarray(wavelength, dtype=float))
		axes, inverse = zip(*[N.unique(c, return_inverse=True) for c in cols])
		f = N.full([len(a) for a in axes], N.nan)
		f[tuple(inverse)] = brdf
		if N.isnan(f).any():
			raise ValueError('The measurements do not cover a full regular grid')
		return cls(axes[0], axes[1], axes[2], f, None if wavelength is None else axes[3], **kwargs)

	@classmethod
	def from_file(cls, filename, degrees=False, delimiter=',', skiprows=0, **kwargs):
		"""Table from a text file with columns theta_i, theta_r, phi, [wavelength,] brdf (see from_columns)."""
		data = N.loadtxt(filename, delimiter=delimiter, skiprows=skiprows, ndmin=2)
		if data.shape[1] == 4:
			return cls.from_columns(*data.T, degrees=degrees, **kwargs)
		return cls.from_columns(data[:,0], data[:,1], data[:,2], data[:,4], wavelength=data[:,3], degrees=degrees, **kwargs)

	@staticmethod
	def _trapz_weights(x):
		if len(x) == 1:
			return N.ones(1)
		d = N.diff(x)
		return N.r_[d[0], d[:-1] + d[1:], d[-1]]/2.

	def _init_source_mixture(self, proxy):
		"""Cached blends of the table with each source spectrum and with the spectral mean (last)."""
		self.mix_eps = proxy.get('eps', .1)
		self._blend_fn = proxy.get('blend')
		self._blend_keys, self._blend_tab = {}, None
		Ni, L, Nt = len(self.thetas_i), len(self.wavelengths), len(self.thetas_r)
		C = self.tables['C'][:, Nt - 1].reshape(Ni, L)
		wt = 2.*N.cos(self.thetas_i)*N.sin(self.thetas_i)
		# DHR per table wavelength averaged over the incidence angles (cosine weighted)
		self.rho_nodes = C # DHR (theta_i nodes, table wavelengths)
		self.rho_bar = N.trapz(C*wt[:,None], self.thetas_i, axis=0)/N.trapz(wt, self.thetas_i) if Ni > 1 else C[0]
		rows, self._source_index = [], {}
		for sid, (sw, ss) in proxy.get('sources', {}).items():
			w = self._energy_projection(N.asarray(sw, dtype=float)).T.dot(N.asarray(ss, dtype=float))
			if not w.max() > 0.:
				raise ValueError('The spectrum of source %s is 0 over the wavelengths of the table' % (sid,))
			w = w + 1e-3*w.max()
			self._source_index[sid] = len(rows)
			rows.append(w/w.sum())
		m = self._trapz_weights(self.wavelengths)
		rows.append(m/m.sum())
		self._mix_weights = N.array(rows) # (sources + 1, L)
		self.mix_tables = self._tables(N.einsum('jl,iltp->ijtp', self._mix_weights, self.f))

	def _blend_tables(self, W):
		"""Positions of the rows of W (blend weights) in a growing stack of blended tables, each built once."""
		pos, new = N.empty(len(W), dtype=int), []
		for r, w in enumerate(W):
			key = w.tobytes()
			if key not in self._blend_keys:
				self._blend_keys[key] = len(self._blend_keys)
				new.append(w)
			pos[r] = self._blend_keys[key]
		if new:
			add = self._tables(N.einsum('jl,iltp->ijtp', N.array(new), self.f))
			if self._blend_tab is None:
				self._blend_tab = add
			else:
				Ni, old = len(self.thetas_i), self._blend_tab
				merged = {'L': old['L'] + add['L']}
				for name in ('f', 'F', 'A', 'C', 'm', 'Q'):
					a, b = old[name], add[name]
					merged[name] = N.concatenate((a.reshape((Ni, old['L']) + a.shape[1:]), b.reshape((Ni, add['L']) + b.shape[1:])),
						axis=1).reshape((-1,) + a.shape[1:])
				self._blend_tab = merged
		return pos

	def _energy_projection(self, grid):
		"""
		P (len(grid), L): the energy a polychromatic ray reflects is sum_l b_l w_l, with b = P^T S for its
		spectrum S on grid and w_l the weights of the table's wavelengths (interpolated linearly onto
		grid, energy by the trapezoidal rule, as in sample()). Blending the table with b makes the
		reflected energy rho_b, whatever the direction drawn.
		"""
		wl = self.wavelengths
		q = self._trapz_weights(grid)
		g = N.clip(N.searchsorted(wl, grid, side='right') - 1, 0, len(wl) - 2)
		s = N.clip((grid - wl[g])/(wl[g+1] - wl[g]), 0., 1.)
		P = N.zeros((len(grid), len(wl)))
		P[N.arange(len(grid)), g] = q*(1. - s)
		P[N.arange(len(grid)), g + 1] += q*s
		return P

	def _tables(self, f):
		"""Cumulative tables of f (Ni, L, Nt, Np), flattened over the (theta_i, wavelength) nodes."""
		Ni, L, Nt, Np = f.shape
		tr, ph = self.thetas_r, self.phis
		F = N.zeros(f.shape)
		F[...,1:] = N.cumsum((f[...,1:] + f[...,:-1])/2.*N.diff(ph), axis=-1)
		A = self.mirror*F[...,-1] # integral over the azimuths (Ni, L, Nt), linear in theta_r between nodes
		# Exact integral of A(theta) cos sin over the theta_r segments (A linear on each).
		a = N.diff(A, axis=-1)/N.diff(tr)
		b = A[...,:-1] - a*tr[:-1]
		P = lambda th: -(a*th + b)*N.cos(2.*th)/4. + a*N.sin(2.*th)/8.
		C = N.zeros(A.shape)
		C[...,1:] = N.cumsum(P(tr[1:]) - P(tr[:-1]), axis=-1)
		m = A*N.cos(tr)*N.sin(tr) # marginal density at the nodes
		Q = N.zeros(A.shape)
		Q[...,1:] = N.cumsum((m[...,1:] + m[...,:-1])/2.*N.diff(tr), axis=-1)
		flat = lambda x: x.reshape((Ni*L,) + x.shape[2:])
		return {'L': L, 'f': flat(f), 'F': flat(F), 'A': flat(A), 'C': flat(C), 'm': flat(m), 'Q': flat(Q)}

	@property
	def spectral(self):
		return self.wavelengths is not None

	def DHR(self, theta_i, wavelength=None):
		"""Directional-hemispherical reflectance of the interpolated table (exact)."""
		C = self.tables['C'].reshape(len(self.thetas_i), self.tables['L'], -1)[...,-1]
		theta_i = N.clip(theta_i, self.thetas_i[0], self.thetas_i[-1])
		if self.wavelengths is None:
			return N.interp(theta_i, self.thetas_i, C[:,0])
		from scipy.interpolate import RegularGridInterpolator
		wavelength = N.clip(wavelength, self.wavelengths[0], self.wavelengths[-1])
		theta_i, wavelength = N.broadcast_arrays(theta_i, wavelength)
		return RegularGridInterpolator((self.thetas_i, self.wavelengths), C)(N.array([theta_i.ravel(), wavelength.ravel()]).T).reshape(theta_i.shape)

	def evaluate(self, theta_i, theta_r, phi, wavelength=None):
		"""Interpolated BRDF value (arguments broadcast together)."""
		from scipy.interpolate import RegularGridInterpolator
		phi = N.mod(phi, 2.*N.pi)
		if self.mirror == 2.:
			phi = N.where(phi > N.pi, 2.*N.pi - phi, phi)
		theta_i = N.clip(theta_i, self.thetas_i[0], self.thetas_i[-1])
		f = N.moveaxis(self.f, 1, 3)
		if self.wavelengths is None:
			args = N.broadcast_arrays(theta_i, theta_r, phi)
			grid = (self.thetas_i, self.thetas_r, self.phis)
			f = f[...,0]
		else:
			args = N.broadcast_arrays(theta_i, theta_r, phi, N.clip(wavelength, self.wavelengths[0], self.wavelengths[-1]))
			grid = (self.thetas_i, self.thetas_r, self.phis, self.wavelengths)
		return RegularGridInterpolator(grid, f)(N.array([a.ravel() for a in args]).T).reshape(args[0].shape)

	# Sampling ----------------------------------------------------------------------------------

	def _axis_mixture(self, x, nodes, exact):
		"""Interpolation (node indices, weights), each (n, 1 or 2), of x on nodes."""
		if len(nodes) == 1:
			return N.zeros((len(x), 1), dtype=int), N.ones((len(x), 1))
		x = N.clip(x, nodes[0], nodes[-1])
		k = N.clip(N.searchsorted(nodes, x, side='right') - 1, 0, len(nodes) - 2)
		s = (x - nodes[k])/(nodes[k+1] - nodes[k])
		if not exact:
			return (k + (N.random.uniform(size=len(x)) < s))[:,None], N.ones((len(x), 1))
		return N.array([k, k+1]).T, N.array([1. - s, s]).T

	def _spectrum_weights(self, hit):
		"""Share b (n, L) of each ray's energy carried by each table wavelength (rows sum to 1)."""
		w = hit.spectra.T.dot(self._energy_projection(hit.grid))
		w = w + 1e-9*N.max(w, axis=1, keepdims=True) + 1e-300
		return w/N.sum(w, axis=1, keepdims=True)

	def _incident_weights(self, hit):
		"""Weights (n, L) of the table's wavelengths from the incident spectra (polychromatic rays)."""
		w = hit.spectra.T.dot(self._energy_projection(hit.grid)) # (n, L): b of each ray
		w = w + 1e-9*N.max(w, axis=1, keepdims=True) + 1e-300 # keep the proxy positive where the BRDF is
		return w/N.sum(w, axis=1, keepdims=True)

	def _incident_tables(self, weights):
		"""Tables of the blends of the table's wavelengths with each row of weights (cached), stacked."""
		parts = []
		for w in weights:
			key = w.tobytes()
			if key not in self._cache:
				if len(self._cache) >= self.incident_cache:
					self._cache.pop(next(iter(self._cache))) # oldest first
				self._cache[key] = self._tables(N.einsum('l,iltp->itp', w, self.f)[:,None])
			else:
				self._cache[key] = self._cache.pop(key) # most recent last
			parts.append(self._cache[key])
		if len(parts) == 1:
			return parts[0]
		Ni, u = len(self.thetas_i), len(parts)
		out = {'L': u}
		for name in ('f', 'F', 'A', 'C', 'm', 'Q'):
			out[name] = N.stack([q[name] for q in parts], axis=1).reshape((Ni*u,) + parts[0][name].shape[1:])
		return out

	def _mixture(self, hit, theta_i):
		"""
		Tables sampled for these rays and their node mixture: (tab, idx, coef, ki, ci, poly, select), idx
		and coef (n, number of blended (theta_i, wavelength) nodes); select: sample one node per ray
		(probability coef x its normalisation) instead of blending the nodes in the search (per-ray
		mixtures of many nodes).
		"""
		nr = hit.n
		exact = self.interpolation == 'exact'
		spectral_table = self.wavelengths is not None
		poly = hit.polychromatic and spectral_table
		ki, ci = self._axis_mixture(theta_i, self.thetas_i, exact)
		select = False
		if poly and isinstance(self.proxy, dict) and self._blend_fn is not None:
			# blend weights from a function of the rays: one row per key, rays index the rows
			info = SimpleNamespace(hit=hit, table=self, a_m=self._mix_weights[-1], rho_bar=self.rho_bar,
				theta_i=theta_i, rho_nodes=self.rho_nodes)
			keys, W = self._blend_fn(info)
			keys = N.asarray(keys, dtype=int)
			W = N.atleast_2d(N.asarray(W, dtype=float))
			W = W + 1e-9*N.max(W, axis=1, keepdims=True) + 1e-300
			W = W/N.sum(W, axis=1, keepdims=True)
			n_new = sum(w.tobytes() not in self._blend_keys for w in W)
			if len(self._blend_keys) + n_new <= self.incident_cache:
				pos = self._blend_tables(W)
				tab = self._blend_tab
				kl, cl = pos[keys][:,None], N.ones((nr, 1))
			else: # too many distinct blends: one table wavelength sampled per ray
				tab = self.tables
				kl, cl = N.tile(N.arange(tab['L']), (nr, 1)), W[keys]
				select = True
		elif poly and isinstance(self.proxy, dict):
			# each ray: (1 - eps) x the blend of its own source + eps x the spectral mean
			tab = self.mix_tables
			J = tab['L']
			si = N.full(nr, J - 1)
			if hit.rays.has_property('source_id'):
				sid = hit.rays.get_source_id(hit.selector)
				for key, j in self._source_index.items():
					si[sid == key] = j
			a_s, a_m = self._mix_weights[si], self._mix_weights[-1]
			if callable(self.mix_eps):
				Ni, L = len(self.thetas_i), len(self.wavelengths)
				C = self.tables['C'][:, len(self.thetas_r) - 1].reshape(Ni, L)
				get = lambda name: hit.rays.__dict__['get_' + name](hit.selector) if hit.rays.has_property(name) else None
				e0 = get('source_energy')
				info = SimpleNamespace(b=self._spectrum_weights(hit), a_s=a_s, a_m=a_m,
					rho=N.einsum('nk,nkl->nl', ci, C[ki]), bounces=get('bounces'),
					energy_ratio=None if e0 is None else hit.energy/N.where(e0 > 0., e0, 1.))
				eps = N.broadcast_to(N.asarray(self.mix_eps(info), dtype=float), (nr,))
			else:
				eps = N.full(nr, float(self.mix_eps))
			eps = N.where(si == J - 1, 1., N.clip(eps, 0., 1.))
			kl, cl = N.c_[si, N.full(nr, J - 1)], N.c_[1. - eps, eps]
			select = True
		elif poly and isinstance(self.proxy, str) and self.proxy == 'incident':
			sp = hit.spectra
			if self.incident_cache and nr and (sp == sp[:,:1]).all():
				# one spectrum for all the rays (e.g. straight from a source): one cached table
				tab = self._incident_tables(self._incident_weights(hit.subset(N.arange(nr) == 0)))
				kl, cl = N.zeros((nr, 1), dtype=int), N.ones((nr, 1))
				uniq = None
			else:
				cl = self._incident_weights(hit)
				uniq, inv = N.unique(cl, axis=0, return_inverse=True)
			if uniq is None:
				pass
			elif len(uniq) <= self.incident_cache:
				# one blended table per distinct incident spectrum, stacked as the 'wavelengths' of tab
				tab = self._incident_tables(uniq)
				kl, cl = N.ravel(inv)[:,None], N.ones((nr, 1))
			else:
				# every wavelength of the table, weighted by each ray's spectrum: one sampled per ray
				tab = self.tables
				kl = N.tile(N.arange(tab['L']), (nr, 1))
				select = True
		elif poly:
			tab = self.proxy_tables
			kl, cl = N.zeros((nr, 1), dtype=int), N.ones((nr, 1))
		elif spectral_table:
			tab = self.tables
			kl, cl = self._axis_mixture(hit.wavelengths(), self.wavelengths, exact)
		else:
			tab = self.tables
			kl, cl = N.zeros((nr, 1), dtype=int), N.ones((nr, 1))
		L = tab['L']
		idx = (ki[:,:,None]*L + kl[:,None,:]).reshape(nr, -1)
		coef = (ci[:,:,None]*cl[:,None,:]).reshape(nr, -1)
		return tab, idx, coef, ki, ci, poly, select

	def sampled_DHR(self, hit, theta_i):
		"""
		DHR of the table the rays are sampled from (the interpolated table for grey rays and rays with
		one wavelength each, the proxy for polychromatic rays), (n,).
		"""
		tab, idx, coef = self._mixture(hit, theta_i)[:3]
		return N.sum(coef*tab['C'][idx, len(self.thetas_r) - 1], axis=1)

	def sample(self, hit, normals):
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = N.arccos(cos_i)
		nr = hit.n
		tab, idx, coef, ki, ci, poly, select = self._mixture(hit, theta_i)

		def blend(table, *ind):
			return N.sum(coef*table[(idx,) + tuple(i[:,None] for i in ind)], axis=1)

		# theta_r
		tr = self.thetas_r
		Nt = len(tr)
		newton = self.theta_sampling == 'newton'
		cum = tab['C'] if newton else tab['Q']
		mixed = select and idx.shape[1] > 1
		if mixed:
			# one node per ray, with probability coef x its normalisation; the weights then use the
			# density of the whole mixture, sum_m coef_m f_m g_m / T (exact, see below)
			idx_all, coef_all = idx, coef
			pm = coef*cum[idx, Nt - 1]
			T = N.sum(pm, axis=1)
			u = N.random.uniform(size=nr)*T
			pick = N.minimum(N.sum(N.cumsum(pm, axis=1) < u[:,None], axis=1), idx.shape[1] - 1)
			idx, coef = idx[N.arange(nr), pick][:,None], N.ones((nr, 1))
		total = blend(cum, N.full(nr, Nt - 1))
		target = N.random.uniform(size=nr)*total
		j = _binary_search(lambda k: blend(cum, k), target, Nt)
		th0, d = tr[j], tr[j+1] - tr[j]
		r = target - blend(cum, j)
		m0, m1 = blend(tab['m'], j), blend(tab['m'], j+1)
		theta = th0 + _linear_root(r, m0, m1, d)
		A0, A1 = blend(tab['A'], j), blend(tab['A'], j+1)
		a = (A1 - A0)/d
		if newton:
			bb = A0 - a*th0
			P = lambda th: -(a*th + bb)*N.cos(2.*th)/4. + a*N.sin(2.*th)/8.
			P0, lo, hi = P(th0), th0.copy(), th0 + d
			tol = 1e-12*N.max(total) if nr else 0.
			for _ in range(60):
				res = P(theta) - P0 - r
				active = N.abs(res) > tol # converged rays are left as they are
				if not active.any():
					break
				lo = N.where(active & (res < 0.), theta, lo)
				hi = N.where(active & (res > 0.), theta, hi)
				g = (a*theta + bb)*N.sin(2.*theta)/2.
				step = theta - res/N.where(g > 0., g, 1.)
				newton_ok = (g > 0.) & (step > lo) & (step < hi)
				theta = N.where(active, N.where(newton_ok, step, (lo + hi)/2.), theta)
			bracket = total # = A cos sin/pdf_theta
		else:
			x = theta - th0
			m_lin = m0 + (m1 - m0)*x/d
			A = A0 + a*x
			bracket = N.where(m_lin > 0., A*N.cos(theta)*N.sin(theta)*total/N.where(m_lin > 0., m_lin, 1.), 0.)
		tt = N.clip((theta - th0)/d, 0., 1.)

		# phi, conditional on theta_r (bilinear in theta_r and phi)
		ph = self.phis
		Np = len(ph)
		def row(table, k):
			return (1. - tt)*blend(table, j, k) + tt*blend(table, j+1, k)
		ftot = row(tab['F'], N.full(nr, Np - 1))
		target = N.random.uniform(size=nr)*ftot
		k = _binary_search(lambda q: row(tab['F'], q), target, Np)
		f0, f1 = row(tab['f'], k), row(tab['f'], k+1)
		dp = ph[k+1] - ph[k]
		x = _linear_root(target - row(tab['F'], k), f0, f1, dp)
		phi = ph[k] + x
		tp = N.clip(x/dp, 0., 1.)
		f_proxy = f0 + (f1 - f0)*tp
		if self.mirror == 2.:
			phi = N.where(N.random.uniform(size=nr) < 0.5, phi, -phi)

		factor = None # cos sin / density at the sampled point, if not bracket/f_proxy
		if mixed:
			# density of node m at the sampled point: f_m g_m / R_m, g_m = cos sin ('newton') or the
			# ratio of its linear theta_r marginal to its azimuthal integral ('linear')
			cs = N.cos(theta)*N.sin(theta)
			f_all = 0.
			for wj, jj in ((1. - tt, j), (tt, j+1)):
				for wk, kk in ((1. - tp, k), (tp, k+1)):
					f_all = f_all + (wj*wk)[:,None]*tab['f'][idx_all, jj[:,None], kk[:,None]]
			if newton:
				g = cs[:,None]
			else:
				lin = lambda q: (1. - tt)[:,None]*tab[q][idx_all, j[:,None]] + tt[:,None]*tab[q][idx_all, (j+1)[:,None]]
				A_all = lin('A')
				g = N.where(A_all > 0., lin('m')/N.where(A_all > 0., A_all, 1.), 0.)
			den = N.sum(coef_all*f_all*g, axis=1)
			total = T
			factor = N.where(den > 0., cs*T/N.where(den > 0., den, 1.), 0.)

		valid = total > 0.
		if self._exact is not None:
			# exact weights: f_exact cos sin / p, with p = f_table cos sin / bracket at the sampled point
			phi_e = N.mod(phi, 2.*N.pi) # the function's convention: phi in [0, 2 pi)
			if self._exact_spectral:
				f_t = hit.evaluate(lambda wl, ti, th, ph: self._exact(ti, th, ph, wl), theta_i, theta, phi_e)
			else:
				f_t = self._exact(theta_i, theta, phi_e)
			if factor is None:
				ok = valid & (f_proxy > 0.)
				factor = N.where(ok, N.where(valid, bracket, 0.)/N.where(ok, f_proxy, 1.), 0.)
			weight = f_t*factor
		elif poly:
			# BRDF at every wavelength of the table at the sampled point (theta_i interpolation as sampled).
			fl = N.zeros((nr, len(self.wavelengths)))
			f4 = self.f
			for wj, jj in ((1. - tt, j), (tt, j+1)):
				for wk, kk in ((1. - tp, k), (tp, k+1)):
					fl += (wj*wk)[:,None]*N.sum(ci[:,:,None]*f4[ki, :, jj[:,None], kk[:,None]], axis=1)
			if factor is None:
				factor = N.where(f_proxy > 0., N.where(valid, bracket, 0.)/N.where(f_proxy > 0., f_proxy, 1.), 0.)
			w_table = fl*factor[:,None] # (n, L)
			grid, wl = hit.grid, self.wavelengths
			g = N.clip(N.searchsorted(wl, grid, side='right') - 1, 0, len(wl) - 2)
			s = N.clip((grid - wl[g])/(wl[g+1] - wl[g]), 0., 1.)
			weight = (1. - s)[:,None]*w_table[:,g].T + s[:,None]*w_table[:,g+1].T
		else:
			weight = N.where(valid, bracket, 0.)

		local = N.array([N.sin(theta)*N.cos(phi), N.sin(theta)*N.sin(phi), N.cos(theta)])
		return rf.to_global(t, b, n, local), weight

# BSDFs: reflection and transmission ----------------------------------------------------------------

def fresnel_dielectric(cos_i, eta_i, eta_o):
	"""
	Unpolarised Fresnel reflectance of a dielectric interface (real indices eta_i on the incident side,
	eta_o on the other), for the cosine cos_i >= 0 of the angle of incidence. 1 under total reflection.
	"""
	cos_i = N.clip(cos_i, 0., 1.)
	eta = eta_i/eta_o
	sin2_t = eta**2*(1. - cos_i**2)
	tir = sin2_t >= 1.
	cos_t = N.sqrt(N.clip(1. - sin2_t, 0., 1.))
	rs = (eta_i*cos_i - eta_o*cos_t)/(eta_i*cos_i + eta_o*cos_t)
	rp = (eta_o*cos_i - eta_i*cos_t)/(eta_o*cos_i + eta_i*cos_t)
	return N.where(tir, 1., (rs**2 + rp**2)/2.)

class RoughDielectricBSDF(object):
	"""
	Rough interface between two transparent media (Walter et al. 2007): GGX microfacets, Smith
	masking-shadowing, Fresnel reflection and refraction at each microfacet. Single scattering on the
	microsurface: energy lost to inter-reflections between microfacets is absorbed.

	Arguments:
	n1, n2 - real refractive indices of the two media (constant: no dispersion).
	alpha - GGX roughness, a number or a function of the incidence angle.
	G - 'separable' (G1(i) G1(o)) or 'height-correlated' Smith masking-shadowing.

	Angular convention as the BRDFs: theta_o in [0, pi/2] for reflection and in (pi/2, pi] for
	transmission (measured from the normal on the incident side), phi from the direction towards the
	source (specular at pi; the unrefracted direction is also at phi = pi).

	The BSDF given by evaluate is the one for ray power (flux): its integral against |cos theta_o|
	is the fraction of the incident power reflected or transmitted. The radiance BSDF of transmission
	differs by the factor (eta_o/eta_i)**2 (Veach 1997), which does not apply to ray power.
	"""
	def __init__(self, n1=1., n2=1.5, alpha=0.1, G='separable'):
		self.n1, self.n2 = float(n1), float(n2)
		self.alpha = alpha
		if G not in ('separable', 'height-correlated'):
			raise ValueError("G must be 'separable' or 'height-correlated'")
		self.G = G
		self._ct = CookTorranceBRDF(m=1., alpha=alpha, G=G)

	alphas = CookTorranceBRDF.alphas
	D = staticmethod(CookTorranceBRDF.D)
	Lambda = staticmethod(CookTorranceBRDF.Lambda)

	def G1(self, cos_v, alpha):
		return 1./(1. + self.Lambda(cos_v, alpha))

	def G2(self, cos_i, cos_o, alpha):
		if self.G == 'separable':
			return self.G1(cos_i, alpha)*self.G1(cos_o, alpha)
		return 1./(1. + self.Lambda(cos_i, alpha) + self.Lambda(cos_o, alpha))

	def other_index(self, eta_i):
		return N.where(N.asarray(eta_i) == self.n1, self.n2, self.n1)

	def evaluate(self, theta_i, theta_o, phi, eta_i=None):
		"""
		BSDF value (1/sr) for rays coming from the medium of index eta_i (default n1); arguments
		broadcast together.
		"""
		eta_i = self.n1 if eta_i is None else eta_i
		theta_i, theta_o, phi, eta_i = N.broadcast_arrays(*[N.asarray(a, dtype=float) for a in (theta_i, theta_o, phi, eta_i)])
		eta_o = self.other_index(eta_i)
		alpha = self.alphas(theta_i)
		w_i = N.array([N.sin(theta_i), N.zeros(theta_i.shape), N.cos(theta_i)])
		w_o = N.array([N.sin(theta_o)*N.cos(phi), N.sin(theta_o)*N.sin(phi), N.cos(theta_o)])
		cos_i, cos_o = w_i[2], w_o[2]
		refl = cos_o > 0.
		# half vectors: reflection (i + o), transmission -(eta_i i + eta_o o), both turned to +z
		h = N.where(refl, w_i + w_o, -(eta_i*w_i + eta_o*w_o))
		h = h/N.sqrt(N.clip(N.sum(h**2, axis=0), 1e-300, None))
		h = h*N.where(h[2] < 0., -1., 1.)
		i_h, o_h = N.sum(w_i*h, axis=0), N.sum(w_o*h, axis=0)
		F = fresnel_dielectric(N.abs(i_h), eta_i, eta_o)
		ac_i, ac_o = N.clip(N.abs(cos_i), 1e-300, None), N.clip(N.abs(cos_o), 1e-300, None)
		DG = self.D(h[2], alpha)*self.G2(ac_i, ac_o, alpha)
		f_r = DG*F/(4.*ac_i*ac_o)
		den = (eta_i*i_h + eta_o*o_h)**2
		f_t = N.abs(i_h*o_h)*eta_o**2*(1. - F)*DG/(ac_i*ac_o*N.clip(den, 1e-300, None))
		valid_t = (i_h > 0.) & (o_h < 0.)
		f = N.where(refl, N.where(i_h > 0., f_r, 0.), N.where(valid_t, f_t, 0.))
		return N.where((cos_i > 0.) & (cos_o != 0.), f, 0.)

	def DHR_DHT(self, theta_i, eta_i=None, n_theta=400, n_phi=400):
		"""Directional-hemispherical reflectance and transmittance by Gauss-Legendre quadrature."""
		out = []
		for a, b in ((0., N.pi/2.), (N.pi/2., N.pi)):
			th, wth = _gauss_legendre(a, b, n_theta)
			ph, wph = _gauss_legendre(0., N.pi, n_phi)
			f = self.evaluate(theta_i, th[:,None], ph[None,:], eta_i)
			out.append(2.*N.sum(f*(N.abs(N.cos(th))*N.sin(th)*wth)[:,None]*wph[None,:]))
		return tuple(out)

	def sample_local(self, w_i, eta_i, eta_o):
		"""
		Sampled outgoing directions (local frame, z towards the incident side), weights (power) and
		transmission flags for local incoming directions w_i (3 by n, towards the source).
		"""
		nr = w_i.shape[1]
		cos_i = w_i[2]
		alpha = self.alphas(N.arccos(N.clip(cos_i, 0., 1.)))
		u = N.random.uniform(size=(3, nr))
		h = self._ct.sample_visible_normals(w_i, alpha, u[0], u[1])
		c = N.clip(N.sum(w_i*h, axis=0), 0., 1.)
		F = fresnel_dielectric(c, eta_i, eta_o)
		refl = u[2] < F
		eta = eta_i/eta_o
		cos_t = N.sqrt(N.clip(1. - eta**2*(1. - c**2), 0., 1.))
		w_r = 2.*c*h - w_i
		w_t = -eta*w_i + (eta*c - cos_t)*h
		w_o = N.where(refl, w_r, w_t)
		cos_o = w_o[2]
		ok = N.where(refl, cos_o > 0., cos_o < 0.)
		ac_o = N.where(ok, N.abs(cos_o), 1.)
		if self.G == 'separable':
			g = self.G1(ac_o, alpha)
		else:
			L_i, L_o = self.Lambda(cos_i, alpha), self.Lambda(ac_o, alpha)
			g = (1. + L_i)/(1. + L_i + L_o)
		return w_o, N.where(ok, g, 0.), ~refl

class BSDFTable(object):
	"""
	Tabulated BSDF of a thin scattering sheet (diffuser, fabric, film, measured sample): a reflection
	table and a transmission table, each a BRDFTable over its own hemisphere. In the transmission
	table theta_r is measured from the normal on the far side, and phi as for reflection (phi = pi
	is the straight-through direction). The rays keep their refractive index.

	Each ray first picks reflection or transmission with probability proportional to the DHR and the
	DHT of the (interpolated or proxy) tables at its incidence angle, then samples that table: grey
	rays get the weight DHR + DHT exactly (with the default sampling options).
	"""
	def __init__(self, reflection, transmission):
		if (reflection.wavelengths is None) != (transmission.wavelengths is None) or (reflection.wavelengths is not None
				and not N.array_equal(reflection.wavelengths, transmission.wavelengths)):
			raise ValueError('The reflection and transmission tables must have the same wavelengths')
		self.reflection, self.transmission = reflection, transmission
		self.wavelengths = reflection.wavelengths

	@classmethod
	def from_model(cls, model, thetas_i, thetas_r, phis, exact_weights=False, **kwargs):
		"""
		Tables of a BSDF on the grid given: model - an object with evaluate(theta_i, theta_o, phi) or a
		vectorised function f(theta_i, theta_o, phi), theta_o up to pi. exact_weights - if True, the
		tables only sample directions and the weights are the model's (exact_brdf of each table).
		"""
		func = model.evaluate if hasattr(model, 'evaluate') else model
		refl = lambda t_i, t_r, p: func(t_i, t_r, p)
		trans = lambda t_i, t_r, p: func(t_i, N.pi - t_r, p)
		ti, tr, ph = N.meshgrid(thetas_i, thetas_r, phis, indexing='ij')
		R = BRDFTable(thetas_i, thetas_r, phis, refl(ti, tr, ph), exact_brdf=refl if exact_weights else None, **kwargs)
		T = BRDFTable(thetas_i, thetas_r, phis, trans(ti, tr, ph), exact_brdf=trans if exact_weights else None, **kwargs)
		return cls(R, T)

	def DHR(self, theta_i, wavelength=None):
		return self.reflection.DHR(theta_i, wavelength)

	def DHT(self, theta_i, wavelength=None):
		return self.transmission.DHR(theta_i, wavelength)

	def sample(self, hit, normals):
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = N.arccos(cos_i)
		R = self.reflection.sampled_DHR(hit, theta_i)
		T = self.transmission.sampled_DHR(hit, theta_i)
		total = R + T
		p_t = N.where(total > 0., T/N.where(total > 0., total, 1.), 0.)
		trans = N.random.uniform(size=hit.n) < p_t
		poly = hit.polychromatic and self.wavelengths is not None
		directions = N.zeros((3, hit.n))
		weight = N.zeros((len(hit.grid), hit.n)) if poly else N.zeros(hit.n)
		for table, sel, p in ((self.reflection, ~trans, 1. - p_t), (self.transmission, trans, p_t)):
			if not sel.any():
				continue
			d, w = table.sample(hit.subset(sel), normals[:,sel])
			if table is self.transmission: # mirror through the tangent plane to the far side
				d = d - 2.*N.sum(d*n[:,sel], axis=0)*n[:,sel]
			directions[:,sel] = d
			weight[...,sel] = w/p[sel]
		return directions, weight

# MERL measured BRDFs ----------------------------------------------------------------------------------
# Matusik, Pfister, Brand, McMillan, "A Data-Driven Reflectance Model", ACM TOG 22(3), 2003: isotropic
# BRDFs on a (theta_h, theta_d, phi_d) grid of 90 x 90 x 180, three channels, as read by the authors'
# BRDFRead.cpp (non-linear theta_h index, nearest-cell lookup, negative values = not measured).

MERL_SCALES = {'red': 1./1500., 'green': 1.15/1500., 'blue': 1.66/1500.}
MERL_CHANNELS = ('red', 'green', 'blue')

def read_merl(filename):
	"""MERL binary file -> array (3, 90, 90, 180) of the raw values (channels, theta_h, theta_d, phi_d)."""
	with open(filename, 'rb') as fh:
		dims = N.fromfile(fh, dtype='<i4', count=3)
		data = N.fromfile(fh, dtype='<f8')
	if tuple(dims) != (90, 90, 180) or data.size != 3*90*90*180:
		raise ValueError('%s is not a MERL BRDF file (dimensions %s)' % (filename, dims))
	return data.reshape(3, 90, 90, 180)

def _rotate(v, axis, angle):
	"""Rotation of vectors v (3, ...) about a fixed unit axis by angles (...)."""
	axis = N.asarray(axis, dtype=float).reshape((3,) + (1,)*(v.ndim - 1))
	c, s = N.cos(angle), N.sin(angle)
	cross = N.array([axis[1]*v[2] - axis[2]*v[1], axis[2]*v[0] - axis[0]*v[2], axis[0]*v[1] - axis[1]*v[0]])
	return v*c + cross*s + axis*N.sum(axis*v, axis=0)*(1. - c)

def merl_lookup(data, theta_i, theta_r, phi, channel='green'):
	"""
	MERL BRDF value (1/sr) in the BRDF angular convention of this module (phi from the direction towards
	the source, specular at pi); not measured = 0. channel - 'red', 'green', 'blue' or 'mean'.
	"""
	theta_i, theta_r, phi = N.broadcast_arrays(*[N.asarray(a, dtype=float) for a in (theta_i, theta_r, phi)])
	w_i = N.array([N.sin(theta_i), N.zeros(theta_i.shape), N.cos(theta_i)])
	w_o = N.array([N.sin(theta_r)*N.cos(phi), N.sin(theta_r)*N.sin(phi), N.cos(theta_r)])
	h = w_i + w_o
	h = h/N.sqrt(N.clip(N.sum(h**2, axis=0), 1e-300, None))
	theta_h = N.arccos(N.clip(h[2], -1., 1.))
	phi_h = N.arctan2(h[1], h[0])
	d = _rotate(_rotate(w_i, (0., 0., 1.), -phi_h), (0., 1., 0.), -theta_h)
	theta_d = N.arccos(N.clip(d[2], -1., 1.))
	phi_d = N.arctan2(d[1], d[0])
	phi_d = N.where(phi_d < 0., phi_d + N.pi, phi_d)
	ih = N.clip(N.floor(N.sqrt(N.clip(theta_h/(N.pi/2.), 0., None))*90.).astype(int), 0, 89)
	ih = N.where(theta_h <= 0., 0, ih)
	idd = N.clip(N.floor(theta_d/(N.pi/2.)*90.).astype(int), 0, 89)
	ip = N.clip(N.floor(phi_d/N.pi*180.).astype(int), 0, 179)
	chans = MERL_CHANNELS if channel == 'mean' else (channel,)
	out = 0.
	for c in chans:
		out = out + N.clip(data[MERL_CHANNELS.index(c)][ih, idd, ip], 0., None)*MERL_SCALES[c]
	out = out/len(chans)
	return N.where((theta_i <= N.pi/2.) & (theta_r <= N.pi/2.), out, 0.)

class MERLBRDF(object):
	"""
	A MERL measured BRDF (Matusik et al. 2003) as an exact BRDF function: evaluate(theta_i, theta_r,
	phi) is the value of the measured cell the directions fall in (nearest cell, unmeasured = 0), the
	mean of phi and -phi (the files fold phi_d by reciprocity, not by mirror symmetry about the plane of
	incidence, and the two differ by about 1% in reflectance). Use it as the exact_brdf of a
	BRDFTable (BRDFTable.from_merl(..., exact_weights=True)) or through MERLSampler.

	filename - a MERL .binary file, or data - the array read_merl returns. channel - 'red', 'green',
	'blue' or 'mean'.
	"""
	spectral = False
	def __init__(self, filename=None, channel='green', data=None):
		self.data = read_merl(filename) if data is None else data
		self.channel = channel

	def evaluate(self, theta_i, theta_r, phi):
		return (merl_lookup(self.data, theta_i, theta_r, phi, self.channel) + merl_lookup(self.data, theta_i, theta_r, -N.asarray(phi), self.channel))/2.

def _from_merl(cls, filename, thetas_i, thetas_r, phis, channel='green', exact_weights=False, **kwargs):
	"""
	Table of a MERL measured BRDF (Matusik et al. 2003) on the grid given (radians; phis over [0, pi],
	the MERL BRDFs being isotropic), with the values of MERLBRDF at the nodes. channel - 'red',
	'green', 'blue' or 'mean'.

	exact_weights - True: the table only samples the directions and every ray is weighted with the
	measured value at its own direction (exact_brdf = MERLBRDF): the result is that of the
	measurement at its native resolution, unbiased whatever the grid, which only sets the noise (the
	table is floored at 1e-6 of each row's maximum so that it is positive wherever the data is).
	False: the table interpolated between its nodes is the BRDF, a resampled copy of the measurement
	whose accuracy depends on the grid (for checks; MERLSampler samples the data directly).
	"""
	merl = MERLBRDF(filename, channel)
	ti, tr, ph = N.meshgrid(thetas_i, thetas_r, phis, indexing='ij')
	f = merl.evaluate(ti, tr, ph)
	if exact_weights:
		f = N.maximum(f, 1e-6*N.max(f, axis=(1, 2), keepdims=True) + 1e-300)
		kwargs['exact_brdf'] = merl
	return cls(thetas_i, thetas_r, phis, f, **kwargs)

BRDFTable.from_merl = classmethod(_from_merl)

class MERLSampler(object):
	"""
	Sampling of a MERL measured BRDF directly from its data, with exact weights (a distribution for
	optics_callables.Reflector, e.g. TabulatedBRDF(table=MERLSampler(...))).

	The half vector h of the reflection is drawn from a piecewise-constant density on the MERL cells
	themselves: u = sqrt(theta_h/(pi/2)) in 90*split bins (the data's theta_h bins, each split in
	'split'), phi_h in 180*split bins over [0, pi] (mirrored), h uniform in solid angle within a cell.
	For each incidence angle node (step theta_i_step), the probability of a cell is its solid angle
	times f cos(theta_o) 4 (i.h), with f the measured value, averaged as (mean + maximum)/2 over 3 x 3
	points reaching the cell's edges: the density follows the data at its own resolution, and cells
	crossed by the horizon or by the edge of an unmeasured region keep a fair share (a value at the
	centre alone would starve them, leaving rare, very large weights).
	Between nodes, a node is picked with its interpolation weight and the density of the mixture is
	used in the weight. Each ray's weight is w = f(i, o) cos(theta_o)/p(o), with f the measured value at
	the sampled direction (MERLBRDF) and p(o) = p_h(h)/(4 (o.h)): unbiased; the cell density only sets
	the spread of the weights. The DHR is the mean weight.

	filename - a MERL .binary file (or data - read_merl's array). channel - 'red', 'green', 'blue' or
	'mean'. Memory: 2 x (number of nodes) x 90 split x 180 split x 8 bytes (23 MB with the defaults);
	built in about 9 s.
	"""
	wavelengths = None

	def __init__(self, filename=None, channel='green', theta_i_step=N.radians(1.), split=1, data=None):
		self.merl = MERLBRDF(filename, channel, data)
		self.split = split
		self.Nu, self.Np = 90*split, 180*split
		self.thetas_i = N.linspace(0., N.pi/2. - 1e-6, int(round(N.pi/2./theta_i_step)) + 1)
		self.du, self.dp = 1./self.Nu, N.pi/self.Np
		# cells uniform in solid angle: cos(theta_h) between the bin edges
		self.cos_edges = N.cos(N.pi/2.*(N.arange(self.Nu + 1)*self.du)**2)
		self.dcos = self.cos_edges[:-1] - self.cos_edges[1:]
		# each cell is evaluated at 3 x 3 points reaching its edges (in cos theta_h and phi_h), so that a
		# cell crossed by the horizon or by the edge of a measured region keeps a fair share of the density
		fr = N.array([.02, .5, .98])
		cos_s = self.cos_edges[:-1,None] - fr[None,:]*self.dcos[:,None] # (Nu, 3)
		ph_s = (N.arange(self.Np)[:,None] + fr[None,:])*self.dp # (Np, 3)
		CS = N.broadcast_to(cos_s[:,None,:,None], (self.Nu, self.Np, 3, 3))
		PS = N.broadcast_to(ph_s[None,:,None,:], (self.Nu, self.Np, 3, 3))
		SS = N.sqrt(N.clip(1. - CS**2, 0., None))
		h = N.array([SS*N.cos(PS), SS*N.sin(PS), CS])
		omega = (self.dcos[:,None]*self.dp*N.ones(self.Np)[None,:]).ravel() # solid angle of a cell
		dens = N.zeros((len(self.thetas_i), self.Nu*self.Np))
		for k, ti in enumerate(self.thetas_i):
			i = N.array([N.sin(ti), 0., N.cos(ti)])
			c = N.tensordot(i, h, axes=1)
			o = 2.*c*h - i[:,None,None,None,None]
			ok = (c > 0.) & (o[2] > 0.)
			f = N.where(ok, self.merl.evaluate(N.full(o[2].shape, ti), N.arccos(N.clip(o[2], -1., 1.)), N.arctan2(o[1], o[0])), 0.)
			g = (f*N.clip(o[2], 0., None)*4.*N.clip(c, 0., None)).reshape(self.Nu*self.Np, 9)
			mass = (.5*g.mean(axis=1) + .5*g.max(axis=1))*omega
			mass = mass + 1e-6*mass.max() + 1e-300 # positive wherever the data may be
			dens[k] = mass/mass.sum()
		self.cdf = N.cumsum(dens, axis=1)
		self.cdf[:,-1] = 1.
		# density per solid angle of h over the full azimuth [0, 2 pi): probability/(cell solid angle)/2
		self.pdf_h = dens/(N.repeat(self.dcos, self.Np)*self.dp)/2.

	def _node_mixture(self, theta_i):
		x = N.clip(theta_i, self.thetas_i[0], self.thetas_i[-1])
		k = N.clip(N.searchsorted(self.thetas_i, x, side='right') - 1, 0, len(self.thetas_i) - 2)
		s = (x - self.thetas_i[k])/(self.thetas_i[k+1] - self.thetas_i[k])
		return k, s

	def sample(self, hit, normals):
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = N.arccos(cos_i)
		nr = hit.n
		k, s = self._node_mixture(theta_i)
		node = k + (N.random.uniform(size=nr) < s)
		cell = N.minimum(self._search(node, N.random.uniform(size=nr)), self.Nu*self.Np - 1)
		iu, ip = cell//self.Np, cell % self.Np
		cos_h = self.cos_edges[iu] - N.random.uniform(size=nr)*self.dcos[iu]
		sin_h = N.sqrt(N.clip(1. - cos_h**2, 0., None))
		ph = (ip + N.random.uniform(size=nr))*self.dp
		ph = N.where(N.random.uniform(size=nr) < .5, ph, -ph)
		h = N.array([sin_h*N.cos(ph), sin_h*N.sin(ph), cos_h])
		i = N.array([N.sin(theta_i), N.zeros(nr), cos_i])
		c = N.sum(i*h, axis=0)
		o = 2.*c*h - i
		ok = (c > 0.) & (o[2] > 0.)
		# density of the mixture of the two nodes at the sampled cell, per solid angle of o
		p_h = (1. - s)*self.pdf_h[k, cell] + s*self.pdf_h[k+1, cell]
		p_o = N.where(ok, p_h/(4.*N.where(ok, c, 1.)), 0.)
		theta_o = N.arccos(N.clip(o[2], -1., 1.))
		f = self.merl.evaluate(theta_i, theta_o, N.arctan2(o[1], o[0]))
		weight = N.where(ok & (p_o > 0.), f*N.clip(o[2], 0., None)/N.where(p_o > 0., p_o, 1.), 0.)
		return rf.to_global(t, b, n, o), weight

	def _search(self, node, x):
		"""Cell index of each ray in its node's cumulative (vectorised over the nodes present)."""
		out = N.empty(len(node), dtype=int)
		for q in N.unique(node):
			sel = node == q
			out[sel] = N.searchsorted(self.cdf[q], x[sel])
		return out
