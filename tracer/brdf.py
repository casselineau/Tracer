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

Backward tracing (next-event estimation) also uses, for local outgoing directions o (3 by n, in the
frame of reflectance.local_frames: z along the normal on the incident side, the direction towards
the source at azimuth 0):
- value(theta_i, o, wavelength=None): the BRDF traced (1/sr), 0 below the surface (BSDFTable: the
  transmission below). wavelength broadcasts with the angles (a column of grid wavelengths gives
  (n_wl, n)); ignored by grey BRDFs.
- pdf(theta_i, o, wavelength=None, hyperspectral=False): the density per solid angle with which
  sample() draws o, so that its weight is value*|cos(theta_o)|/pdf. wavelength - each ray's for rays
  with one wavelength each, the grid for hyperspectral ones (hyperspectral=True).

Wavelengths: rays with one wavelength each are weighted at their wavelength. Hyperspectral rays (see
tracer.spectral) get a single direction for their whole spectrum, sampled from a wavelength
independent density, and a weight per node of their wavelength grid, (n_wl, n).
"""
import inspect
import numpy as N
from tracer import optics
from tracer import reflectance as rf
from tracer.array_module import xp_of, to_numpy, device_copy

def _call(func, xp, *args):
	"""
	func(*args) on the array module xp: directly if func runs on it (NumPy, or a function marked
	xp_generic, e.g. MERLBRDF.evaluate), else on the CPU with the result brought to xp.
	"""
	if xp is N or getattr(getattr(func, '__self__', func), 'xp_generic', False):
		return func(*args)
	return xp.asarray(func(*[to_numpy(a) for a in args]))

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
		xp = xp_of(theta_i)
		if callable(self.alpha): # a user function: evaluated on the CPU
			return xp.asarray(N.asarray(self.alpha(to_numpy(theta_i)), dtype=float))
		return xp.full(N.shape(theta_i), float(self.alpha))

	def fresnel(self, cos_h, wavelengths=None):
		"""Unpolarised Fresnel reflectance at cos(i.h), at the given wavelengths (same shape) if spectral."""
		xp = xp_of(cos_h, wavelengths)
		theta = xp.arccos(xp.clip(cos_h, 0., 1.))
		if self.spectral:
			if wavelengths is None:
				raise ValueError('This Cook-Torrance BRDF depends on wavelength (material): the rays need wavelengths or spectra')
			theta, wavelengths = xp.broadcast_arrays(theta, xp.asarray(wavelengths, dtype=float))
			m = N.reshape(self.material.m(N.ravel(to_numpy(wavelengths))), theta.shape) # materials on the CPU
			m = m if xp is N else xp.asarray(m)
		else:
			m = self.m
		R_p, R_s, theta2 = optics.fresnel_to_attenuating(self.n1, m, theta)
		return (R_p + R_s)/2.

	@staticmethod
	def D(cos_h, alpha):
		"""GGX distribution of microfacet normals."""
		xp = xp_of(cos_h, alpha)
		a2 = alpha**2
		d = cos_h**2*(a2 - 1.) + 1.
		return xp.where(cos_h > 0., a2/(N.pi*d**2), 0.)

	@staticmethod
	def Lambda(cos_v, alpha):
		xp = xp_of(cos_v, alpha)
		cos2 = xp.clip(cos_v**2, 1e-300, 1.)
		return (xp.sqrt(1. + alpha**2*(1. - cos2)/cos2) - 1.)/2.

	def G1(self, cos_v, alpha):
		return 1./(1. + self.Lambda(cos_v, alpha))

	def G2(self, cos_i, cos_o, alpha):
		if self.G == 'separable':
			return self.G1(cos_i, alpha)*self.G1(cos_o, alpha)
		return 1./(1. + self.Lambda(cos_i, alpha) + self.Lambda(cos_o, alpha))

	xp_generic = True # evaluate runs on NumPy or CuPy arrays (e.g. as the exact BRDF of a table on the GPU)

	def evaluate(self, theta_i, theta_r, phi, wavelength=None):
		"""BRDF value (1/sr), arguments broadcast together (see the module's angular convention)."""
		xp = xp_of(theta_i, theta_r, phi, wavelength)
		theta_i, theta_r, phi = xp.broadcast_arrays(*[xp.asarray(a, dtype=float) for a in (theta_i, theta_r, phi)])
		if wavelength is not None:
			theta_i, theta_r, phi, wavelength = xp.broadcast_arrays(theta_i, theta_r, phi, xp.asarray(wavelength))
		alpha = self.alphas(theta_i)
		w_i = xp.array([xp.sin(theta_i), xp.zeros(theta_i.shape), xp.cos(theta_i)])
		w_o = xp.array([xp.sin(theta_r)*xp.cos(phi), xp.sin(theta_r)*xp.sin(phi), xp.cos(theta_r)])
		h = w_i + w_o
		h = h/xp.sqrt(xp.sum(h**2, axis=0))
		cos_i, cos_o = w_i[2], w_o[2]
		valid = (cos_i > 0.) & (cos_o > 0.)
		cos_i, cos_o = xp.where(valid, cos_i, 1.), xp.where(valid, cos_o, 1.)
		spec = self.D(h[2], alpha)*self.fresnel(xp.sum(w_i*h, axis=0), wavelength)*self.G2(cos_i, cos_o, alpha)/(4.*cos_i*cos_o)
		return xp.where(valid, spec + self.R_lam/N.pi, 0.)

	def DHR(self, theta_i, wavelength=None, n_theta=400, n_phi=400):
		"""Directional-hemispherical reflectance by Gauss-Legendre quadrature (reference values)."""
		th, wth = _gauss_legendre(0., N.pi/2., n_theta)
		ph, wph = _gauss_legendre(0., N.pi, n_phi) # symmetric about the incidence plane
		f = self.evaluate(theta_i, th[:,None], ph[None,:], wavelength)
		return 2.*N.sum(f*(N.cos(th)*N.sin(th)*wth)[:,None]*wph[None,:])

	def sample_visible_normals(self, w_i, alpha, u1, u2):
		"""GGX visible normals (local frame, 3 by n) for the local incoming directions w_i (Heitz 2018)."""
		xp = xp_of(w_i, alpha, u1)
		v = xp.array([alpha*w_i[0], alpha*w_i[1], w_i[2]])
		v = v/xp.sqrt(xp.sum(v**2, axis=0))
		lensq = v[0]**2 + v[1]**2
		ok = lensq > 0.
		inv = xp.where(ok, 1./xp.sqrt(xp.where(ok, lensq, 1.)), 0.)
		T1 = xp.array([xp.where(ok, -v[1]*inv, 1.), xp.where(ok, v[0]*inv, 0.), xp.zeros(len(u1))])
		T2 = xp.cross(v.T, T1.T).T
		r = xp.sqrt(u1)
		phi = 2.*N.pi*u2
		t1, t2 = r*xp.cos(phi), r*xp.sin(phi)
		s = 0.5*(1. + v[2])
		t2 = (1. - s)*xp.sqrt(xp.clip(1. - t1**2, 0., None)) + s*t2
		nh = t1*T1 + t2*T2 + xp.sqrt(xp.clip(1. - t1**2 - t2**2, 0., None))*v
		ne = xp.array([alpha*nh[0], alpha*nh[1], xp.clip(nh[2], 1e-12, None)])
		return ne/xp.sqrt(xp.sum(ne**2, axis=0))

	def lambertian_probability(self, cos_i, wavelength=None):
		"""Probability of sampling the Lambertian lobe, R_lam/(R_lam + F(theta_i)) (0 without R_lam)."""
		if not self.R_lam > 0.:
			return xp_of(cos_i).zeros(N.shape(cos_i))
		return self.R_lam/(self.R_lam + self.fresnel(cos_i, wavelength))

	def value(self, theta_i, o, wavelength=None):
		xp = xp_of(o)
		theta_r = xp.arccos(xp.clip(o[2], 0., 1.))
		f = self.evaluate(theta_i, theta_r, xp.arctan2(o[1], o[0]), wavelength if self.spectral else None)
		return xp.where(o[2] > 0., f, 0.)

	def pdf(self, theta_i, o, wavelength=None, hyperspectral=False):
		"""
		Density per solid angle of the sampled local direction o (3 by n): visible normals of the
		specular lobe mixed with the cosine Lambertian lobe (the lobe choice uses the ray's wavelength,
		or the middle node of the grid of hyperspectral rays, for a spectral BRDF).
		"""
		if self.spectral and hyperspectral:
			wavelength = wavelength[len(wavelength)//2]
		xp = xp_of(theta_i, o)
		theta_i = xp.asarray(theta_i, dtype=float)
		alpha = self.alphas(theta_i)
		cos_i = xp.cos(theta_i)
		i = xp.stack([xp.sin(theta_i), xp.zeros(theta_i.shape), cos_i])
		cos_o = o[2]
		h = i + o
		norm = xp.sqrt(xp.sum(h**2, axis=0))
		ok = (cos_o > 0.) & (cos_i > 0.) & (norm > 0.)
		h_z = xp.where(ok, h[2]/xp.where(ok, norm, 1.), 0.)
		p_spec = xp.where(ok, self.G1(xp.where(ok, cos_i, 1.), alpha)*self.D(h_z, alpha)/(4.*xp.where(ok, cos_i, 1.)), 0.)
		p_d = self.lambertian_probability(cos_i, wavelength if self.spectral else None)
		return (1. - p_d)*p_spec + p_d*xp.where(ok, cos_o/N.pi, 0.)

	def sample(self, hit, normals):
		xp = xp_of(hit.directions, normals)
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = xp.arccos(cos_i)
		alpha = self.alphas(theta_i)
		nr = hit.n
		w_i = xp.array([xp.sin(theta_i), xp.zeros(nr), cos_i])
		poly = hit.hyperspectral and self.spectral
		lambdas = None if not self.spectral else (hit.grid[:,None] if poly else hit.wavelengths())

		# Lobe selection: probability of the Lambertian lobe ~ R_lam/(R_lam + F(theta_i)), F at the middle of
		# the grid for hyperspectral rays (any positive probability is unbiased, this one balances the weights).
		if self.R_lam > 0.:
			F_est = self.fresnel(cos_i, hit.grid[len(hit.grid)//2] if poly else lambdas)
			p_d = self.R_lam/(self.R_lam + F_est)
		else:
			p_d = xp.zeros(nr)
		u = xp.random.uniform(size=(3, nr))
		diffuse = u[0] < p_d
		spec = ~diffuse

		local = xp.empty((3, nr))
		weight = xp.zeros((len(hit.grid), nr)) if poly else xp.zeros(nr)
		# Specular lobe
		if spec.any():
			h = self.sample_visible_normals(w_i[:,spec], alpha[spec], u[1,spec], u[2,spec])
			cos_ih = xp.sum(w_i[:,spec]*h, axis=0)
			w_o = 2.*cos_ih*h - w_i[:,spec]
			local[:,spec] = w_o
			cos_o = w_o[2]
			above = cos_o > 0.
			if self.G == 'separable':
				shadow = self.G1(xp.where(above, cos_o, 1.), alpha[spec])
			else:
				L_i, L_o = self.Lambda(cos_i[spec], alpha[spec]), self.Lambda(xp.where(above, cos_o, 1.), alpha[spec])
				shadow = (1. + L_i)/(1. + L_i + L_o)
			g = xp.where(above, shadow, 0.)/(1. - p_d[spec])
			if poly:
				weight[:,spec] = self.fresnel(cos_ih[None,:], lambdas)*g
			else:
				weight[spec] = self.fresnel(cos_ih, None if lambdas is None else lambdas[spec])*g
		# Lambertian lobe
		if diffuse.any():
			r = xp.sqrt(u[1,diffuse])
			phi = 2.*N.pi*u[2,diffuse]
			local[:,diffuse] = xp.array([r*xp.cos(phi), r*xp.sin(phi), xp.sqrt(xp.clip(1. - r**2, 0., None))])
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
	xp = xp_of(target)
	lo = xp.zeros(len(target), dtype=int)
	hi = xp.full(len(target), size - 1, dtype=int)
	for _ in range(int(xp.ceil(xp.log2(max(size - 1, 1)))) + 1):
		open_ = hi - lo > 1
		if not open_.any():
			break
		mid = (lo + hi)//2
		go = cumulative(mid) <= target
		lo = xp.where(open_ & go, mid, lo)
		hi = xp.where(open_ & ~go, mid, hi)
	return lo

def _linear_root(r, f0, f1, d):
	"""x in [0, d] with integral_0^x of the linear density (f0 at 0, f1 at d) equal to r."""
	xp = xp_of(r, f0, f1, d)
	disc = xp.clip(f0**2 + 2.*(f1 - f0)/d*r, 0., None)
	den = f0 + xp.sqrt(disc)
	x = xp.where(den > 0., 2.*r/xp.where(den > 0., den, 1.), 0.)
	return xp.clip(x, 0., d)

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
	proxy - hyperspectral rays only: the wavelength-independent BRDF the directions are sampled from;
		the weight at each wavelength is f(lambda)/f_proxy times the DHR of the proxy. 'mean' (the only
		option): spectral mean of the table (trapezoidal over the table's wavelengths). Other proxies
		(the ray's own spectrum, source spectra, source-mean mixtures, bounce exponents) were studied
		and are kept in the study commits (33951ab, 966605b, tests/proxy_*_benchmark.py there): all
		unbiased, none converging clearly faster than 'mean' once stopping on a Student-t interval.
	exact_brdf - None (the table is the BRDF), or the exact BRDF to trace, the table then serving only
		as the sampling density: each ray's weight is w = f_exact cos sin / p_table. Either an object
		with evaluate(theta_i, theta_r, phi[, wavelength]) (e.g. CookTorranceBRDF, another BRDFTable)
		or a vectorised function f(theta_i, theta_r, phi[, wavelength]) returning the BRDF in 1/sr
		(arguments as for this class: radians, phi from the direction towards the source, wavelength
		in m). It gets wavelengths if it is spectral: an object whose attribute spectral is true, or a
		function with a parameter named wavelength (grid wavelengths for hyperspectral rays, the ray's
		own otherwise). Unbiased wherever the table is positive where f_exact is; the table's
		resolution then sets only the spread of the weights ('newton' brings nothing here).
	"""
	def __init__(self, thetas_i, thetas_r, phis, brdf, wavelengths=None, interpolation='exact',
		theta_sampling='linear', proxy='mean', exact_brdf=None):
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
		if not (isinstance(proxy, str) and proxy == 'mean'):
			raise ValueError("proxy must be 'mean'")
		self.proxy = proxy
		if self.wavelengths is not None:
			w = self._trapz_weights(self.wavelengths)
			self.proxy_tables = self._tables(N.einsum('l,iltp->itp', w/w.sum(), self.f)[:,None])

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

	def _on(self, tab, xp):
		"""The cumulative tables tab on the array module xp (device copies kept)."""
		if xp is N:
			return tab
		return dict((k, v if k == 'L' else device_copy(self, k, v, xp)) for k, v in tab.items())

	@staticmethod
	def _interpolator(xp):
		"""RegularGridInterpolator of SciPy (NumPy arrays) or of cupyx.scipy (CuPy arrays)."""
		if xp is N:
			from scipy.interpolate import RegularGridInterpolator
		else:
			from cupyx.scipy.interpolate import RegularGridInterpolator
		return RegularGridInterpolator

	xp_generic = True # DHR and evaluate run on NumPy or CuPy arrays (e.g. as an exact BRDF on the GPU)

	def DHR(self, theta_i, wavelength=None):
		"""Directional-hemispherical reflectance of the interpolated table (exact)."""
		xp = xp_of(theta_i, wavelength)
		on = lambda name, a: device_copy(self, name, a, xp)
		C = on('C_DHR', self.tables['C'].reshape(len(self.thetas_i), self.tables['L'], -1)[...,-1].copy()) if xp is not N \
			else self.tables['C'].reshape(len(self.thetas_i), self.tables['L'], -1)[...,-1]
		theta_i = xp.clip(theta_i, self.thetas_i[0], self.thetas_i[-1])
		if self.wavelengths is None:
			return xp.interp(theta_i, on('thetas_i', self.thetas_i), C[:,0])
		wavelength = xp.clip(xp.asarray(wavelength), self.wavelengths[0], self.wavelengths[-1])
		theta_i, wavelength = xp.broadcast_arrays(theta_i, wavelength)
		grid = (on('thetas_i', self.thetas_i), on('wavelengths', self.wavelengths))
		return self._interpolator(xp)(grid, C)(xp.array([theta_i.ravel(), wavelength.ravel()]).T).reshape(theta_i.shape)

	def evaluate(self, theta_i, theta_r, phi, wavelength=None):
		"""Interpolated BRDF value (arguments broadcast together)."""
		xp = xp_of(theta_i, theta_r, phi, wavelength)
		on = lambda name, a: device_copy(self, name, a, xp)
		theta_i, theta_r, phi = (xp.asarray(a) for a in (theta_i, theta_r, phi))
		phi = xp.mod(phi, 2.*N.pi)
		if self.mirror == 2.:
			phi = xp.where(phi > N.pi, 2.*N.pi - phi, phi)
		theta_i = xp.clip(theta_i, self.thetas_i[0], self.thetas_i[-1])
		f = xp.moveaxis(on('f', self.f), 1, 3)
		if self.wavelengths is None:
			args = xp.broadcast_arrays(theta_i, theta_r, phi)
			grid = (on('thetas_i', self.thetas_i), on('thetas_r', self.thetas_r), on('phis', self.phis))
			f = f[...,0]
		else:
			args = xp.broadcast_arrays(theta_i, theta_r, phi, xp.clip(xp.asarray(wavelength), self.wavelengths[0], self.wavelengths[-1]))
			grid = (on('thetas_i', self.thetas_i), on('thetas_r', self.thetas_r), on('phis', self.phis), on('wavelengths', self.wavelengths))
		return self._interpolator(xp)(grid, f)(xp.array([a.ravel() for a in args]).T).reshape(args[0].shape)

	# Sampling ----------------------------------------------------------------------------------

	def _axis_mixture(self, x, nodes, exact):
		"""Interpolation (node indices, weights), each (n, 1 or 2), of x on nodes."""
		xp = xp_of(x)
		nodes = device_copy(self, 'axis', nodes, xp)
		if len(nodes) == 1:
			return xp.zeros((len(x), 1), dtype=int), xp.ones((len(x), 1))
		x = xp.clip(x, nodes[0], nodes[-1])
		k = xp.clip(xp.searchsorted(nodes, x, side='right') - 1, 0, len(nodes) - 2)
		s = (x - nodes[k])/(nodes[k+1] - nodes[k])
		if not exact:
			return (k + (xp.random.uniform(size=len(x)) < s))[:,None], xp.ones((len(x), 1))
		return xp.array([k, k+1]).T, xp.array([1. - s, s]).T

	def _mixture(self, hit, theta_i):
		"""
		Tables sampled for these rays and their node mixture: (tab, idx, coef, ki, ci, poly), idx and coef
		(n, number of blended (theta_i, wavelength) nodes).
		"""
		xp = xp_of(theta_i)
		nr = hit.n
		exact = self.interpolation == 'exact'
		spectral_table = self.wavelengths is not None
		poly = hit.hyperspectral and spectral_table
		ki, ci = self._axis_mixture(theta_i, self.thetas_i, exact)
		if poly:
			tab = self.proxy_tables
			kl, cl = xp.zeros((nr, 1), dtype=int), xp.ones((nr, 1))
		elif spectral_table:
			tab = self.tables
			kl, cl = self._axis_mixture(hit.wavelengths(), self.wavelengths, exact)
		else:
			tab = self.tables
			kl, cl = xp.zeros((nr, 1), dtype=int), xp.ones((nr, 1))
		tab = self._on(tab, xp)
		L = tab['L']
		idx = (ki[:,:,None]*L + kl[:,None,:]).reshape(nr, -1)
		coef = (ci[:,:,None]*cl[:,None,:]).reshape(nr, -1)
		return tab, idx, coef, ki, ci, poly

	def _node_coefficients(self, theta_i, wavelength=None, hyperspectral=False):
		"""
		Deterministic node mixture of the sampled tables (tab, idx, coef), each (n, K): the blend of
		interpolation='exact', the probabilities of the node picked with 'nodes'.
		"""
		xp = xp_of(theta_i)
		theta_i = xp.atleast_1d(xp.asarray(theta_i, dtype=float))
		nr = len(theta_i)
		ki, ci = self._axis_mixture(theta_i, self.thetas_i, True)
		if hyperspectral and self.wavelengths is not None:
			tab = self.proxy_tables
			kl, cl = xp.zeros((nr, 1), dtype=int), xp.ones((nr, 1))
		elif self.wavelengths is not None:
			if wavelength is None:
				raise ValueError('This table depends on wavelength: give the wavelengths')
			tab = self.tables
			kl, cl = self._axis_mixture(xp.broadcast_to(xp.asarray(wavelength, dtype=float), (nr,)), self.wavelengths, True)
		else:
			tab = self.tables
			kl, cl = xp.zeros((nr, 1), dtype=int), xp.ones((nr, 1))
		tab = self._on(tab, xp)
		L = tab['L']
		idx = (ki[:,:,None]*L + kl[:,None,:]).reshape(nr, -1)
		coef = (ci[:,:,None]*cl[:,None,:]).reshape(nr, -1)
		return tab, idx, coef

	def sampled_total(self, theta_i, wavelength=None, hyperspectral=False):
		"""Expected sampled_DHR (deterministic node mixture), (n,)."""
		tab, idx, coef = self._node_coefficients(theta_i, wavelength, hyperspectral)
		return xp_of(coef).sum(coef*tab['C'][idx, len(self.thetas_r) - 1], axis=1)

	def pdf(self, theta_i, o, wavelength=None, hyperspectral=False):
		"""
		Density per solid angle of the sampled local direction o (3 by n), for the sampling options of
		the table: exact with interpolation='exact' (blend of the node tables) and with 'nodes' (mixture
		of the nodes' densities). wavelength - the rays' (one each) for a spectral table;
		hyperspectral - rays sampled from the proxy table.
		"""
		tab, idx, coef = self._node_coefficients(theta_i, wavelength, hyperspectral)
		xp = xp_of(coef, o)
		cos_o = xp.clip(o[2], -1., 1.)
		above = cos_o > 0.
		theta = xp.arccos(xp.clip(cos_o, 0., 1.))
		phi = xp.mod(xp.arctan2(o[1], o[0]), 2.*N.pi)
		if self.mirror == 2.:
			phi = xp.where(phi > N.pi, 2.*N.pi - phi, phi)
		tr, ph = device_copy(self, 'thetas_r', self.thetas_r, xp), device_copy(self, 'phis', self.phis, xp)
		Nt, Np = len(tr), len(ph)
		j = xp.clip(xp.searchsorted(tr, theta, side='right') - 1, 0, Nt - 2)
		tt = xp.clip((theta - tr[j])/(tr[j+1] - tr[j]), 0., 1.)[:,None]
		k = xp.clip(xp.searchsorted(ph, phi, side='right') - 1, 0, Np - 2)
		tp = xp.clip((phi - ph[k])/(ph[k+1] - ph[k]), 0., 1.)[:,None]
		J, K = j[:,None], k[:,None]
		f = tab['f']
		f_n = (1. - tt)*((1. - tp)*f[idx, J, K] + tp*f[idx, J, K+1]) + tt*((1. - tp)*f[idx, J+1, K] + tp*f[idx, J+1, K+1])
		A_n = (1. - tt)*tab['A'][idx, J] + tt*tab['A'][idx, J+1]
		newton = self.theta_sampling == 'newton'
		total_n = (tab['C'] if newton else tab['Q'])[idx, Nt - 1]
		m_n = (1. - tt)*tab['m'][idx, J] + tt*tab['m'][idx, J+1]
		cs = (xp.cos(theta)*xp.sin(theta))[:,None]
		sin = xp.sin(theta)[:,None]
		def density(fv, Av, mv, tot):
			# (n, K): p_theta*p_phi/sin(theta), p_phi = f/A over the full azimuth, p_theta per theta_sampling
			p_theta = (Av*cs if newton else mv)/xp.where(tot > 0., tot, 1.)
			ok = (tot > 0.) & (Av > 0.) & (sin > 0.)
			return xp.where(ok, p_theta*fv/xp.where(ok, Av, 1.)/xp.where(ok, sin, 1.), 0.)
		if self.interpolation == 'exact': # the blended table is sampled
			blend = lambda x: xp.sum(coef*x, axis=1, keepdims=True)
			p = density(blend(f_n), blend(A_n), blend(m_n), blend(total_n))[:,0]
		else: # one node picked with its probability: mixture of the nodes' densities
			p = xp.sum(coef*density(f_n, A_n, m_n, total_n), axis=1)
		return xp.where(above, p, 0.)

	def value(self, theta_i, o, wavelength=None):
		"""
		The BRDF traced (exact_brdf if given, else the interpolated table) at the local outgoing
		directions o, 0 below the surface. wavelength - broadcast with the angles (e.g. a grid as a
		column for a spectral BRDF: result (len(grid), n)); not used by grey BRDFs.
		"""
		xp = xp_of(theta_i, o)
		theta_r = xp.arccos(xp.clip(o[2], -1., 1.))
		phi = xp.mod(xp.arctan2(o[1], o[0]), 2.*N.pi)
		above = o[2] > 0.
		theta_r = xp.where(above, theta_r, 0.)
		if self._exact is not None: # user functions on the CPU (see _call)
			f = _call(self._exact, xp, *xp.broadcast_arrays(xp.asarray(theta_i), theta_r, phi, xp.asarray(wavelength))) \
				if self._exact_spectral else _call(self._exact, xp, theta_i, theta_r, phi)
		elif self.wavelengths is not None:
			f = self.evaluate(theta_i, theta_r, phi, wavelength)
		else:
			f = self.evaluate(theta_i, theta_r, phi)
		return xp.where(above, f, 0.)

	def sampled_DHR(self, hit, theta_i):
		"""
		DHR of the table the rays are sampled from (the interpolated table for grey rays and rays with
		one wavelength each, the proxy for hyperspectral rays), (n,).
		"""
		xp = xp_of(theta_i)
		tab, idx, coef = self._mixture(hit, theta_i)[:3]
		return xp.sum(coef*tab['C'][idx, len(self.thetas_r) - 1], axis=1)

	def sample(self, hit, normals):
		xp = xp_of(hit.directions, normals)
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = xp.arccos(cos_i)
		nr = hit.n
		tab, idx, coef, ki, ci, poly = self._mixture(hit, theta_i)

		def blend(table, *ind):
			return xp.sum(coef*table[(idx,) + tuple(i[:,None] for i in ind)], axis=1)

		# theta_r
		tr = device_copy(self, 'thetas_r', self.thetas_r, xp)
		Nt = len(tr)
		newton = self.theta_sampling == 'newton'
		cum = tab['C'] if newton else tab['Q']
		total = blend(cum, xp.full(nr, Nt - 1))
		target = xp.random.uniform(size=nr)*total
		j = _binary_search(lambda k: blend(cum, k), target, Nt)
		th0, d = tr[j], tr[j+1] - tr[j]
		r = target - blend(cum, j)
		m0, m1 = blend(tab['m'], j), blend(tab['m'], j+1)
		theta = th0 + _linear_root(r, m0, m1, d)
		A0, A1 = blend(tab['A'], j), blend(tab['A'], j+1)
		a = (A1 - A0)/d
		if newton:
			bb = A0 - a*th0
			P = lambda th: -(a*th + bb)*xp.cos(2.*th)/4. + a*xp.sin(2.*th)/8.
			P0, lo, hi = P(th0), th0.copy(), th0 + d
			tol = 1e-12*xp.max(total) if nr else 0.
			for _ in range(60):
				res = P(theta) - P0 - r
				active = xp.abs(res) > tol # converged rays are left as they are
				if not active.any():
					break
				lo = xp.where(active & (res < 0.), theta, lo)
				hi = xp.where(active & (res > 0.), theta, hi)
				g = (a*theta + bb)*xp.sin(2.*theta)/2.
				step = theta - res/xp.where(g > 0., g, 1.)
				newton_ok = (g > 0.) & (step > lo) & (step < hi)
				theta = xp.where(active, xp.where(newton_ok, step, (lo + hi)/2.), theta)
			bracket = total # = A cos sin/pdf_theta
		else:
			x = theta - th0
			m_lin = m0 + (m1 - m0)*x/d
			A = A0 + a*x
			bracket = xp.where(m_lin > 0., A*xp.cos(theta)*xp.sin(theta)*total/xp.where(m_lin > 0., m_lin, 1.), 0.)
		tt = xp.clip((theta - th0)/d, 0., 1.)

		# phi, conditional on theta_r (bilinear in theta_r and phi)
		ph = device_copy(self, 'phis', self.phis, xp)
		Np = len(ph)
		def row(table, k):
			return (1. - tt)*blend(table, j, k) + tt*blend(table, j+1, k)
		ftot = row(tab['F'], xp.full(nr, Np - 1))
		target = xp.random.uniform(size=nr)*ftot
		k = _binary_search(lambda q: row(tab['F'], q), target, Np)
		f0, f1 = row(tab['f'], k), row(tab['f'], k+1)
		dp = ph[k+1] - ph[k]
		x = _linear_root(target - row(tab['F'], k), f0, f1, dp)
		phi = ph[k] + x
		tp = xp.clip(x/dp, 0., 1.)
		f_proxy = f0 + (f1 - f0)*tp
		if self.mirror == 2.:
			phi = xp.where(xp.random.uniform(size=nr) < 0.5, phi, -phi)

		valid = total > 0.
		if self._exact is not None:
			# exact weights: f_exact cos sin / p, with p = f_table cos sin / bracket at the sampled point
			phi_e = xp.mod(phi, 2.*N.pi) # the function's convention: phi in [0, 2 pi)
			if self._exact_spectral:
				f_t = hit.evaluate(lambda wl, ti, th, ph: _call(self._exact, xp, ti, th, ph, wl), theta_i, theta, phi_e)
			else:
				f_t = _call(self._exact, xp, theta_i, theta, phi_e)
			ok = valid & (f_proxy > 0.)
			factor = xp.where(ok, xp.where(valid, bracket, 0.)/xp.where(ok, f_proxy, 1.), 0.)
			weight = f_t*factor
		elif poly:
			# BRDF at every wavelength of the table at the sampled point (theta_i interpolation as sampled).
			fl = xp.zeros((nr, len(self.wavelengths)))
			f4 = self.f
			for wj, jj in ((1. - tt, j), (tt, j+1)):
				for wk, kk in ((1. - tp, k), (tp, k+1)):
					fl += (wj*wk)[:,None]*xp.sum(ci[:,:,None]*f4[ki, :, jj[:,None], kk[:,None]], axis=1)
			factor = xp.where(f_proxy > 0., xp.where(valid, bracket, 0.)/xp.where(f_proxy > 0., f_proxy, 1.), 0.)
			w_table = fl*factor[:,None] # (n, L)
			grid, wl = hit.grid, self.wavelengths
			g = xp.clip(xp.searchsorted(wl, grid, side='right') - 1, 0, len(wl) - 2)
			s = xp.clip((grid - wl[g])/(wl[g+1] - wl[g]), 0., 1.)
			weight = (1. - s)[:,None]*w_table[:,g].T + s[:,None]*w_table[:,g+1].T
		else:
			weight = xp.where(valid, bracket, 0.)

		local = xp.array([xp.sin(theta)*xp.cos(phi), xp.sin(theta)*xp.sin(phi), xp.cos(theta)])
		return rf.to_global(t, b, n, local), weight

# BSDFs: reflection and transmission ----------------------------------------------------------------

def fresnel_dielectric(cos_i, eta_i, eta_o):
	"""
	Unpolarised Fresnel reflectance of a dielectric interface (real indices eta_i on the incident side,
	eta_o on the other), for the cosine cos_i >= 0 of the angle of incidence. 1 under total reflection.
	"""
	xp = xp_of(cos_i, eta_i, eta_o)
	cos_i = xp.clip(cos_i, 0., 1.)
	eta = eta_i/eta_o
	sin2_t = eta**2*(1. - cos_i**2)
	tir = sin2_t >= 1.
	cos_t = xp.sqrt(xp.clip(1. - sin2_t, 0., 1.))
	rs = (eta_i*cos_i - eta_o*cos_t)/(eta_i*cos_i + eta_o*cos_t)
	rp = (eta_o*cos_i - eta_i*cos_t)/(eta_o*cos_i + eta_i*cos_t)
	return xp.where(tir, 1., (rs**2 + rp**2)/2.)

class RoughDielectricBSDF(object):
	"""
	Rough interface between two transparent media (Walter et al. 2007): GGX microfacets, Smith
	masking-shadowing, Fresnel reflection and refraction at each microfacet. Single scattering on the
	microsurface: energy lost to inter-reflections between microfacets is absorbed.

	Arguments:
	n1, n2 - real refractive indices of the two media (constant; dispersive media give eta_i and
		eta_o per call instead, see optics_callables.RoughRefractive).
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
		xp = xp_of(eta_i)
		return xp.where(xp.asarray(eta_i) == self.n1, self.n2, self.n1)

	def evaluate(self, theta_i, theta_o, phi, eta_i=None, eta_o=None):
		"""
		BSDF value (1/sr) for rays coming from the medium of index eta_i (default n1) towards the
		medium of index eta_o (default: the other of n1 and n2; given for dispersive media, see
		optics_callables.RoughRefractive); arguments broadcast together.
		"""
		xp = xp_of(theta_i, theta_o, phi, eta_i, eta_o) # NumPy or CuPy arrays
		eta_i = self.n1 if eta_i is None else eta_i
		eta_o = self.other_index(eta_i) if eta_o is None else eta_o
		theta_i, theta_o, phi, eta_i, eta_o = xp.broadcast_arrays(*[xp.asarray(a, dtype=float) for a in (theta_i, theta_o, phi, eta_i, eta_o)])
		alpha = self.alphas(theta_i)
		w_i = xp.stack([xp.sin(theta_i), xp.zeros(theta_i.shape), xp.cos(theta_i)])
		w_o = xp.stack([xp.sin(theta_o)*xp.cos(phi), xp.sin(theta_o)*xp.sin(phi), xp.cos(theta_o)])
		cos_i, cos_o = w_i[2], w_o[2]
		refl = cos_o > 0.
		# half vectors: reflection (i + o), transmission -(eta_i i + eta_o o), both turned to +z
		h = xp.where(refl, w_i + w_o, -(eta_i*w_i + eta_o*w_o))
		h = h/xp.sqrt(xp.clip(xp.sum(h**2, axis=0), 1e-300, None))
		h = h*xp.where(h[2] < 0., -1., 1.)
		i_h, o_h = xp.sum(w_i*h, axis=0), xp.sum(w_o*h, axis=0)
		F = fresnel_dielectric(xp.abs(i_h), eta_i, eta_o)
		ac_i, ac_o = xp.clip(xp.abs(cos_i), 1e-300, None), xp.clip(xp.abs(cos_o), 1e-300, None)
		DG = self.D(h[2], alpha)*self.G2(ac_i, ac_o, alpha)
		f_r = DG*F/(4.*ac_i*ac_o)
		den = (eta_i*i_h + eta_o*o_h)**2
		f_t = xp.abs(i_h*o_h)*eta_o**2*(1. - F)*DG/(ac_i*ac_o*xp.clip(den, 1e-300, None))
		valid_t = (i_h > 0.) & (o_h < 0.)
		f = xp.where(refl, xp.where(i_h > 0., f_r, 0.), xp.where(valid_t, f_t, 0.))
		return xp.where((cos_i > 0.) & (cos_o != 0.), f, 0.)

	def DHR_DHT(self, theta_i, eta_i=None, n_theta=400, n_phi=400, eta_o=None):
		"""Directional-hemispherical reflectance and transmittance by Gauss-Legendre quadrature."""
		out = []
		for a, b in ((0., N.pi/2.), (N.pi/2., N.pi)):
			th, wth = _gauss_legendre(a, b, n_theta)
			ph, wph = _gauss_legendre(0., N.pi, n_phi)
			f = self.evaluate(theta_i, th[:,None], ph[None,:], eta_i, eta_o)
			out.append(2.*N.sum(f*(N.abs(N.cos(th))*N.sin(th)*wth)[:,None]*wph[None,:]))
		return tuple(out)

	def value(self, theta_i, o, eta_i, eta_o=None):
		"""
		evaluate() at local outgoing directions o (3 by ...; below the surface: transmission),
		broadcast with theta_i and the indices.
		"""
		xp = xp_of(theta_i, o, eta_i, eta_o)
		theta_o = xp.arccos(xp.clip(o[2], -1., 1.))
		return self.evaluate(theta_i, theta_o, xp.arctan2(o[1], o[0]), eta_i, eta_o)

	def pdf(self, theta_i, o, eta_i, eta_o=None):
		"""
		Density per solid angle with which sample_local draws the local direction o (3 by ...) for
		rays coming from the medium of index eta_i (towards eta_o, default the other index): visible
		normal h, then reflection with probability F(i.h) or refraction, times the Jacobian of o with
		respect to h. Directions sampled on the wrong side of the macro-surface (absorbed, weight 0)
		are not counted.
		"""
		xp = xp_of(theta_i, o, eta_i, eta_o)
		eta_o = self.other_index(eta_i) if eta_o is None else eta_o
		theta_i, eta_i, eta_o, _ = xp.broadcast_arrays(xp.asarray(theta_i, dtype=float), xp.asarray(eta_i, dtype=float),
			xp.asarray(eta_o, dtype=float), o[2])
		alpha = self.alphas(theta_i)
		cos_i = xp.cos(theta_i)
		i = xp.stack([xp.sin(theta_i), xp.zeros(theta_i.shape), cos_i])
		refl = o[2] > 0.
		h = xp.where(refl, i + o, -(eta_i*i + eta_o*o))
		h = h/xp.sqrt(xp.clip(xp.sum(h**2, axis=0), 1e-300, None))
		h = h*xp.where(h[2] < 0., -1., 1.)
		i_h, o_h = xp.sum(i*h, axis=0), xp.sum(o*h, axis=0)
		ac_i = xp.clip(cos_i, 1e-300, None)
		p_h = self.G1(ac_i, alpha)*xp.clip(i_h, 0., None)*self.D(h[2], alpha)/ac_i
		F = fresnel_dielectric(xp.clip(i_h, 0., 1.), eta_i, eta_o)
		jac_r = 1./(4.*xp.clip(xp.abs(o_h), 1e-300, None))
		den = (eta_i*i_h + eta_o*o_h)**2
		jac_t = eta_o**2*xp.abs(o_h)/xp.clip(den, 1e-300, None)
		p = xp.where(refl, F*p_h*jac_r, xp.where((i_h > 0.) & (o_h < 0.), (1. - F)*p_h*jac_t, 0.))
		return xp.where((cos_i > 0.) & (o[2] != 0.), p, 0.)

	def sample_local(self, w_i, eta_i, eta_o):
		"""
		Sampled outgoing directions (local frame, z towards the incident side), weights (power) and
		transmission flags for local incoming directions w_i (3 by n, towards the source).
		"""
		xp = xp_of(w_i, eta_i, eta_o)
		nr = w_i.shape[1]
		cos_i = w_i[2]
		alpha = self.alphas(xp.arccos(xp.clip(cos_i, 0., 1.)))
		u = xp.random.uniform(size=(3, nr))
		h = self._ct.sample_visible_normals(w_i, alpha, u[0], u[1])
		c = xp.clip(xp.sum(w_i*h, axis=0), 0., 1.)
		F = fresnel_dielectric(c, eta_i, eta_o)
		refl = u[2] < F
		eta = eta_i/eta_o
		cos_t = xp.sqrt(xp.clip(1. - eta**2*(1. - c**2), 0., 1.))
		w_r = 2.*c*h - w_i
		w_t = -eta*w_i + (eta*c - cos_t)*h
		w_o = xp.where(refl, w_r, w_t)
		cos_o = w_o[2]
		ok = xp.where(refl, cos_o > 0., cos_o < 0.)
		ac_o = xp.where(ok, xp.abs(cos_o), 1.)
		if self.G == 'separable':
			g = self.G1(ac_o, alpha)
		else:
			L_i, L_o = self.Lambda(cos_i, alpha), self.Lambda(ac_o, alpha)
			g = (1. + L_i)/(1. + L_i + L_o)
		return w_o, xp.where(ok, g, 0.), ~refl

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

	@property
	def spectral(self):
		return self.wavelengths is not None

	@staticmethod
	def _far(o):
		"""Directions below the surface mirrored to the transmission table's hemisphere."""
		return xp_of(o).stack([o[0], o[1], -o[2]])

	def value(self, theta_i, o, wavelength=None):
		"""Reflection table above the surface, transmission table below."""
		return xp_of(o).where(o[2] > 0., self.reflection.value(theta_i, o, wavelength),
			self.transmission.value(theta_i, self._far(o), wavelength))

	def pdf(self, theta_i, o, wavelength=None, hyperspectral=False):
		"""
		Density of the sampled direction: the choice between the tables (expected over the node
		picked with interpolation='nodes') times the density of the table.
		"""
		mono = None if hyperspectral else wavelength
		R = self.reflection.sampled_total(theta_i, mono, hyperspectral)
		T = self.transmission.sampled_total(theta_i, mono, hyperspectral)
		total = R + T
		xp = xp_of(total, o)
		p_t = xp.where(total > 0., T/xp.where(total > 0., total, 1.), 0.)
		return xp.where(o[2] > 0., (1. - p_t)*self.reflection.pdf(theta_i, o, mono, hyperspectral),
			p_t*self.transmission.pdf(theta_i, self._far(o), mono, hyperspectral))

	def DHT(self, theta_i, wavelength=None):
		return self.transmission.DHR(theta_i, wavelength)

	def sample(self, hit, normals):
		xp = xp_of(hit.directions, normals)
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = xp.arccos(cos_i)
		R = self.reflection.sampled_DHR(hit, theta_i)
		T = self.transmission.sampled_DHR(hit, theta_i)
		total = R + T
		p_t = xp.where(total > 0., T/xp.where(total > 0., total, 1.), 0.)
		trans = xp.random.uniform(size=hit.n) < p_t
		poly = hit.hyperspectral and self.wavelengths is not None
		directions = xp.zeros((3, hit.n))
		weight = xp.zeros((len(hit.grid), hit.n)) if poly else xp.zeros(hit.n)
		for table, sel, p in ((self.reflection, ~trans, 1. - p_t), (self.transmission, trans, p_t)):
			if not sel.any():
				continue
			d, w = table.sample(hit.subset(sel), normals[:,sel])
			if table is self.transmission: # mirror through the tangent plane to the far side
				d = d - 2.*xp.sum(d*n[:,sel], axis=0)*n[:,sel]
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
	xp = xp_of(v, angle)
	axis = xp.asarray(axis, dtype=float).reshape((3,) + (1,)*(v.ndim - 1))
	c, s = xp.cos(angle), xp.sin(angle)
	cross = xp.array([axis[1]*v[2] - axis[2]*v[1], axis[2]*v[0] - axis[0]*v[2], axis[0]*v[1] - axis[1]*v[0]])
	return v*c + cross*s + axis*xp.sum(axis*v, axis=0)*(1. - c)

def merl_lookup(data, theta_i, theta_r, phi, channel='green'):
	"""
	MERL BRDF value (1/sr) in the BRDF angular convention of this module (phi from the direction towards
	the source, specular at pi); not measured = 0. channel - 'red', 'green', 'blue' or 'mean'.
	"""
	xp = xp_of(theta_i, theta_r, phi)
	theta_i, theta_r, phi = xp.broadcast_arrays(*[xp.asarray(a, dtype=float) for a in (theta_i, theta_r, phi)])
	w_i = xp.array([xp.sin(theta_i), xp.zeros(theta_i.shape), xp.cos(theta_i)])
	w_o = xp.array([xp.sin(theta_r)*xp.cos(phi), xp.sin(theta_r)*xp.sin(phi), xp.cos(theta_r)])
	h = w_i + w_o
	h = h/xp.sqrt(xp.clip(xp.sum(h**2, axis=0), 1e-300, None))
	theta_h = xp.arccos(xp.clip(h[2], -1., 1.))
	phi_h = xp.arctan2(h[1], h[0])
	d = _rotate(_rotate(w_i, (0., 0., 1.), -phi_h), (0., 1., 0.), -theta_h)
	theta_d = xp.arccos(xp.clip(d[2], -1., 1.))
	phi_d = xp.arctan2(d[1], d[0])
	phi_d = xp.where(phi_d < 0., phi_d + N.pi, phi_d)
	ih = xp.clip(xp.floor(xp.sqrt(xp.clip(theta_h/(N.pi/2.), 0., None))*90.).astype(int), 0, 89)
	ih = xp.where(theta_h <= 0., 0, ih)
	idd = xp.clip(xp.floor(theta_d/(N.pi/2.)*90.).astype(int), 0, 89)
	ip = xp.clip(xp.floor(phi_d/N.pi*180.).astype(int), 0, 179)
	chans = MERL_CHANNELS if channel == 'mean' else (channel,)
	out = 0.
	for c in chans:
		out = out + xp.clip(data[MERL_CHANNELS.index(c)][ih, idd, ip], 0., None)*MERL_SCALES[c]
	out = out/len(chans)
	return xp.where((theta_i <= N.pi/2.) & (theta_r <= N.pi/2.), out, 0.)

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
	xp_generic = True # evaluate runs on NumPy or CuPy arrays
	def __init__(self, filename=None, channel='green', data=None):
		self.data = read_merl(filename) if data is None else data
		self.channel = channel

	def evaluate(self, theta_i, theta_r, phi):
		xp = xp_of(theta_i, theta_r, phi)
		data = device_copy(self, 'data', self.data, xp)
		return (merl_lookup(data, theta_i, theta_r, phi, self.channel) + merl_lookup(data, theta_i, theta_r, -xp.asarray(phi), self.channel))/2.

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
	spectral = False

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
		xp = xp_of(theta_i)
		th = device_copy(self, 'thetas_i', self.thetas_i, xp)
		x = xp.clip(theta_i, self.thetas_i[0], self.thetas_i[-1])
		k = xp.clip(xp.searchsorted(th, x, side='right') - 1, 0, len(th) - 2)
		s = (x - th[k])/(th[k+1] - th[k])
		return k, s

	def sample(self, hit, normals):
		xp = xp_of(hit.directions, normals)
		t, b, n, cos_i = rf.local_frames(hit.directions, normals)
		theta_i = xp.arccos(cos_i)
		nr = hit.n
		k, s = self._node_mixture(theta_i)
		node = k + (xp.random.uniform(size=nr) < s)
		cell = xp.minimum(self._search(node, xp.random.uniform(size=nr)), self.Nu*self.Np - 1)
		iu, ip = cell//self.Np, cell % self.Np
		cos_edges, dcos = device_copy(self, 'cos_edges', self.cos_edges, xp), device_copy(self, 'dcos', self.dcos, xp)
		cos_h = cos_edges[iu] - xp.random.uniform(size=nr)*dcos[iu]
		sin_h = xp.sqrt(xp.clip(1. - cos_h**2, 0., None))
		ph = (ip + xp.random.uniform(size=nr))*self.dp
		ph = xp.where(xp.random.uniform(size=nr) < .5, ph, -ph)
		h = xp.array([sin_h*xp.cos(ph), sin_h*xp.sin(ph), cos_h])
		i = xp.array([xp.sin(theta_i), xp.zeros(nr), cos_i])
		c = xp.sum(i*h, axis=0)
		o = 2.*c*h - i
		ok = (c > 0.) & (o[2] > 0.)
		# density of the mixture of the two nodes at the sampled cell, per solid angle of o
		pdf_h = device_copy(self, 'pdf_h', self.pdf_h, xp)
		p_h = (1. - s)*pdf_h[k, cell] + s*pdf_h[k+1, cell]
		p_o = xp.where(ok, p_h/(4.*xp.where(ok, c, 1.)), 0.)
		theta_o = xp.arccos(xp.clip(o[2], -1., 1.))
		f = self.merl.evaluate(theta_i, theta_o, xp.arctan2(o[1], o[0]))
		weight = xp.where(ok & (p_o > 0.), f*xp.clip(o[2], 0., None)/xp.where(p_o > 0., p_o, 1.), 0.)
		return rf.to_global(t, b, n, o), weight

	def pdf(self, theta_i, o, wavelength=None, hyperspectral=False):
		"""Density per solid angle of the sampled local direction o (3 by n) (mixture of the two nodes)."""
		xp = xp_of(theta_i, o)
		theta_i = xp.atleast_1d(xp.asarray(theta_i, dtype=float))
		k, s = self._node_mixture(theta_i)
		i = xp.stack([xp.sin(theta_i), xp.zeros(len(theta_i)), xp.cos(theta_i)])
		h = i + o
		norm = xp.sqrt(xp.sum(h**2, axis=0))
		ok = (o[2] > 0.) & (i[2] > 0.) & (norm > 0.)
		h = h/xp.where(ok, norm, 1.)
		c = xp.sum(i*h, axis=0)
		ok &= c > 0.
		# cell of h: u = sqrt(theta_h/(pi/2)), |phi_h| in [0, pi]
		u = xp.sqrt(xp.arccos(xp.clip(h[2], -1., 1.))/(N.pi/2.))
		iu = xp.clip((u/self.du).astype(int), 0, self.Nu - 1)
		ip = xp.clip((xp.abs(xp.arctan2(h[1], h[0]))/self.dp).astype(int), 0, self.Np - 1)
		cell = iu*self.Np + ip
		pdf_h = device_copy(self, 'pdf_h', self.pdf_h, xp)
		p_h = (1. - s)*pdf_h[k, cell] + s*pdf_h[k+1, cell]
		return xp.where(ok, p_h/(4.*xp.where(ok, c, 1.)), 0.)

	def value(self, theta_i, o, wavelength=None):
		"""Measured BRDF at the local outgoing directions o, 0 below the surface."""
		xp = xp_of(theta_i, o)
		above = o[2] > 0.
		theta_o = xp.arccos(xp.clip(o[2], 0., 1.))
		return xp.where(above, self.merl.evaluate(theta_i, theta_o, xp.arctan2(o[1], o[0])), 0.)

	def _search(self, node, x):
		"""Cell index of each ray in its node's cumulative (vectorised over the nodes present)."""
		xp = xp_of(node, x)
		cdf = device_copy(self, 'cdf', self.cdf, xp)
		out = xp.empty(len(node), dtype=int)
		for q in to_numpy(xp.unique(node)):
			sel = node == q
			out[sel] = xp.searchsorted(cdf[q], x[sel])
		return out
