# Tests of the composable reflective optics (tracer.reflectance, optics_callables.Reflector) and of the
# BRDFs/BSDFs of tracer.brdf (Cook-Torrance, rough dielectric, tables, MERL files), for rays with one wavelength each and
# polychromatic rays. Uses the flat-surface helpers of test_optics_callables.

import unittest
import numpy as N
from scipy.interpolate import RegularGridInterpolator

from tracer import optics_callables as oc
from tracer import spectral
from tracer.reflectance import Angular, Spectral, SlopeError, SpecularDiffuse, Diffuse
import os, tempfile
from tracer.brdf import CookTorranceBRDF, BRDFTable, RoughDielectricBSDF, BSDFTable, fresnel_dielectric, read_merl, merl_lookup, MERLBRDF, MERLSampler
from ray_trace_utils.sampling import BDRF_distribution
from tests.test_optics_callables import incoming, hit, StubMaterial
from tests.test_polychromatic import poly
from tracer.sources import make_polychromatic

class LinearDispersion(object):
	"""Material with a refractive index varying linearly with wavelength, absorbing beyond 700 nm."""
	def m(self, wavelengths):
		wavelengths = N.asarray(wavelengths, dtype=float)
		return 1.4 + .2*(wavelengths - 400e-9)/600e-9 + .5j*(wavelengths > 700e-9)

def run(opt, thetas, **props):
	bund = incoming(thetas, **props)[0]
	gm, sel = hit(bund)
	return bund, opt(gm, bund, sel)

def theta_r(out):
	return N.arccos(N.clip(out.get_directions()[2], -1., 1.))

class BRDFTestCase(unittest.TestCase):
	def setUp(self):
		N.random.seed(12)

	def assert_mean(self, samples, expected, sigmas=4.):
		"""The mean of samples is expected within sigmas standard errors (or exactly if no spread)."""
		se = N.std(samples)/N.sqrt(len(samples))
		self.assertLessEqual(abs(N.mean(samples) - expected), sigmas*se + 1e-12*abs(expected) + 1e-15,
			'mean %g, expected %g (standard error %g)' % (N.mean(samples), expected, se))

class TestReflector(BRDFTestCase):
	def test_presets_are_reflectors(self):
		"""A preset gives the same rays as the Reflector composed with the same parts."""
		thetas = N.linspace(0., 1.4, 200)
		pairs = [
			(oc.Lambertian(.2, ang_var='absorptance', IAM=.16), oc.Reflector(Angular(.2, IAM=.16), Diffuse())),
			(oc.RealReflective(.1, 2e-3), oc.Reflector(.1, normals=SlopeError(2e-3))),
			(oc.LambertianSpecular(.1, .7), oc.Reflector(.1, SpecularDiffuse(.7))),
			(oc.Reflective_spectral(N.r_[.1, .5], N.r_[400e-9, 1000e-9]), oc.Reflector(Spectral(N.r_[400e-9, 1000e-9], N.r_[.1, .5]))),
		]
		wl = N.linspace(400e-9, 1000e-9, 200)
		for preset, composed in pairs:
			with self.subTest(preset=type(preset).__name__):
				outs = []
				for opt in (preset, composed):
					N.random.seed(3)
					outs.append(run(opt, thetas, wavelengths=wl)[1])
				N.testing.assert_array_equal(outs[0].get_directions(), outs[1].get_directions())
				N.testing.assert_array_equal(outs[0].get_energy(), outs[1].get_energy())

	def test_accountant_classes(self):
		for name in ('ReflectorReceiver', 'ReflectorPolychromaticAbsorber', 'CookTorranceDetector',
				'CookTorrancePolychromaticAbsorber', 'TabulatedBRDFReceiver', 'LambertianReceiver'):
			self.assertTrue(hasattr(oc, name), name)

	def test_one_sided(self):
		bund_up = incoming(N.full(3, .3))[0]
		bund_down = incoming(N.full(3, .3), from_below=True)[0]
		for bund, expected in ((bund_up, .9), (bund_down, 0.)):
			gm, sel = hit(bund)
			out = oc.Reflector(.1, one_sided=True)(gm, bund, sel)
			N.testing.assert_allclose(out.get_energy(), expected)

	def test_slope_errors_do_not_modify_geometry(self):
		bund = incoming(N.full(100, .3), ref_index=N.ones(100))[0]
		gm, sel = hit(bund)
		normals = gm.get_normals().copy()
		oc.RefractiveHomogenous(1., 1.5, sigma=1e-2)(gm, bund, sel)
		oc.RealReflective(0., 1e-2)(gm, bund, sel)
		N.testing.assert_array_equal(gm.get_normals(), normals)

	def test_wavelength_dependent_part_needs_wavelengths(self):
		with self.assertRaises(ValueError):
			run(oc.Reflector(Spectral(N.r_[400e-9, 1000e-9], N.r_[.1, .5])), N.zeros(2))

class TestCookTorrance(BRDFTestCase):
	n = 40000

	def test_reflectance_matches_quadrature(self):
		for G in ('separable', 'height-correlated'):
			ct = CookTorranceBRDF(m=1.5, alpha=.3, R_lam=.05, G=G)
			for th in (0., .6, 1.2):
				with self.subTest(G=G, theta=th):
					bund, out = run(oc.Reflector(distribution=ct), N.full(self.n, th))
					self.assert_mean(out.get_energy(), ct.DHR(th))

	def test_angular_distribution(self):
		"""Reflected energy in bins of theta_r matches the quadrature of f cos over the bins."""
		ct = CookTorranceBRDF(m=1.5+.1j, alpha=.25)
		th_i = .7
		bund, out = run(oc.Reflector(distribution=ct), N.full(4*self.n, th_i))
		edges = N.linspace(0., N.pi/2., 7)
		t = theta_r(out)
		e = out.get_energy()
		x, w = N.polynomial.legendre.leggauss(200)
		ph = N.pi/2.*(x + 1.); wph = N.pi/2.*w
		for a, b in zip(edges[:-1], edges[1:]):
			th = (b - a)/2.*x + (a + b)/2.; wth = (b - a)/2.*w
			expected = 2.*N.sum(ct.evaluate(th_i, th[:,None], ph[None,:])*(N.cos(th)*N.sin(th)*wth)[:,None]*wph[None,:])
			self.assert_mean(e*((t >= a) & (t < b)), expected)

	def test_reciprocity(self):
		ct = CookTorranceBRDF(m=1.5+.2j, alpha=.2, R_lam=.01)
		a, b, phi = N.r_[.1, .5, 1.], N.r_[.7, .2, 1.3], N.r_[.3, 2., 3.1]
		N.testing.assert_allclose(ct.evaluate(a, b, phi), ct.evaluate(b, a, phi))

	def test_alpha_function_of_incidence(self):
		ct = CookTorranceBRDF(m=1.5, alpha=lambda th: .1 + .2*th)
		for th in (.2, 1.):
			bund, out = run(oc.Reflector(distribution=ct), N.full(self.n, th))
			self.assert_mean(out.get_energy(), ct.DHR(th))

	def test_wavelength_per_ray(self):
		ct = CookTorranceBRDF(material=LinearDispersion(), alpha=.3, R_lam=.02)
		for wl in (450e-9, 900e-9):
			bund, out = run(oc.Reflector(distribution=ct), N.full(self.n, .5), wavelengths=N.full(self.n, wl))
			self.assert_mean(out.get_energy(), ct.DHR(.5, wl))

	def test_polychromatic(self):
		ct = CookTorranceBRDF(material=LinearDispersion(), alpha=.3, R_lam=.02)
		bund = poly(N.full(self.n, .5), grid=N.linspace(400e-9, 1000e-9, 7), shape=N.ones(7))[0]
		gm, sel = hit(bund)
		out = oc.CookTorrancePolychromaticAbsorber(material=LinearDispersion(), alpha=.3, R_lam=.02)
		outg = out(gm, bund, sel)
		N.testing.assert_allclose(outg.get_energy(), spectral.integrate(outg.get_spectra(), outg.spectral_grid))
		incident = spectral.resample(bund.get_spectra(), bund.spectral_grid, outg.spectral_grid)
		for i, wl in enumerate(outg.spectral_grid):
			self.assert_mean(outg.get_spectra()[i]/incident[i], ct.DHR(.5, wl))
		grid, absorbed = out.get_all_hits()[0]
		N.testing.assert_allclose(spectral.integrate(absorbed, grid) + outg.get_energy(), bund.get_energy())

class TestBRDFTable(BRDFTestCase):
	n = 40000
	options = [dict(interpolation=i, theta_sampling=t) for i in ('exact', 'nodes') for t in ('newton', 'linear')]

	def lambertian(self, rho=.5, phis=N.linspace(0., N.pi, 13), **kw):
		ti, tr = N.linspace(0., 1.4, 5), N.linspace(0., N.pi/2., 10)
		return BRDFTable(ti, tr, phis, N.full((len(ti), len(tr), len(phis)), rho/N.pi), **kw)

	def test_lambertian(self):
		for opts in self.options:
			for phis in (N.linspace(0., N.pi, 13), N.linspace(0., 2.*N.pi, 25)):
				with self.subTest(phis=phis[-1], **opts):
					tab = self.lambertian(phis=phis, **opts)
					self.assertAlmostEqual(tab.DHR(.3), .5)
					bund, out = run(oc.Reflector(distribution=tab), N.full(self.n, .3))
					self.assert_mean(out.get_energy(), .5)
					if opts['theta_sampling'] == 'newton':
						N.testing.assert_allclose(out.get_energy(), .5)
					# cosine distribution: mean cos(theta_r) = 2/3, azimuth uniform
					cz = out.get_directions()[2]
					self.assert_mean(cz*out.get_energy()/.5, 2./3.)
					self.assert_mean(out.get_directions()[1]*out.get_energy(), 0.)

	def test_table_of_cook_torrance(self):
		"""The tabulated model converges to the model: DHR within the interpolation error."""
		ct = CookTorranceBRDF(m=1.5, alpha=.4, R_lam=.05)
		tab = BRDFTable.from_model(ct, N.linspace(0., 1.4, 15), N.linspace(0., N.pi/2., 91), N.linspace(0., N.pi, 91))
		for th in (0., .4, 1.):
			self.assertAlmostEqual(tab.DHR(th), ct.DHR(th), delta=2e-3*ct.DHR(th))

	def test_exact_weights(self):
		"""A coarse table as the sampling density only: the mean weight is the model's DHR, not the table's."""
		ct = CookTorranceBRDF(m=.4 + 2.5j, alpha=.15)
		grid = N.radians(N.arange(0., 85.1, 10.)), N.radians(N.arange(0., 90.1, 5.)), N.radians(N.arange(0., 180.1, 10.))
		for opts in ({}, dict(interpolation='nodes', theta_sampling='linear')):
			tab = BRDFTable.from_model(ct, *grid, exact_weights=True, **opts)
			th = N.radians(80.)
			self.assertGreater(tab.DHR(th), 1.3*ct.DHR(th)) # the table itself overestimates by 45%
			bund, out = run(oc.TabulatedBRDF(table=tab), N.full(100000, th))
			self.assert_mean(out.get_energy(), ct.DHR(th, n_theta=1000, n_phi=1000))

	def test_exact_weights_polychromatic(self):
		"""Grey proposal, dispersive target: each grid wavelength gets the model's own DHR."""
		gold = CookTorranceBRDF(material=LinearDispersion(), alpha=.3)
		grey = CookTorranceBRDF(m=1.6 + .2j, alpha=.3)
		tab = BRDFTable.from_model(grey, N.linspace(0., 1.4, 8), N.linspace(0., N.pi/2., 31), N.linspace(0., N.pi, 31), exact_brdf=gold)
		bund = poly(N.full(50000, .6))[0]
		gm, sel = hit(bund)
		out = oc.TabulatedBRDF(table=tab)(gm, bund, sel)
		lit = bund.get_spectra()[:,0] > 0.
		W = out.get_spectra()[lit]/bund.get_spectra()[lit]
		for l, w in zip(bund.spectral_grid[lit], W):
			self.assert_mean(w, gold.DHR(.6, wavelength=l))

	@staticmethod
	def lobe(theta_i, theta_r, phi):
		"""A user BRDF as a plain function: Gaussian lobe around the mirror direction + diffuse part."""
		d2 = (theta_r - theta_i)**2 + (N.sin(theta_r)*(N.pi - phi))**2
		return .6/N.pi*N.exp(-d2/(2.*.08**2))/.08**2*.05 + .05/N.pi

	@staticmethod
	def quadrature_DHR(f, theta_i, n=600):
		x, w = N.polynomial.legendre.leggauss(n)
		th, wth = (x + 1.)*N.pi/4., w*N.pi/4.
		ph, wph = (x + 1.)*N.pi/2., w*N.pi/2.
		return 2.*N.sum(f(theta_i, th[:,None], ph[None,:])*(N.cos(th)*N.sin(th)*wth)[:,None]*wph[None,:])

	def test_exact_weights_any_function(self):
		"""A plain function as exact_brdf: the mean weight is its own DHR whatever the (coarse) table."""
		grid = N.radians(N.arange(0., 85.1, 10.)), N.radians(N.arange(0., 90.1, 10.)), N.radians(N.arange(0., 180.1, 20.))
		tab = BRDFTable.from_model(self.lobe, *grid, exact_weights=True)
		for th in (.3, 1.):
			bund, out = run(oc.TabulatedBRDF(table=tab), N.full(100000, th))
			self.assert_mean(out.get_energy(), self.quadrature_DHR(self.lobe, th))

	def test_exact_weights_spectral_function(self):
		"""A function with a wavelength parameter gets each grid wavelength (polychromatic rays)."""
		rho = lambda wl: .3 + .5*(wl - 400e-9)/600e-9
		spectral = lambda theta_i, theta_r, phi, wavelength: rho(wavelength)*self.lobe(theta_i, theta_r, phi)
		grid = N.linspace(0., 1.4, 8), N.linspace(0., N.pi/2., 31), N.linspace(0., N.pi, 31)
		tab = BRDFTable.from_model(self.lobe, *grid, exact_brdf=spectral) # grey table, spectral weights
		bund = poly(N.full(50000, .6))[0]
		gm, sel = hit(bund)
		out = oc.TabulatedBRDF(table=tab)(gm, bund, sel)
		lit = bund.get_spectra()[:,0] > 0.
		W = out.get_spectra()[lit]/bund.get_spectra()[lit]
		grey = self.quadrature_DHR(self.lobe, .6)
		for l, w in zip(bund.spectral_grid[lit], W):
			self.assert_mean(w, rho(l)*grey)

	@staticmethod
	def table_bin_reflectance(tab, th_i, a, b):
		"""Integral of f cos sin over theta_r in [a, b] (on nodes) and all azimuths, by Gauss quadrature
		per table segment (exact up to the smoothness of cos sin), with tab.evaluate."""
		x, w = N.polynomial.legendre.leggauss(8)
		tr, ph = tab.thetas_r, tab.phis
		total = 0.
		for t0, t1 in zip(tr[:-1], tr[1:]):
			if t0 < a - 1e-12 or t1 > b + 1e-12:
				continue
			th = (t1 - t0)/2.*x + (t0 + t1)/2.; wth = (t1 - t0)/2.*w
			for p0, p1 in zip(ph[:-1], ph[1:]):
				phi = (p1 - p0)/2.*x + (p0 + p1)/2.; wph = (p1 - p0)/2.*w
				f = tab.evaluate(th_i, th[:,None], phi[None,:])
				total += N.sum(f*(N.cos(th)*N.sin(th)*wth)[:,None]*wph[None,:])
		return tab.mirror*total

	def test_sampled_distribution_matches_table(self):
		"""Energy reflected in theta_r bins equals the integral of the interpolated table over the bins."""
		ct = CookTorranceBRDF(m=1.5, alpha=.3, R_lam=.02)
		ti, tr, ph = N.linspace(0., 1.4, 8), N.linspace(0., N.pi/2., 31), N.linspace(0., N.pi, 31)
		edges = tr[::5]
		th_i = .55 # between nodes
		expected = [self.table_bin_reflectance(BRDFTable.from_model(ct, ti, tr, ph), th_i, a, b) for a, b in zip(edges[:-1], edges[1:])]
		for opts in self.options:
			with self.subTest(**opts):
				tab = BRDFTable.from_model(ct, ti, tr, ph, **opts)
				self.assertAlmostEqual(sum(expected), tab.DHR(th_i), delta=1e-6)
				bund, out = run(oc.Reflector(distribution=tab), N.full(4*self.n, th_i))
				t = theta_r(out)
				for (a, b), e in zip(zip(edges[:-1], edges[1:]), expected):
					self.assert_mean(out.get_energy()*((t >= a) & (t < b)), e)

	def spectral_table(self, **kw):
		ct = CookTorranceBRDF(material=LinearDispersion(), alpha=.3, R_lam=.02)
		wl = N.linspace(400e-9, 1000e-9, 4)
		return BRDFTable.from_model(ct, N.linspace(0., 1.4, 8), N.linspace(0., N.pi/2., 31), N.linspace(0., N.pi, 31), wl, **kw)

	def test_wavelength_per_ray(self):
		for interp in ('exact', 'nodes'):
			tab = self.spectral_table(interpolation=interp, theta_sampling='newton')
			for wl in (450e-9, 800e-9):
				with self.subTest(interpolation=interp, wl=wl):
					bund, out = run(oc.Reflector(distribution=tab), N.full(self.n, .55), wavelengths=N.full(self.n, wl))
					self.assert_mean(out.get_energy(), tab.DHR(.55, wl))
					if interp == 'exact':
						N.testing.assert_allclose(out.get_energy(), tab.DHR(.55, wl))

	def test_polychromatic_proxies(self):
		grid = N.linspace(400e-9, 1000e-9, 13)
		for proxy in ('mean', 'incident', N.r_[0., 1., 1., 0.], (grid, N.linspace(1., 2., 13))):
			tab = self.spectral_table(proxy=proxy)
			with self.subTest(proxy=str(proxy)):
				bund = poly(N.full(self.n, .55), grid=grid, shape=N.ones(13))[0]
				gm, sel = hit(bund)
				out = oc.Reflector(distribution=tab)(gm, bund, sel)
				N.testing.assert_allclose(out.get_energy(), spectral.integrate(out.get_spectra(), out.spectral_grid))
				incident = spectral.resample(bund.get_spectra(), bund.spectral_grid, out.spectral_grid)
				for i, wl in enumerate(out.spectral_grid):
					self.assert_mean(out.get_spectra()[i]/incident[i], tab.DHR(.55, wl))

	def test_incident_cache(self):
		"""Rays sharing a spectrum use one cached blended table; with more distinct spectra than the cache,
		each ray samples one table wavelength (mixture): the same proxy, so with 'newton' every ray reflects
		the DHR of its blend either way."""
		grid = N.linspace(400e-9, 1000e-9, 13)
		shapes = (N.linspace(1., 3., 13), N.linspace(3., 1., 13))
		outs = []
		for cache in (16, 0): # 0: one table wavelength sampled per ray
			tab = self.spectral_table(proxy='incident', incident_cache=cache, theta_sampling='newton')
			N.random.seed(3)
			bund = poly(N.full(2000, .55), grid=grid, shape=shapes[0])[0]
			spectra = bund.get_spectra()
			spectra[:,1000:] = spectra[:,1000:]*shapes[1][:,None]/shapes[0][:,None]
			bund.set_spectra(spectra)
			bund.set_energy(spectral.integrate(spectra, grid))
			gm, sel = hit(bund)
			outs.append(oc.Reflector(distribution=tab)(gm, bund, sel))
			if cache:
				self.assertEqual(len(tab._cache), 2)
		N.testing.assert_allclose(outs[0].get_energy(), outs[1].get_energy(), rtol=1e-7)

	def test_source_mixture(self):
		"""Source-mean mixture: unbiased; with eps = 0, rays carrying their source's spectrum are sampled
		as with proxy=(wavelengths, spectrum)."""
		grid = N.linspace(400e-9, 1000e-9, 13)
		shape = N.exp(-.5*((grid - 500e-9)/60e-9)**2) + .05
		ref = self.spectral_table(proxy='incident', theta_sampling='newton')
		N.random.seed(4)
		bund = poly(N.full(4000, .55), grid=grid, shape=shape)[0]
		gm, sel = hit(bund)
		expected = oc.Reflector(distribution=ref)(gm, bund, sel).get_energy() # DHR of the blend, every ray
		for proxy in ({'sources': {7: (grid, shape)}}, {'sources': {7: (grid, shape)}, 'eps': 0., 'eps_min': 0.}):
			with self.subTest(proxy=proxy):
				tab = self.spectral_table(proxy=proxy, theta_sampling='newton')
				N.random.seed(5)
				bund = poly(N.full(self.n, .55), grid=grid, shape=shape)[0]
				make_polychromatic(bund, grid, shape, source_id=7)
				gm, sel = hit(bund)
				out = oc.Reflector(distribution=tab)(gm, bund, sel)
				self.assert_mean(out.get_energy(), expected[0])
				if proxy.get('eps') == 0.:
					self.assertLess(out.get_energy().std()/out.get_energy().mean(), 1e-3)

	def test_incident_energy_exact(self):
		"""'incident': every ray reflects the DHR of its blend whatever the direction drawn (exact with
		'newton'); 'mean' does not when the lobe changes with wavelength."""
		ti, tr, ph = N.linspace(0., 1.4, 8), N.linspace(0., N.pi/2., 31), N.linspace(0., N.pi, 31)
		TI, TR, PH = N.meshgrid(ti, tr, ph, indexing='ij')
		f = N.stack([CookTorranceBRDF(m=.4 + 2.5j, alpha=a).evaluate(TI, TR, PH) for a in (.4, .2, .1, .05)], axis=-1)
		grid = N.linspace(400e-9, 1000e-9, 13)
		shape = N.exp(-.5*((grid - 500e-9)/60e-9)**2)
		for proxy in ('incident', 'mean'):
			with self.subTest(proxy=proxy):
				tab = BRDFTable(ti, tr, ph, f, N.linspace(400e-9, 1000e-9, 4), proxy=proxy, theta_sampling='newton')
				N.random.seed(2)
				bund = poly(N.full(4000, .55), grid=grid, shape=shape)[0]
				gm, sel = hit(bund)
				ratio = oc.Reflector(distribution=tab)(gm, bund, sel).get_energy()/bund.get_energy()
				if proxy == 'incident':
					N.testing.assert_allclose(ratio, ratio[0], rtol=1e-6)
				else:
					self.assertGreater(ratio.std()/ratio.mean(), .05)

	def test_from_columns(self):
		tab = self.lambertian()
		TI, TR, PH = N.meshgrid(tab.thetas_i, tab.thetas_r, tab.phis, indexing='ij')
		order = N.random.permutation(TI.size)
		cols = [N.degrees(X.ravel()[order]) for X in (TI, TR, PH)]
		tab2 = BRDFTable.from_columns(*cols, tab.f[:,0].ravel()[order], degrees=True)
		N.testing.assert_allclose(tab2.f, tab.f)
		with self.assertRaises(ValueError):
			BRDFTable.from_columns(*[c[1:] for c in cols], tab.f[:,0].ravel()[order][1:], degrees=True)

	def test_invalid_tables(self):
		tr, ph = N.linspace(0., N.pi/2., 5), N.linspace(0., N.pi, 5)
		f = N.ones((2, 5, 5))
		for args in ((N.r_[0., 1.], tr[:-1], ph, f[:,:-1]), (N.r_[0., 1.], tr, ph[:-1], f[:,:,:-1]), (N.r_[0., 1.], tr, ph, -f)):
			with self.assertRaises(ValueError):
				BRDFTable(*args)

class TestRoughDielectric(BRDFTestCase):
	def test_fresnel(self):
		from tracer import optics
		th = N.linspace(0., 1.5, 20)
		dirs = N.array([N.sin(th), N.zeros(20), -N.cos(th)])
		normals = N.tile([[0.], [0.], [1.]], (1, 20))
		N.testing.assert_allclose(fresnel_dielectric(N.cos(th), 1., 1.5), optics.fresnel(dirs, normals, N.ones(20), N.full(20, 1.5)), atol=1e-12)
		self.assertEqual(fresnel_dielectric(N.cos(.9), 1.5, 1.), 1.) # beyond the critical angle

	def test_power_normalisation(self):
		"""Nearly smooth interface: the BSDF integrates to the Fresnel reflectance and 1 - R."""
		for n1, n2, th in ((1., 1.5, .5), (1.5, 1., .3)):
			R, T = RoughDielectricBSDF(n1, n2, alpha=.01).DHR_DHT(th, eta_i=n1, n_theta=2000, n_phi=1000)
			F = fresnel_dielectric(N.cos(th), n1, n2)
			self.assertAlmostEqual(R, F, delta=2e-3)
			self.assertAlmostEqual(T, 1. - F, delta=2e-3)

	def test_optics_against_quadrature(self):
		for n1, n2, th in ((1., 1.5, .4), (1.5, 1., .6)):
			m = RoughDielectricBSDF(n1, n2, alpha=.3)
			R, T = m.DHR_DHT(th, eta_i=n1, n_theta=600, n_phi=600)
			bund, out = run(oc.RoughRefractiveHomogenous(n1, n2, alpha=.3), N.full(200000, th), ref_index=N.full(200000, n1))
			e, up = out.get_energy(), out.get_directions()[2] > 0.
			self.assert_mean(N.where(up, e, 0.), R)
			self.assert_mean(N.where(~up, e, 0.), T)
			live = e > 0.
			index = out.get_ref_index()
			self.assertTrue(N.all(index[live & up] == n1) and N.all(index[live & ~up] == n2))

	def test_smooth_limit(self):
		bund, out = run(oc.RoughRefractiveHomogenous(1., 1.5, alpha=1e-5), N.full(50000, .7), ref_index=N.ones(50000))
		d = out.get_directions()
		refr = d[2] < 0.
		sin_t = N.hypot(d[0], d[1])[refr]
		self.assertAlmostEqual(N.median(sin_t), N.sin(.7)/1.5, delta=1e-5) # Snell (GGX tails: a few rays deviate more)
		self.assertGreater(N.mean(N.abs(sin_t - N.sin(.7)/1.5) < 1e-3), .99)
		self.assertAlmostEqual(refr.mean(), 1. - fresnel_dielectric(N.cos(.7), 1., 1.5), delta=.01)

	def test_polychromatic(self):
		bund = poly(N.full(20000, .5), ref_index=N.ones(20000))[0]
		gm, sel = hit(bund)
		out = oc.RoughRefractiveHomogenous(1., 1.5, alpha=.2)(gm, bund, sel)
		e_in, e_out = bund.get_spectra(), out.get_spectra()
		lit = N.all(e_in > 0., axis=1)
		scale = e_out[lit]/e_in[lit]
		N.testing.assert_allclose(scale, N.broadcast_to(scale[:1], scale.shape), rtol=1e-12) # weight independent of wavelength

class TestBSDFTable(BRDFTestCase):
	def test_lambertian_sheet(self):
		"""Thin sheet: Lambertian reflection 0.3 and Lambertian transmission 0.5."""
		ti, tr, ph = N.linspace(0., 1.4, 6), N.linspace(0., N.pi/2., 10), N.linspace(0., N.pi, 7)
		R = BRDFTable(ti, tr, ph, N.full((6, 10, 7), .3/N.pi), theta_sampling='newton')
		T = BRDFTable(ti, tr, ph, N.full((6, 10, 7), .5/N.pi), theta_sampling='newton')
		bund, out = run(oc.TabulatedBSDF(R, T), N.full(100000, .6))
		e, d = out.get_energy(), out.get_directions()
		N.testing.assert_allclose(e, .8, rtol=1e-9) # weight DHR + DHT on every ray
		self.assertAlmostEqual((d[2] < 0.).mean(), .5/.8, delta=.01)
		self.assert_mean(N.abs(d[2]), 2./3.) # cosine distribution on both sides

	def test_lambertian_sheet_linear(self):
		"""Default theta_sampling ('linear'): unbiased, weights within 1% of DHR + DHT for these steps."""
		ti, tr, ph = N.linspace(0., 1.4, 6), N.linspace(0., N.pi/2., 10), N.linspace(0., N.pi, 7)
		bund, out = run(oc.TabulatedBSDF(BRDFTable(ti, tr, ph, N.full((6, 10, 7), .3/N.pi)), BRDFTable(ti, tr, ph, N.full((6, 10, 7), .5/N.pi))), N.full(100000, .6))
		e = out.get_energy()
		self.assert_mean(e, .8)
		self.assertLess(e.std()/e.mean(), .01)

	def test_table_of_rough_dielectric(self):
		m = RoughDielectricBSDF(1., 1.5, alpha=.4)
		tab = BSDFTable.from_model(m, N.radians(N.arange(0., 85.1, 5.)), N.radians(N.arange(0., 90.1, 2.)), N.radians(N.arange(0., 180.1, 4.)),
			theta_sampling='newton')
		R, T = m.DHR_DHT(.5)
		self.assertAlmostEqual(tab.DHR(.5), R, delta=.01*R)
		self.assertAlmostEqual(tab.DHT(.5), T, delta=.005*T)
		bund, out = run(oc.TabulatedBSDF(table=tab), N.full(50000, .5))
		e, d = out.get_energy(), out.get_directions()
		N.testing.assert_allclose(e, tab.DHR(.5) + tab.DHT(.5), rtol=1e-9)
		# transmitted lobe: same mean direction as the analytic model's
		bund, ref = run(oc.RoughRefractiveHomogenous(1., 1.5, alpha=.4), N.full(50000, .5), ref_index=N.ones(50000))
		for o in (out, ref):
			dd, ee = o.get_directions(), o.get_energy()
			refr = dd[2] < 0.
			o.mean_dir = N.sum(dd[:, refr]*ee[refr], axis=1)/N.sum(ee[refr])
		N.testing.assert_allclose(out.mean_dir, ref.mean_dir, atol=.01)

	def test_exact_weights(self):
		"""Coarse tables of a rough dielectric as sampling densities: R and T of the model itself."""
		m = RoughDielectricBSDF(1., 1.5, alpha=.3)
		grid = N.radians(N.arange(0., 85.1, 10.)), N.radians(N.arange(0., 90.1, 5.)), N.radians(N.arange(0., 180.1, 10.))
		tab = BSDFTable.from_model(m, *grid, exact_weights=True)
		R, T = m.DHR_DHT(.2, n_theta=600, n_phi=600)
		bund, out = run(oc.TabulatedBSDF(table=tab), N.full(100000, .2))
		e, up = out.get_energy(), out.get_directions()[2] > 0.
		self.assert_mean(N.where(up, e, 0.), R)
		self.assert_mean(N.where(~up, e, 0.), T)

class TestMERL(BRDFTestCase):
	def test_constant_file(self):
		"""A MERL file of constant raw value v gives f = v*scale everywhere it is measured."""
		raw = N.full((3, 90, 90, 180), 300.)
		raw[:, 0, 0, 0] = -1. # not measured
		fn = os.path.join(tempfile.mkdtemp(), 'const.binary')
		with open(fn, 'wb') as fh:
			N.array([90, 90, 180], dtype='<i4').tofile(fh)
			raw.astype('<f8').tofile(fh)
		data = read_merl(fn)
		f = merl_lookup(data, .4, N.linspace(.1, 1.4, 7), N.linspace(0., 3., 7))
		N.testing.assert_allclose(f, 300./1500.*1.15)
		self.assertEqual(merl_lookup(data, 0., 0., 0.), 0.)
		tab = BRDFTable.from_merl(fn, N.linspace(0., 1.4, 4), N.linspace(0., N.pi/2., 10), N.linspace(0., N.pi, 7), channel='red')
		self.assertAlmostEqual(tab.DHR(.7), N.pi*300./1500., delta=1e-3)

	def lobe_file(self):
		"""A MERL file depending on theta_h only: a peak in the first bins plus a constant part."""
		uh = (N.arange(90) + .5)/90.
		raw = 30. + 3e5*N.exp(-(uh/.08)**2)
		raw = N.broadcast_to(raw[None,:,None,None], (3, 90, 90, 180)).copy()
		fn = os.path.join(tempfile.mkdtemp(), 'lobe.binary')
		with open(fn, 'wb') as fh:
			N.array([90, 90, 180], dtype='<i4').tofile(fh)
			raw.astype('<f8').tofile(fh)
		return fn

	def lobe_dhr(self, merl, theta_i):
		"""DHR by quadrature over half vectors, with Gauss points inside each theta_h bin of the file."""
		xs, ws = N.polynomial.legendre.leggauss(8)
		u = (N.arange(90)[:,None] + (xs[None,:] + 1.)/2.).ravel()/90.
		wu = N.tile(ws/2./90., 90)
		ph, wph = N.polynomial.legendre.leggauss(400)
		ph, wph = N.pi/2.*(ph + 1.), N.pi/2.*wph
		th = N.pi/2.*u**2
		T, P = N.meshgrid(th, ph, indexing='ij')
		h = N.array([N.sin(T)*N.cos(P), N.sin(T)*N.sin(P), N.cos(T)])
		i = N.array([N.sin(theta_i), 0., N.cos(theta_i)])
		c = N.tensordot(i, h, axes=1)
		o = 2.*c*h - i[:,None,None]
		f = merl.evaluate(N.full(T.shape, theta_i), N.arccos(N.clip(o[2], -1., 1.)), N.arctan2(o[1], o[0]))
		g = N.where((c > 0.) & (o[2] > 0.), f*o[2]*4.*c, 0.)
		return N.sum(g*(wu*N.sin(th)*N.pi*u)[:,None]*wph[None,:])*2.

	def test_exact_weights(self):
		"""MERLSampler and tables with exact weights (any grid) give the DHR of the data itself."""
		fn = self.lobe_file()
		merl = MERLBRDF(fn)
		dists = (MERLSampler(fn, theta_i_step=N.radians(5.)),
			BRDFTable.from_merl(fn, N.radians(N.arange(0., 90., 15.)), N.radians(N.arange(0., 90.1, 10.)), N.radians(N.arange(0., 180.1, 30.)), exact_weights=True))
		for theta_i in N.radians([0., 22.5, 60., 80.]):
			ref = self.lobe_dhr(merl, theta_i)
			for d in dists:
				bund = incoming(N.full(100000, theta_i))[0]
				gm, sel = hit(bund)
				w = oc.TabulatedBRDF(table=d)(gm, bund, sel).get_energy()/bund.get_energy()
				self.assert_mean(w, ref)

	def test_sampler_follows_data(self):
		"""The data's own cells as proposal: small weight spread at a node, even for the sharp lobe."""
		fn = self.lobe_file()
		bund = incoming(N.full(100000, N.radians(30.)))[0]
		gm, sel = hit(bund)
		w = oc.TabulatedBRDF(table=MERLSampler(fn))(gm, bund, sel).get_energy()/bund.get_energy()
		self.assertLess(N.std(w)/N.mean(w), .05)

	def test_sampler_horizon_cells(self):
		"""
		Constant BRDF 1/pi: DHR 1 at grazing incidence, with no large weights. Cells crossed by the horizon
		must keep their share of the density (evaluated at their centre only, they were starved: weights
		up to 26 times the mean and a bias of -2e-4).
		"""
		smp = MERLSampler(data=N.full((3, 90, 90, 180), 1500./N.pi), channel='red', theta_i_step=N.radians(5.))
		for theta_i in N.radians([10., 80.]):
			bund = incoming(N.full(200000, theta_i))[0]
			gm, sel = hit(bund)
			w = oc.TabulatedBRDF(table=smp)(gm, bund, sel).get_energy()/bund.get_energy()
			self.assert_mean(w, 1.)
			self.assertLess(w.max(), 5.)

class TestBDRFDistribution(BRDFTestCase):
	def test_lambertian(self):
		th, ph = N.linspace(0., N.pi/2., 10), N.linspace(0., 2.*N.pi, 13)
		d = BDRF_distribution(RegularGridInterpolator((th, N.r_[0., 1.], th, ph), N.full((10, 2, 10, 13), .5/N.pi)))
		self.assertAlmostEqual(d.DHR(.3, 0.), .5)
		t, p, w = d.sample(.3, 0., 100000)
		self.assert_mean(w, 1.)
		self.assert_mean(N.cos(t)*w, 2./3.)

if __name__ == '__main__':
	unittest.main()
