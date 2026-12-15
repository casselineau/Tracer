# Tests for dispersion with hyperspectral rays (tracer.dispersion): wavelength collapse at smooth
# dispersive interfaces (optics_callables.Refractive) and mixture proxy sampling at rough ones
# (optics_callables.RoughRefractive), against monochromatic rays at each node of the grid.

import unittest
import numpy as N

from tracer import spectral, dispersion, optics
from tracer import optics_callables as oc
from tracer.ray_bundle import RayBundle
from tracer.sources import make_hyperspectral

from tests.test_optics_callables import incoming, hit

GRID = N.linspace(400e-9, 700e-9, 5)
SHAPE = N.r_[1., 1.5, 2., 1.2, .6]

class Glass(object):
	"""Cauchy dispersion, strong (n from 1.97 at 400 nm to 1.72 at 700 nm), absorption index k."""
	def __init__(self, k=0.):
		self.k = k
	def m(self, wavelengths):
		w = N.asarray(wavelengths, dtype=float)*1e6
		return (1.6 + .06/w**2) + self.k*1j

class Air(object):
	def m(self, wavelengths):
		return N.ones(N.shape(wavelengths), dtype=complex)

def poly(n, theta, from_below=False, ref_index=1.+0j):
	bund, L, normal = incoming(N.full(n, theta), from_below, ref_index=N.full(n, ref_index, dtype=complex))
	make_hyperspectral(bund, GRID, SHAPE)
	return bund

def mono(n, theta, wavelength, from_below=False, ref_index=1.+0j):
	bund, L, normal = incoming(N.full(n, theta), from_below, ref_index=N.full(n, ref_index, dtype=complex),
		wavelengths=N.full(n, wavelength))
	return bund

def run(optics_manager, bund):
	gm, sel = hit(bund)
	return optics_manager(gm, bund, sel)

class TestCollapse(unittest.TestCase):
	def setUp(self):
		N.random.seed(3)

	def test_unbiased(self):
		"""Each node keeps its spectral power on average; every ray keeps its energy exactly."""
		n = 200000
		spectra = N.tile(SHAPE[:,None], (1, n))
		j, new = dispersion.collapse(spectra, GRID)
		N.testing.assert_allclose(spectral.integrate(new, GRID), spectral.integrate(spectra, GRID), rtol=1e-12)
		self.assertTrue(N.all(dispersion.single_node(new) == j))
		se = new.std(axis=1)/N.sqrt(n)
		self.assertTrue(N.all(N.abs(new.mean(axis=1) - SHAPE) < 4.*se))

	def test_collapsed_kept(self):
		"""A ray non-zero at a single node keeps it."""
		spectra = N.zeros((len(GRID), 1000))
		spectra[2] = 3.
		j, new = dispersion.collapse(spectra, GRID)
		self.assertTrue(N.all(j == 2))
		N.testing.assert_allclose(new, spectra)

	def test_stratified(self):
		"""
		Stratified draws over groups of K rays (as a pixel's rays): each node keeps its power on
		average, and the per-node means of the groups are less noisy than with independent draws.
		"""
		K, groups = 4, 50000
		n = K*groups
		spectra = N.tile(SHAPE[:,None], (1, n))
		u = (N.tile(N.arange(K), groups) + N.random.uniform(size=n))/K
		res = []
		for uu in (u, None):
			j, new = dispersion.collapse(spectra, GRID, uu)
			means = new.reshape(len(GRID), groups, K).mean(axis=2) # per group (pixel)
			m, se = means.mean(axis=1), means.std(axis=1)/N.sqrt(groups)
			self.assertTrue(N.all(N.abs(m - SHAPE) < 4.*se))
			res.append(means.var(axis=1))
		self.assertTrue(N.all(res[0] < .9*res[1]) and res[0].sum() < .7*res[1].sum(), res)

	def test_float32(self):
		j, new = dispersion.collapse(N.tile(SHAPE[:,None], (1, 10)).astype(N.float32), GRID)
		self.assertEqual(new.dtype, N.float32)

class TestSmooth(unittest.TestCase):
	def setUp(self):
		N.random.seed(5)

	def test_paths_per_node(self):
		"""
		Refraction into dispersive glass: every outgoing ray carries one node, refracted by Snell's law
		at its wavelength, with the glass index at its wavelength as ref_index. Reflected rays are
		not collapsed: specular, whole spectrum weighted by R(lambda)/P (P the ray's reflected energy
		share), the air index, the ray's energy.
		"""
		theta = .6
		bund = poly(20000, theta)
		out = run(oc.Refractive(Air(), Glass()), bund)
		d = out.get_directions()
		trans = d[2] < 0.
		j = dispersion.single_node(out.get_spectra()[:, trans])
		self.assertTrue(N.all(j >= 0))
		n2 = Glass().m(GRID[j])
		N.testing.assert_allclose(d[0, trans], N.sin(theta)/n2.real, rtol=1e-12)
		N.testing.assert_allclose(out.get_ref_index()[trans], n2)
		self.assertTrue(len(N.unique(N.round(d[0, trans], 12))) == len(GRID))
		refl = ~trans
		self.assertTrue(refl.any())
		N.testing.assert_allclose(out.get_ref_index()[refl], 1.)
		N.testing.assert_allclose(d[:, refl], N.c_[[N.sin(theta), 0., N.cos(theta)]]*N.ones(refl.sum()), atol=1e-12)
		R = N.array([optics.fresnel(N.c_[[N.sin(theta), 0., -N.cos(theta)]], N.c_[[0., 0., 1.]], N.r_[1.+0j],
			N.r_[Glass().m(lam)])[0].real for lam in GRID])
		S = bund.get_spectra()[:, 0]
		w = spectral.trapezoid_weights(GRID)
		P = N.sum(w*S*R)/N.sum(w*S)
		N.testing.assert_allclose(out.get_spectra()[:, refl], ((S*R/P)[:,None])*N.ones(refl.sum()), rtol=1e-12)
		N.testing.assert_allclose(out.get_energy(), bund.get_energy()[out.get_parents()], rtol=1e-12)

	def test_fresnel_per_node(self):
		"""Transmitted and reflected spectral power at each node: the Fresnel values of its wavelength."""
		theta, n = 1.2, 400000
		bund = poly(n, theta)
		out = run(oc.Refractive(Air(), Glass()), bund)
		trans = out.get_directions()[2] < 0.
		S = bund.get_spectra()[:,0]
		for k, lam in enumerate(GRID):
			R = optics.fresnel(N.c_[[N.sin(theta), 0., -N.cos(theta)]], N.c_[[0., 0., 1.]], N.r_[1.+0j], N.r_[Glass().m(lam)])[0].real
			x = N.where(trans, out.get_spectra()[k], 0.)/S[k]
			self.assertLess(abs(x.mean() - (1. - R)), 4.*x.std()/N.sqrt(n))
			x = N.where(~trans, out.get_spectra()[k], 0.)/S[k]
			self.assertLess(abs(x.mean() - R), 4.*x.std()/N.sqrt(n))

	def test_exit(self):
		"""Rays collapsed in the glass leave it by their own wavelength's index (both ref_index conventions)."""
		theta = .3
		out = run(oc.Refractive(Air(), Glass()), poly(5000, 0.))
		inside = out.get_directions()[2] < 0.
		# the rays that entered the glass, sent back up to the interface from below
		spectra = out.get_spectra()[:, inside]
		lam = GRID[dispersion.single_node(spectra)]
		n = N.sum(inside)
		bund, L, normal = incoming(N.full(n, theta), True, ref_index=out.get_ref_index()[inside])
		make_hyperspectral(bund, GRID, SHAPE)
		bund.set_spectra(spectra)
		bund.set_energy(out.get_energy()[inside])
		back = run(oc.Refractive(Air(), Glass()), bund)
		self.assertTrue(N.all(dispersion.single_node(back.get_spectra()) == dispersion.single_node(spectra)[back.get_parents()]))
		d = back.get_directions()
		up = d[2] > 0.
		n_in = Glass().m(lam[back.get_parents()]).real
		ok = up & (N.sin(theta)*n_in < 1.)
		N.testing.assert_allclose(d[0, ok], N.sin(theta)*n_in[ok], rtol=1e-12)
		N.testing.assert_allclose(back.get_ref_index()[ok], 1.)

	def test_absorbing(self):
		"""
		Hyperspectral rays not collapsed in absorbing dispersive glass (ref_index at the grid's first
		node): leaving it, each collapsed ray is attenuated with the absorption index at its wavelength.
		"""
		glass = Glass(k=2e-7)
		n = 2000
		bund, L, normal = incoming(N.zeros(n), True, ref_index=N.full(n, glass.m(GRID[0])))
		make_hyperspectral(bund, GRID, SHAPE)
		E = bund.get_energy()
		out = run(oc.RefractiveAbsorbant(Air(), glass, single_ray=True), bund)
		trans = out.get_directions()[2] > 0. # out of the glass (the rays come from below)
		par = out.get_parents()
		j = dispersion.single_node(out.get_spectra()[:, trans])
		w = spectral.trapezoid_weights(GRID)
		expect = E[par[trans]]/w[j]*N.exp(-4.*N.pi*glass.k*L[par[trans]]/GRID[j])
		N.testing.assert_allclose(out.get_spectra()[j, N.flatnonzero(trans)], expect, rtol=1e-12)
		# reflected back into the glass: whole spectrum, R(lambda)/P, attenuated per node
		refl = ~trans
		self.assertTrue(refl.any())
		m = glass.m(GRID)
		R = N.array([optics.fresnel(N.c_[[0., 0., 1.]], N.c_[[0., 0., -1.]], N.r_[m[k]], N.r_[1.+0j])[0].real for k in range(len(GRID))])
		P = N.sum(w*SHAPE*R)/N.sum(w*SHAPE)
		S0 = bund.get_spectra()[:, 0]
		att = N.exp(-4.*N.pi*glass.k*L[0]/GRID)
		N.testing.assert_allclose(out.get_spectra()[:, refl], ((S0*R/P*att)[:,None])*N.ones(refl.sum()), rtol=1e-12)

	def test_unknown_medium(self):
		with self.assertRaisesRegex(ValueError, 'neither material'):
			run(oc.Refractive(Air(), Glass()), poly(10, .2, ref_index=1.3))

	def test_scattering_medium(self):
		"""
		Scattering medium in front of dispersive glass (RefractiveScattering): the rays scattered
		before the interface keep their whole spectrum and medium; the others are collapsed and
		refracted per node (Snell at their wavelength), each with its own collapsed spectrum.
		"""
		theta, n = .6, 20000
		bund = poly(n, theta)
		bund._create_property('scat_coeff', N.full(n, 1.))
		E = bund.get_energy()
		out = run(oc.RefractiveScattering(Air(), Glass(), 1., 0., 0., 0.), bund)
		par = out.get_parents()
		v, d = out.get_vertices(), out.get_directions()
		scat = N.abs(v[2]) > 1e-9 # scattered in the air, before reaching z = 0
		# fraction scattered: 1 - exp(-s_c L), L = 1/cos(theta)
		p = 1. - N.exp(-1./N.cos(theta))
		self.assertLess(abs(scat.mean() - p), 4.*N.sqrt(p*(1. - p)/n))
		N.testing.assert_allclose(out.get_spectra()[:,scat], bund.get_spectra()[:,par[scat]], rtol=1e-12)
		N.testing.assert_allclose(out.get_ref_index()[scat], 1.)
		N.testing.assert_allclose(out.get_scat_coeff()[scat], 1.)
		N.testing.assert_allclose(spectral.integrate(out.get_spectra(), GRID), E[par], rtol=1e-12)
		trans = ~scat & (d[2] < 0.)
		self.assertTrue(N.all(dispersion.single_node(out.get_spectra()[:,trans]) >= 0))
		refl = ~scat & (d[2] > 0.)
		self.assertTrue(refl.any() and N.all(dispersion.single_node(out.get_spectra()[:,refl]) == -1))
		N.testing.assert_allclose(out.get_scat_coeff()[refl], 1.)
		jt = dispersion.single_node(out.get_spectra()[:,trans])
		n2 = Glass().m(GRID[jt])
		N.testing.assert_allclose(d[0, trans], N.sin(theta)/n2.real, rtol=1e-12)
		N.testing.assert_allclose(out.get_ref_index()[trans], n2)
		N.testing.assert_allclose(out.get_scat_coeff()[trans], 0.)

class TestRough(unittest.TestCase):
	def setUp(self):
		N.random.seed(7)

	def compare(self, alpha, theta, from_below=False):
		"""Angular distribution of the power at each node: hyperspectral rays vs monochromatic ones."""
		n = 200000
		glass = Glass()
		ri = glass.m(GRID[0]) if from_below else 1.+0j
		opt = oc.RoughRefractive(Air(), glass, alpha=alpha)
		bund = poly(n, theta, from_below, ri)
		out = run(opt, bund)
		S = bund.get_spectra()[:,0]
		bins = N.linspace(-1., 1., 21)
		for k, lam in enumerate(GRID):
			x = out.get_directions()
			key = x[0] + 2.*(x[2] < 0.) # direction bins, reflection and transmission apart
			edges = N.r_[bins, bins[1:] + 2.]
			wp = out.get_spectra()[k]/S[k]
			hp = N.histogram(key, edges, weights=wp)[0]/n
			sp = N.sqrt(N.histogram(key, edges, weights=wp**2)[0])/n
			mb = mono(n, theta, lam, from_below, glass.m(lam) if from_below else 1.+0j)
			om = run(opt, mb)
			y = om.get_directions()
			km = y[0] + 2.*(y[2] < 0.)
			hm = N.histogram(km, edges, weights=om.get_energy())[0]/n
			sm = N.sqrt(N.histogram(km, edges, weights=om.get_energy()**2)[0])/n
			s = N.hypot(sp, sm)
			z = (hp - hm)/N.where(s > 0., s, 1.)
			self.assertLess(N.abs(z).max(), 4.5, (alpha, theta, k))
			self.assertLess(abs(hp.sum() - hm.sum()), 4.*N.sqrt((s**2).sum()), (alpha, theta, k))

	def test_mixture_matches_monochromatic(self):
		for alpha, theta in ((.05, .6), (.3, 1.1)):
			self.compare(alpha, theta)

	def test_from_inside(self):
		"""From the glass, with total internal reflection at the short wavelengths first."""
		self.compare(.1, .5, from_below=True)

	def test_collapsed_ray(self):
		"""A ray carrying one node is sampled exactly for its wavelength: one weight for its spectrum."""
		bund = poly(1000, .5)
		sp = N.zeros_like(bund.get_spectra())
		sp[3] = bund.get_energy()/spectral.trapezoid_weights(GRID)[3]
		bund.set_spectra(sp)
		out = run(oc.RoughRefractive(Air(), Glass(), alpha=.2), bund)
		self.assertTrue(N.all(out.get_spectra()[[0, 1, 2, 4]] == 0.))
		trans = (out.get_directions()[2] < 0.) & (out.get_energy() > 0.) # (wrong-side samples: absorbed)
		N.testing.assert_allclose(out.get_ref_index()[trans], Glass().m(GRID[3]))

class TestDensities(unittest.TestCase):
	def test_mixture_pdf(self):
		"""The mixture density integrates to the probability of a direction on the right side."""
		opt = oc.RoughRefractive(Air(), Glass(), alpha=.3)
		eta_i = N.ones((len(GRID), 1))
		eta_o = Glass().m(GRID).real[:,None]
		c = (SHAPE/SHAPE.sum())[:,None]
		th = N.linspace(0., N.pi, 801)[1:-1]
		ph = N.linspace(-N.pi, N.pi, 801)
		T, P = N.meshgrid(th, ph, indexing='ij')
		o = N.array([N.sin(T)*N.cos(P), N.sin(T)*N.sin(P), N.cos(T)]).reshape(3, -1)
		p = opt.mixture_pdf(N.full(o.shape[1], .5), o, N.tile(eta_i, (1, o.shape[1])), N.tile(eta_o, (1, o.shape[1])), N.tile(c, (1, o.shape[1])))
		total = N.sum(p*N.sin(T).ravel())*(th[1] - th[0])*(ph[1] - ph[0])
		self.assertTrue(.9 < total <= 1.001)

if __name__ == '__main__':
	unittest.main()
