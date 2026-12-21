# Tests for hyperspectral rays (tracer.spectral): rays carrying a piecewise linear spectrum on a
# wavelength grid shared by their bundle, through non-dispersive optics.

import unittest
import numpy as N

from tracer import spectral
from tracer import optics_callables as oc
from tracer.ray_bundle import RayBundle, concatenate_rays
from tracer.sources import make_hyperspectral
from tracer.surface import Surface
from tracer.flat_surface import FlatGeometryManager
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.spatial_geometry import roty

from tests.test_optics_callables import incoming, hit, StubMaterial

GRID = N.r_[400., 500., 700., 1000.]*1e-9
SHAPE = N.r_[0., 2., 1., .5] # spectral power shape on GRID

def poly(thetas, from_below=False, energy=None, grid=GRID, shape=SHAPE, **props):
	"""Hyperspectral version of tests.test_optics_callables.incoming."""
	bund, L, normal = incoming(thetas, from_below, **props)
	if energy is not None:
		bund.set_energy(N.asarray(energy, dtype=float))
	make_hyperspectral(bund, grid, shape)
	return bund, L, normal

# Ray angles to the normal used with PeriodicAbsorbingLayer (10 mm deep, 10 mm period), with the
# number of periodic wall crossings: the rays move d*tan(theta) = 5.8, 17.3 and 27 mm sideways.
LAYER_ORIENTATIONS = ((N.radians(30.), 1), (N.radians(60.), 2), (N.arctan(2.7), 3))

class PeriodicAbsorbingLayer(object):
	"""
	Scene of TestTrace.test_periodic_absorbing_layer, also drawn by tests/hyperspectral_figures.py:
	a laterally infinite absorbing layer, modelled as one cell of width `period` between two
	periodic boundaries (planes x = -period/2 and x = +period/2, AbsorbantPeriodicBoundary), above
	a black Lambertian bottom at z = -d. Hyperspectral rays start at the top centre (z = 0) going
	down at `theta` to the normal in the XZ plane, so they cross the periodic walls several times
	before reaching the bottom.

	The medium has the complex refractive index 1 + k i: its real part matches the surroundings,
	so the ray paths do not depend on wavelength (non-dispersive), while its absorption
	coefficient 4 pi k / lambda does. Along the slanted path s = d/cos(theta), each wavelength is
	transmitted as exp(-4 pi k s / lambda) (Beer-Lambert) and absorbed by the bottom; the rest is
	absorbed in the medium.

	Units: SI (metres), wavelengths included.
	"""
	WALL_COLOR, BOTTOM_COLOR = (.55, .55, .55, .6), (.8, .8, .8, .75) # rendering only: RGB, transparency

	def __init__(self, d=.01, k=1.5e-6, theta=N.arctan(2.7), period=.01,
			wavelengths=N.linspace(300e-9, 1100e-9, 33), T_source=5800.):
		self.d, self.k, self.theta, self.period = d, k, theta, period
		self.grid = N.asarray(wavelengths, dtype=float)
		# Spectral shape of the source: Planck's law at T_source (sunlight-like for 5800 K).
		h, c, kB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
		self.shape = 1./self.grid**5/(N.exp(h*c/(self.grid*kB*T_source)) - 1.)
		self.walls = [oc.AbsorbantPeriodicBoundaryHyperspectralAttenuator(period) for x in (-.5, .5)]
		self.bottom = oc.LambertianAbsorbantHyperspectralAttenuatorHyperspectralAbsorber(absorptivity=1., attenuation_coefficient=None)
		# Wall normals along x. The walls are infinite planes: placing their origin at mid-depth only
		# centres their drawing on the layer.
		surfs = [Surface(FlatGeometryManager(), w, location=N.r_[x*period, 0., -d/2.], rotation=roty(N.pi/2.)[:3,:3],
			fixed_color=self.WALL_COLOR) for w, x in zip(self.walls, (-.5, .5))]
		surfs.append(Surface(FlatGeometryManager(), self.bottom, location=N.r_[0., 0., -d], fixed_color=self.BOTTOM_COLOR))
		self.assembly = Assembly(objects=[AssembledObject(surfs=surfs)])

	@property
	def path(self):
		"""Length of the slanted path from the top to the bottom."""
		return self.d/N.cos(self.theta)

	def absorption_coefficient(self, wavelengths=None):
		"""4 pi k / lambda, in 1/m."""
		return 4.*N.pi*self.k/(self.grid if wavelengths is None else wavelengths)

	def transmittance(self, wavelengths=None):
		"""Fraction of each wavelength reaching the bottom (Beer-Lambert on the slanted path)."""
		return N.exp(-self.absorption_coefficient(wavelengths)*self.path)

	def source_spectrum(self):
		"""Spectrum of each source ray (unit energy), on self.grid, in 1/m."""
		return self.shape/spectral.integrate(self.shape, self.grid)

	def trace_engine(self, num_rays=20, reps=20, width=0.):
		"""
		Trace num_rays hyperspectral rays of unit energy; returns the TracerEngine.
		width - the rays start spread over this width along y (for drawing only: the layer is
			invariant along y, so the results do not depend on it).
		"""
		for opt in self.walls + [self.bottom]:
			opt.reset()
		direction = N.c_[[N.sin(self.theta), 0., -N.cos(self.theta)]]
		vertices = N.zeros((3, num_rays))
		if width:
			vertices[1] = N.linspace(-width/2., width/2., num_rays)
		bund = RayBundle(vertices=vertices, directions=N.tile(direction, (1, num_rays)),
			energy=N.ones(num_rays), ref_index=N.full(num_rays, 1. + self.k*1j))
		make_hyperspectral(bund, self.grid, self.shape)
		engine = TracerEngine(self.assembly)
		engine.ray_tracer(bund, reps=reps, min_energy=1e-12, tree=True)
		return engine

	def trace(self, num_rays=20, reps=20):
		"""
		Trace and return the per-ray mean spectra on self.grid: 'absorbed' by the bottom and
		'attenuated' in the medium (walls and bottom counters); 'crossings', the number of
		periodic wall crossings per ray; 'hits', the number of bottom hits.
		"""
		self.trace_engine(num_rays, reps)
		(g, absorbed), (gb, att_bottom) = self.bottom.get_all_hits()
		attenuated = spectral.resample(att_bottom, gb, self.grid).sum(axis=1)
		crossings = 0
		for w in self.walls:
			gw, att = w.get_all_hits()[0]
			if att.shape[1]:
				attenuated += spectral.resample(att, gw, self.grid).sum(axis=1)
				crossings += att.shape[1]//2 # a stopped and a translated ray per crossing
		return {'absorbed': spectral.resample(absorbed, g, self.grid).sum(axis=1)/num_rays,
			'attenuated': attenuated/num_rays, 'crossings': crossings/num_rays, 'hits': absorbed.shape[1]}

class HyperspectralTestCase(unittest.TestCase):
	def setUp(self):
		N.random.seed(1234)

	def assert_consistent(self, bund):
		"""Energy is the integral of the spectra."""
		N.testing.assert_allclose(bund.get_energy(), spectral.integrate(bund.get_spectra(), bund.spectral_grid), rtol=1e-12, atol=1e-30)

class TestSpectral(HyperspectralTestCase):
	def test_resample_refinement_is_lossless(self):
		spectra = N.random.uniform(size=(len(GRID), 5))
		fine = spectral.merge_grids(GRID, N.linspace(350e-9, 1100e-9, 17), within=(GRID[0], GRID[-1]))
		self.assertEqual(fine[0], GRID[0])
		self.assertEqual(fine[-1], GRID[-1])
		out = spectral.resample(spectra, GRID, fine)
		N.testing.assert_allclose(spectral.integrate(out, fine), spectral.integrate(spectra, GRID))
		# The original nodes keep their values, the new ones are on the segments:
		N.testing.assert_allclose(spectral.resample(out, fine, GRID), spectra)
		N.testing.assert_allclose(out, N.array([N.interp(fine, GRID, s) for s in spectra.T]).T)

	def test_merge_grids_drops_close_nodes(self):
		g = spectral.merge_grids(N.r_[1., 2., 3.], N.r_[2.+1e-12, 2.5])
		N.testing.assert_array_equal(g, N.r_[1., 2., 2.5, 3.])

	def test_make_hyperspectral(self):
		bund, L, normal = poly(N.r_[0., .2, .4], energy=N.r_[1., 2., 3.])
		N.testing.assert_allclose(bund.get_energy(), N.r_[1., 2., 3.])
		self.assert_consistent(bund)
		# One spectrum per ray: energy set to its integral.
		spectra = N.outer(SHAPE, N.r_[1., 3., 0.])
		make_hyperspectral(bund, GRID, spectra)
		N.testing.assert_allclose(bund.get_energy(), spectral.integrate(SHAPE, GRID)*N.r_[1., 3., 0.])

	def test_bundle_operations_keep_grid(self):
		bund, L, normal = poly(N.r_[0., .2, .4], energy=N.r_[1., 2., 3.])
		sub = bund.inherit(N.r_[2, 0])
		N.testing.assert_array_equal(sub.spectral_grid, GRID)
		N.testing.assert_allclose(sub.get_energy(), N.r_[3., 1.])
		self.assert_consistent(sub)
		N.testing.assert_array_equal(bund.delete_rays(N.r_[1]).spectral_grid, GRID)

	def test_join_different_grids(self):
		"""Bundles on different grids (same range) are joined on the merged grid, energies unchanged."""
		a, L, normal = poly(N.r_[0., .2], energy=N.r_[1., 2.])
		b, L, normal = poly(N.r_[.3], energy=N.r_[5.])
		spectral.refine(b, N.r_[450e-9, 800e-9, 1200e-9])
		N.testing.assert_allclose(b.spectral_grid, N.r_[400., 450., 500., 700., 800., 1000.]*1e-9)
		self.assert_consistent(b)
		for joined in (a + b, concatenate_rays([a, b])):
			N.testing.assert_array_equal(joined.spectral_grid, b.spectral_grid)
			N.testing.assert_allclose(joined.get_energy(), N.r_[1., 2., 5.])
			self.assert_consistent(joined)

	def test_join_with_empty_bundle_keeps_spectra(self):
		a, L, normal = poly(N.r_[0., .2])
		for joined in (a + RayBundle.empty_bund(), RayBundle.empty_bund() + a,
				concatenate_rays([RayBundle.empty_bund(), a])):
			self.assertTrue(spectral.is_hyperspectral(joined))
			self.assert_consistent(joined)

	def test_join_different_ranges_raises(self):
		a, L, normal = poly(N.r_[0.])
		b, L, normal = poly(N.r_[0.], grid=GRID*2.)
		with self.assertRaisesRegex(ValueError, 'different wavelength ranges'):
			a + b

class TestGreyOptics(HyperspectralTestCase):
	def test_grey_optics_scale_spectra_like_energy(self):
		thetas = N.r_[0., .4, 1.]
		optics = {'Reflective': oc.Reflective(.3),
			'Lambertian': oc.Lambertian(.3),
			'RealReflective': oc.RealReflective(.3, 1e-3),
			'LambertianSpecular': oc.LambertianSpecular(.3, .5),
			'SemiLambertian': oc.SemiLambertian(.3, .5),
			'Reflective IAM': oc.Reflective(.3, ang_var='absorptance', IAM=.16),
			'Transparent': oc.Transparent()}
		for name, opt in optics.items():
			with self.subTest(optics=name):
				bund, L, normal = poly(thetas, energy=N.r_[1., 2., 3.])
				spectra_in = bund.get_spectra().copy()
				gm, sel = hit(bund)
				out = opt(gm, bund, sel)
				self.assert_consistent(out)
				ratio = out.get_energy()/bund.get_energy()[out.get_parents()]
				N.testing.assert_allclose(out.get_spectra(), spectra_in[:, out.get_parents()]*ratio)
				# The incoming bundle is not modified:
				N.testing.assert_array_equal(bund.get_spectra(), spectra_in)

	def test_one_sided(self):
		for opt in (oc.OneSidedReflective(.2), oc.OneSidedRealReflective(.2, 1e-3)):
			with self.subTest(optics=type(opt).__name__):
				up, L, normal = poly(N.r_[.2, .3])
				down, L, normal = poly(N.r_[.2], from_below=True)
				bund = up + down
				gm, sel = hit(bund)
				out = opt(gm, bund, sel)
				self.assert_consistent(out)
				N.testing.assert_allclose(out.get_energy(), N.r_[.8, .8, 0.])

class TestSpectralTables(HyperspectralTestCase):
	WL = N.r_[450e-9, 600e-9, 900e-9]
	ABS = N.r_[.1, .9, .5]

	def test_reflective_spectral(self):
		bund, L, normal = poly(N.r_[0., .5], energy=N.r_[1., 2.])
		gm, sel = hit(bund)
		out = oc.Reflective_spectral(self.ABS, self.WL)(gm, bund, sel)
		grid = out.spectral_grid
		N.testing.assert_allclose(grid, N.r_[400., 450., 500., 600., 700., 900., 1000.]*1e-9)
		expected = spectral.resample(bund.get_spectra(), GRID, grid)*(1. - N.interp(grid, self.WL, self.ABS))[:, None]
		N.testing.assert_allclose(out.get_spectra(), expected)
		self.assert_consistent(out)
		# The incoming bundle keeps its grid:
		N.testing.assert_array_equal(bund.spectral_grid, GRID)

	def test_reflective_spectral_single_wavelength(self):
		bund, L, normal = incoming(N.r_[0., .5], wavelengths=N.r_[450e-9, 600e-9])
		gm, sel = hit(bund)
		out = oc.Reflective_spectral(self.ABS, self.WL)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), N.r_[.9, .1])

	def test_lambertian_spectral_table(self):
		thetas = N.r_[0., N.pi/4., N.pi/2.]
		table = N.array([[.1, .2, .3], [.3, .4, .5], [.8, .9, 1.]]) # (thetas, wavelengths)
		opt = oc.Lambertian_directional_axisymmetric_piecewise_spectral(thetas, table, self.WL)
		self.assertIs(oc.Lambertian_directional_axisymmetric_piecewise_Polychromatic,
			oc.Lambertian_directional_axisymmetric_piecewise_spectral)
		inc = N.r_[0., N.pi/8.]
		bund, L, normal = poly(inc, energy=N.r_[1., 1.])
		gm, sel = hit(bund)
		out = opt(gm, bund, sel)
		grid = out.spectral_grid
		# Absorptance: bilinear in (theta, wavelength), constant beyond the table's wavelengths.
		wl = N.clip(grid, self.WL[0], self.WL[-1])
		at = N.array([N.interp(wl, self.WL, row) for row in table])
		absorptance = N.array([[N.interp(th, thetas, at[:, i]) for th in inc] for i in range(len(grid))])
		expected = spectral.resample(bund.get_spectra(), GRID, grid)*(1. - absorptance)
		N.testing.assert_allclose(out.get_spectra(), expected)
		self.assert_consistent(out)
		self.assertTrue((N.dot(normal, out.get_directions()) >= 0.).all())

class TestFresnel(HyperspectralTestCase):
	def test_split_scales_spectra(self):
		bund, L, normal = poly(N.r_[0., .6], ref_index=N.r_[1., 1.])
		gm, sel = hit(bund)
		out = oc.RefractiveHomogenous(1., 1.5, single_ray=False)(gm, bund, sel)
		self.assert_consistent(out)
		self.assertEqual(out.get_num_rays(), 4)
		for p in range(2):
			total = out.get_spectra()[:, out.get_parents() == p].sum(axis=1)
			N.testing.assert_allclose(total, bund.get_spectra()[:, p])

	def test_single_ray_keeps_spectrum(self):
		bund, L, normal = poly(N.full(200, .6), ref_index=N.ones(200))
		gm, sel = hit(bund)
		out = oc.RefractiveHomogenous(1., 1.5)(gm, bund, sel)
		self.assert_consistent(out)
		N.testing.assert_allclose(out.get_spectra(), bund.get_spectra()[:, out.get_parents()])

	def test_conductor_per_wavelength(self):
		class Conductor(StubMaterial):
			def m(self, wavelengths):
				return 1. + 1e7*N.asarray(wavelengths)*1j # k increases with wavelength
		bund, L, normal = poly(N.r_[0., .5])
		gm, sel = hit(bund)
		material = Conductor(None)
		out = oc.FresnelConductorHomogenous(1., material)(gm, bund, sel)
		self.assert_consistent(out)
		from tracer import optics
		for i, wl in enumerate(GRID):
			R_p, R_s, th = optics.fresnel_conductor(bund.get_directions(), gm.get_normals(), N.full(2, wl), material, n1=1.)
			N.testing.assert_allclose(out.get_spectra()[i], bund.get_spectra()[i]*(R_p + R_s)/2.)

	def test_dispersive_refraction_collapses(self):
		"""Refractive optics with materials take hyperspectral rays, collapsed to one node each (tests/test_dispersion.py)."""
		from tracer import dispersion
		bund, L, normal = poly(N.r_[0., .3, .6], ref_index=N.full(3, 1.+0j))
		gm, sel = hit(bund)
		for opt in (oc.Refractive(StubMaterial(1.), StubMaterial(1.5)),
				oc.RefractiveAbsorbant(StubMaterial(1.), StubMaterial(1.5))):
			with self.subTest(optics=type(opt).__name__):
				out = opt(gm, bund, sel)
				self.assert_consistent(out)
				self.assertTrue(N.all(dispersion.single_node(out.get_spectra()) >= 0))
				N.testing.assert_allclose(out.get_energy(), bund.get_energy()[out.get_parents()])

class TestAttenuation(HyperspectralTestCase):
	def test_per_wavelength_from_absorption_index(self):
		"""Rays travel 1/cos(theta) in a medium of absorption index k: exp(-4 pi k s / lambda) per node."""
		k = 1e-7
		thetas = N.r_[0., .5]
		bund, L, normal = poly(thetas, ref_index=N.full(2, 1.+k*1j))
		gm, sel = hit(bund)
		opt = oc.Absorbant()
		out = oc.Transparent()(gm, bund, sel)
		opt.attenuate(bund, out)
		T = N.exp(-4.*N.pi*k*L[None, :]/GRID[:, None])
		N.testing.assert_allclose(out.get_spectra(), bund.get_spectra()*T)
		self.assert_consistent(out)
		N.testing.assert_allclose(opt.attenuations, bund.get_energy() - out.get_energy())
		N.testing.assert_allclose(opt.spectral_attenuations, bund.get_spectra()*(1. - T))

	def test_grey_coefficient(self):
		bund, L, normal = poly(N.r_[0., .5], ref_index=N.ones(2))
		gm, sel = hit(bund)
		out = oc.Transparent()(gm, bund, sel)
		oc.Absorbant(attenuation_coefficients=.7).attenuate(bund, out)
		N.testing.assert_allclose(out.get_spectra(), bund.get_spectra()*N.exp(-.7*L))
		self.assert_consistent(out)

	def test_lambertian_absorbant(self):
		bund, L, normal = poly(N.r_[0., .5], ref_index=N.ones(2))
		gm, sel = hit(bund)
		out = oc.LambertianAbsorbant(absorptivity=.4, attenuation_coefficient=.7)(gm, bund, sel)
		N.testing.assert_allclose(out.get_spectra(), bund.get_spectra()*N.exp(-.7*L)*.6)
		self.assert_consistent(out)

class TestAccountant(HyperspectralTestCase):
	def test_absorbed_spectra(self):
		acc = oc.HyperspectralAbsorptionAccountant()
		acc.reset()
		N.testing.assert_array_equal(acc.get_data()[1].shape, (0, 0))
		opt = oc.Reflective_spectral(N.r_[.1, .9], N.r_[450e-9, 900e-9])
		bund, L, normal = poly(N.r_[0., .5], energy=N.r_[1., 2.])
		gm, sel = hit(bund)
		out = opt(gm, bund, sel)
		acc.count(gm, bund, sel, out)
		# A second hit on the original grid: joined on the merged grid.
		out2 = oc.Reflective(.25)(gm, bund, sel)
		acc.count(gm, bund, sel, out2)
		grid, absorbed = acc.get_data()
		N.testing.assert_array_equal(grid, out.spectral_grid)
		self.assertEqual(absorbed.shape, (len(grid), 4))
		N.testing.assert_allclose(spectral.integrate(absorbed, grid),
			N.r_[bund.get_energy() - out.get_energy(), .25*bund.get_energy()])

	def test_attenuation_not_counted_as_absorbed(self):
		opt = oc.LambertianAbsorbantHyperspectralAbsorber(absorptivity=.4, attenuation_coefficient=.7)
		bund, L, normal = poly(N.r_[0., .5], ref_index=N.ones(2))
		gm, sel = hit(bund)
		opt.reset()
		out = opt(gm, bund, sel)
		grid, absorbed = opt.get_all_hits()[0]
		N.testing.assert_allclose(absorbed, bund.get_spectra()*N.exp(-.7*L)*.4)

	def test_blocked_on_refractive_and_periodic(self):
		for name in ('RefractiveHomogenousHyperspectralAbsorber', 'PeriodicBoundaryHyperspectralAbsorber'):
			with self.subTest(name=name):
				with self.assertRaisesRegex(AttributeError, 'do not absorb energy'):
					getattr(oc, name)

class TestPeriodicBoundaries(HyperspectralTestCase):
	"""Periodic boundaries in non-dispersive media keep the spectra of the rays they translate."""
	def test_periodic_boundary(self):
		bund, L, normal = poly(N.r_[0., .3, .6], energy=N.r_[1., 2., 3.])
		gm, sel = hit(bund)
		out = oc.PeriodicBoundary(2.5)(gm, bund, sel)
		self.assert_consistent(out)
		N.testing.assert_array_equal(out.spectral_grid, GRID)
		# For each hit: a stopped zero-energy copy, then the translated ray with its whole spectrum.
		N.testing.assert_array_equal(out.get_spectra()[:, ::2], 0.)
		N.testing.assert_allclose(out.get_spectra()[:, 1::2], bund.get_spectra())

	def test_absorbant_periodic_boundary_per_wavelength(self):
		k = 1e-7
		bund, L, normal = poly(N.r_[0., .3, .6], ref_index=N.full(3, 1.+k*1j))
		gm, sel = hit(bund)
		opt = oc.AbsorbantPeriodicBoundary(2.5)
		out = opt(gm, bund, sel)
		self.assert_consistent(out)
		T = N.exp(-4.*N.pi*k*L[None, :]/GRID[:, None])
		N.testing.assert_allclose(out.get_spectra()[:, 1::2], bund.get_spectra()*T)
		N.testing.assert_allclose(opt.spectral_attenuations[:, 1::2], bund.get_spectra()*(1. - T))
		N.testing.assert_array_equal(opt.spectral_attenuations[:, ::2], 0.)

	def test_scattering_periodic_boundaries(self):
		"""Scattered and translated rays carry their parent's spectrum (grey scattering), attenuated
		per wavelength along their own path in an absorbing medium."""
		n, s_c, k = 400, 1., 1e-7
		for absorbing in (False, True):
			with self.subTest(absorbing=absorbing):
				bund, L, normal = poly(N.zeros(n), ref_index=N.full(n, 1.+k*1j), scat_coeff=N.full(n, s_c))
				gm, sel = hit(bund)
				if absorbing:
					opt = oc.ScatteringAbsorbantPeriodicBoundary(2., s_c, 0.)
				else:
					opt = oc.ScatteringPeriodicBoundary(2., s_c, 0.)
				out = opt(gm, bund, sel)
				self.assert_consistent(out)
				live = out.get_energy() > 0.
				parents = out.get_parents()[live]
				self.assertGreater(live.sum(), n//2)
				spectra = out.get_spectra()[:, live]
				if absorbing:
					# Path in the medium: from the ray vertex (z=1) down to the scattering point
					# or the boundary.
					s = 1. - N.minimum(out.get_vertices()[2, live], 1.)
					s[N.isclose(out.get_vertices()[2, live], 0.) | N.isclose(out.get_vertices()[2, live], 2.)] = 1.
					T = N.exp(-4.*N.pi*k*s[None, :]/GRID[:, None])
				else:
					T = 1.
				N.testing.assert_allclose(spectra, bund.get_spectra()[:, parents]*T, rtol=1e-9)

	def test_hyperspectral_attenuation_accountant(self):
		k = 1e-7
		bund, L, normal = poly(N.r_[0., .3], ref_index=N.full(2, 1.+k*1j))
		gm, sel = hit(bund)
		opt = oc.AbsorbantPeriodicBoundaryHyperspectralAttenuator(2.5)
		opt.reset()
		self.assertEqual(opt.get_all_hits()[0][1].shape, (0, 0))
		out = opt(gm, bund, sel)
		grid, attenuated = opt.get_all_hits()[0]
		N.testing.assert_array_equal(grid, GRID)
		N.testing.assert_allclose(attenuated, opt.get_optics().spectral_attenuations)
		# Nothing recorded for optics without volume attenuation:
		mirror = oc.ReflectiveHyperspectralAttenuator(.2)
		mirror.reset()
		mirror(gm, bund, sel)
		self.assertEqual(mirror.get_all_hits()[0][1].shape, (0, 0))

class TestTrace(HyperspectralTestCase):
	def test_spectral_receiver_energy_balance(self):
		"""
		Rays go down from z=.5 onto a spectrally selective diffuse receiver at z=0; what it
		reflects is fully absorbed by a black plate at z=1. The receiver's absorbed spectrum is the
		incident spectrum times its absorptance at normal incidence, on the grid refined with its
		table; per wavelength, incident = absorbed by the receiver + absorbed by the plate.
		"""
		thetas = N.r_[0., N.pi/2.]
		WL = N.r_[450e-9, 600e-9, 900e-9]
		table = N.array([[.1, .7, .4], [.1, .7, .4]])
		receiver = oc.Lambertian_directional_axisymmetric_piecewise_spectralHyperspectralAbsorber(thetas, table, WL)
		plate = oc.ReflectiveHyperspectralAbsorber(1.)
		obj = AssembledObject(surfs=[Surface(FlatGeometryManager(), receiver),
			Surface(FlatGeometryManager(), plate, location=N.r_[0., 0., 1.])])
		engine = TracerEngine(Assembly(objects=[obj]))

		n = 50
		bund = RayBundle(vertices=N.tile(N.c_[[0., 0., .5]], (1, n)), directions=N.tile(N.c_[[0., 0., -1.]], (1, n)),
			energy=N.ones(n))
		make_hyperspectral(bund, GRID, SHAPE)
		engine.ray_tracer(bund, reps=5, min_energy=1e-12)

		grid_r, abs_r = receiver.get_all_hits()[0]
		grid_p, abs_p = plate.get_all_hits()[0]
		N.testing.assert_allclose(grid_r, N.r_[400., 450., 500., 600., 700., 900., 1000.]*1e-9)
		absorptance = N.interp(grid_r, WL, table[0])
		incident = N.interp(grid_r, GRID, SHAPE)/spectral.integrate(SHAPE, GRID)
		N.testing.assert_allclose(abs_r, (incident*absorptance)[:, None]*N.ones(n))
		total = abs_r.sum(axis=1) + spectral.resample(abs_p, grid_p, grid_r).sum(axis=1)
		N.testing.assert_allclose(total, n*incident, rtol=1e-12)

	def test_periodic_absorbing_layer(self):
		"""
		PeriodicAbsorbingLayer: a 10 mm layer of index 1 + 1.5e-6 i between periodic walls 10 mm
		apart, above a black bottom, for rays going down at three angles to the normal, crossing a
		wall 1, 2 and 3 times (LAYER_ORIENTATIONS). For each, per wavelength, the bottom absorbs
		S exp(-4 pi k s / lambda), s = d/cos(theta), and the walls and bottom record the rest as
		attenuated in the medium; absorbed plus attenuated is the incident spectrum.
		"""
		n = 20
		for theta, crossings in LAYER_ORIENTATIONS:
			with self.subTest(theta_deg=round(N.degrees(theta), 1)):
				layer = PeriodicAbsorbingLayer(theta=theta)
				res = layer.trace(n)
				S, T = layer.source_spectrum(), layer.transmittance()
				self.assertEqual(res['hits'], n)
				self.assertEqual(res['crossings'], crossings)
				N.testing.assert_allclose(res['absorbed'], S*T, rtol=1e-9)
				N.testing.assert_allclose(res['attenuated'], S*(1. - T), rtol=1e-9)
				N.testing.assert_allclose(res['absorbed'] + res['attenuated'], S, rtol=1e-12)
				# Only the wall the rays move towards (x = +period/2) is crossed:
				self.assertEqual(layer.walls[0].get_all_hits()[0][1].shape, (0, 0))

if __name__ == '__main__':
	unittest.main()
