# Tests for the optical managers of tracer.optics_callables that are not covered by
# tests/test_opt_callable.py. Hyperspectral rays are covered in tests/test_hyperspectral.py.
#
# Every test uses a flat surface (local Z up) in the identity frame. Rays come from
# above (z=1) or below (z=-1) in the XZ plane at a given incidence angle, so the
# intersection point, the path length to it and the facing normal are known in advance.

import unittest
import numpy as N
from scipy import stats

from tracer import optics_callables as oc
from tracer import optics
from tracer.ray_bundle import RayBundle
from tracer.flat_surface import FlatGeometryManager

class StubMaterial(object):
	"""A material with a constant (complex) refractive index, see ray_trace_utils.optical_constants."""
	def __init__(self, m):
		self._m = m
	def m(self, wavelengths):
		return N.full(N.shape(wavelengths), self._m, dtype=complex)

def incoming(thetas, from_below=False, **props):
	"""
	Rays hitting the plane z=0 at incidence angles `thetas` (to the normal), in the XZ
	plane, from a vertex at distance 1 from the plane. Extra keywords are ray properties.
	Returns the bundle, the path lengths to the surface and the unit normal facing the rays.
	"""
	thetas = N.atleast_1d(N.asarray(thetas, dtype=float))
	n = len(thetas)
	side = -1. if from_below else 1.
	dirs = N.vstack((N.sin(thetas), N.zeros(n), -side*N.cos(thetas)))
	verts = N.vstack((N.zeros(n), N.zeros(n), N.full(n, side)))
	props.setdefault('energy', N.ones(n))
	bund = RayBundle(verts, dirs, **props)
	return bund, 1./N.cos(thetas), N.r_[0., 0., side]

def hit(bund):
	"""Register the bundle on a flat surface and select all rays, as the engine does."""
	gm = FlatGeometryManager()
	gm.find_intersections(N.eye(4), bund)
	sel = N.arange(bund.get_num_rays())
	gm.select_rays(sel)
	return gm, sel

def specular(bund, normal):
	return optics.reflections(bund.get_directions(), N.tile(normal[:,None], (1, bund.get_num_rays())))

def is_specular(out_dirs, bund, normal):
	return N.isclose(out_dirs, specular(bund, normal), rtol=0., atol=1e-9).all(axis=0)

def martin_ruiz_IAM(cos_theta, a_r, c=1.):
	"""Incidence angle modifier of Martin and Ruiz, 1 at normal incidence."""
	return (1. - N.exp(-cos_theta**c/a_r))/(1. - N.exp(-1./a_r))

class OpticsTestCase(unittest.TestCase):
	def setUp(self):
		N.random.seed(1234)

	def assert_lambertian(self, out_dirs, normal):
		"""Directions leave the surface on the normal side with a cosine-weighted distribution."""
		cos = N.dot(normal, out_dirs)
		self.assertTrue((cos >= 0.).all())
		# For a cosine-weighted hemisphere, sin(theta)**2 is uniform on [0, 1]:
		p = stats.kstest(1. - cos**2, 'uniform').pvalue
		self.assertGreater(p, 1e-3)

	def assert_fraction(self, count, n, p):
		"""count/n is compatible with probability p (4 standard deviations)."""
		self.assertLess(abs(count - n*p), 4.*N.sqrt(n*p*(1. - p)) + 1)

class TestTransparent(OpticsTestCase):
	def test_passes_through(self):
		bund, L, normal = incoming(N.r_[0., .3, .6], energy=N.r_[1., 2., 3.])
		gm, sel = hit(bund)
		out = oc.Transparent()(gm, bund, sel)
		N.testing.assert_allclose(out.get_vertices(), gm.get_intersection_points_global())
		N.testing.assert_array_equal(out.get_directions(), bund.get_directions())
		N.testing.assert_array_equal(out.get_energy(), N.r_[1., 2., 3.])
		N.testing.assert_array_equal(out.get_parents(), sel)

class TestReflectiveSpectral(OpticsTestCase):
	def test_absorptance_interpolated_per_wavelength(self):
		wl = N.r_[400e-9, 500e-9, 600e-9, 800e-9]
		bund, L, normal = incoming(N.full(4, .2), wavelengths=wl)
		gm, sel = hit(bund)
		out = oc.Reflective_spectral(N.r_[.1, .5], N.r_[400e-9, 800e-9])(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), 1. - N.r_[.1, .2, .3, .5])
		self.assertTrue(is_specular(out.get_directions(), bund, normal).all())

class TestRealReflective(OpticsTestCase):
	def test_no_slope_error_is_specular(self):
		bund, L, normal = incoming(N.r_[0., .4, .8])
		gm, sel = hit(bund)
		out = oc.RealReflective(.2, 0.)(gm, bund, sel)
		self.assertTrue(is_specular(out.get_directions(), bund, normal).all())
		N.testing.assert_allclose(out.get_energy(), .8)

	def deviations(self, bi_var, sigma, n=4000):
		bund, L, normal = incoming(N.zeros(n))
		gm, sel = hit(bund)
		out = oc.RealReflective(.2, sigma, bi_var=bi_var)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), .8)
		cos = N.sum(out.get_directions()*specular(bund, normal), axis=0)
		return N.arccos(N.clip(cos, -1., 1.))

	def test_conical_slope_error(self):
		"""Normal tilt angle ~ N(0, sigma): reflected rays deviate by 2|tilt|."""
		sigma = 2e-3
		dev = self.deviations(False, sigma)
		self.assertAlmostEqual(N.mean(dev)/(2.*sigma*N.sqrt(2./N.pi)), 1., delta=.05)

	def test_bivariate_slope_error(self):
		"""Normal tilts ~ N(0, sigma) on x and y: deviation is twice a Rayleigh(sigma) variable."""
		sigma = 2e-3
		dev = self.deviations(True, sigma)
		self.assertAlmostEqual(N.mean(dev)/(2.*sigma*N.sqrt(N.pi/2.)), 1., delta=.05)

class TestOneSidedRealReflective(OpticsTestCase):
	def test_back_side_absorbs(self):
		top, _, normal = incoming(N.r_[0., .5])
		bottom, _, _ = incoming(N.r_[0., .5], from_below=True)
		bund = top + bottom
		gm, sel = hit(bund)
		out = oc.OneSidedRealReflective(.1, 0.)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), N.r_[.9, .9, 0., 0.])

class TestIAM(OpticsTestCase):
	"""
	Incidence angle modifier optics. At normal incidence the modifier is 1, so the
	reflected energy is 1 - absorptivity whatever the model.
	"""
	a_r = .16
	absorptivity = .1

	def normal_incidence(self, opt):
		bund, L, normal = incoming(N.zeros(3))
		gm, sel = hit(bund)
		return opt(gm, bund, sel)

	def test_reflective_IAM_normal_incidence(self):
		out = self.normal_incidence(oc.Reflective_IAM(self.absorptivity, self.a_r))
		N.testing.assert_allclose(out.get_energy(), 1. - self.absorptivity)

	def test_lambertian_IAM_normal_incidence(self):
		out = self.normal_incidence(oc.Lambertian_IAM(self.absorptivity, self.a_r))
		N.testing.assert_allclose(out.get_energy(), 1. - self.absorptivity)

	def test_real_reflective_IAM_normal_incidence(self):
		out = self.normal_incidence(oc.RealReflective_IAM(self.absorptivity, self.a_r, 0.))
		N.testing.assert_allclose(out.get_energy(), 1. - self.absorptivity)

	def test_lambertian_specular_IAM_normal_incidence(self):
		out = self.normal_incidence(oc.LambertianSpecular_IAM(self.absorptivity, .5, self.a_r))
		N.testing.assert_allclose(out.get_energy(), 1. - self.absorptivity)

class TestIAMAngularModel(OpticsTestCase):
	"""
	Martin and Ruiz model (cited by the IAM classes): the absorbed fraction is
	absorptivity*IAM(theta), so the reflected energy is 1 - absorptivity*IAM(theta) and
	increases towards grazing incidence.
	"""
	a_r = .16
	absorptivity = .9
	thetas = N.r_[0., .5, 1., 1.4]

	def check(self, opt):
		bund, L, normal = incoming(self.thetas)
		gm, sel = hit(bund)
		out = opt(gm, bund, sel)
		expected = 1. - self.absorptivity*martin_ruiz_IAM(N.cos(self.thetas), self.a_r)
		N.testing.assert_allclose(out.get_energy(), expected)

	def test_reflective_IAM(self):
		self.check(oc.Reflective_IAM(self.absorptivity, self.a_r))

	def test_lambertian_IAM(self):
		self.check(oc.Lambertian_IAM(self.absorptivity, self.a_r))

	def test_real_reflective_IAM(self):
		self.check(oc.RealReflective_IAM(self.absorptivity, self.a_r, 0.))

	def test_lambertian_specular_IAM(self):
		self.check(oc.LambertianSpecular_IAM(self.absorptivity, .5, self.a_r))

class TestPiecewiseAngularAbsorptance(OpticsTestCase):
	thetas = N.linspace(0., N.pi/2., 5)
	absorptance = N.r_[.1, .15, .3, .6, .9]
	inc = N.r_[0., .3, .7, 1.2, 1.5]

	def test_lambertian(self):
		bund, L, normal = incoming(N.repeat(self.inc, 400))
		gm, sel = hit(bund)
		out = oc.Lambertian_directional_axisymmetric_piecewise(self.thetas, self.absorptance)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), 1. - N.interp(N.repeat(self.inc, 400), self.thetas, self.absorptance))
		self.assert_lambertian(out.get_directions(), normal)

	def test_lambertian_spectral(self):
		"""Absorptance linear in angle and wavelength, so the 2D interpolation is exact."""
		wls = N.linspace(400e-9, 800e-9, 3)
		TH, WL = N.meshgrid(self.thetas, wls, indexing='ij')
		absorptance = .1 + .4*TH/(N.pi/2.) + .2*(WL - 400e-9)/400e-9
		inc = N.repeat(self.inc, 200)
		wl = N.tile(N.r_[450e-9, 700e-9], 500)
		bund, L, normal = incoming(inc, wavelengths=wl)
		gm, sel = hit(bund)
		opt = oc.Lambertian_directional_axisymmetric_piecewise_spectral(self.thetas, absorptance.ravel(), wls)
		out = opt(gm, bund, sel)
		expected = 1. - (.1 + .4*inc/(N.pi/2.) + .2*(wl - 400e-9)/400e-9)
		N.testing.assert_allclose(out.get_energy(), expected)
		self.assert_lambertian(out.get_directions(), normal)

	def test_lambertian_specular(self):
		n = 4000
		bund, L, normal = incoming(N.full(n, .7))
		gm, sel = hit(bund)
		opt = oc.LambertianSpecular_directional_axisymmetric_piecewise(self.thetas, self.absorptance, specularity=.3)
		out = opt(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), 1. - N.interp(.7, self.thetas, self.absorptance))
		spec = is_specular(out.get_directions(), bund, normal)
		self.assert_fraction(spec.sum(), n, .3)
		self.assert_lambertian(out.get_directions()[:,~spec], normal)

	def test_lambertian_piecewise_specular(self):
		"""Specularity also interpolated on the incidence angle."""
		n = 4000
		specularity = N.r_[.9, .7, .5, .3, .1]
		inc = N.r_[.2, 1.3]
		bund, L, normal = incoming(N.repeat(inc, n))
		gm, sel = hit(bund)
		opt = oc.Lambertian_piecewise_Specular_directional_axisymmetric_piecewise(self.thetas, self.absorptance, specularity)
		out = opt(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), 1. - N.interp(N.repeat(inc, n), self.thetas, self.absorptance))
		spec = is_specular(out.get_directions(), bund, normal).reshape(2, n)
		for i, th in enumerate(inc):
			self.assert_fraction(spec[i].sum(), n, N.interp(th, self.thetas, specularity))

class TestLambertianSpecular(OpticsTestCase):
	def test_specular_fraction_and_energy(self):
		n = 4000
		bund, L, normal = incoming(N.full(n, .4))
		gm, sel = hit(bund)
		out = oc.LambertianSpecular(.2, .6)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), .8)
		spec = is_specular(out.get_directions(), bund, normal)
		self.assert_fraction(spec.sum(), n, .6)
		self.assert_lambertian(out.get_directions()[:,~spec], normal)

class TestAngularVariation(OpticsTestCase):
	"""
	ang_var argument of the reflectors: the absorptance or the reflectance varies with the
	incidence angle, through the Martin and Ruiz IAM or a piecewise linear table.
	"""
	thetas = N.r_[0., .4, .8, 1.2, 1.5]
	inc = N.r_[0., .3, .7, 1.1, 1.4]
	table = N.r_[.1, .2, .35, .6, .9]
	a_r, c = .16, 1.
	absorptivity = .2

	def expected(self, ang_var, IAM):
		cos = N.cos(self.inc)
		if IAM:
			iam = martin_ruiz_IAM(cos, self.a_r, self.c)
			return 1. - self.absorptivity*iam if ang_var == 'absorptance' else (1. - self.absorptivity)*iam
		value = N.interp(self.inc, self.thetas, self.table)
		return 1. - value if ang_var == 'absorptance' else value

	def kwargs(self, ang_var, IAM):
		if IAM:
			return dict(absorptivity=self.absorptivity, ang_var=ang_var, IAM=(self.a_r, self.c))
		return dict(ang_var=ang_var, thetas=self.thetas, values=self.table)

	def reflectors(self, **kw):
		return {
			'Reflective': oc.Reflective(**kw),
			'Lambertian': oc.Lambertian(**kw),
			'RealReflective': oc.RealReflective(kw.get('absorptivity', 0.), 0.,
				**{k: v for k, v in kw.items() if k != 'absorptivity'}),
			'LambertianSpecular': oc.LambertianSpecular(specularity=.5, **kw),
		}

	def test_energy_all_modes_all_reflectors(self):
		for ang_var in ('absorptance', 'reflectance'):
			for IAM in (True, False):
				for name, opt in self.reflectors(**self.kwargs(ang_var, IAM)).items():
					with self.subTest(reflector=name, ang_var=ang_var, IAM=IAM):
						bund, L, normal = incoming(self.inc, energy=N.full(len(self.inc), 2.))
						gm, sel = hit(bund)
						out = opt(gm, bund, sel)
						N.testing.assert_allclose(out.get_energy(), 2.*self.expected(ang_var, IAM))

	def test_iam_modes_opposite_trends(self):
		"""Same at normal incidence; towards grazing the absorptance IAM reflects more and the
		reflectance IAM (tapering) less."""
		absorptance = self.expected('absorptance', True)
		reflectance = self.expected('reflectance', True)
		self.assertAlmostEqual(absorptance[0], reflectance[0])
		self.assertTrue((N.diff(absorptance) > 0).all())
		self.assertTrue((N.diff(reflectance) < 0).all())

	def test_iam_scalar_is_c_1(self):
		bund, L, normal = incoming(self.inc)
		gm, sel = hit(bund)
		out = oc.Reflective(.2, ang_var='absorptance', IAM=self.a_r)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), self.expected('absorptance', True))

	def test_no_angular_variation_unchanged(self):
		bund, L, normal = incoming(self.inc)
		gm, sel = hit(bund)
		N.testing.assert_allclose(oc.Reflective(.2)(gm, bund, sel).get_energy(), .8)

	def test_spectra_scaled_like_energy(self):
		for name, opt in self.reflectors(**self.kwargs('absorptance', True)).items():
			with self.subTest(reflector=name):
				bund, L, normal = incoming(self.inc, spectra=N.ones((3, len(self.inc))))
				gm, sel = hit(bund)
				out = opt(gm, bund, sel)
				N.testing.assert_allclose(out.get_spectra(), N.tile(self.expected('absorptance', True), (3, 1)))

	def test_specularity_table(self):
		n = 4000
		inc = N.r_[.2, 1.3]
		specularity = N.r_[.9, .7, .5, .3, .1]
		bund, L, normal = incoming(N.repeat(inc, n))
		gm, sel = hit(bund)
		out = oc.LambertianSpecular(.1, specularity, thetas=self.thetas)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), .9)
		spec = is_specular(out.get_directions(), bund, normal).reshape(2, n)
		for i, th in enumerate(inc):
			self.assert_fraction(spec[i].sum(), n, N.interp(th, self.thetas, specularity))

	def test_invalid_arguments(self):
		bad = [
			dict(ang_var='emittance', IAM=.16),                                    # unknown property
			dict(IAM=.16),                                                         # no ang_var
			dict(thetas=self.thetas, values=self.table),                           # no ang_var
			dict(ang_var='absorptance'),                                           # neither IAM nor table
			dict(ang_var='absorptance', IAM=.16, thetas=self.thetas, values=self.table), # both
			dict(ang_var='absorptance', thetas=self.thetas[:3], values=self.table),     # lengths differ
			dict(ang_var='absorptance', values=self.table),                        # no thetas
			dict(absorptivity=.2, ang_var='absorptance', thetas=self.thetas, values=self.table), # absorptivity unused
		]
		for kw in bad:
			with self.subTest(**{k: str(v) for k, v in kw.items()}):
				with self.assertRaises(ValueError):
					oc.Reflective(**kw)
		with self.assertRaises(ValueError):
			oc.LambertianSpecular(specularity=N.r_[.1, .2]) # specularity table without thetas

class TestSemiLambertian(OpticsTestCase):
	"""Diffuse (with absorption) within the angular range of the normal, specular beyond."""
	def test_split_by_incidence_angle(self):
		n = 2000
		inc = N.r_[N.full(n, .3), N.full(n, 1.2)] # inside, then beyond the angular range
		bund, L, normal = incoming(inc)
		gm, sel = hit(bund)
		out = oc.SemiLambertian(.2, N.pi/4.)(gm, bund, sel)
		self.assertEqual(out.get_num_rays(), 2*n)
		parents = out.get_parents()
		diffuse = parents < n
		dirs = out.get_directions()
		self.assertTrue(is_specular(dirs[:,~diffuse], bund.inherit(parents[~diffuse]), normal).all())
		self.assert_lambertian(dirs[:,diffuse], normal)
		N.testing.assert_allclose(out.get_energy()[diffuse], .8)

	def test_one_ray_per_hit_absorbing(self):
		"""One outgoing ray per hit, in selector order; specular rays are absorbed too; spectra scaled."""
		inc = N.r_[1.2, .3, 1.3, 0., .9]
		bund, L, normal = incoming(inc, energy=N.arange(1., 6.), spectra=N.ones((2, 5)))
		gm, sel = hit(bund)
		out = oc.SemiLambertian(.2, N.pi/4.)(gm, bund, sel)
		N.testing.assert_array_equal(out.get_parents(), sel)
		N.testing.assert_allclose(out.get_energy(), .8*N.arange(1., 6.))
		N.testing.assert_allclose(out.get_spectra(), .8)
		N.testing.assert_allclose(out.get_vertices(), gm.get_intersection_points_global())
		glancing = inc > N.pi/4.
		self.assertTrue(is_specular(out.get_directions()[:,glancing], bund.inherit(sel[glancing]), normal).all())

class TestPeriodicBoundary(OpticsTestCase):
	def test_translated_copy(self):
		bund, L, normal = incoming(N.r_[0., .3, .6], energy=N.r_[1., 2., 3.])
		gm, sel = hit(bund)
		out = oc.PeriodicBoundary(2.5)(gm, bund, sel)
		hits = gm.get_intersection_points_global()
		self.assertEqual(out.get_num_rays(), 6)
		# For each hit (hit order): a zero-energy ray stopped on the boundary, then the ray carried
		# on from the other side.
		N.testing.assert_allclose(out.get_vertices()[:,::2], hits)
		N.testing.assert_allclose(out.get_vertices()[:,1::2], hits + 2.5*normal[:,None])
		N.testing.assert_array_equal(out.get_energy(), N.r_[0., 1., 0., 2., 0., 3.])
		N.testing.assert_array_equal(out.get_directions(), N.repeat(bund.get_directions(), 2, axis=1))
		N.testing.assert_array_equal(out.get_parents(), N.repeat(sel, 2))

	def test_absorbant_periodic_boundary(self):
		"""Same periodic behaviour; the medium attenuation is applied to the translated ray."""
		bund, L, normal = incoming(N.r_[0., .3, .6])
		gm, sel = hit(bund)
		out = oc.AbsorbantPeriodicBoundary(2.5, .5)(gm, bund, sel)
		hits = gm.get_intersection_points_global()
		N.testing.assert_allclose(out.get_vertices()[:,::2], hits)
		N.testing.assert_allclose(out.get_vertices()[:,1::2], hits + 2.5*normal[:,None])
		N.testing.assert_allclose(out.get_energy()[1::2], N.exp(-.5*L))

class TestRefractive(OpticsTestCase):
	def test_single_ray_keeps_ray_properties(self):
		"""Outgoing rays carry the properties of their own parent ray, also when the hit rays are
		not the first rays of the bundle (single_ray=True draws reflection or refraction)."""
		th = N.r_[0., 1.05, 1.05, .2] # ray 0 does not hit; 1, 2 totally reflected in glass; 3 refracted out
		dirs = N.vstack((N.sin(th), N.zeros(4), -N.cos(th)))
		b = RayBundle(N.tile(N.c_[[0., 0., 1.]], 4), dirs, energy=N.ones(4), ref_index=N.r_[1., 1.5, 1.5, 1.5],
			wavelengths=N.r_[4e-7, 5e-7, 6e-7, 7e-7], scat_coeff=N.r_[0., 1., 2., 3.])
		sel = N.r_[1, 2, 3]
		for name, opt in (('RefractiveHomogenous', lambda: oc.RefractiveHomogenous(1., 1.5)),
				('Refractive', lambda: oc.Refractive(StubMaterial(1.), StubMaterial(1.5)))):
			with self.subTest(optics=name):
				gm, _ = hit(b)
				gm.select_rays(sel)
				out = opt()(gm, b, sel)
				order = N.argsort(out.get_parents())
				N.testing.assert_array_equal(out.get_parents()[order], sel)
				N.testing.assert_allclose(out.get_ref_index()[order].real, [1.5, 1.5, 1.])
				N.testing.assert_array_equal(out.get_wavelengths()[order], b.get_wavelengths()[sel])
				N.testing.assert_array_equal(out.get_scat_coeff()[order], b.get_scat_coeff()[sel])

	"""Material-based refraction, compared with RefractiveHomogenous (constant indices)."""
	def test_same_as_homogenous(self):
		inc = N.r_[0., .4, .9]
		bund, L, normal = incoming(inc, ref_index=N.ones(3), wavelengths=N.full(3, 600e-9))
		gm, sel = hit(bund)
		out = oc.Refractive(StubMaterial(1.), StubMaterial(1.5), single_ray=False)(gm, bund, sel)
		gm, sel = hit(bund)
		ref = oc.RefractiveHomogenous(1., 1.5, single_ray=False)(gm, bund, sel)
		N.testing.assert_allclose(out.get_vertices(), ref.get_vertices())
		N.testing.assert_allclose(out.get_directions(), ref.get_directions())
		N.testing.assert_allclose(out.get_energy(), ref.get_energy())
		N.testing.assert_allclose(out.get_ref_index().real, ref.get_ref_index().real)

	def test_normal_incidence_fresnel(self):
		bund, L, normal = incoming(N.zeros(2), ref_index=N.ones(2), wavelengths=N.full(2, 600e-9))
		gm, sel = hit(bund)
		out = oc.Refractive(StubMaterial(1.), StubMaterial(1.5), single_ray=False)(gm, bund, sel)
		R = ((1. - 1.5)/(1. + 1.5))**2
		N.testing.assert_allclose(out.get_energy(), N.r_[R, 1. - R, R, 1. - R]) # hit order

	def test_single_ray_reflected_fraction(self):
		n = 20000
		bund, L, normal = incoming(N.zeros(n), ref_index=N.ones(n), wavelengths=N.full(n, 600e-9))
		gm, sel = hit(bund)
		out = oc.Refractive(StubMaterial(1.), StubMaterial(1.5))(gm, bund, sel)
		self.assertEqual(out.get_num_rays(), n)
		N.testing.assert_allclose(out.get_energy(), 1.)
		reflected = out.get_directions()[2] > 0
		self.assert_fraction(reflected.sum(), n, ((1. - 1.5)/(1. + 1.5))**2)

class TestFresnelConductor(OpticsTestCase):
	def test_normal_incidence(self):
		m = .5 + 3j
		bund, L, normal = incoming(N.zeros(2), wavelengths=N.full(2, 600e-9))
		gm, sel = hit(bund)
		out = oc.FresnelConductorHomogenous(1., StubMaterial(m))(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), abs((1. - m)/(1. + m))**2)
		self.assertTrue(is_specular(out.get_directions(), bund, normal).all())

class TestAttenuation(OpticsTestCase):
	"""
	Attenuation in the medium the rays travelled through before the hit:
	energy * exp(-a_c*L), a_c chosen by the medium (refractive index) of the incident ray.
	"""
	a_c = [0., .5] # medium 1 (n=1) is clear, medium 2 (n=1.5) absorbs
	inc = N.r_[0., .3, .6]

	def energy_per_parent(self, opt, n_medium, **props):
		props.setdefault('wavelengths', N.full(3, 600e-9))
		bund, L, normal = incoming(self.inc, ref_index=N.full(3, n_medium), **props)
		gm, sel = hit(bund)
		out = opt(gm, bund, sel)
		return N.bincount(out.get_parents(), out.get_energy(), minlength=3), L

	def check(self, make, **props):
		E, L = self.energy_per_parent(make(), 1., **props)
		N.testing.assert_allclose(E, 1.)
		E, L = self.energy_per_parent(make(), 1.5, **props)
		N.testing.assert_allclose(E, N.exp(-.5*L))

	def test_refractive_transmissive_homogenous(self):
		self.check(lambda: oc.RefractiveTransmissiveHomogenous(1., 1.5, self.a_c, single_ray=False))

	def test_refractive_absorbant_homogenous(self):
		self.check(lambda: oc.RefractiveAbsorbantHomogenous(1., 1.5, single_ray=False,
			attenuation_coefficient_1=self.a_c[0], attenuation_coefficient_2=self.a_c[1]))

	def test_refractive_absorbant(self):
		self.check(lambda: oc.RefractiveAbsorbant(StubMaterial(1.), StubMaterial(1.5), single_ray=False,
			attenuation_coefficient_1=self.a_c[0], attenuation_coefficient_2=self.a_c[1]))

	def test_refractive_absorbant_homogenous_without_coefficients(self):
		"""Without given coefficients and with real indices, nothing is attenuated."""
		E, L = self.energy_per_parent(oc.RefractiveAbsorbantHomogenous(1., 1.5, single_ray=False), 1.5)
		N.testing.assert_allclose(E, 1.)

	def test_lambertian_absorbant(self):
		bund, L, normal = incoming(self.inc)
		gm, sel = hit(bund)
		opt = oc.LambertianAbsorbant(absorptivity=.2, attenuation_coefficient=.5)
		out = opt(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy(), N.exp(-.5*L)*.8)
		N.testing.assert_allclose(opt.attenuations, 1. - N.exp(-.5*L))
		self.assertTrue((N.dot(normal, out.get_directions()) >= 0.).all())

	def test_complex_index_attenuates_in_incident_medium(self):
		"""Without given coefficients, the attenuation uses the absorption index k of the medium
		the ray travelled through (the incident ray's), not the one it enters."""
		k, wl = 1e-7, 600e-9
		m2 = 1.5 + k*1j
		opt = lambda: oc.RefractiveAbsorbantHomogenous(1., m2, single_ray=False)
		E, L = self.energy_per_parent(opt(), m2)
		N.testing.assert_allclose(E, N.exp(-4.*N.pi*k*L/wl))
		E, L = self.energy_per_parent(opt(), 1.)
		N.testing.assert_allclose(E, 1.)

	def test_absorption_not_counted_as_attenuation(self):
		"""An absorber on an attenuating medium counts surface absorption only; the
		attenuator counts the volume attenuation."""
		bund, L, normal = incoming(self.inc)
		gm, sel = hit(bund)
		opt = oc.LambertianAbsorbantAttenuatorAbsorber(absorptivity=.2, attenuation_coefficient=.5)
		opt(gm, bund, sel)
		absorbed, attenuated = opt.get_all_hits() # accountants order: absorber, attenuator
		N.testing.assert_allclose(attenuated, 1. - N.exp(-.5*L))
		N.testing.assert_allclose(absorbed, .2*N.exp(-.5*L))

	def test_scattering_absorbant_periodic_boundary_path(self):
		"""Without scattering, the translated ray is attenuated over the path to the boundary,
		not to its translated vertex."""
		bund, L, normal = incoming(self.inc, scat_coeff=N.zeros(3))
		gm, sel = hit(bund)
		out = oc.ScatteringAbsorbantPeriodicBoundary(2.5, 0., 0., .5)(gm, bund, sel)
		N.testing.assert_allclose(out.get_energy()[::2], 0.)
		N.testing.assert_allclose(out.get_energy()[1::2], N.exp(-.5*L))

class TestScattering(OpticsTestCase):
	"""Volume scattering: a ray travelling L in a medium of scattering coefficient s
	scatters before reaching the surface with probability 1 - exp(-s*L)."""
	n = 4000
	s_c = .5

	def rays(self, s_c, **props):
		bund, L, normal = incoming(N.zeros(self.n), scat_coeff=N.full(self.n, s_c), **props)
		gm, sel = hit(bund)
		return bund, gm, sel

	def check_scattered(self, out, bund):
		"""Scattered rays have their vertex between the ray vertex and the surface (z in ]0, 1[)."""
		scattered = (out.get_vertices()[2] > 1e-9) & (out.get_vertices()[2] < 1. - 1e-9)
		self.assert_fraction(len(N.unique(out.get_parents()[scattered])), self.n, 1. - N.exp(-self.s_c))
		self.assertTrue((out.get_energy() <= bund.get_energy()[out.get_parents()] + 1e-12).all())

	def test_scattering_periodic_boundary(self):
		bund, gm, sel = self.rays(self.s_c)
		out = oc.ScatteringPeriodicBoundary(2., self.s_c, 0.)(gm, bund, sel)
		self.check_scattered(out, bund)

	def test_scattering_absorbant_periodic_boundary(self):
		bund, gm, sel = self.rays(self.s_c)
		out = oc.ScatteringAbsorbantPeriodicBoundary(2., self.s_c, 0., .1)(gm, bund, sel)
		self.check_scattered(out, bund)

	def test_refractive_scattering_homogenous(self):
		bund, gm, sel = self.rays(self.s_c, ref_index=N.ones(self.n))
		out = oc.RefractiveScatteringHomogenous(1., 1.5, self.s_c, 0., 0., 0., single_ray=False)(gm, bund, sel)
		self.check_scattered(out, bund)

	def test_refractive_scattering_homogenous_clear_medium(self):
		"""No scattering in a clear medium: same as RefractiveHomogenous."""
		bund, L, normal = incoming(N.r_[0., .4, .9], ref_index=N.ones(3), scat_coeff=N.zeros(3))
		gm, sel = hit(bund)
		out = oc.RefractiveScatteringHomogenous(1., 1.5, 0., .5, 0., 0., single_ray=False)(gm, bund, sel)
		gm, sel = hit(bund)
		ref = oc.RefractiveHomogenous(1., 1.5, single_ray=False)(gm, bund, sel)
		N.testing.assert_allclose(out.get_directions(), ref.get_directions())
		N.testing.assert_allclose(out.get_energy(), ref.get_energy())

	def test_refractive_scattering(self):
		bund, gm, sel = self.rays(self.s_c, ref_index=N.ones(self.n), wavelengths=N.full(self.n, 600e-9))
		opt = oc.RefractiveScattering(StubMaterial(1.), StubMaterial(1.5), self.s_c, 0., 0., 0., single_ray=False)
		self.check_scattered(opt(gm, bund, sel), bund)

	def test_refractive_scattering_absorbant(self):
		bund, gm, sel = self.rays(self.s_c, ref_index=N.ones(self.n), wavelengths=N.full(self.n, 600e-9))
		opt = oc.RefractiveScatteringAbsorbant(StubMaterial(1.), StubMaterial(1.5), self.s_c, 0., 0., 0.,
			attenuation_coefficient_1=0., attenuation_coefficient_2=0., single_ray=False)
		self.check_scattered(opt(gm, bund, sel), bund)

	def test_scaling(self):
		"""With scaling, scene lengths are multiplied by the scaling to get physical lengths."""
		bund, gm, sel = self.rays(self.s_c)
		out = oc.ScatteringPeriodicBoundary(2., self.s_c, 0., scaling=2.)(gm, bund, sel)
		scattered = (out.get_vertices()[2] > 1e-9) & (out.get_vertices()[2] < 1. - 1e-9)
		self.assert_fraction(scattered.sum(), self.n, 1. - N.exp(-2.*self.s_c))

	def test_periodic_remaining_path(self):
		"""Rays crossing the periodic boundary unscattered carry the path left before scattering
		(imaginary part of the scattering coefficient, physical units). On the next boundary,
		they scatter exactly there if it is shorter than the path to the boundary."""
		for scaling in (1., 2.):
			with self.subTest(scaling=scaling):
				bund, gm, sel = self.rays(self.s_c)
				opt = oc.ScatteringPeriodicBoundary(2., self.s_c, 0., scaling=scaling)
				out = opt(gm, bund, sel)
				moved = out.get_energy() > 0.
				moved &= N.isclose(out.get_vertices()[2], 2.) # translated by 2 along the normal
				b2 = out.inherit(N.flatnonzero(moved))
				left = b2.get_scat_coeff().imag
				N.testing.assert_array_equal(b2.get_scat_coeff().real, self.s_c)
				self.assertTrue((left > 0.).all())
				# second boundary: the plane z=0 again, at distance 2 (2*scaling in physical units)
				b2.set_directions(N.tile(N.c_[[0., 0., -1.]], b2.get_num_rays()))
				gm2, sel2 = hit(b2)
				out2 = opt(gm2, b2, sel2)
				z = out2.get_vertices()[2]
				scattered = (z > 1e-9) & (z < 2. - 1e-9)
				translated = N.isclose(z, 4.)
				expected = left < 2.*scaling
				N.testing.assert_array_equal(N.isin(sel2, out2.get_parents()[scattered]), expected)
				N.testing.assert_allclose(2. - out2.get_vertices()[2, scattered], left[out2.get_parents()[scattered]]/scaling)
				# scattered rays used up the remaining path, the others carry what is left
				N.testing.assert_array_equal(out2.get_scat_coeff()[scattered].imag, 0.)
				N.testing.assert_allclose(out2.get_scat_coeff()[translated].imag,
					left[out2.get_parents()[translated]] - 2.*scaling)

	def test_complex_scattering_coefficient_medium(self):
		"""A remaining path length (imaginary part) does not change the medium seen by the refraction."""
		n = 200
		bund, L, normal = incoming(N.zeros(n), ref_index=N.ones(n), scat_coeff=N.full(n, .5 + 100j))
		gm, sel = hit(bund)
		out = oc.RefractiveScatteringHomogenous(1., 1.5, .5, .1, 0., 0., single_ray=True)(gm, bund, sel)
		refracted = out.get_ref_index() == 1.5
		self.assertTrue(refracted.any() and (~refracted).any())
		N.testing.assert_array_equal(out.get_scat_coeff()[refracted], .1)
		N.testing.assert_array_equal(out.get_scat_coeff()[~refracted], .5)

class TestBiFacial(OpticsTestCase):
	def rays(self):
		top, L, _ = incoming(N.r_[0., .3])
		bottom, L, _ = incoming(N.r_[.1, .5], from_below=True)
		bund = top + bottom
		gm, sel = hit(bund)
		return bund, gm, sel

	def test_front_and_back_optics(self):
		bund, gm, sel = self.rays()
		out = oc.BiFacial(oc.Reflective(.1), oc.Reflective(.6))(gm, bund, sel)
		order = N.argsort(out.get_parents())
		N.testing.assert_array_equal(out.get_parents()[order], sel)
		N.testing.assert_allclose(out.get_energy()[order], N.r_[.9, .9, .4, .4])
		N.testing.assert_allclose(out.get_vertices()[:,order], gm.get_intersection_points_global())

	def test_accounting_per_side(self):
		"""Each side's accountants only see the rays hitting that side."""
		front, back = oc.ReflectiveReceiver(.1), oc.ReflectiveReceiver(.6)
		bund, gm, sel = self.rays()
		oc.BiFacial(front, back)(gm, bund, sel)
		N.testing.assert_allclose(front.get_all_hits()[0], N.r_[.1, .1])
		N.testing.assert_allclose(back.get_all_hits()[0], N.r_[.6, .6])
		# hit locations of each side
		hits = gm.get_intersection_points_global()
		N.testing.assert_allclose(front.get_all_hits()[1], hits[:,:2])
		N.testing.assert_allclose(back.get_all_hits()[1], hits[:,2:])

	def test_side_optics_see_their_normals(self):
		"""Each side's optics gets the hit points and normals of its own rays only."""
		bund, gm, sel = self.rays()
		out = oc.BiFacial(oc.Lambertian(), oc.Lambertian())(gm, bund, sel)
		N.testing.assert_allclose(out.get_vertices(), gm.get_intersection_points_global()[:,out.get_parents()])
		up = out.get_parents() < 2 # front rays come from above and go back up
		self.assertTrue((out.get_directions()[2, up] > 0.).all())
		self.assertTrue((out.get_directions()[2, ~up] < 0.).all())

	def test_hits_without_accountants(self):
		bifacial = oc.BiFacial(oc.Reflective(.1), oc.ReflectiveReceiver(.6))
		bund, gm, sel = self.rays()
		bifacial(gm, bund, sel)
		front, back = bifacial.get_all_hits()
		self.assertEqual(front, [])
		N.testing.assert_allclose(back[0], N.r_[.6, .6])
		bifacial.reset() # the side without accountants is skipped

	def test_reset(self):
		front, back = oc.ReflectiveReceiver(.1), oc.ReflectiveReceiver(.6)
		bifacial = oc.BiFacial(front, back)
		bund, gm, sel = self.rays()
		bifacial(gm, bund, sel)
		bifacial.reset()
		self.assertEqual(len(front.get_all_hits()[0]), 0)
		self.assertEqual(len(back.get_all_hits()[0]), 0)

class TestAccountants(OpticsTestCase):
	"""Base accountants: count() on successive interactions, get_data() aggregates, reset() empties."""
	def interaction(self, thetas, energy):
		bund, L, normal = incoming(thetas, energy=energy, wavelengths=N.full(len(thetas), 500e-9))
		gm, sel = hit(bund)
		out = oc.Reflective(.25)(gm, bund, sel)
		return dict(geometry=gm, rays=bund, selector=sel, new_bundle=out)

	def run_twice(self, accountant, **extra):
		first = self.interaction(N.r_[0., .3], N.r_[1., 2.])
		second = self.interaction(N.r_[.6], N.r_[4.])
		accountant.count(**first, **extra.get('first', {}))
		accountant.count(**second, **extra.get('second', {}))
		return first, second

	def check_reset(self, accountant, empty_shape):
		accountant.reset()
		self.assertEqual(N.shape(accountant.get_data()), empty_shape)

	def test_location(self):
		acc = oc.LocationAccountant()
		first, second = self.run_twice(acc)
		N.testing.assert_allclose(acc.get_data(), N.hstack((first['geometry'].get_intersection_points_global(),
			second['geometry'].get_intersection_points_global())))
		self.check_reset(acc, (3, 0))

	def test_absorption(self):
		acc = oc.AbsorptionAccountant()
		self.run_twice(acc)
		N.testing.assert_allclose(acc.get_data(), .25*N.r_[1., 2., 4.])
		self.check_reset(acc, (0,))

	def test_reception(self):
		acc = oc.ReceptionAccountant()
		self.run_twice(acc)
		N.testing.assert_allclose(acc.get_data(), N.r_[1., 2., 4.])
		self.check_reset(acc, (0,))

	def test_scattering(self):
		acc = oc.ScatteringAccountant()
		self.run_twice(acc)
		N.testing.assert_allclose(acc.get_data(), .75*N.r_[1., 2., 4.])
		self.check_reset(acc, (0,))

	def test_direction(self):
		acc = oc.DirectionAccountant()
		first, second = self.run_twice(acc)
		N.testing.assert_allclose(acc.get_data(), N.hstack((first['rays'].get_directions(), second['rays'].get_directions())))
		self.check_reset(acc, (3, 0))

	def test_normal(self):
		acc = oc.NormalAccountant()
		self.run_twice(acc)
		N.testing.assert_allclose(acc.get_data(), N.tile(N.c_[[0., 0., 1.]], (1, 3)))
		self.check_reset(acc, (3, 0))

	def test_spectral(self):
		acc = oc.SpectralAccountant()
		self.run_twice(acc)
		N.testing.assert_allclose(acc.get_data(), N.full(3, 500e-9))
		self.check_reset(acc, (0,))

	def test_attenuation(self):
		acc = oc.AttenuationAccountant()
		self.run_twice(acc, first={'attenuations': N.r_[.1, .2]}, second={'attenuations': N.r_[.3]})
		N.testing.assert_allclose(acc.get_data(), N.r_[.1, .2, .3])
		self.check_reset(acc, (0,))

	def test_no_absorber_on_refractive_and_periodic(self):
		"""Refractive and periodic boundary optics do not absorb at the surface and give several or
		reordered rays per hit: their Absorber, Receiver and Detector combinations do not exist and
		explain why."""
		for name in ('RefractiveHomogenousAbsorber', 'RefractiveHomogenousReceiver',
				'RefractiveAbsorbantHomogenousAttenuatorAbsorber', 'RefractiveScatteringDetector',
				'PeriodicBoundaryDetector', 'AbsorbantPeriodicBoundaryAbsorber'):
			with self.subTest(name=name):
				self.assertFalse(hasattr(oc, name))
				with self.assertRaisesRegex(AttributeError, 'do not absorb energy'):
					getattr(oc, name)
				with self.assertRaisesRegex(ImportError, name):
					exec('from tracer.optics_callables import ' + name, {})
		with self.assertRaisesRegex(AttributeError, 'has no attribute'):
			oc.NotAnOpticsClass

	def test_alias_composition(self):
		"""Aliases stand for exactly their accountants: a combination with more accountants does not
		take the alias name (e.g. Absorber + Transmitter is not a Transmitter)."""
		expected = {'ReflectiveTransmitter': ['ScatteringAccountant', 'LocationAccountant'],
			'ReflectiveReceiver': ['AbsorptionAccountant', 'LocationAccountant'],
			'ReflectiveDetector': ['AbsorptionAccountant', 'LocationAccountant', 'DirectionAccountant'],
			'ReflectiveDirectionalTransmitter': ['ScatteringAccountant', 'LocationAccountant', 'DirectionAccountant'],
			'ReflectiveAbsorberTransmitter': ['AbsorptionAccountant', 'ScatteringAccountant', 'LocationAccountant'],
			'ReflectiveHyperspectralAbsorberReceiver': ['AbsorptionAccountant', 'HyperspectralAbsorptionAccountant', 'LocationAccountant']}
		for name, accs in expected.items():
			with self.subTest(name=name):
				self.assertEqual([type(a).__name__ for a in getattr(oc, name)().accountants], accs)

	def test_other_accountants_still_available(self):
		for name in ('RefractiveHomogenousLocation', 'RefractiveHomogenousTransmitter',
				'RefractiveAbsorbantHomogenousAttenuator', 'PeriodicBoundaryLocation',
				'FresnelConductorHomogenousAbsorber', 'ReflectiveReceiver'):
			with self.subTest(name=name):
				self.assertTrue(issubclass(getattr(oc, name), oc.OpticsCallable))

if __name__ == '__main__':
	unittest.main()
