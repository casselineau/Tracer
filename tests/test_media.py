"""Media (tracer.media): identity, ray tags, side resolution, and the volume steps against the classes they replace."""
import unittest
import numpy as N

from tracer.media import Medium, HenyeyGreenstein, resolve, scatter, attenuate, UNTAGGED
from tracer.ray_bundle import RayBundle, concatenate_rays
from tracer import optics_callables as oc

class Glass(object):
	"""A dispersive material: n(lambda) = 1.5 + 4000/lambda**2 + 1e-6j*lambda."""
	def m(self, wl):
		wl = N.asarray(wl, dtype=float)
		return 1.5 + 4000./wl**2 + 1e-6j*wl

def rays(n=500, seed=0, **kw):
	rng = N.random.default_rng(seed)
	v = rng.uniform(-1., 1., (3, n))
	d = rng.normal(size=(3, n))
	d /= N.linalg.norm(d, axis=0)
	return RayBundle(v, d, energy=rng.uniform(.5, 1., n), **kw)

def hyper(n=300, seed=1, **kw):
	grid = N.linspace(400., 800., 9)
	b = rays(n, seed, spectral_grid=grid, **kw)
	S = N.random.default_rng(seed).uniform(0., 1., (len(grid), n))
	b._create_property('spectra', S)
	from tracer import spectral
	b.set_energy(spectral.integrate(S, grid))
	return b

class TestMedium(unittest.TestCase):
	def test_interned(self):
		a = Medium(1.5, attenuation=200.)
		self.assertIs(Medium(1.5, attenuation=200.), a)
		self.assertIsNot(Medium(1.5, attenuation=100.), a)
		self.assertIs(Medium(1.5, attenuation=0.), Medium(1.5)) # real index: no attenuation either way
		self.assertIsNot(Medium(1.5+.01j, attenuation=0.), Medium(1.5+.01j)) # 0 overrides k
		hg = HenyeyGreenstein(5., .7)
		self.assertIs(Medium(1., scattering=hg), Medium(1., scattering=HenyeyGreenstein(5., .7)))
		g = Glass()
		self.assertIs(Medium(g), Medium(g))
		self.assertIsNot(Medium(g), Medium(Glass())) # materials: by identity
		import pickle
		self.assertIs(pickle.loads(pickle.dumps(a)), a)

	def test_set_medium(self):
		b = rays(10)
		glass = Medium(1.5)
		b.set_medium(glass)
		self.assertEqual(b.get_media(), [glass]*10)
		N.testing.assert_array_equal(b.get_ref_index(), 1.5)
		fog = Medium(1., scattering=HenyeyGreenstein(2.))
		b.set_medium(fog, N.arange(5))
		self.assertEqual(b.get_media(), [fog]*5 + [glass]*5)
		N.testing.assert_array_equal(b.get_scat_coeff(), [2.]*5 + [0.]*5)
		# Dispersive: the index at the rays' wavelengths
		w = rays(4, wavelengths=N.r_[400., 500., 600., 700.])
		w.set_medium(Medium(Glass()))
		N.testing.assert_array_equal(w.get_ref_index(), Glass().m(N.r_[400., 500., 600., 700.]))

	def test_tags_kept_when_joined(self):
		a, b = rays(3), rays(4, seed=2)
		a.set_medium(Medium(1.5))
		for joined in (concatenate_rays([b, a]), b + a, a + b):
			tags = joined.get_medium_tag()
			self.assertEqual(sorted(tags.tolist()), [UNTAGGED]*4 + [Medium(1.5).tag]*3)

class TestResolve(unittest.TestCase):
	def test_tags(self):
		air, glass, fog = Medium(1.), Medium(1.5), Medium(1., scattering=HenyeyGreenstein(3.))
		b = rays(6)
		b.set_medium(glass, N.arange(3))
		b.set_medium(air, N.arange(3, 6))
		N.testing.assert_array_equal(resolve((air, glass), b, N.arange(6)), [1, 1, 1, 0, 0, 0])
		b.set_medium(fog, N.r_[0])
		with self.assertRaises(ValueError): # in fog, at a surface between air and glass
			resolve((air, glass), b, N.arange(6))
		with self.assertRaises(ValueError): # surface in glass only
			resolve((glass,), b, N.arange(6))

	def test_untagged(self):
		air, glass = Medium(1.), Medium(1.5)
		b = rays(4, ref_index=N.r_[1., 1.5, 1.5, 1.])
		N.testing.assert_array_equal(resolve((air, glass), b, N.arange(4)), [0, 1, 1, 0])
		N.testing.assert_array_equal(resolve((glass,), b, N.arange(4)), 0) # a single medium: that one
		# Same index: the scattering coefficient tells
		clear, fog = Medium(1.), Medium(1., scattering=HenyeyGreenstein(3.))
		b._create_property('scat_coeff', N.r_[0., 3., 3., 0.])
		N.testing.assert_array_equal(resolve((clear, fog), b, N.arange(4)), [0, 1, 1, 0])
		# Nothing tells: an error asking for a medium
		with self.assertRaises(ValueError):
			resolve((Medium(1.), Medium(1., attenuation=5.)), b, N.arange(4))

class TestVolume(unittest.TestCase):
	def test_scatter_as_before(self):
		"""Same draws, same scattering points and directions as optics_callables.Scattering."""
		old = oc.RefractiveScatteringHomogenous(1., 1.5, 2., .5, .7, -.3)
		media = (Medium(1., scattering=HenyeyGreenstein(2., .7)), Medium(1.5, scattering=HenyeyGreenstein(.5, -.3)))
		b = rays(2000, ref_index=N.where(N.arange(2000) % 3, 1., 1.5))
		b._create_property('scat_coeff', N.where(N.arange(2000) % 3, 2., .5))
		sel = N.arange(0, 2000, 2)
		inters = b.get_vertices(sel) + 3.*b.get_directions(sel)
		N.random.seed(3)
		ref, nonscat = old._make_scattering_bundle(b, sel, inters, b.get_directions(sel))
		N.random.seed(3)
		side = resolve(media, b, sel)
		scat, points, dirs, _ = scatter(media, side, b, sel, inters)
		N.testing.assert_array_equal(scat, ~nonscat)
		N.testing.assert_array_equal(points, ref.get_vertices())
		N.testing.assert_array_equal(dirs, ref.get_directions())

	def check_attenuation(self, old, media, prev, sel, rtol=0.):
		new = prev.inherit(sel, vertices=prev.get_vertices(sel) + .3*prev.get_directions(sel), parents=sel)
		a, b = new.inherit(), new.inherit()
		old.attenuate(prev, a)
		lost, spectral_lost = attenuate(media, resolve(media, prev, sel), prev, b)
		N.testing.assert_allclose(b.get_energy(), a.get_energy(), rtol=rtol, atol=0.)
		N.testing.assert_allclose(lost, old.attenuations, rtol=0., atol=rtol*N.abs(a.get_energy()).max())
		if old.spectral_attenuations is not None:
			N.testing.assert_array_equal(b.get_spectra(), a.get_spectra())
			N.testing.assert_array_equal(spectral_lost, old.spectral_attenuations)

	def test_attenuation_as_before(self):
		sel = N.arange(0, 400, 3)
		ref = N.where(N.arange(400) % 2, 1., 1.5)
		# Grey coefficients
		old = oc.RefractiveAbsorbantHomogenous(1., 1.5, attenuation_coefficient_1=.5, attenuation_coefficient_2=2.)
		self.check_attenuation(old, (Medium(1., attenuation=.5), Medium(1.5, attenuation=2.)), rays(400, ref_index=ref), sel)
		old = oc.RefractiveAbsorbantHomogenous(1., 1.5, attenuation_coefficient_2=2., scaling=10.)
		self.check_attenuation(old, (Medium(1., scaling=10.), Medium(1.5, attenuation=2., scaling=10.)),
			rays(400, ref_index=ref), sel)
		# Absorption index, one wavelength per ray
		refk = N.where(N.arange(400) % 2, 1., 1.5+1e-4j)
		old = oc.RefractiveAbsorbantHomogenous(1., 1.5+1e-4j)
		self.check_attenuation(old, (Medium(1.), Medium(1.5+1e-4j)),
			rays(400, ref_index=refk, wavelengths=N.full(400, 550.)), sel)
		# Hyperspectral: per wavelength (absorption index), grey (coefficients). The former code set
		# the energy of the rays in the clear medium to the integral of their (unchanged) spectra:
		# the same within rounding.
		self.check_attenuation(oc.RefractiveAbsorbantHomogenous(1., 1.5+1e-4j), (Medium(1.), Medium(1.5+1e-4j)),
			hyper(400, ref_index=refk), sel, rtol=1e-14)
		self.check_attenuation(oc.RefractiveAbsorbantHomogenous(1., 1.5, attenuation_coefficient_2=2.),
			(Medium(1.), Medium(1.5, attenuation=2.)), hyper(400, ref_index=ref), sel)
		# Dispersive material, hyperspectral
		g = Glass()
		old = oc.RefractiveAbsorbant(oc_air(), g)
		h = hyper(400)
		grid = h.spectral_grid
		h.set_ref_index(N.where(N.arange(400) % 2, oc_air().m(grid[:1])[0], g.m(grid[:1])[0]))
		self.check_attenuation(old, (Medium(oc_air()), Medium(g)), h, sel)

_AIR = None
def oc_air():
	global _AIR
	if _AIR is None:
		class Air(object):
			def m(self, wl):
				return N.ones(N.shape(wl), dtype=complex)
		_AIR = Air()
	return _AIR

if __name__ == '__main__':
	unittest.main()
