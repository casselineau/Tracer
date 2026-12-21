"""RayBundleView: rays of a bundle copied only when read, as the engine passes them to surfaces."""
import unittest

import numpy as N

from tracer.ray_bundle import RayBundle, RayBundleView

class TestRayBundleView(unittest.TestCase):
	def setUp(self):
		n = 7
		r = N.random.RandomState(1)
		self.b = RayBundle(r.rand(3, n), r.rand(3, n), energy=r.rand(n), parents=N.arange(n), ref_index=N.ones(n),
			wavelengths=N.tile(N.linspace(1., 2., 4)[:, None], (1, n)))
		self.b._create_property('spectra', r.rand(4, n))
		self.rel = N.array([5, 1, 3, 6])

	def test_reads_and_inherit_match_a_copy(self):
		v = RayBundleView(self.b, self.rel)
		c = self.b.inherit(self.rel)
		self.assertEqual(v.get_num_rays(), 4)
		self.assertFalse(v._copied) # nothing copied yet
		for p in ('vertices', 'directions', 'energy', 'parents', 'ref_index', 'wavelengths', 'spectra'):
			N.testing.assert_array_equal(getattr(v, 'get_' + p)(N.array([2, 0])), getattr(c, 'get_' + p)(N.array([2, 0])))
		self.assertFalse(v._copied) # selected rays: read from the parent
		sel = N.array([3, 0])
		a, b = v.inherit(sel, energy=N.r_[9., 8.]), c.inherit(sel, energy=N.r_[9., 8.])
		for attr in c._check_attr:
			N.testing.assert_array_equal(a.__dict__['get' + attr](), b.__dict__['get' + attr]())
		N.testing.assert_array_equal(v.get_spectra(), c.get_spectra())
		self.assertEqual(list(v._copied), ['_spectra']) # read in full: copied once
		N.testing.assert_array_equal(v._vertices, c._vertices) # direct reads too
		self.assertTrue(v.has_property('spectra'))

	def test_view_of_a_view_and_setters(self):
		v = RayBundleView(RayBundleView(self.b, self.rel), N.array([3, 0]))
		self.assertIs(v._parent, self.b)
		N.testing.assert_array_equal(v._rel, [6, 5])
		v.set_energy(N.r_[1., 2.])
		N.testing.assert_array_equal(v.get_energy(), [1., 2.])
		N.testing.assert_array_equal(self.b.get_energy()[[6, 5]], self.b.inherit(N.r_[6, 5]).get_energy()) # parent untouched
		v.set_energy(7., N.array([1]))
		N.testing.assert_array_equal(v.get_energy(), [1., 7.])

	def test_hyperspectral(self):
		"""A view of hyperspectral rays is hyperspectral, and so are the bundles it gives."""
		from tracer import spectral
		from tracer.sources import make_hyperspectral
		r = N.random.RandomState(2)
		b = make_hyperspectral(RayBundle(r.rand(3, 7), r.rand(3, 7), energy=r.rand(7)), N.linspace(400e-9, 700e-9, 4),
			N.r_[1., 2., 1.5, .5])
		v = RayBundleView(RayBundleView(b, self.rel), N.array([2, 0]))
		self.assertTrue(spectral.is_hyperspectral(v))
		N.testing.assert_array_equal(v.spectral_grid, b.spectral_grid)
		for out in (v.inherit(), v.inherit(N.array([1]))):
			self.assertTrue(spectral.is_hyperspectral(out))
			N.testing.assert_array_equal(out.spectral_grid, b.spectral_grid)
		N.testing.assert_array_equal(v.inherit().get_spectra(), b.get_spectra()[:, self.rel[[2, 0]]])

if __name__ == '__main__':
	unittest.main()
