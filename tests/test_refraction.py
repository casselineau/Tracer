"""Refractor (tracer.refraction): the former refractive classes (now its presets, bitwise the same as the former code when replaced) against Refractor built from media, ray by ray with the same random draws."""
import unittest
import numpy as N

from tests.test_media import rays, hyper, Glass, oc_air
from tracer import optics_callables as oc
from tracer.media import Medium, HenyeyGreenstein as HG
from tracer.refraction import Refractor, SlopeError, Rough

class Geom(object):
	"""Hits 0.7 along the rays, with random normals (both sides of the surface)."""
	def __init__(self, b, sel):
		self.p = b.get_vertices(sel) + .7*b.get_directions(sel)
		n = N.random.default_rng(9).normal(size=(3, len(sel)))
		self.n = n/N.linalg.norm(n, axis=0)
	def get_normals(self):
		return self.n
	def get_intersection_points_global(self):
		return self.p

N_RAYS = 3000
SEL = N.arange(0, N_RAYS, 2)
SIDE = N.arange(N_RAYS) % 3 != 0 # rays in the first medium
G, A = Glass(), oc_air()
WL = N.random.default_rng(2).uniform(400., 800., N_RAYS)

def plain():
	return rays(N_RAYS, ref_index=N.where(SIDE, 1., 1.5))

def mono():
	return rays(N_RAYS, ref_index=N.where(SIDE, A.m(WL), G.m(WL)), wavelengths=WL)

def spectra(): # hyperspectral rays in the dispersive media (index at the grid's first node)
	h = hyper(N_RAYS)
	g0 = h.spectral_grid[:1]
	h.set_ref_index(N.where(SIDE, A.m(g0)[0], G.m(g0)[0]))
	return h

def scattering(b):
	b._create_property('scat_coeff', N.where(SIDE, .4, 1.3))
	return b

class TestAsBefore(unittest.TestCase):
	def check(self, old, new, b, attenuating=None):
		if attenuating is not None:
			new.attenuating = attenuating
		g = Geom(b, SEL)
		N.random.seed(5)
		ref = old(g, b, SEL)
		N.random.seed(5)
		out = new(g, b, SEL)
		order = N.argsort(ref.get_parents(), kind='stable') # hit order (reflected first)
		self.assertEqual(out.get_num_rays(), ref.get_num_rays())
		for p in ('parents', 'vertices', 'directions', 'energy', 'ref_index', 'spectra', 'scat_coeff'):
			r = getattr(ref, '_' + p, None)
			if r is None:
				continue
			N.testing.assert_array_equal(getattr(out, 'get_' + p)(), r[..., order], err_msg=p)
		if getattr(old, 'attenuations', None) is not None:
			N.testing.assert_array_equal(new.attenuations, old.attenuations[order])

	def test_smooth(self):
		for single in (True, False):
			with self.subTest(single=single):
				self.check(oc.RefractiveHomogenous(1., 1.5, single_ray=single), Refractor((1., 1.5), single_ray=single), plain())
				self.check(oc.RefractiveHomogenous(1., 1.5, single_ray=single, sigma=.05),
					Refractor((1., 1.5), SlopeError(.05), single_ray=single), plain())
				self.check(oc.RefractiveHomogenous(1., 1.5, single_ray=single), Refractor((1., 1.5), single_ray=single), hyper(N_RAYS, ref_index=N.where(SIDE, 1., 1.5)))

	def test_dispersive(self):
		"""The former classes ignored the absorption index of the materials: attenuating off."""
		for single in (True, False):
			with self.subTest(single=single):
				self.check(oc.Refractive(A, G, single_ray=single), Refractor((A, G), single_ray=single), mono(), False)
				self.check(oc.Refractive(A, G, single_ray=single), Refractor((A, G), single_ray=single), spectra(), False)

	def test_volumes(self):
		for single in (True, False):
			with self.subTest(single=single):
				self.check(oc.RefractiveAbsorbantHomogenous(1., 1.5, single, attenuation_coefficient_2=3.),
					Refractor((1., Medium(1.5, attenuation=3.)), single_ray=single), plain())
				self.check(oc.RefractiveScatteringHomogenous(1., 1.5, .4, 1.3, .6, -.2, single_ray=single),
					Refractor((Medium(1., scattering=HG(.4, .6)), Medium(1.5, scattering=HG(1.3, -.2))), single_ray=single),
					scattering(plain()))
				self.check(oc.RefractiveAbsorbant(A, G, single_ray=single), Refractor((A, G), single_ray=single), mono())
				self.check(oc.RefractiveAbsorbant(A, G, single_ray=single), Refractor((A, G), single_ray=single), spectra())
				self.check(oc.RefractiveScatteringAbsorbant(A, G, .4, 1.3, .6, -.2, attenuation_coefficient_2=2., single_ray=single),
					Refractor((Medium(A, scattering=HG(.4, .6)), Medium(G, attenuation=2., scattering=HG(1.3, -.2))), single_ray=single),
					scattering(mono()))

	def test_rough(self):
		self.check(oc.RoughRefractiveHomogenous(1., 1.5, .3), Refractor((1., 1.5), Rough(.3)), plain())
		self.check(oc.RoughRefractiveHomogenous(1., 1.5, .3), Refractor((1., 1.5), Rough(.3)), hyper(N_RAYS, ref_index=N.where(SIDE, 1., 1.5)))
		self.check(oc.RoughRefractive(A, G, .3), Refractor((A, G), Rough(.3)), mono(), False)
		self.check(oc.RoughRefractive(A, G, .3), Refractor((A, G), Rough(.3)), spectra(), False)

class TestTags(unittest.TestCase):
	def test_outgoing_media(self):
		"""Outgoing rays carry the medium they are in; a tagged ray from elsewhere is an error."""
		air, glass = Medium(1.), Medium(1.5, attenuation=2.)
		b = plain()
		g = Geom(b, SEL)
		out = Refractor((air, glass))(g, b, SEL)
		media = out.get_media()
		ref = out.get_ref_index()
		self.assertTrue(set(media) <= {air, glass})
		N.testing.assert_array_equal(ref, [m.index for m in media])
		b.set_medium(Medium(1.33), SEL[:1])
		with self.assertRaises(ValueError):
			Refractor((air, glass))(g, b, SEL)

if __name__ == '__main__':
	unittest.main()
