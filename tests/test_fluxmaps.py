"""
Fluxmaps of geometry managers: hits land in the bins of the mesh faces at their place, and
flux times bin area gives back the energy.
"""
import unittest

import numpy as N

from tracer.flat_surface import RoundPlateGM
from tracer.paraboloid import ParabolicDishGM
from tracer.sphere_surface import SphericalGM

class TestRoundPlateFluxmap(unittest.TestCase):
	def test_angle_bins_follow_the_mesh(self):
		# Hits at 10 degrees from +x towards +y, r = 0.55: in the first angle bin of the
		# mesh (x = r cos, y = r sin), not mirrored about the diagonal.
		g = RoundPlateGM(1.)
		res = 8
		a = N.radians(10.)
		pts = N.vstack((N.full(100, .55*N.cos(a)), N.full(100, .55*N.sin(a)), N.zeros(100)))
		flux = g.get_fluxmap(N.ones(100), pts, res).reshape(res, -1)
		r, k = N.unravel_index(N.argmax(flux), flux.shape)
		self.assertEqual((r, k), (4, 0))
		# The face of the mesh at that place has its corners at 0 and 45 degrees.
		x, y, z = g.mesh(res)
		corners = N.degrees(N.arctan2(y[r:r + 2, k:k + 2], x[r:r + 2, k:k + 2]))
		N.testing.assert_allclose(sorted(set(N.round(corners.ravel(), 6))), [0., 45.])

class TestParabolicDishFluxmap(unittest.TestCase):
	def test_bin_areas_sum_to_the_surface_area(self):
		D, f = 2., 1.
		d = ParabolicDishGM(D, f)
		R, a = D/2., d.a
		N.random.seed(1)
		n = 40000
		r = R*N.sqrt(N.random.rand(n))
		t = 2*N.pi*N.random.rand(n)
		pts = N.vstack((r*N.cos(t), r*N.sin(t), a*r**2))
		res = 10
		flux = d.get_fluxmap(N.ones(n), pts, res)
		eners = N.histogram2d(r, t, bins=[N.linspace(0, R, res + 1), N.linspace(0, 2*N.pi, res + 1)])[0].ravel()
		self.assertTrue((eners > 0).all())
		areas = eners/flux
		exact = 2*N.pi/(12*a**2)*((1 + 4*a**2*R**2)**1.5 - 1.)
		self.assertAlmostEqual(areas.sum(), exact, places=6)
		# Ring by ring, from the same integral.
		rs = N.linspace(0, R, res + 1)
		ring = 2*N.pi/(12*a**2)*((1 + 4*a**2*rs[1:]**2)**1.5 - (1 + 4*a**2*rs[:-1]**2)**1.5)
		N.testing.assert_allclose(areas.reshape(res, res).sum(axis=1), ring)

class TestSphereFluxmap(unittest.TestCase):
	def test_default_resolution(self):
		g = SphericalGM(2.)
		N.random.seed(2)
		v = N.random.normal(size=(3, 500))
		pts = 2.*v/N.linalg.norm(v, axis=0)
		e = N.random.rand(500)
		flux = g.get_fluxmap(e, pts, None)
		N.testing.assert_array_equal(flux, g.get_fluxmap(e, pts, 40))
		x, y, z = g.mesh(None)
		self.assertEqual(len(flux), (x.shape[0] - 1)*(x.shape[1] - 1))
		# Energy back from flux times bin area.
		ths, phis = N.linspace(0, N.pi, 41), N.linspace(0, 2*N.pi, 81)
		areas = 4.*N.outer(N.cos(ths[:-1]) - N.cos(ths[1:]), N.diff(phis)).ravel()
		self.assertAlmostEqual((flux*areas).sum(), e.sum(), places=9)

if __name__ == '__main__':
	unittest.main()
