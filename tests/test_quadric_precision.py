"""
QuadricGM root selection: independent of the length unit, and free of roots that only exist
through rounding (see QuadricGM._well_conditioned()).
"""
import unittest

import numpy as N

from tracer.ray_bundle import RayBundle
from tracer.sphere_surface import SphericalGM
from tracer.cylinder import InfiniteCylinder
from tracer.spatial_geometry import generate_transform

def disc_rays(R, n, seed=1):
	"""Rays along -z, uniform over the disc of radius R, starting at z = 2R."""
	rng = N.random.default_rng(seed)
	r = R*N.sqrt(rng.uniform(size=n)); ph = rng.uniform(0., 2.*N.pi, n)
	v = N.vstack((r*N.cos(ph), r*N.sin(ph), N.full(n, 2.*R)))
	return RayBundle(v, N.tile([[0.], [0.], [-1.]], (1, n)), energy=N.ones(n))

class TestScaleIndependence(unittest.TestCase):
	def test_sphere_all_scales(self):
		"""The same rays scaled by any length unit hit a sphere at the same scaled distances."""
		ref = None
		for R in (1e-4, 1e-3, 1., 1e3):
			prm = SphericalGM(R).find_intersections(N.eye(4), disc_rays(R, 20000))
			self.assertTrue(N.isfinite(prm).all(), 'R=%g: %i misses' % (R, (~N.isfinite(prm)).sum()))
			if ref is None:
				ref = prm/R
			else:
				N.testing.assert_allclose(prm/R, ref, rtol=1e-9)

class TestRoundingRoots(unittest.TestCase):
	def setUp(self):
		self.cyl = InfiniteCylinder(1.5)
		axis = N.r_[1., 2., .5]/N.linalg.norm(N.r_[1., 2., .5])
		self.frame = generate_transform(axis, 0.7, N.c_[[.3, -.2, .5]])

	def rays(self, tilt):
		"""Rays inside the cylinder, along its axis tilted by angle tilt (local x), to global."""
		n = 50
		rng = N.random.default_rng(2)
		v = N.vstack((rng.uniform(-.5, .5, n), rng.uniform(-.5, .5, n), rng.uniform(-1., 1., n)))
		d = N.tile(N.c_[[N.sin(tilt), 0., N.cos(tilt)]], (1, n))
		R, t = self.frame[:3, :3], self.frame[:3, 3][:, None]
		return RayBundle(N.dot(R, v) + t, N.dot(R, d), energy=N.ones(n)), v, d

	def test_parallel_to_axis_misses(self):
		"""Rays parallel to the axis of a rotated cylinder: A is only rounding (~1e-32), no hit."""
		b, _, _ = self.rays(0.)
		prm = self.cyl.find_intersections(self.frame, b)
		self.assertFalse(N.isfinite(prm).any(), prm[N.isfinite(prm)][:5])

	def test_nearly_parallel_hits(self):
		"""A genuine small tilt (1e-5 rad) hits where the exact solution says."""
		tilt = 1e-5
		b, v, d = self.rays(tilt)
		prm = self.cyl.find_intersections(self.frame, b)
		self.assertTrue(N.isfinite(prm).all())
		# Exact: (vx + t sin)^2 + vy^2 = R^2, forward root (vy, the offset across the tilt, fixed).
		s, R = N.sin(tilt), self.cyl._R # InfiniteCylinder takes the diameter
		t = (-v[0] + N.sqrt(R**2 - v[1]**2))/s
		N.testing.assert_allclose(prm, t, rtol=1e-9)

if __name__ == '__main__':
	unittest.main()
