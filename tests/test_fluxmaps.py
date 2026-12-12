"""
Fluxmaps of geometry managers: hits land in the bins of the mesh faces at their place, and
flux times bin area gives back the energy.
"""
import unittest

import numpy as N

from tracer.cylinder import FiniteCylinder, RectCutCylinder
from tracer.flat_surface import RectPlateGM, RoundPlateGM, StraightCutRoundPlateGM
from tracer.geometry_manager import resolution_pair
from tracer.paraboloid import ParabolicDishGM
from tracer.sphere_surface import CutSphereGM, HemisphereGM, SphericalGM
from tracer.boundary_shape import BoundarySphere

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

def surface_points(gm, n, seed=3):
	"""n points on the geometry, in local coordinates, from its own mesh faces."""
	rng = N.random.RandomState(seed)
	x, y, z = [N.asarray(a, dtype=float) for a in gm.get_scene_graph((40, 60))[:3]] # fine: chords near the surface
	i = rng.randint(0, x.shape[0] - 1, n)
	j = rng.randint(0, x.shape[1] - 1, n)
	u, v = rng.rand(n), rng.rand(n)
	def at(a):
		return (1 - u)*(1 - v)*a[i, j] + u*(1 - v)*a[i + 1, j] + (1 - u)*v*a[i, j + 1] + u*v*a[i + 1, j + 1]
	p = N.vstack((at(x), at(y), at(z)))
	return p[:, ~N.isnan(p).any(axis=0)]

class TestResolutionPairs(unittest.TestCase):
	"""Meshes and fluxmaps with a pair of bin counts along the geometry's two directions."""
	def geometries(self):
		return [RectPlateGM(2., 1.), RoundPlateGM(1.), RoundPlateGM(1., .3), StraightCutRoundPlateGM(1., .4),
			SphericalGM(.5), CutSphereGM(.5, BoundarySphere(radius=10.)), FiniteCylinder(1., 2.),
			ParabolicDishGM(2., 1.)]

	def test_resolution_pair(self):
		self.assertEqual(resolution_pair(None), (40, 40))
		self.assertEqual(resolution_pair(12), (12, 12))
		self.assertEqual(resolution_pair(12., factors=(1, 2)), (12, 24))
		self.assertEqual(resolution_pair((3, 9), factors=(1, 2)), (3, 9))
		self.assertEqual(resolution_pair((1, 9), minimum=2), (2, 9))
		self.assertRaises(ValueError, resolution_pair, (1, 2, 3))

	def test_mesh_and_fluxmap_shapes(self):
		for gm in self.geometries():
			with self.subTest(gm=type(gm).__name__):
				self.assertEqual(len(gm.resolution_axes), 2)
				x = gm.get_scene_graph((7, 5))[0]
				self.assertEqual(x.shape, (8, 6))
				p = surface_points(gm, 2000)
				e = N.random.RandomState(4).rand(p.shape[1])
				flux = gm.get_fluxmap(e, p, (7, 5))
				self.assertEqual(flux.shape, (35,))
				# A number is the same pair along both directions (the sphere: n x 2n).
				n2 = 10 if isinstance(gm, SphericalGM) else 5
				N.testing.assert_array_equal(gm.get_fluxmap(e, p, 5), gm.get_fluxmap(e, p, (5, n2)))

	def test_energy_from_flux_times_area(self):
		# Flux times the area of each mesh face gives back the energy (meshes fine enough
		# for the face areas to follow the curved surface).
		for gm in self.geometries():
			with self.subTest(gm=type(gm).__name__):
				res = (6, 9)
				p = surface_points(gm, 3000)
				e = N.random.RandomState(5).rand(p.shape[1])
				flux = gm.get_fluxmap(e, p, res)
				fine = 24
				x, y, z = [N.asarray(a, dtype=float) for a in gm.get_scene_graph((res[0]*fine, res[1]*fine))[:3]]
				P = N.stack((x, y, z), axis=-1)
				# Quad areas: half the cross product of the diagonals (exact for planar quads).
				a = N.linalg.norm(N.cross(P[1:, 1:] - P[:-1, :-1], P[:-1, 1:] - P[1:, :-1]), axis=-1)/2.
				a = N.nan_to_num(a).reshape(res[0], fine, res[1], fine).sum(axis=(1, 3)).ravel()
				N.testing.assert_allclose((flux*a).sum(), e.sum(), rtol=.01)

	def test_pair_on_geometries_without_axes(self):
		# Geometries whose mesh takes one number use the larger of the two.
		for gm in (HemisphereGM(1.), RectCutCylinder(1., 1., .8, .8)):
			with self.subTest(gm=type(gm).__name__):
				self.assertIsNone(gm.resolution_axes)
				self.assertEqual(gm.normal_resolution((4, 9)), 9)
				a = [N.shape(m) for m in gm.get_scene_graph((4, 9))]
				b = [N.shape(m) for m in gm.get_scene_graph(9)]
				self.assertEqual(a, b)

if __name__ == '__main__':
	unittest.main()
