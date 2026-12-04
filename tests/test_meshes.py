"""
Meshes used for rendering (no Coin3D needed): every finite reference geometry gives
2D grids of matching shapes, for default, integer and float resolutions.
"""
import os, sys
import unittest
import numpy as N

sys.path.insert(0, os.path.dirname(__file__))
from test_geometry_reference import geometries

from tracer.flat_surface import StraightCutRoundPlateGM
from tracer.cylinder import RectCutCylinder
from tracer.sphere_surface import CutSphereGM
from tracer.boundary_shape import BoundaryBox
from tracer.spatial_geometry import translate

INFINITE = ('FlatGeometryManager', 'InfiniteCylinder', 'InfiniteCone', 'Paraboloid',
	'ParabolicCylinder', 'Ellipsoid', 'FlatQuadricSurfaceGM')

class TestMeshes(unittest.TestCase):
	def test_all_finite_geometries_mesh(self):
		for name, make in geometries().items():
			if name in INFINITE:
				continue
			for res in (None, 20, 24.):
				with self.subTest(geometry=name, resolution=res):
					meshes = make().get_scene_graph(res, frame=N.eye(4))
					self.assertGreater(len(meshes), 0)
					self.assertEqual(len(meshes) % 3, 0)
					for k in range(0, len(meshes), 3):
						x, y, z = [N.asarray(a) for a in meshes[k:k+3]]
						self.assertEqual(x.ndim, 2)
						self.assertTrue(x.shape == y.shape == z.shape)
						self.assertTrue(min(x.shape) >= 2)

	def test_straight_cut_plate_fluxmap_matches_mesh(self):
		gm = StraightCutRoundPlateGM(1., .5)
		x, y, z = gm.mesh(12)
		self.assertTrue((x <= .5 + 1e-12).all())
		self.assertTrue((x**2 + y**2 <= 1. + 1e-12).all())
		rng = N.random.default_rng(0)
		pts = rng.uniform(-1., 1., (2, 20000))
		pts = pts[:, (N.sum(pts**2, axis=0) <= 1.) & (pts[0] <= .5)]
		flux = gm.get_fluxmap(N.ones(pts.shape[1]), N.vstack((pts, N.zeros(pts.shape[1]))), 12)
		self.assertEqual(flux.size, (x.shape[0] - 1)*(x.shape[1] - 1))
		# Uniform hits: the flux is about the same everywhere (hits per unit area).
		self.assertAlmostEqual(N.median(flux)/(pts.shape[1]/(N.pi - (N.pi/3. - .5*N.sqrt(.75)))), 1., delta=.3)

	def test_rect_cut_cylinder_arcs(self):
		# Rectangle larger than the cylinder: the full wall, in one patch.
		meshes = RectCutCylinder(1., 1., 2., 2.).mesh(20)
		self.assertEqual(len(meshes), 3)
		angs = N.arctan2(meshes[1], meshes[0])
		self.assertAlmostEqual(N.amax(N.unwrap(angs[0])) - N.amin(N.unwrap(angs[0])), 2.*N.pi)
		# Rectangle cutting the sides at x = +-0.6: two arcs, both inside the rectangle.
		meshes = RectCutCylinder(1.5, 1., 1.2, 2.).mesh(20)
		self.assertEqual(len(meshes), 6)
		for x in meshes[0::3]:
			self.assertTrue((N.abs(x) <= .6 + 1e-9).all())

	def test_cut_sphere_mesh_inside_bounds(self):
		frame = translate(1., 2., 3.)
		box = BoundaryBox(N.array([[-2., -2., -2.], [.3, 2., .5]]))
		box.transform_frame(frame)
		x, y, z = CutSphereGM(1., box).get_scene_graph(20, frame=frame)
		ok = N.isfinite(x)
		self.assertTrue(ok.any() and (~ok).any())
		self.assertTrue((x[ok] <= .3 + 1e-6).all() and (z[ok] <= .5 + 1e-6).all())
		# The cut edge lies on the boundary.
		self.assertAlmostEqual(N.amax(x[ok]), .3, places=5)

if __name__ == '__main__':
	unittest.main()
