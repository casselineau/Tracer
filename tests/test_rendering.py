"""
Tests of the rendering support: ray segments of a trace and Coin3D scene graphs (skipped
without pivy). Nothing here opens a window.
"""
import importlib.util
import logging
import unittest

import numpy as N

from tracer.ray_bundle import RayBundle
from tracer.trace_tree import RayTree
from tracer.surface import Surface
from tracer.flat_surface import FlatGeometryManager, RectPlateGM
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
import tracer.optics_callables as oc

HAS_PIVY = importlib.util.find_spec('pivy') is not None
if not HAS_PIVY:
	raise unittest.SkipTest('pivy not installed')
from pivy import coin
from tracer.CoIn_rendering.rendering import Renderer, ray_segments, clip_segments

def bundle(vertices, directions, energy, parents=None):
	v = N.asarray(vertices, dtype=float).T
	d = N.asarray(directions, dtype=float).T
	return RayBundle(v, d, energy=N.asarray(energy, dtype=float),
		parents=None if parents is None else N.asarray(parents), ref_index=N.ones(v.shape[1]))

class TestRaySegments(unittest.TestCase):
	def setUp(self):
		down = (0., 0., -1.)
		self.tree = RayTree()
		self.tree.append(bundle([(0, 0, 1), (1, 0, 1)], [down, down], [1., 1.]))
		# Ray 0 is split in two children at (0, 0, 0): a zero-energy one (preferred, as with
		# a periodic boundary) and one starting elsewhere. Ray 1 has one child.
		self.tree.append(bundle([(5, 5, 5), (0, 0, 0), (1, 0, 0)], [down, (0, 0, 1), down], [.5, 0., .8], parents=[0, 0, 1]))

	def test_segments(self):
		seg = ray_segments(self.tree, escaping_len=.5)
		# Level 0: two segments to the children; level 1: three escaping rays, one of which
		# (zero energy) is not drawn.
		self.assertEqual(len(seg['starts']), 4)
		N.testing.assert_allclose(seg['starts'][:2], [(0, 0, 1), (1, 0, 1)])
		N.testing.assert_allclose(seg['ends'][:2], [(0, 0, 0), (1, 0, 0)])
		N.testing.assert_array_equal(seg['level'], [0, 0, 1, 1])
		N.testing.assert_array_equal(seg['escaping'], [False, False, True, True])
		N.testing.assert_allclose(seg['ends'][2:], [(5, 5, 4.5), (1, 0, -.5)])
		N.testing.assert_allclose(seg['energy'], [1., 1., .5, .8])

	def test_max_rays_keeps_descendants(self):
		N.random.seed(3)
		seg = ray_segments(self.tree, max_rays=1)
		src = seg['starts'][seg['level'] == 0]
		self.assertEqual(len(src), 1)
		# The descendants drawn are those of the chosen source ray only.
		kids = seg['starts'][seg['level'] == 1]
		if src[0, 0] == 0.:
			N.testing.assert_allclose(kids, [(5, 5, 5)])
		else:
			N.testing.assert_allclose(kids, [(1, 0, 0)])

	def test_min_energy(self):
		seg = ray_segments(self.tree, min_energy=.6)
		N.testing.assert_allclose(seg['energy'], [1., 1., .8])

	def test_empty_tree(self):
		seg = ray_segments(RayTree())
		self.assertEqual(seg['starts'].shape, (0, 3))

	def test_clip(self):
		starts = N.array([(0., 0., 2.), (5., 5., 5.), (-2., 0., 0.)])
		ends = N.array([(0., 0., -2.), (6., 6., 6.), (2., 0., 0.)])
		s, e, keep = clip_segments(starts, ends, ((-1, -1, -1), (1, 1, 1)))
		N.testing.assert_array_equal(keep, [True, False, True])
		N.testing.assert_allclose(s, [(0, 0, 1), (-1, 0, 0)])
		N.testing.assert_allclose(e, [(0, 0, -1), (1, 0, 0)])

class TestSceneGraph(unittest.TestCase):
	def setUp(self):
		logging.disable(logging.CRITICAL)
		N.random.seed(0)
		self.plate = Surface(RectPlateGM(2., 2.), oc.LambertianReceiver(1.))
		self.mirror = Surface(FlatGeometryManager(), oc.Reflective(0.), location=N.r_[0., 0., 2.])
		self.engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[self.plate, self.mirror])]))
		n = 200
		v = N.vstack((N.random.uniform(-.9, .9, (2, n)), N.ones(n)))
		d = N.tile(N.c_[[0., 0., -1.]], n)
		self.engine.ray_tracer(RayBundle(v, d, energy=N.ones(n), ref_index=N.ones(n)), reps=5, min_energy=1e-6, tree=True)

	def tearDown(self):
		logging.disable(logging.NOTSET)

	def nodes(self, root, cls):
		search = coin.SoSearchAction()
		search.setType(cls.getClassTypeId())
		search.setInterest(coin.SoSearchAction.ALL)
		search.apply(root)
		paths = search.getPaths()
		return [paths[k].getTail() for k in range(paths.getLength())]

	def test_import_needs_no_gui(self):
		import subprocess, sys
		code = 'import sys; sys.path[:] = %r; import tracer.CoIn_rendering.rendering; print("pivy.sogui" in sys.modules)' % sys.path
		out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
		self.assertEqual(out.stdout.strip(), 'False')

	def test_infinite_plane(self):
		r = Renderer(self.engine, axes=False)
		r.geom()
		self.assertEqual(len(self.nodes(r.r, coin.SoIndexedFaceSet)), 1) # plate only, no crash
		r = Renderer(self.engine, axes=False)
		r.geom(infinite_size=3.)
		faces = self.nodes(r.r, coin.SoIndexedFaceSet)
		self.assertEqual(len(faces), 2)
		coords = [c.point.getValues() for c in self.nodes(r.r, coin.SoCoordinate3)]
		square = [p for p in coords if len(p) == 4]
		self.assertEqual(len(square), 1)
		N.testing.assert_allclose(N.abs([tuple(p) for p in square[0]])[:, :2], 1.5)

	def test_fluxmap(self):
		r = Renderer(self.engine, axes=False)
		r.geom(resolution=4, fluxmap=True)
		binds = [b.value.getValue() for b in self.nodes(r.r, coin.SoMaterialBinding)]
		self.assertIn(coin.SoMaterialBinding.PER_FACE, binds)
		mats = [m for m in self.nodes(r.r, coin.SoMaterial) if m.diffuseColor.getNum() == 16]
		self.assertEqual(len(mats), 1) # 4 x 4 faces coloured
		r = Renderer(self.engine, axes=False)
		r.geom(resolution=4, fluxmap=False)
		binds = [b.value.getValue() for b in self.nodes(r.r, coin.SoMaterialBinding)]
		self.assertNotIn(coin.SoMaterialBinding.PER_FACE, binds)

	def test_fluxmap_default_resolution(self):
		r = Renderer(self.engine, axes=False)
		r.geom(fluxmap=True) # resolution None: no crash, mesh and fluxmap agree
		mats = [m for m in self.nodes(r.r, coin.SoMaterial) if m.diffuseColor.getNum() == 1600]
		self.assertEqual(len(mats), 1)

	def test_rays(self):
		r = Renderer(self.engine, axes=False)
		seg = ray_segments(self.engine.tree, min_energy=self.engine.minener)
		r.rays(color=lambda s, e, en, lev: N.c_[en, N.zeros(len(en)), 1. - en], fade=True, line_width=2.)
		ls = self.nodes(r.r, coin.SoLineSet)
		self.assertEqual(len(ls), 1)
		self.assertEqual(ls[0].numVertices.getNum(), len(seg['starts']))
		self.assertEqual(self.nodes(r.r, coin.SoDrawStyle)[0].lineWidth.getValue(), 2.)
		r = Renderer(self.engine, axes=False)
		r.rays(clip=((-1, -1, .5), (1, 1, 1.5)))
		pts = N.array([tuple(p) for p in self.nodes(r.r, coin.SoCoordinate3)[0].point.getValues()])
		self.assertTrue((pts[:, 2] >= .5 - 1e-6).all() and (pts[:, 2] <= 1.5 + 1e-6).all())

	def test_bad_color(self):
		with self.assertRaises(ValueError):
			Renderer(self.engine, axes=False).rays(color='energy')

if __name__ == '__main__':
	unittest.main()
