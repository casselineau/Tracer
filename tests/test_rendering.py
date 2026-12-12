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

class TestExplorer(unittest.TestCase):
	"""Interactive viewer state (tracer.CoIn_rendering.interactive), without a window."""
	def setUp(self):
		logging.disable(logging.CRITICAL)
		N.random.seed(0)
		self.plate = Surface(RectPlateGM(2., 2.), oc.LambertianReceiver(.9), name='plate')
		self.side = Surface(RectPlateGM(.5, .5), oc.LambertianReceiver(1.), location=N.r_[2., 0., 0.])
		self.dark = Surface(RectPlateGM(.5, .5), oc.LambertianReceiver(1.), location=N.r_[-2., 0., 0.])
		self.box = AssembledObject(surfs=[self.plate, self.side], name='box')
		self.sub = Assembly(objects=[AssembledObject(surfs=[self.dark])])
		self.engine = TracerEngine(Assembly(objects=[self.box], subassemblies=[self.sub]))
		n = 400
		# Rays on the plate (x in [-.9, .9]) and on the side plate (x in [1.8, 2.2]).
		x = N.r_[N.random.uniform(-.9, .9, n), N.random.uniform(1.8, 2.2, n//4)]
		y = N.random.uniform(-.2, .2, len(x))
		v = N.vstack((x, y, N.ones(len(x))))
		d = N.tile(N.c_[[0., 0., -1.]], len(x))
		self.engine.ray_tracer(RayBundle(v, d, energy=N.ones(len(x)), ref_index=N.ones(len(x))), reps=2,
			min_energy=1e-6, tree=True)
		self.r = Renderer(self.engine, axes=False)
		self.ex = self.r.explorer(groups={'receivers': [self.box]}, resolution=4, rays=True)
		self.by_surface = {id(e.surface): e for e in self.ex.registry}

	def tearDown(self):
		logging.disable(logging.NOTSET)

	def entry(self, s):
		return self.by_surface[id(s)]

	def test_registry(self):
		reg = self.ex.registry
		self.assertEqual(len(reg), 3)
		self.assertEqual([n.node.getName().getString() for n in reg], ['tracer_sfc_0', 'tracer_sfc_1', 'tracer_sfc_2'])
		e = self.entry(self.side)
		self.assertIs(e.parents[-1][0], self.box)
		self.assertEqual((e.parents[-1][1], e.index), (0, 1))
		e = self.entry(self.dark)
		self.assertEqual([type(c).__name__ for c, k in e.parents], ['Assembly', 'Assembly', 'AssembledObject'])
		self.assertTrue(self.entry(self.plate).has_flux() and self.entry(self.side).has_flux())
		self.assertFalse(self.entry(self.dark).has_flux()) # no hits

	def test_plain_graph_unchanged(self):
		# Without a registry, nothing is named and the fluxmap is not computed.
		g = self.engine._asm.get_scene_graph(4, False, False, None, None, False)
		search = coin.SoSearchAction()
		search.setName(coin.SbName('tracer_sfc_0'))
		search.apply(g)
		self.assertIsNone(search.getPath())

	def test_pick(self):
		from tracer.CoIn_rendering.interactive import entry_for_path
		root = coin.SoSeparator()
		cam = coin.SoOrthographicCamera()
		cam.position = (0., 0., 5.)
		cam.height = 6.
		root.addChild(cam)
		root.addChild(self.r.r)
		vp = coin.SbViewportRegion(600, 600)
		for x, surface in ((0., self.plate), (2., self.side), (-2., self.dark)):
			pa = coin.SoRayPickAction(vp)
			pa.setPoint(coin.SbVec2s(int(300 + x*100), 300)) # rays are not pickable
			pa.apply(root)
			self.assertIs(entry_for_path(self.ex.registry, pa.getPickedPoint().getPath()).surface, surface)
		pa = coin.SoRayPickAction(vp)
		pa.setPoint(coin.SbVec2s(300, 20))
		pa.apply(root)
		self.assertIsNone(pa.getPickedPoint())

	def test_info(self):
		ex = self.ex
		ex.click(self.entry(self.plate))
		text = '\n'.join(ex.info_lines())
		for s in ("Surface 'plate'", "AssembledObject 0 'box' / surface 0", 'Geometry: RectPlateGM',
				'width = 2', 'Optics: LambertianReceiver', 'abs = 0.9', 'accountants[0]: AbsorptionAccountant'):
			self.assertIn(s, text)
		ex.click(self.entry(self.side))
		self.assertIn('position = [2., 0., 0.]', '\n'.join(ex.info_lines()))
		ex.click(None)
		self.assertEqual(ex.info_lines(), [])

	def test_selection(self):
		ex = self.ex
		p, s, d = self.entry(self.plate), self.entry(self.side), self.entry(self.dark)
		ex.click(p)
		ex.click(s, shift=True)
		self.assertEqual(ex.selection, [p, s])
		ex.click(s, shift=True)
		self.assertEqual(ex.selection, [p])
		ex.key('o')
		self.assertEqual(ex.selection, [p, s])
		ex.click(d)
		ex.key('a')
		self.assertEqual(ex.selection, [d]) # its sub-assembly
		ex.key('a')
		self.assertEqual(len(ex.selection), 3) # the top assembly
		ex.key('c')
		self.assertEqual(ex.selection, [])
		# Outlines follow the selection.
		ex.click(p)
		on = [sw.whichChild.getValue() for sw in ex._outline(p)]
		off = [sw.whichChild.getValue() for sw in ex._outline(s)]
		self.assertEqual((on, off), ([coin.SO_SWITCH_ALL], [coin.SO_SWITCH_NONE]))

	def test_fluxmap_colours(self):
		import matplotlib
		ex = self.ex
		p, s = self.entry(self.plate), self.entry(self.side)
		ex.click(p)
		ex.key('f')
		self.assertEqual(ex.group, [p])
		lo, hi = N.amin(p.meshes[0].flux), N.amax(p.meshes[0].flux)
		self.assertEqual((ex.vmin, ex.vmax), (lo, hi))
		ex.set_limits(vmin=lo + 1., vmax=hi - 1.)
		m = p.meshes[0]
		self.assertEqual(m.binding.value.getValue(), coin.SoMaterialBinding.PER_FACE)
		got = N.array([tuple(c) for c in m.material.diffuseColor.getValues()])
		want = matplotlib.colormaps['viridis'](N.clip((m.flux - lo - 1.)/(hi - lo - 2.), 0., 1.))[:, :3]
		N.testing.assert_allclose(got, want, atol=1e-6)
		self.assertEqual(ex._unlit(m).whichChild.getValue(), coin.SO_SWITCH_ALL)
		# The side plate is coloured on the same scale when it joins the group; leaving it
		# restores the plain material.
		ex.key('1')
		self.assertEqual(ex.group, [p, s])
		self.assertEqual(s.meshes[0].binding.value.getValue(), coin.SoMaterialBinding.PER_FACE)
		ex.click(p)
		ex.key('f')
		self.assertEqual(s.meshes[0].binding.value.getValue(), coin.SoMaterialBinding.OVERALL)
		self.assertEqual(s.meshes[0].material.diffuseColor.getNum(), 1)
		self.assertEqual(ex._unlit(s.meshes[0]).whichChild.getValue(), coin.SO_SWITCH_NONE)
		ex.key('f') # same selection as the group: hidden
		self.assertEqual(ex.group, [])
		self.assertEqual(m.binding.value.getValue(), coin.SoMaterialBinding.OVERALL)

	def test_limit_keys(self):
		ex = self.ex
		ex.key('[')
		self.assertIn('no fluxmap', ex.message)
		ex.click(self.entry(self.plate))
		ex.key('f')
		lo, hi = ex.vmin, ex.vmax
		step = .05*(hi - lo)
		ex.key(']'); ex.key(']')
		self.assertAlmostEqual(ex.vmin, lo + 2*step)
		ex.key('-')
		self.assertAlmostEqual(ex.vmax, hi - step)
		ex.key('=')
		self.assertAlmostEqual(ex.vmax, hi)
		for ch in 'v12.5Backspace'.replace('Backspace', '\b'):
			ex.key('Backspace' if ch == '\b' else ch)
		self.assertEqual(ex.typing, ['vmin', '12.'])
		ex.key('Enter')
		self.assertEqual(ex.vmin, 12.)
		for ch in ('V', '1', 'Enter'): # vmax 1 < vmin: refused
			ex.key(ch)
		self.assertEqual(ex.vmax, hi)
		self.assertIn('refused', ex.message)
		ex.key('V'); ex.key('x') # other key: cancelled
		self.assertIsNone(ex.typing)
		ex.key('r')
		self.assertEqual((ex.vmin, ex.vmax), (lo, hi))
		self.assertFalse(ex.key('z'))
		# Colour bar labels follow the limits.
		labels = [t.string[0] for t in ex.bar_labels]
		self.assertEqual(labels[0], '%.4g' % lo)
		self.assertEqual(labels[2], '%.4g' % hi)
		self.assertEqual(ex.bar_switch.whichChild.getValue(), coin.SO_SWITCH_ALL)

	def test_initial_limits_and_groups(self):
		r = Renderer(self.engine, axes=False)
		ex = r.explorer(groups={'all': [self.engine._asm]}, resolution=4, vmin=0., vmax=500.)
		ex.key('1')
		self.assertEqual(len(ex.group), 3)
		self.assertEqual((ex.vmin, ex.vmax), (0., 500.))
		self.assertIn('1 of 3 surfaces without fluxmap', ex.message)
		ex.key('2')
		self.assertEqual(ex.message, 'no group 2')

if __name__ == '__main__':
	unittest.main()
