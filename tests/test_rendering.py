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
from tracer.sources import make_hyperspectral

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
			Renderer(self.engine, axes=False).rays(color='bogus')

class TestLevelOfDetail(unittest.TestCase):
	"""Coarse meshes from afar (tracer.CoIn_rendering.lod)."""
	def ring(self, rows=41, cols=41, height=1e-3, radius=.3):
		# a short cylinder wall, closed: like the walls of Fresnel lens teeth
		t = N.linspace(0., 2.*N.pi, cols)
		z = N.linspace(0., height, rows)
		T, Z = N.meshgrid(t, z)
		return radius*N.cos(T), radius*N.sin(T), Z

	def test_levels(self):
		from tracer.CoIn_rendering import lod
		X, Y, Z = self.ring()
		valid = N.ones(X.shape, dtype=bool)
		face_ok = N.ones(40*40, dtype=bool)
		center, ranges, levels = lod.lod_levels(X, Y, Z, valid, face_ok)
		N.testing.assert_allclose(center, [0., 0., .5e-3], atol=1e-9)
		self.assertTrue(len(levels) >= 2)
		self.assertTrue(N.all(N.diff(ranges) > 0))
		nfaces = [len(idx)//5 for Q, idx, mi in levels]
		self.assertTrue(all(a > b for a, b in zip(nfaces, nfaces[1:]))) # coarser and coarser
		# the 1 mm high wall is coarsened along its height first: the ring keeps its 40 sides
		Q, idx, mi = levels[0]
		rows = len(N.unique(N.round(Q[:, 2], 9)))
		self.assertLess(rows, 41)
		self.assertEqual(len(Q), 41*rows)
		# however far, a closed ring keeps at least 3 sides
		Q, idx, mi = levels[-1]
		self.assertGreaterEqual(len(N.unique(N.round(Q[:, :2], 9), axis=0)), 3)
		# material indices: drawn faces of the full mesh
		for Q, idx, mi in levels:
			self.assertTrue(N.all((mi >= 0) & (mi < face_ok.sum())))
			self.assertEqual(len(mi), len(idx)//5)
		# small meshes are drawn as they are
		self.assertEqual(lod.lod_levels(*self.ring(3, 3), N.ones((3, 3), bool), N.ones(4, bool))[2], [])

	def test_scene(self):
		from tracer.CoIn_rendering import lod
		s = Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(.9))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s])]))
		r = Renderer(engine, axes=False)
		ex = r.explorer(resolution=20)
		m = ex.registry[0].meshes[0]
		self.assertIsNotNone(m.lod_binding)
		B = coin.SoMaterialBinding
		m.set_binding(B.PER_FACE)
		self.assertEqual(m.lod_binding.value.getValue(), B.PER_FACE_INDEXED)
		m.set_binding(B.OVERALL)
		self.assertEqual(m.lod_binding.value.getValue(), B.OVERALL)
		# picks hit the full mesh: a face of the full grid
		vp = coin.SbViewportRegion(200, 200)
		r.set_camera((0., 0., 50.), (0., 0., 0.), up=(0., 1., 0.)) # far: the coarsest level is drawn
		pa = coin.SoRayPickAction(vp)
		pa.setPoint(coin.SbVec2s(100, 100))
		pa.apply(r._view_root(vp))
		pp = pa.getPickedPoint()
		self.assertIsNotNone(pp)
		self.assertTrue(m.owns(pp.getPath().getTail()))
		mesh, face = ex.cell_at(ex.registry[0], pp)
		self.assertIs(mesh, m)
		self.assertTrue(0 <= face < len(m.coord_index)//5)
		# the scene graph of geom() (screenshots) is drawn at full detail
		self.assertEqual(lod.lod_enabled(), True)
		lod.set_lod_enabled(False)
		self.assertEqual(lod.master_switch().whichChild.getValue(), 0)
		lod.set_lod_enabled(True)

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
				'width = 2', 'Optics: LambertianReceiver', 'absorptance: Constant', 'a = 0.9', 'accountants[0]: AbsorptionAccountant'):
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
		got = ex.face_rgb(m) # shaded (default): diffuse + emissive
		want = matplotlib.colormaps['viridis'](N.clip((m.flux - lo - 1.)/(hi - lo - 2.), 0., 1.))[:, :3]
		N.testing.assert_allclose(got, want, atol=1e-6)
		# The side plate is coloured on the same scale when it joins the group; leaving it
		# restores the plain material.
		ex.key('1')
		self.assertEqual(ex.group, [p, s])
		self.assertEqual(s.meshes[0].binding.value.getValue(), coin.SoMaterialBinding.PER_FACE)
		ex.click(p)
		ex.key('f')
		self.assertEqual(s.meshes[0].binding.value.getValue(), coin.SoMaterialBinding.OVERALL)
		self.assertEqual(s.meshes[0].material.diffuseColor.getNum(), 1)
		N.testing.assert_allclose(ex.face_rgb(s.meshes[0]), [s.meshes[0].base['diffuseColor']], atol=1e-6)
		ex.key('f') # same selection as the group: hidden
		self.assertEqual(ex.group, [])
		self.assertEqual(m.binding.value.getValue(), coin.SoMaterialBinding.OVERALL)

	def test_view_selection(self):
		ex = self.ex
		calls = []
		class Viewer(object):
			def __init__(self): self.cam = coin.SoPerspectiveCamera()
			def getCamera(self): return self.cam
			def viewAll(self): calls.append('all')
			def isViewing(self): return True
		ex.viewer = Viewer()
		ex.size = (800, 800)
		self.assertTrue(ex.key('z')) # nothing selected
		self.assertIn('select surfaces first', ex.message)
		lo, hi = ex.bounds_of([self.entry(self.side)])
		N.testing.assert_allclose(lo[:2], [1.75, -.25], atol=1e-9)
		N.testing.assert_allclose(hi[:2], [2.25, .25], atol=1e-9)
		ex.click(self.entry(self.side))
		self.assertTrue(ex.key('z'))
		cam = ex.viewer.cam
		N.testing.assert_allclose(cam.position.getValue().getValue()[:2], [2., 0.], atol=1e-6) # looks at its centre along -z
		d_side = cam.position.getValue().getValue()[2]
		ex.click(self.entry(self.plate))
		ex.view_selection()
		self.assertGreater(cam.position.getValue().getValue()[2], d_side) # the larger plate: further away
		self.assertIn('view: 1 surface', ex.message)
		self.assertTrue(ex.key('Z'))
		self.assertEqual(calls, ['all'])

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
		self.assertFalse(ex.key('k'))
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

class TestExplorerControls(unittest.TestCase):
	"""Viewing mode, colour bar dragging and label typing, context menu and resolution."""
	setUp, tearDown, entry = TestExplorer.setUp, TestExplorer.tearDown, TestExplorer.entry

	def test_tab_and_fade(self):
		ex = self.ex
		self.assertTrue(ex.viewing) # no viewer: starts in viewing mode, as the examiner viewer
		ex.key('Tab')
		self.assertEqual(ex.fade_switch.whichChild.getValue(), coin.SO_SWITCH_NONE) # no fade without a viewer
		ex.key('Tab')
		ex.fade_without_viewer = True
		ex.update()
		self.assertEqual(ex.fade_switch.whichChild.getValue(), coin.SO_SWITCH_NONE) # viewing: no fade
		self.assertTrue(ex.status_line().startswith('VIEW'))
		self.assertTrue(ex.key('Tab'))
		self.assertFalse(ex.viewing)
		self.assertEqual(ex.fade_switch.whichChild.getValue(), coin.SO_SWITCH_ALL) # selection: fade
		self.assertTrue(ex.status_line().startswith('SELECT'))
		ex.click(self.entry(self.plate))
		self.assertTrue(ex.key('Escape')) # used, so that the viewer does not switch modes
		self.assertFalse(ex.viewing)
		self.assertEqual((ex.selection, ex.current), ([], None)) # Esc clears the selection
		# The fade bands follow the viewport size.
		ex._layout((1000, 500))
		pts = N.array([tuple(p) for p in ex._fade_nodes[0].vertex.getValues()])
		self.assertEqual(len(pts), 16)
		N.testing.assert_allclose(pts[2, :2], (1. - ex.FADE_PX*2./1000, -1. + ex.FADE_PX*2./500))

	def show_plate(self):
		self.ex._layout((800, 600))
		self.ex.click(self.entry(self.plate))
		self.ex.key('f')

	def test_drag_bar(self):
		ex = self.ex
		self.assertFalse(ex.mouse_press((.88, 0.)), 'no bar shown yet')
		self.show_plate()
		self.assertEqual(ex.overlay_hit((.88, 0.)), ('bar',))
		self.assertTrue(ex.mouse_press((.88, 0.)))
		self.assertTrue(ex.mouse_move((.5, .1)))
		self.assertTrue(ex.mouse_release((.4, .2)))
		N.testing.assert_allclose(ex.bar_offset, (-.48, .2))
		N.testing.assert_allclose(tuple(ex.bar_translation.translation.getValue()), (-.48, .2, 0.), atol=1e-6)
		self.assertEqual(ex.overlay_hit((.88 - .48, .2)), ('bar',))
		self.assertIsNone(ex.overlay_hit((.88, 0.)))
		self.assertFalse(ex.mouse_move((0., 0.))) # drag over

	def test_click_limit_labels(self):
		ex = self.ex
		self.show_plate()
		lo, hi = ex.vmin, ex.vmax
		x, y = ex._label_pos[0]
		px, py = ex._px()
		self.assertEqual(ex.overlay_hit((x - 2*px, y + 3*py)), ('label', 'vmin'))
		x, y = ex._label_pos[2]
		self.assertTrue(ex.mouse_press((x - 2*px, y + 3*py)))
		self.assertEqual(ex.typing, ['vmax', ''])
		for ch in '250':
			ex.key(ch)
		self.assertEqual(ex.bar_labels[2].string[0].getString(), '250_') # typed in place
		N.testing.assert_allclose(tuple(ex.bar_label_materials[2].diffuseColor[0]), ex.HIGHLIGHT, atol=1e-6)
		ex.key('Enter')
		self.assertEqual((ex.vmin, ex.vmax), (lo, 250.))
		self.assertEqual(ex.bar_labels[2].string[0].getString(), '250')
		# Escape and a click elsewhere cancel.
		ex.start_typing('vmin'); ex.key('1'); ex.key('Escape')
		self.assertIsNone(ex.typing)
		ex.start_typing('vmin')
		self.assertFalse(ex.mouse_press((0., 0.)))
		self.assertIsNone(ex.typing)
		self.assertEqual(ex.vmin, lo)

	def test_menu(self):
		ex = self.ex
		ex._layout((800, 600))
		d = self.entry(self.dark)
		self.assertTrue(ex.mouse_press((0., 0.), button=2, entry=d))
		texts = [t for t, a in ex.menu['items']]
		self.assertIn('  Select object AssembledObject 0', texts)
		self.assertIn('  Select assembly Assembly 0', texts)
		self.assertIn('  Select assembly top Assembly', texts)
		self.assertIn('  Resolution of surface (now 4)', texts)
		self.assertIn('    5', texts)
		# Hover and choose 'Select assembly top Assembly' with the mouse.
		i = texts.index('  Select assembly top Assembly')
		x0, y0 = ex.menu['origin']
		pos = (x0 + .02, y0 - (i + .5)*ex.LINE_PX*ex._px()[1])
		self.assertTrue(ex.mouse_move(pos))
		self.assertEqual(ex.menu['hover'], i)
		self.assertTrue(ex.mouse_press(pos))
		self.assertIsNone(ex.menu)
		self.assertEqual(len(ex.selection), 3)
		# Title lines do nothing; a click outside or a key closes the menu.
		ex.open_menu(d, (0., 0.))
		ex.menu_choose(0)
		self.assertIsNotNone(ex.menu)
		self.assertTrue(ex.mouse_press((-.99, -.99)))
		self.assertIsNone(ex.menu)
		ex.open_menu(None, (.9, -.9)) # kept inside the window
		x0, y0 = ex.menu['origin']
		self.assertLessEqual(x0 + ex.menu['width'], 1.)
		self.assertIn('  Resolution of 3 surfaces (now 4)', [t for t, a in ex.menu['items']])
		self.assertTrue(ex.key('x'))
		self.assertIsNone(ex.menu)

	def test_resolution(self):
		ex = self.ex
		p, s = self.entry(self.plate), self.entry(self.side)
		ex.click(p); ex.click(s, shift=True)
		ex.key('f')
		old_flux = N.sum(p.meshes[0].flux*(2./4)**2) # flux density x face area: absorbed power
		k = ex.registry.index(p)
		ex.set_resolution([p], 10)
		new = ex.registry[k]
		self.assertIsNot(new, p)
		self.assertIs(new.surface, self.plate)
		self.assertEqual(len(new.meshes[0].flux), 100)
		N.testing.assert_allclose(N.sum(new.meshes[0].flux*(2./10)**2), old_flux)
		self.assertEqual(new.node.getName().getString(), 'tracer_sfc_%i' % k)
		self.assertEqual(ex.selection, [new, s])
		self.assertEqual(ex.group, [new, s])
		self.assertIs(ex.groups[0][1][0], new)
		# The new node replaced the old one in the scene and is coloured.
		search = coin.SoSearchAction()
		search.setNode(p.node)
		search.apply(self.r.r)
		self.assertIsNone(search.getPath())
		search.setNode(new.node)
		search.apply(self.r.r)
		self.assertIsNotNone(search.getPath())
		self.assertEqual(new.meshes[0].material.diffuseColor.getNum(), 100)
		self.assertEqual((ex.vmin, ex.vmax), ex.data_range()) # limits followed (not set by hand)
		self.assertEqual(ex.resolution_of(new), 10)
		ex.click(new)
		self.assertIn('  resolution: 10; cells 10 x 10 (x x y)', ex.info_lines())
		ex.click(s, shift=True)
		# From the menu: the selection, since the surface is in it.
		ex.open_menu(new, (0., 0.))
		texts = [t for t, a in ex.menu['items']]
		self.assertIn('  Resolution of 2 surfaces (now mixed)', texts)
		ex.set_limits(vmin=1.)
		ex.menu_choose(texts.index('    20'))
		self.assertEqual([len(e.meshes[0].flux) for e in ex.selection], [400, 400])
		self.assertEqual(ex.vmin, 1.) # set by hand: kept

	def test_resolution_pairs(self):
		ex = self.ex
		p, s = self.entry(self.plate), self.entry(self.side)
		ex.click(p); ex.key('f')
		power = N.sum(p.meshes[0].flux)*(2./4)**2
		k = ex.registry.index(p)
		ex.set_resolution([p], (8, 2))
		p = ex.registry[k]
		self.assertEqual(p.meshes[0].shape, (9, 3))
		self.assertEqual(len(p.meshes[0].flux), 16)
		N.testing.assert_allclose(N.sum(p.meshes[0].flux)*(2./8)*(2./2), power)
		self.assertEqual(ex.resolution_of(p), (8, 2))
		self.assertEqual(ex.axes_of([p, s]), ('x', 'y'))
		ex.click(p)
		self.assertIn('  resolution: 8 x 2; cells 8 x 2 (x x y)', ex.info_lines())
		# Finer along y, coarser along x, both: from the cells drawn.
		ex.refine([p], 1, 2.); p = ex.registry[k]
		self.assertEqual(ex.resolution_of(p), (8, 4))
		ex.refine([p], 0, .5); p = ex.registry[k]
		self.assertEqual(ex.resolution_of(p), (4, 4))
		ex.refine([p], None, 2.); p = ex.registry[k]
		self.assertEqual(ex.resolution_of(p), (8, 8))
		self.assertEqual(ex.selection, [p])
		# The menu offers both directions and the default.
		ex.open_menu(p, (0., 0.))
		texts = [t for t, a in ex.menu['items']]
		for t in ('    finer in x (x2)', '    coarser in y (/2)', '    default'):
			self.assertIn(t, texts)
		ex.menu_choose(texts.index('    finer in y (x2)'))
		p = ex.registry[k]
		self.assertEqual(p.meshes[0].shape, (9, 17))
		ex.set_resolution([p], None) # back to the scene's (4)
		p = ex.registry[k]
		self.assertEqual(p.meshes[0].shape, (5, 5))
		self.assertEqual(ex.resolution_of(p), 4)

	def test_flux_with_three_hits(self):
		# Three hits: the energies (length 3) are not taken for the positions (3 x n).
		plate = Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(1.))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[plate])]))
		v = N.array([[-.25, .25, .25], [-.25, -.25, .25], [1., 1., 1.]])
		engine.ray_tracer(RayBundle(v, N.tile(N.c_[[0., 0., -1.]], 3), energy=N.r_[1., 2., 3.], ref_index=N.ones(3)),
			reps=1, min_energy=1e-6)
		ex = Renderer(engine, axes=False).explorer(resolution=2)
		N.testing.assert_allclose(ex.registry[0].meshes[0].flux*.25, [1., 0., 2., 3.])

	def test_surface_own_resolution(self):
		# Triangles drawn with their own resolution (one face each), whatever the scene's.
		from tracer.models.triangulated_surface import TriangulatedSurface
		verts = N.array([[-.5, -.5, 0.], [.5, -.5, 0.], [.5, .5, 0.], [-.5, .5, 0.]])
		tris = TriangulatedSurface(verts, [[0, 1, 2], [0, 2, 3]], oc.LambertianReceiver(1.), copy_optics=True,
			name='tris')
		engine = TracerEngine(Assembly(objects=[tris]))
		n = 200
		v = N.vstack((N.random.uniform(-.4, .4, (2, n)), N.ones(n)))
		engine.ray_tracer(RayBundle(v, N.tile(N.c_[[0., 0., -1.]], n), energy=N.ones(n), ref_index=N.ones(n)),
			reps=1, min_energy=1e-6)
		ex = Renderer(engine, axes=False).explorer(resolution=20)
		self.assertEqual(len(ex.registry), 2)
		for e in ex.registry:
			self.assertEqual(e.meshes[0].shape, (2, 2))
			self.assertTrue(e.has_flux())
			self.assertEqual(ex.resolution_of(e), 2)
		self.assertIsNone(ex.axes_of(ex.registry))
		# Total power back from the two triangles (area 0.5 each).
		N.testing.assert_allclose(sum(e.meshes[0].flux[0]*.5 for e in ex.registry), n)
		ex.refine(ex.registry, None, 2.)
		self.assertEqual([e.meshes[0].shape for e in ex.registry], [(4, 4), (4, 4)])
		ex.set_resolution(ex.registry, None)
		self.assertEqual([e.meshes[0].shape for e in ex.registry], [(2, 2), (2, 2)])
		# Too many cells at once: refused, nothing rebuilt.
		ex.MAX_CELLS = 1000
		old = list(ex.registry)
		self.assertEqual(ex.set_resolution(ex.registry, 40), [])
		self.assertEqual(ex.registry, old)
		self.assertIn('refused', ex.message)

class TestExplorerAppearance(unittest.TestCase):
	"""Colour map, lighting, surface transparency, background and rays of the Explorer."""
	setUp, tearDown, entry = TestExplorer.setUp, TestExplorer.tearDown, TestExplorer.entry

	def test_cmap_and_lit(self):
		import matplotlib
		ex = self.ex
		p = self.entry(self.plate)
		ex.click(p)
		ex.key('f')
		ex.set_cmap('inferno')
		m = p.meshes[0]
		got = ex.face_rgb(m)
		norm = (m.flux - ex.vmin)/(ex.vmax - ex.vmin)
		N.testing.assert_allclose(got, matplotlib.colormaps['inferno'](norm)[:, :3], atol=1e-6)
		top = tuple(ex._bar_material.diffuseColor[ex._bar_material.diffuseColor.getNum() - 1])
		N.testing.assert_allclose(top, matplotlib.colormaps['inferno'](1.)[:3], atol=1e-6)
		with self.assertRaises(KeyError):
			ex.set_cmap('no such map')
		want = matplotlib.colormaps['inferno'](norm)[:, :3]
		# Shaded (default): the exact colours, the shared shader on, smooth normals.
		self.assertEqual(ex.lighting, 'shaded')
		N.testing.assert_allclose(ex.face_rgb(m), want, atol=1e-6)
		self.assertEqual(ex._shaded(m).whichChild.getValue(), coin.SO_SWITCH_ALL)
		self.assertEqual(int(ex._shaded(m).getChild(0).this), int(ex._shaded(self.entry(self.side).meshes[0]).getChild(0).this))
		hints = [m.sep.getChild(i) for i in range(m.sep.getNumChildren())
			if m.sep.getChild(i).isOfType(coin.SoShapeHints.getClassTypeId())]
		self.assertAlmostEqual(hints[0].creaseAngle.getValue(), ex.CREASE_ANGLE, places=6)
		ex.set_lighting(shading=.7)
		self.assertAlmostEqual(ex._shader[1].value.getValue(), .7, places=6)
		# Flat: unlit fluxmap.
		ex.set_lighting('flat')
		self.assertEqual(ex._unlit(m).whichChild.getValue(), coin.SO_SWITCH_ALL)
		self.assertEqual(ex._shaded(m).whichChild.getValue(), coin.SO_SWITCH_NONE)
		N.testing.assert_allclose(ex.face_rgb(m), want, atol=1e-6)
		self.assertEqual(hints[0].creaseAngle.getValue(), 0.)
		ex.set_lit(True)
		self.assertEqual(ex.lighting, 'lights')
		self.assertEqual(ex._unlit(m).whichChild.getValue(), coin.SO_SWITCH_NONE)
		self.assertEqual(ex._shaded(m).whichChild.getValue(), coin.SO_SWITCH_NONE)
		self.assertTrue(ex.lit)
		with self.assertRaises(ValueError):
			ex.set_lighting('dark')
		# Rebuilt meshes follow the lighting.
		ex.set_lighting('shaded')
		new = ex.set_resolution([p], 6)[0]
		self.assertEqual(ex._shaded(new.meshes[0]).whichChild.getValue(), coin.SO_SWITCH_ALL)
		N.testing.assert_allclose(ex.face_rgb(new.meshes[0])[0], matplotlib.colormaps['inferno'](
			(new.meshes[0].flux[0] - ex.vmin)/(ex.vmax - ex.vmin))[:3], atol=1e-6)

	def test_transparency(self):
		ex = self.ex
		p, s = self.entry(self.plate), self.entry(self.side)
		ex.set_transparency([s], .6)
		self.assertAlmostEqual(s.meshes[0].material.transparency[0], .6, places=6)
		self.assertAlmostEqual(ex.transparency_of(s), .6)
		# With its fluxmap shown, and after leaving the group, it stays transparent.
		ex.click(s); ex.key('f')
		self.assertAlmostEqual(s.meshes[0].material.transparency[0], .6, places=6)
		ex.key('f')
		self.assertAlmostEqual(s.meshes[0].material.transparency[0], .6, places=6)
		# Kept when the surface is rebuilt with another resolution.
		ex.set_resolution([s], 6)
		new = ex.registry[ex.registry.index(ex.current)]
		self.assertAlmostEqual(new.meshes[0].material.transparency[0], .6, places=6)
		self.assertAlmostEqual(p.meshes[0].material.transparency[0], 0.)

	def test_background(self):
		ex = self.ex
		got = []
		ex.hooks['background'] = got.append # Renderer.explorer() puts its own here
		ex.set_background((.05, .05, .1))
		self.assertEqual(got, [(.05, .05, .1)])
		self.assertEqual(ex.text_rgb, (1., 1., 1.)) # white text on a dark background
		N.testing.assert_allclose(tuple(ex._text_material.diffuseColor[0]), (1., 1., 1.))
		r = Renderer(self.engine, axes=False)
		ex2 = r.explorer(resolution=4)
		ex2.set_background((1., 1., 1.))
		self.assertEqual(r.background, (1., 1., 1.))
		self.assertEqual(ex2.text_rgb, (0., 0., 0.))

	def ray_nodes(self, cls):
		search = coin.SoSearchAction()
		search.setType(cls.getClassTypeId())
		search.setInterest(coin.SoSearchAction.ALL)
		search.apply(self.r.r)
		return [search.getPaths()[k].getTail() for k in range(search.getPaths().getLength())]

	def test_rays(self):
		ex = self.ex
		self.assertTrue(ex.rays_shown) # explorer(rays=True)
		self.assertEqual(ex.n_source_rays, 500)
		n0 = self.ray_nodes(coin.SoLineSet)[0].numVertices.getNum()
		ex.set_rays(max_rays=50)
		lines = self.ray_nodes(coin.SoLineSet)
		self.assertEqual(len(lines), 1) # rebuilt, not added
		self.assertLess(lines[0].numVertices.getNum(), n0)
		ex.set_rays(max_rays=50) # same seed: same subset
		self.assertEqual(self.ray_nodes(coin.SoLineSet)[0].numVertices.getNum(), lines[0].numVertices.getNum())
		ex.set_rays(color='energy', transparency=.5, style='points', point_size=4.)
		styles = [d for d in self.ray_nodes(coin.SoDrawStyle) if d.style.getValue() == coin.SoDrawStyle.POINTS]
		self.assertEqual(len(styles), 1)
		self.assertEqual(styles[0].pointSize.getValue(), 4.)
		mats = [m for m in self.ray_nodes(coin.SoMaterial) if m.transparency.getNum() > 1]
		self.assertEqual(len(mats), 1)
		self.assertAlmostEqual(mats[0].transparency[0], .5, places=6)
		ex.set_rays(color=(0., 1., 0.))
		ex.set_rays(show=False)
		self.assertEqual(self.ray_nodes(coin.SoLineSet), [])
		with self.assertRaises(TypeError):
			ex.set_rays(colour='red')
		# Rays stay out of picking (see test_pick) when shown again.
		ex.set_rays(show=True)
		picks = [p for p in self.ray_nodes(coin.SoPickStyle) if p.style.getValue() == coin.SoPickStyle.UNPICKABLE]
		self.assertTrue(picks)

	def test_native_menu_hook(self):
		ex = self.ex
		got = []
		ex.hooks['menu'] = got.append
		ex.mouse_press((0., 0.), button=2, entry=self.entry(self.plate))
		self.assertIsNone(ex.menu) # no overlay menu
		items = got[0]
		sub = [a for t, a in items if isinstance(a, list)]
		self.assertEqual(len(sub), 1) # resolution submenu
		self.assertEqual([t.strip() for t, a in sub[0]][:2], ['5', '10'])
		sub[0][1][1]()
		self.assertEqual(ex.resolution_of(ex.entries_of([self.plate])[0]), 10)

	def test_panel_key(self):
		ex = self.ex
		self.assertFalse(ex.key('p')) # no panel
		calls = []
		ex.hooks['panel'] = lambda: calls.append(1)
		self.assertTrue(ex.key('p'))
		self.assertEqual(calls, [1])

HAS_PYSIDE2 = importlib.util.find_spec('PySide2') is not None

@unittest.skipUnless(HAS_PYSIDE2, 'PySide2 not installed')
class TestExplorerFeedback(unittest.TestCase):
	"""Fade colour, overlay font, colour bar drag outline and pointer shapes."""
	setUp, tearDown, entry = TestExplorer.setUp, TestExplorer.tearDown, TestExplorer.entry

	def fade_rgba(self):
		c = int(self.ex._fade_nodes[0].orderedRGBA[0])
		return tuple(((c >> k) & 255)/255. for k in (24, 16, 8, 0))

	def test_fade_contrasts_with_the_background(self):
		ex = self.ex
		ex.set_background((.95, .95, .9))
		r, g, b, a = self.fade_rgba()
		self.assertLess(max(r, g, b), .2) # dark on light
		self.assertGreater(a, .3)
		ex.set_background((.05, .05, .1))
		self.assertEqual(self.fade_rgba()[:3], (1., 1., 1.)) # white on dark
		self.assertGreater(self.fade_rgba()[3], .5)

	def test_font(self):
		ex = self.ex
		self.assertEqual(ex.font.name.getValue().getString(), 'DejaVu Sans')
		self.assertEqual(ex.font.size.getValue(), 14.)
		ex.set_font_size(20)
		self.assertEqual(ex.font.size.getValue(), 20.)
		self.assertEqual(ex.LINE_PX, 26)
		self.assertAlmostEqual(ex.CHAR_PX, 12.)

	def test_drag_outline_and_cursor(self):
		ex = self.ex
		ex.click(self.entry(self.plate)); ex.key('f')
		rects, cursors = [], []
		ex.hooks['drag_outline'] = rects.append
		ex.hooks['cursor'] = cursors.append
		x0, x1, y0, y1 = ex.BAR
		on_bar = ((x0 + x1)/2., (y0 + y1)/2.)
		self.assertFalse(ex.mouse_move((0., 0.)))
		ex.mouse_move(on_bar)
		self.assertEqual(cursors, ['move'])
		self.assertTrue(ex.mouse_press(on_bar))
		self.assertEqual(cursors[-1], 'grab')
		before = tuple(ex.bar_translation.translation.getValue())
		ex.mouse_move((on_bar[0] - .3, on_bar[1] + .1))
		# While dragging, only the outline moves; the bar moves on release.
		self.assertEqual(tuple(ex.bar_translation.translation.getValue()), before)
		N.testing.assert_allclose(N.array(rects[-1]) - N.array(rects[0]), (-.3, .1, -.3, .1), atol=1e-9)
		self.assertTrue(ex.mouse_release((on_bar[0] - .3, on_bar[1] + .1)))
		self.assertIsNone(rects[-1])
		N.testing.assert_allclose(tuple(ex.bar_translation.translation.getValue())[:2], (-.3, .1), atol=1e-6)
		self.assertEqual(cursors[-1], 'move')
		ex.mouse_move((0., 0.))
		self.assertIsNone(cursors[-1]) # off the bar: the viewer's cursor back
		# Over the vmax label: a text cursor.
		(ax, ay), (ox, oy) = ex._label_pos[2], ex.bar_offset
		ex.mouse_move((ax + ox - .01, ay + oy + .005))
		self.assertEqual(cursors[-1], 'text')

class TestExplorerScene(unittest.TestCase):
	"""Box selection, exploded view, gradient background, boundary and Kd-tree boxes."""
	setUp, tearDown, entry = TestExplorer.setUp, TestExplorer.tearDown, TestExplorer.entry

	def world_center(self, entry):
		# Independently of Explorer.center_of(): the drawn mesh centre, through the frames
		# and the explosion translation.
		ex = self.ex
		c = ex.center_of(entry)
		t = ex._explode_nodes.get(id(entry.surface))
		if t is None or entry.node.findChild(t) < 0:
			return c
		R = ex.frame_of(entry, surface=False)[:3, :3]
		return c + N.dot(R, N.array(t.translation.getValue()))

	def test_centers_and_projection(self):
		ex = self.ex
		N.testing.assert_allclose(ex.center_of(self.entry(self.side)), (2., 0., 0.), atol=1e-6)
		ex.camera = self.r.set_camera(position=(0., 0., 10.), target=(0., 0., 0.), up=(0., 1., 0.))
		xy = ex.project([(0., 0., 0.), (2., 0., 0.)])
		N.testing.assert_allclose(xy[0], (0., 0.), atol=1e-6)
		self.assertGreater(xy[1, 0], .1)
		self.assertAlmostEqual(xy[1, 1], 0., places=6)

	def test_box_selection(self):
		ex = self.ex
		ex.camera = self.r.set_camera(position=(0., 0., 10.), target=(0., 0., 0.), up=(0., 1., 0.))
		ex.key('Tab') # selection mode
		outlines = []
		ex.hooks['box_outline'] = outlines.append
		# A press and a small move: still a click, not a box.
		self.assertFalse(ex.mouse_press((-.1, -.1)))
		self.assertFalse(ex.mouse_move((-.1 + .002, -.1)))
		self.assertFalse(ex.mouse_release((-.1 + .002, -.1)))
		self.assertEqual(outlines, [])
		# A drag around the plate only (centre at the origin).
		ex.mouse_press((-.1, -.1))
		self.assertTrue(ex.mouse_move((.1, .1)))
		self.assertEqual(outlines[-1], (-.1, -.1, .1, .1))
		self.assertTrue(ex.mouse_release((.1, .1)))
		self.assertIsNone(outlines[-1])
		self.assertEqual([e.surface for e in ex.selection], [self.plate])
		# Shift adds; the box can be drawn from any corner.
		ex.mouse_press((.99, .99), shift=True)
		ex.mouse_move((-.99, -.99))
		ex.mouse_release((-.99, -.99))
		self.assertEqual(set(id(e.surface) for e in ex.selection), set(map(id, (self.plate, self.side, self.dark))))
		self.assertIn('3 surfaces in the box', ex.message)
		# No box in viewing mode (the mouse moves the camera).
		ex.key('Tab')
		ex.mouse_press((-.1, -.1))
		self.assertFalse(ex.mouse_move((.5, .5)))

	def test_explode(self):
		ex = self.ex
		p, s, d = self.entry(self.plate), self.entry(self.side), self.entry(self.dark)
		ex.set_explode(surfaces=1.)
		# Object 'box': plate (0, 0, 0) and side (2, 0, 0), centre (1, 0, 0).
		N.testing.assert_allclose(self.world_center(p), (-1., 0., 0.), atol=1e-6)
		N.testing.assert_allclose(self.world_center(s), (3., 0., 0.), atol=1e-6)
		N.testing.assert_allclose(self.world_center(d), (-2., 0., 0.), atol=1e-6) # alone in its object
		ex.set_explode(surfaces=0., objects=.5)
		# Scene centre (0, 0, 0): the box object moves by (0.5, 0, 0), dark's by (-1, 0, 0).
		N.testing.assert_allclose(self.world_center(s), (2.5, 0., 0.), atol=1e-6)
		N.testing.assert_allclose(self.world_center(d), (-3., 0., 0.), atol=1e-6)
		# After a resolution change, the rebuilt surface keeps its place.
		k = ex.registry.index(s)
		ex.set_resolution([s], 6)
		N.testing.assert_allclose(self.world_center(ex.registry[k]), (2.5, 0., 0.), atol=1e-6)
		# Only the selection.
		ex.click(self.entry(self.dark))
		ex.set_explode(objects=1., only=True)
		N.testing.assert_allclose(self.world_center(ex.registry[k]), (2., 0., 0.), atol=1e-6)
		ex.set_explode(surfaces=0., objects=0., only=False)
		N.testing.assert_allclose(self.world_center(self.entry(self.dark)), (-2., 0., 0.), atol=1e-6)

	def test_explode_in_a_turned_object(self):
		from tracer.spatial_geometry import rotx
		a = Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(1.), location=N.r_[0., 1., 0.])
		b = Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(1.), location=N.r_[0., -1., 0.])
		obj = AssembledObject(surfs=[a, b], transform=rotx(N.pi/2)) # local y is global z
		engine = TracerEngine(Assembly(objects=[obj]))
		r = Renderer(engine, axes=False)
		ex = r.explorer()
		self.ex = ex
		ea = [e for e in ex.registry if e.surface is a][0]
		N.testing.assert_allclose(ex.center_of(ea), (0., 0., 1.), atol=1e-6)
		ex.set_explode(surfaces=1.)
		N.testing.assert_allclose(self.world_center(ea), (0., 0., 2.), atol=1e-6)

	def test_gradient_background(self):
		ex = self.ex
		# The sky gradient by default; a plain colour; then another gradient.
		self.assertEqual(ex.gradient_switch.whichChild.getValue(), coin.SO_SWITCH_ALL)
		self.assertEqual(ex.background_top, next(b for b in ex.BACKGROUNDS if b[0].startswith('Sky'))[2])
		ex.set_background((.9, .9, .8))
		self.assertEqual(ex.gradient_switch.whichChild.getValue(), coin.SO_SWITCH_NONE)
		self.assertEqual(Renderer(self.ex.registry[0].surface, axes=False, background=(1., 1., 1.)).background,
			(1., 1., 1.))
		ex.set_background((.05, .05, .05), top=(.3, .3, .4))
		self.assertEqual(ex.gradient_switch.whichChild.getValue(), coin.SO_SWITCH_ALL)
		cols = [int(c) for c in ex._gradient_nodes[0].orderedRGBA.getValues()]
		self.assertEqual(cols[0], ex._rgba((.05, .05, .05), 1.))
		self.assertEqual(cols[2], ex._rgba((.3, .3, .4), 1.))
		self.assertEqual(ex.text_rgb, (1., 1., 1.)) # dark on average
		# The background node is first in the scene and not in its bounding box.
		self.assertEqual(self.r.r.findChild(ex.background_node), 0)
		# Empty-space menu: presets.
		items = dict(ex.menu_items(None))
		names = [t for t, a in items['  Background']]
		self.assertIn('Sky gradient', names)
		dict(items['  Background'])['White']()
		self.assertEqual((ex.background, ex.background_top), ((1., 1., 1.), None))
		self.assertEqual(ex.gradient_switch.whichChild.getValue(), coin.SO_SWITCH_NONE)

	def test_boundary_and_kd_boxes(self):
		from tracer.boundary_shape import BoundaryBox
		from tracer.CoIn_rendering.rendering import kd_tree_cells, boundary_boxes
		objs = []
		for x in (-2., 0., 2.):
			s = Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(1.), location=N.r_[x, 0., 0.])
			objs.append(AssembledObject(surfs=[s], bounds=[BoundaryBox([[x - .5, -.5, -.01], [x + .5, .5, .01]])]))
		engine = TracerEngine(Assembly(objects=objs))
		n = 300
		v = N.vstack((N.random.uniform(-2.4, 2.4, n), N.random.uniform(-.4, .4, n), N.ones(n)))
		engine.ray_tracer(RayBundle(v, N.tile(N.c_[[0., 0., -1.]], n), energy=N.ones(n), ref_index=N.ones(n)),
			reps=1, min_energy=1e-6, accel=True)
		boxes = boundary_boxes(engine._asm)
		self.assertEqual(boxes.shape, (3, 2, 3))
		cells, levels = kd_tree_cells(engine.Kd_Tree)
		self.assertGreaterEqual(len(cells), 3)
		root = N.array([N.ravel(engine.Kd_Tree.minpoint), N.ravel(engine.Kd_Tree.maxpoint)])
		self.assertTrue((cells[:, 0] >= root[0] - 1e-12).all() and (cells[:, 1] <= root[1] + 1e-12).all())
		# Every boundary box centre is in a non-empty cell.
		for b in boxes:
			c = b.mean(axis=0)
			self.assertTrue(((cells[:, 0] <= c) & (c <= cells[:, 1])).all(axis=1).any())
		r = Renderer(engine, axes=False)
		ex = r.explorer()
		self.assertEqual(sorted(ex.box_layers), ['kd']) # (no boundary box option any more)
		ex.set_boxes('kd', True)
		self.assertTrue(ex.boxes_shown('kd'))
		ex.set_boxes('kd', False)
		self.assertFalse(ex.boxes_shown('kd'))
		# Traced without accel: no cells to show.
		self.assertEqual(list(self.ex.box_layers), [])

class TestSpectral(unittest.TestCase):
	"""Spectra of cells and groups of cells (spectral.py and the Explorer)."""
	def setUp(self):
		from tracer.CoIn_rendering.spectral import Bands
		N.random.seed(3)
		# A plate absorbing more at long wavelengths (wavelengths in metres, as in Tracer).
		self.plate = Surface(RectPlateGM(2., 2.), oc.Reflective_spectralSpectralReceiver(N.array([.1, .9]),
			N.array([400e-9, 1000e-9])), name='plate')
		self.engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[self.plate])]))
		n = 4000
		v = N.vstack((N.random.uniform(-1., 1., n), N.random.uniform(-1., 1., n), N.ones(n)))
		b = RayBundle(v, N.tile(N.c_[[0., 0., -1.]], n), energy=N.ones(n)/n, ref_index=N.ones(n),
			wavelengths=N.random.uniform(400e-9, 1000e-9, n))
		self.engine.ray_tracer(b, reps=1, min_energy=1e-12)
		self.r = Renderer(self.engine, axes=False)
		self.ex = self.r.explorer(resolution=4)
		self.e = self.ex.registry[0]
		self.Bands = Bands

	def test_bands(self):
		B = self.Bands.parse('400:1000:100', 'bands', 'nm')
		self.assertEqual(len(B), 6)
		N.testing.assert_allclose(B.lo[0], 400e-9)
		N.testing.assert_allclose(B.hi[-1], 1000e-9)
		B = self.Bands.parse('400, 550; 1000', 'bands', 'nm')
		N.testing.assert_allclose(B.widths, [150e-9, 450e-9])
		B = self.Bands.parse('500 700', 'values', 'nm', width=20.)
		N.testing.assert_allclose(B.lo, [490e-9, 690e-9])
		B = self.Bands.parse('0.4:1:0.25', 'bands', 'um')
		N.testing.assert_allclose(B.hi[-1], 1e-6) # the last, shorter band reaches the stop
		for bad in ('400', '', 'a:b', '1000:400:10'):
			with self.assertRaises(ValueError):
				self.Bands.parse(bad, 'bands', 'nm')

	def test_cell_spectra_add_up_to_the_fluxmap(self):
		from tracer.CoIn_rendering import spectral
		ex, e = self.ex, self.e
		hits = ex.spectral_hits(e)
		self.assertEqual(hits['kind'], 'spectral')
		self.assertEqual(hits['scale'], 1.)
		B = self.Bands.parse('400:1000:50', 'bands', 'nm')
		P = spectral.band_power(hits, B)
		N.testing.assert_allclose(P.sum(axis=0), hits['energy']) # every ray in one band
		ex.set_bands(B)
		(flux, areas), = ex.entry_spectra(e)
		N.testing.assert_allclose(flux.sum(axis=1), e.meshes[0].flux, rtol=1e-12)
		N.testing.assert_allclose(areas, .25) # 4 x 4 cells of 0.5 x 0.5
		# Long wavelengths absorbed more.
		ex.click(e)
		sp = ex.selection_spectrum()
		self.assertEqual((sp['what'], sp['cells'], sp['surfaces']), ('surfaces', 16, 1))
		N.testing.assert_allclose(sp['power'].sum(), hits['energy'].sum(), rtol=1e-12)
		N.testing.assert_allclose(sp['average']*sp['area'], sp['power'])
		self.assertGreater(sp['average'][-1], 3.*sp['average'][0])
		# Quantities.
		dens = spectral.to_quantity(sp['average'], B, 'density', 'nm')
		N.testing.assert_allclose(dens*50., sp['average'])
		self.assertEqual(spectral.quantity_label('density', 'um'), 'Spectral flux (W/m\u00b2/\u00b5m)')

	def test_cells(self):
		ex, e = self.ex, self.e
		m = e.meshes[0]
		ex.set_bands(self.Bands.parse('400:1000:200', 'bands', 'nm'))
		ex.click_cell(e, m, 5)
		ex.click_cell(e, m, 6, add=True)
		self.assertEqual(ex.cells, {(id(self.plate), 0): {5, 6}})
		self.assertIn('2 cells selected on 1 surface', ex.message)
		self.assertEqual(len(ex._cell_marks), 1)
		sp = ex.selection_spectrum()
		(flux, areas), = ex.entry_spectra(e)
		self.assertEqual(sp['what'], 'cells')
		N.testing.assert_allclose(sp['average'], flux[[5, 6]].mean(axis=0)) # equal areas
		ex.click_cell(e, m, 6, add=True) # removed
		N.testing.assert_allclose(ex.selection_spectrum()['average'], flux[5])
		ex.key('Escape')
		self.assertEqual((ex.cells, ex._cell_marks), ({}, {}))
		# the outline is gone: shader switch, coordinates, hints, material, binding, and the faces, or
		# with level of detail their pick copy and detail switch
		self.assertEqual(m.sep.getNumChildren(), 6 + (m.lod_binding is not None))
		# Cells in a box: the four centre cells, seen from above.
		ex.camera = self.r.set_camera(position=(0., 0., 10.), target=(0., 0., 0.), up=(0., 1., 0.))
		xy = ex.project_many(N.array([[0., 0., 0.], [.5, .5, 0.]]))
		N.testing.assert_allclose(xy, ex.project([[0., 0., 0.], [.5, .5, 0.]]), atol=1e-6)
		x = xy[1, 0]*1.2
		ex.key('Tab')
		ex.mouse_press((-x, -x), ctrl=True)
		ex.mouse_move((x, x))
		ex.mouse_release((x, x))
		self.assertEqual(sorted(ex.cells[(id(self.plate), 0)]), [5, 6, 9, 10])
		# A ray pick on the scene: the face under the pointer is the cell there (x bins along
		# rows, y bins along columns: the cell at (-0.75, 0.25) is row 0, column 2).
		vp = coin.SbViewportRegion(400, 400)
		ex.size = (400, 400)
		root = self.r._view_root(vp, headlight=False)
		px = (ex.project([[-.75, .25, 0.]])[0] + 1.)/2.*400
		pa = coin.SoRayPickAction(vp)
		pa.setPoint(coin.SbVec2s(int(px[0]), int(px[1])))
		pa.apply(root)
		pp = pa.getPickedPoint()
		mesh, face = ex.cell_at(e, pp)
		self.assertIs(mesh, m)
		self.assertEqual(m.cells[face], 2)
		# A new resolution forgets the cells of the surface.
		ex.set_resolution([ex.registry[0]], 6)
		self.assertEqual(ex.cells, {})

	def test_band_fluxmap(self):
		ex, e = self.ex, self.e
		ex.set_bands(self.Bands.parse('400:1000:200', 'bands', 'nm'))
		total = e.meshes[0].flux.copy()
		ex.show_band(2)
		(flux, areas), = ex.entry_spectra(e)
		N.testing.assert_allclose(e.meshes[0].flux, flux[:, 2])
		self.assertIn('800-1000 nm', ex.label)
		self.assertLessEqual(ex.vmax, total.max())
		ex.set_resolution([e], 4) # rebuilt: still the band
		e = ex.registry[0]
		N.testing.assert_allclose(e.meshes[0].flux, flux[:, 2])
		ex.show_band(None)
		N.testing.assert_allclose(e.meshes[0].flux, total)
		self.assertNotIn('Band', ex.label)

	def test_flux_views_one_wavelength_per_ray(self):
		import matplotlib
		ex, e = self.ex, self.e
		ex.set_bands(self.Bands.parse('400:1000:200', 'bands', 'nm'))
		(flux, areas), = ex.entry_spectra(e)
		# At a wavelength: its band's flux over the band width (W/m2/nm).
		ex.show_flux_view('wavelength', wavelength=650e-9)
		N.testing.assert_allclose(e.meshes[0].flux, flux[:, 1]/200.)
		self.assertIn('650 nm', ex.label)
		ex.show_flux_view('wavelength', wavelength=1500e-9) # outside the bands: no value, grey
		self.assertTrue(N.isnan(e.meshes[0].flux).all())
		self.assertIsNone(ex.data_range())
		N.testing.assert_allclose(ex.face_rgb(e.meshes[0]), .6)
		# Weighted average of the bands, in the spectral quantity.
		ex.show_flux_view('weighted', weighting='custom', weights='1, 0, 3')
		N.testing.assert_allclose(e.meshes[0].flux, (flux[:, 0] + 3.*flux[:, 2])/4./200.)
		ex.set_spectral_quantity('band')
		N.testing.assert_allclose(e.meshes[0].flux, (flux[:, 0] + 3.*flux[:, 2])/4.)
		self.assertIn('W/m\u00b2 per band', ex.label)
		ex.show_flux_view('weighted', weighting='photopic')
		from tracer.CoIn_rendering.spectral import photopic
		V = photopic(N.r_[500e-9, 700e-9, 900e-9])
		N.testing.assert_allclose(e.meshes[0].flux, N.dot(flux, V)/V.sum())
		N.testing.assert_allclose(photopic(555e-9), 1.019*N.exp(-285.4*.004**2))
		view = dict(ex.flux_view)
		ex.show_flux_view('weighted', weighting='custom', weights='1, 2') # 2 weights for 3 bands: refused
		self.assertIn('2 weights for 3 bands', ex.message)
		self.assertEqual(ex.flux_view['weighting'], view['weighting'])
		# Mean wavelength: of the rays' wavelengths, weighted by their absorbed energy.
		ex.show_flux_view('mean_wavelength')
		hits = self.plate.get_optics_manager().get_all_hits()
		x, y = hits[2][0], hits[2][1]
		inside = (x >= -.5) & (x < 0.) & (y >= 0.) & (y < .5) # cell 6
		k = list(e.meshes[0].cells).index(6)
		self.assertAlmostEqual(e.meshes[0].flux[k], N.average(hits[1][inside], weights=hits[0][inside])*1e9, places=6)
		self.assertEqual(ex.label, 'Mean wavelength (nm)')
		ex.show_flux_view('total')
		self.assertIsNone(ex.band)
		with self.assertRaises(ValueError):
			ex.show_flux_view('colour')

	def test_polychromatic_split(self):
		from tracer.CoIn_rendering import spectral
		wl = N.linspace(400., 1000., 7) # nm
		spectra = N.array([[1., 1., 1., 1., 1., 1., 1.], [0., 0., 0., 1., 1., 1., 1.]]).T
		hits = dict(kind='polychromatic', energy=N.array([2., 3.]), wavelengths=N.tile(wl[:, None], (1, 2)),
			spectra=spectra, scale=spectral.data_scale(wl))
		self.assertEqual(hits['scale'], 1e-9)
		B = self.Bands.parse('400, 700, 1000', 'bands', 'nm')
		P = spectral.band_power(hits, B)
		N.testing.assert_allclose(P[:, 0], [1., 1.]) # flat spectrum: half in each band
		# Ramp from 600 to 700, then flat: integral 50 below 700, 300 above.
		N.testing.assert_allclose(P[:, 1], [3.*50./350., 3.*300./350.])
		# Accountant data of a surface: no record without spectral accountants.
		self.assertIsNone(spectral.spectral_hits(Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(.5))))

	def test_panel_in_slices(self):
		# Work longer than a time slice: done from the event loop, a progress bar over the plot meanwhile.
		import os
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestSpectral.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering.qt_panel import SpectrumPanel, SlicedWork
		ex = self.ex
		p = SpectrumPanel(ex)
		p.resize(400, 500)
		p.show()
		p.work.SLICE = 0. # one surface per slice
		p.refresh(force=True)
		ex.click(self.e)
		ex._spec_cells.clear()
		p.refresh()
		self.assertTrue(p.work.running)
		overlay = p.work.overlays[0]
		self.assertTrue(overlay.isVisible())
		self.assertIn('Spectra:', overlay.label.text())
		self.assertNotIn('16 cells', p.info.text()) # not drawn yet
		before = p.figure
		app = QtWidgets.QApplication.instance()
		for k in range(500):
			if not p.work.running:
				break
			app.processEvents()
		self.assertFalse(p.work.running)
		self.assertFalse(overlay.isVisible())
		self.assertIn('16 cells on 1 surface', p.info.text())
		# A new selection while computing replaces the work; a refresh with the same one does not restart it.
		ex._spec_cells.clear()
		ex.click(None)
		p.refresh()
		ex.click(self.e)
		p.refresh()
		gen = p.work.gen
		p.refresh()
		self.assertIs(p.work.gen, gen)
		for k in range(500):
			if not p.work.running:
				break
			app.processEvents()
		self.assertIn('16 cells on 1 surface', p.info.text())
		p.close()

	def test_csv_and_panel(self):
		import os, tempfile
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestSpectral.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering import spectral
		from tracer.CoIn_rendering.qt_panel import SpectrumPanel
		ex = self.ex
		p = SpectrumPanel(ex)
		self.assertEqual(ex.wl_unit, 'nm') # from the data
		self.assertEqual(ex.bands.text, '400:1000:25') # round edges over the data, about 20 bands
		self.assertEqual(p.band_box.count(), len(ex.bands))
		p.refresh(force=True)
		self.assertIn('Select surfaces', p.info.text())
		ex.click(self.e)
		p.refresh()
		self.assertIn('16 cells on 1 surface', p.info.text())
		self.assertTrue(p.export.isEnabled())
		# Typed bands, in um, as wavelengths with a width.
		p.unit.setCurrentIndex(p.unit.findData('um'))
		self.assertEqual(ex.wl_unit, 'um')
		self.assertEqual(p.q_density.text(), 'W/m\u00b2/\u00b5m')
		p.mode.setCurrentIndex(p.mode.findData('values'))
		p.text.setText('0.5, 0.9')
		p.width.setValue(.1)
		p.apply_bands()
		N.testing.assert_allclose(ex.bands.lo, [450e-9, 850e-9])
		self.assertEqual(p.band_box.count(), 2)
		p.view_box.setCurrentIndex(p.view_box.findData('band'))
		self.assertEqual(ex.band, 0)
		p.band_box.setCurrentIndex(1)
		self.assertEqual(ex.band, 1)
		p.q_band.setChecked(True)
		self.assertEqual(ex.spectral_quantity, 'band')
		p.text.setText('oops')
		p.apply_bands()
		self.assertIn('bands:', ex.message)
		self.assertEqual(len(ex.bands), 2) # unchanged
		with tempfile.TemporaryDirectory() as d:
			path = os.path.join(d, 's.csv')
			spectral.write_csv(path, ex.selection_spectrum(), 'density', 'um')
			lines = open(path).read().splitlines()
		self.assertTrue(lines[0].startswith('# Tracer spectrum'))
		self.assertEqual(lines[2], 'lo_um,hi_um,center_um,average,plate')
		row = [float(v) for v in lines[3].split(',')]
		sp = ex.selection_spectrum()
		N.testing.assert_allclose(row[:3], [.45, .55, .5])
		N.testing.assert_allclose(row[3], sp['average'][0]/.1, rtol=1e-6)

	def test_no_spectral_data(self):
		r = Renderer(TracerEngine(Assembly(objects=[AssembledObject(surfs=[Surface(RectPlateGM(1., 1.),
			oc.LambertianReceiver(.5))])])), axes=False)
		ex = r.explorer()
		self.assertFalse(ex.has_spectra())
		self.assertIsNone(ex.ensure_bands())
		self.assertIsNone(ex.selection_spectrum())

class TestPolychromatic(unittest.TestCase):
	"""Exact spectra of cells from polychromatic rays (a piecewise-linear spectrum per ray)."""
	def setUp(self):
		N.random.seed(5)
		self.wl = N.linspace(300e-9, 2500e-9, 23)
		# Green paint: absorbs little at 550 nm, much elsewhere; no angular variation.
		paint = oc.Lambertian_directional_axisymmetric_piecewise_spectralHyperspectralAbsorberReceiver(
			N.r_[0., N.pi/2.].repeat(3), N.tile(N.r_[.9, .1, .9], 2), N.tile(N.r_[300e-9, 550e-9, 2500e-9], 2))
		self.plate = Surface(RectPlateGM(2., 2.), paint, name='plate')
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[self.plate])]))
		n = 3000
		v = N.vstack((N.random.uniform(-1., 1., n), N.random.uniform(-1., 1., n), N.ones(n)))
		shape = N.exp(-((self.wl - 700e-9)/400e-9)**2)
		spectra = N.outer(shape, N.random.uniform(.5, 1.5, n))/n # W/m, absolute
		b = RayBundle(v, N.tile(N.c_[[0., 0., -1.]], n), energy=N.trapezoid(spectra, self.wl, axis=0),
			ref_index=N.ones(n))
		make_hyperspectral(b, self.wl, spectra)
		engine.ray_tracer(b, reps=1, min_energy=1e-15)
		self.r = Renderer(engine, axes=False)
		self.ex = self.r.explorer(resolution=4)
		self.e = self.ex.registry[0]
		hits = self.plate.get_optics_manager().get_all_hits()
		# absorbed spectra on one grid: the rays' nodes and the paint's (550 nm), see tracer.spectral
		self.energy, (self.grid, self.absorbed), self.xyz = hits[0], hits[1], hits[2]

	def test_exact_node_spectra(self):
		ex = self.ex
		self.assertEqual(ex.spectral_kind([self.e]), 'polychromatic')
		ex.click(self.e)
		sp = ex.selection_spectrum()
		self.assertTrue(sp['native'])
		N.testing.assert_allclose(self.grid, N.unique(N.r_[self.wl, 550e-9]))
		N.testing.assert_allclose(sp['grid'], self.grid)
		# The whole plate (4 m2): the sum of the absorbed spectra of its hits, over its area.
		N.testing.assert_allclose(sp['average']*4., self.absorbed.sum(axis=1), rtol=1e-10)
		N.testing.assert_allclose(sp['total'], self.energy.sum(), rtol=1e-10)
		# Most absorbed away from 550 nm (green paint).
		k550, k400 = N.argmin(abs(self.grid - 550e-9)), N.argmin(abs(self.grid - 400e-9))
		shape = N.exp(-((self.grid - 700e-9)/400e-9)**2)
		ratio = sp['average']/shape
		self.assertLess(ratio[k550], ratio[k400]/3.)
		# One cell: its hits only, over its area.
		cell = 6 # row 1 (x in [-0.5, 0]), column 2 (y in [0, 0.5])
		ex.click_cell(self.e, self.e.meshes[0], cell)
		sp = ex.selection_spectrum()
		x, y = self.xyz[0], self.xyz[1]
		inside = (x >= -.5) & (x < 0.) & (y >= 0.) & (y < .5)
		N.testing.assert_allclose(sp['average'], self.absorbed[:, inside].sum(axis=1)/.25, rtol=1e-10)

	def test_exact_band_integrals(self):
		from tracer.CoIn_rendering import spectral
		ex = self.ex
		ex.click(self.e)
		# Edges inside the node segments: exact integrals of the piecewise-linear spectra.
		B = spectral.Bands.parse('333, 777, 1234.5, 2400', 'bands', 'nm')
		ex.set_bands(B)
		ex.set_spectral_quantity('band')
		sp = ex.selection_spectrum()
		self.assertFalse(sp['native'])
		total = self.absorbed.sum(axis=1)
		fine = N.unique(N.r_[self.grid, B.lo, B.hi])
		tf = N.interp(fine, self.grid, total)
		for k in range(len(B)):
			sel = (fine >= B.lo[k]) & (fine <= B.hi[k])
			N.testing.assert_allclose(sp['power'][k], N.trapezoid(tf[sel], fine[sel]), rtol=1e-10)

	def test_flux_views_exact(self):
		import os, tempfile
		ex, e = self.ex, self.e
		x, y = self.xyz[0], self.xyz[1]
		inside = (x >= -.5) & (x < 0.) & (y >= 0.) & (y < .5) # cell 6, 0.25 m2
		k = list(e.meshes[0].cells).index(6)
		cell = self.absorbed[:, inside].sum(axis=1)/.25 # W/m2/m at the nodes
		for lam in (self.wl[5], .5*(self.wl[5] + self.wl[6]), 1234.5e-9):
			ex.show_flux_view('wavelength', wavelength=lam)
			self.assertAlmostEqual(e.meshes[0].flux[k], N.interp(lam, self.grid, cell)*1e-9, places=12)
		# Mean wavelength: exact integral of wl*s over the piecewise-linear spectra.
		ex.show_flux_view('mean_wavelength')
		fine = N.linspace(self.grid[0], self.grid[-1], 200001)
		s = N.interp(fine, self.grid, cell)
		self.assertAlmostEqual(e.meshes[0].flux[k], N.trapezoid(fine*s, fine)/N.trapezoid(s, fine)*1e9, places=4)
		# Weights from a CSV curve, interpolated at the band centres.
		B = ex.ensure_bands()
		with tempfile.TemporaryDirectory() as d:
			path = os.path.join(d, 'w.csv')
			with open(path, 'w') as f:
				f.write('# wavelength (nm), weight\n300, 0\n3000, 2\n')
			ex.show_flux_view('weighted', weighting='custom', weights=path)
		(flux, areas), = ex.entry_spectra(e)
		w = N.interp(B.centers*1e9, [300., 3000.], [0., 2.], left=0., right=0.) # 0 outside the curve
		N.testing.assert_allclose(e.meshes[0].flux, N.dot(flux/(B.widths*1e9), w)/w.sum(), rtol=1e-12)
		# Exported with the 3D scene.
		with tempfile.TemporaryDirectory() as d:
			ms = ex.export_scene(os.path.join(d, 's.ply'))
		N.testing.assert_allclose(ms[0].cell_data['shown'], e.meshes[0].flux)
		self.assertIn('Weighted mean', ms[0].field_data['shown'])

	def test_flux_view_panel(self):
		import os
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestPolychromatic.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering.qt_panel import SpectrumPanel
		ex = self.ex
		p = SpectrumPanel(ex)
		p.view_box.setCurrentIndex(p.view_box.findData('wavelength'))
		self.assertEqual(ex.flux_view['kind'], 'total') # no wavelength typed yet
		self.assertEqual(p.view_params.currentWidget(), p.wl_edit)
		p.wl_edit.setText('600')
		p.wl_edit.returnPressed.emit()
		self.assertEqual(ex.flux_view['kind'], 'wavelength')
		self.assertAlmostEqual(ex.flux_view['wavelength'], 600e-9)
		p.view_box.setCurrentIndex(p.view_box.findData('weighted'))
		self.assertEqual(ex.flux_view['weighting'], 'uniform')
		p.weight_box.setCurrentIndex(p.weight_box.findData('custom'))
		self.assertFalse(p.weight_text.isHidden())
		p.weight_text.setText(', '.join(['1']*len(ex.bands)))
		p.weight_text.returnPressed.emit()
		self.assertEqual(ex.flux_view['weighting'], 'custom')
		p.view_box.setCurrentIndex(p.view_box.findData('mean_wavelength'))
		self.assertIn('Mean wavelength', ex.label)
		p.view_box.setCurrentIndex(p.view_box.findData('total'))
		self.assertEqual(ex.flux_view['kind'], 'total')

	def test_different_grids(self):
		from tracer.CoIn_rendering import spectral
		wls = N.array([[1., 2., 3.], [1., 2.5, 4.]]).T*1e-6
		hits = dict(kind='polychromatic', energy=N.array([1., 3.]), wavelengths=wls,
			spectra=N.array([[1., 1., 1.], [0., 2., 0.]]).T, scale=1.)
		x, sides = spectral.node_grid(hits)
		# The first spectrum ends at 3 um, inside the other's range: a jump there.
		N.testing.assert_allclose(x, N.r_[1., 2., 2.5, 3., 3., 4.]*1e-6)
		N.testing.assert_array_equal(sides, [0, 0, 0, -1, 1, 0])
		D = spectral.node_density(hits, (x, sides))
		N.testing.assert_allclose(spectral.integrate(x, D.T), [1., 3.], rtol=1e-12) # energy kept
		N.testing.assert_allclose(D[:, 0], N.r_[1., 1., 1., 1., 0., 0.]/2e-6, rtol=1e-12)
		N.testing.assert_allclose(D[:, 1], N.r_[0., 4./3., 2., 4./3., 4./3., 0.]*3./3e-6, rtol=1e-12)
		# Two surfaces on different grids: the union keeps both exact.
		U, S = spectral.union_nodes([(N.r_[1., 2.], N.r_[0, 0]), (N.r_[1.5, 3.], N.r_[0, 0])])
		N.testing.assert_allclose(U, [1., 1.5, 1.5, 2., 2., 3.])
		V = spectral.evaluate(N.r_[1., 2.], N.r_[0, 0], N.r_[[2., 4.]], U, S)
		N.testing.assert_allclose(V[0], [2., 3., 3., 4., 0., 0.])

	def test_export_scene(self):
		import os, tempfile
		from ray_trace_utils import mesh_io
		ex = self.ex
		ex.click(self.e)
		ex.show_group([self.e])
		m = self.e.meshes[0]
		shown = ex.face_rgb(m)[:len(m.cells)]
		with tempfile.TemporaryDirectory() as d:
			ms = ex.export_scene(os.path.join(d, 's.vtm'), selection=True)
			self.assertEqual(len(ms), 1)
			N.testing.assert_allclose(ms[0].colors, shown, atol=1e-6) # the colours on screen
			self.assertEqual(ms[0].cell_data['spectrum'].shape, (16, len(self.grid)))
			self.assertEqual(ms[0].cell_data['band_flux'].shape[0], 16)
			N.testing.assert_allclose(ms[0].cell_data['power'].sum(), self.energy.sum(), rtol=1e-12)
			V, F, cells, fields = mesh_io.read_vtp(os.path.join(d, 's', '0000_plate.vtp'))
			N.testing.assert_array_equal(cells['RGB'], N.round(shown*255))
			ex.clear_selection()
			self.assertEqual(ex.export_scene(os.path.join(d, 's.glb'), selection=True), [])

	def test_panel_and_csv(self):
		import os, tempfile
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestPolychromatic.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering import spectral
		from tracer.CoIn_rendering.qt_panel import SpectrumPanel
		ex = self.ex
		p = SpectrumPanel(ex)
		ex.click(self.e)
		p.refresh(force=True)
		self.assertIn('Exact polychromatic spectra', p.info.text())
		self.assertIn('%i wavelength nodes' % len(self.grid), p.info.text())
		line = p.figure.axes[0].lines[-1]
		N.testing.assert_allclose(line.get_xdata(), self.grid*1e9)
		with tempfile.TemporaryDirectory() as d:
			path = os.path.join(d, 's.csv')
			spectral.write_csv(path, ex.selection_spectrum(), 'density', 'nm')
			lines = open(path).read().splitlines()
		self.assertEqual(lines[2], 'wavelength_nm,average,plate')
		self.assertEqual(len(lines), 3 + len(self.grid))
		row = [float(v) for v in lines[3].split(',')]
		N.testing.assert_allclose(row[1], ex.selection_spectrum()['average'][0]*1e-9, rtol=1e-8)
		p.q_band.setChecked(True)
		p.refresh()
		self.assertIn('Exact integrals of the piecewise-linear spectra', p.info.text())

class TestDirections(unittest.TestCase):
	"""Directions of the absorbed light (directional.py, the Explorer, the Directions tab)."""
	def setUp(self):
		from tracer.spatial_geometry import rotx, translate
		N.random.seed(4)
		# A tilted plate absorbing everything; rays from two directions, at two wavelengths:
		# A: theta 30 deg, phi 0 (from local +y), 500 nm; B: theta 60 deg, phi 90 deg (from -x), 800 nm.
		self.plate = Surface(RectPlateGM(2., 2.), oc.LambertianDirectionalSpectralReceiver(1.), name='plate')
		obj = AssembledObject(surfs=[self.plate])
		F = N.dot(translate(.5, -1., 2.), rotx(.3))
		obj.set_transform(F)
		engine = TracerEngine(Assembly(objects=[obj]))
		n = 2000
		th = N.r_[N.full(n, N.radians(30.)), N.full(n, N.radians(60.))]
		v = N.where(N.arange(2*n) < n, [[0.], [1.], [0.]]*N.sin(th) + [[0.], [0.], [1.]]*N.cos(th),
			[[-1.], [0.], [0.]]*N.sin(th) + [[0.], [0.], [1.]]*N.cos(th)) # towards the sources, local
		hit = N.vstack((N.random.uniform(-1., 1., 2*n), N.random.uniform(-1., 1., 2*n), N.zeros(2*n)))
		start = hit + 3.*v
		R, o = F[:3, :3], F[:3, 3:]
		self.energy = N.r_[N.full(n, 1./n), N.full(n, 2./n)] # A: 1 W, B: 2 W
		b = RayBundle(N.dot(R, start) + o, -N.dot(R, v), energy=self.energy, ref_index=N.ones(2*n),
			wavelengths=N.r_[N.full(n, 500e-9), N.full(n, 800e-9)])
		engine.ray_tracer(b, reps=1, min_energy=1e-12)
		self.r = Renderer(engine, axes=False)
		self.ex = self.r.explorer(resolution=4)
		self.e = self.ex.registry[0]

	def test_angles_and_hemisphere(self):
		from tracer.CoIn_rendering import directional
		ex, e = self.ex, self.e
		self.assertTrue(ex.has_directions())
		a = ex.entry_angles(e)
		A = a['energy'] < 1.5/2000
		N.testing.assert_allclose(N.degrees(a['theta'][A]), 30., atol=1e-6)
		N.testing.assert_allclose(N.degrees(a['phi'][A]), 0., atol=1e-6)
		N.testing.assert_allclose(N.degrees(a['theta'][~A]), 60., atol=1e-6)
		N.testing.assert_allclose(N.degrees(a['phi'][~A]), 90., atol=1e-6)
		ex.click(e)
		g = ex.selection_directions(9, 12, 'sr')
		self.assertAlmostEqual(g['total'], 3.)
		self.assertAlmostEqual(g['area'], 4.)
		# Equal solid angles: cos 30 deg in ring 1 ((1 - cos)*9 = 1.2), cos 60 in ring 4 (4.5).
		i, j = N.nonzero(g['energy'])
		self.assertEqual(sorted(zip(i, j)), [(1, 6), (4, 9)])
		omega = 2.*N.pi/(9*12)
		self.assertAlmostEqual(g['values'][1, 6], 1./(4.*omega))
		N.testing.assert_allclose(g['profile'][[1, 4]], N.r_[1., 2.]/(4.*2.*N.pi/9))
		te, pe = g['theta_edges'], g['phi_edges']
		N.testing.assert_allclose(directional.bin_solid_angles(te, pe).sum(), 2.*N.pi)
		N.testing.assert_allclose(directional.bin_solid_angles(te, pe, projected=True).sum(), N.pi)
		g = ex.selection_directions(9, 12, 'radiance')
		proj = directional.bin_solid_angles(te, pe, projected=True)
		self.assertAlmostEqual(g['values'][4, 9], 2./(4.*proj[4, 9]))
		# One cell: its hits only.
		ex.click_cell(e, e.meshes[0], 5)
		g = ex.selection_directions(9, 12)
		self.assertEqual(g['cells'], 1)
		self.assertAlmostEqual(g['area'], .25)
		self.assertLess(g['total'], .5)

	def test_filter(self):
		from tracer.CoIn_rendering import directional
		ex, e = self.ex, self.e
		ex.click(e)
		ex.show_group([e])
		ex.set_direction_filter(theta=(0., 45.))
		self.assertIn('\u03b8 0-45\u00b0', ex.label)
		N.testing.assert_allclose(N.sum(e.meshes[0].flux*.25), 1.) # only A
		sp = ex.selection_spectrum(native=False)
		self.assertAlmostEqual(sp['total'], 1.)
		ex.show_flux_view('mean_wavelength')
		N.testing.assert_allclose(e.meshes[0].flux, 500.) # nm
		ex.set_direction_filter(theta=(0., 90.), phi=(45., 135.))
		N.testing.assert_allclose(e.meshes[0].flux, 800.) # only B
		g = ex.selection_directions(9, 12)
		self.assertAlmostEqual(g['total'], 3.) # the map shows every direction
		self.assertTrue(g['inside'][4, 9] and not g['inside'][1, 6])
		ex.set_direction_filter()
		self.assertIsNone(ex.direction_filter)
		ex.show_flux_view('total')
		N.testing.assert_allclose(N.sum(e.meshes[0].flux*.25), 3.)
		# phi ranges across 180 deg.
		phi = N.radians(N.r_[170., -170., 0.])
		N.testing.assert_array_equal(directional.in_filter(N.zeros(3), phi,
			dict(theta=(0., 1.), phi=tuple(N.radians([160., -160.])))), [True, True, False])
		ex.set_direction_filter(theta=(50., 10.))
		self.assertIn('low <= high', ex.message)

	def test_panel_and_csv(self):
		import os, tempfile
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestDirections.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering.qt_panel import DirectionPanel
		from tracer.CoIn_rendering import directional
		ex = self.ex
		p = DirectionPanel(ex)
		p.refresh(force=True)
		self.assertIn('Select surfaces', p.info.text())
		ex.click(self.e)
		p.refresh()
		self.assertIn('absorbed 3 W', p.info.text())
		# A click on bin (4, 9) of the map: theta 60 deg (r = sqrt(2) sin 30), phi 90 deg.
		class Ev(object):
			pass
		ev = Ev()
		ev.inaxes = p.figure.axes[0]
		ev.xdata, ev.ydata = N.radians(90.), N.sqrt(2.)*N.sin(N.radians(30.))
		p._clicked(ev)
		f = ex.direction_filter
		te = directional.theta_edges(9)
		(t0, t1, p0, p1), = f['bins']
		N.testing.assert_allclose((t0, t1), te[4:6])
		N.testing.assert_allclose(N.degrees((p0, p1)), [90., 120.]) # 12 sectors from -180: edges every 30 deg
		# Shift+click another bin: both kept; again: removed.
		ev.key = 'shift'
		ev.xdata = N.radians(-100.)
		p._clicked(ev)
		self.assertEqual(len(ex.direction_filter['bins']), 2)
		p._clicked(ev)
		self.assertEqual(len(ex.direction_filter['bins']), 1)
		# A drag from bin (2, phi 0-30) to bin (3, phi 60-90): the 2 x 3 bins between.
		ev.key = None
		ev2 = Ev()
		ev2.inaxes, ev2.key = ev.inaxes, None
		ev.xdata, ev.ydata = N.radians(10.), N.sqrt(2.)*N.sin(.5*(te[2] + te[3])/2.)
		ev2.xdata, ev2.ydata = N.radians(80.), N.sqrt(2.)*N.sin(.5*(te[3] + te[4])/2.)
		p._pressed(ev)
		p._released(ev2)
		self.assertEqual(len(ex.direction_filter['bins']), 6)
		# Rings from the theta profile: a click keeps a whole ring.
		ev.inaxes, ev.xdata, ev.ydata = p.profile_ax, 5., 0.
		p._clicked(ev)
		(t0, t1, p0, p1), = ex.direction_filter['bins']
		N.testing.assert_allclose((t0, t1, p0, p1), (0., te[1], -N.pi, N.pi))
		self.assertIn('\u03b8 0-', directional.filter_text(ex.direction_filter))
		p.f_theta.setText('0-45')
		p.f_phi.setText('')
		p.apply_filter()
		N.testing.assert_allclose(N.degrees(ex.direction_filter['theta']), [0., 45.])
		self.assertIsNone(ex.direction_filter['phi'])
		p.f_phi.setText('150--150')
		p.apply_filter()
		N.testing.assert_allclose(N.degrees(ex.direction_filter['phi']), [150., -150.])
		p.clear_filter()
		self.assertIsNone(ex.direction_filter)
		with tempfile.TemporaryDirectory() as d:
			path = os.path.join(d, 'dirs.csv')
			directional.write_csv(path, p.grid)
			lines = open(path).read().splitlines()
		self.assertEqual(lines[2], 'theta_lo_deg,theta_hi_deg,phi_lo_deg,phi_hi_deg,energy_W,value')
		self.assertEqual(len(lines), 3 + 9*12)
		self.assertAlmostEqual(sum(float(l.split(',')[4]) for l in lines[3:]), 3.)

class TestDirectionBins(TestDirections):
	"""Direction filters made of hemisphere bins; the 3D plot; power per cell."""
	def test_bins_share_out(self):
		from tracer.CoIn_rendering import directional
		ex, e = self.ex, self.e
		ex.click(e)
		te, pe = N.degrees(directional.theta_edges(9)), N.degrees(directional.phi_edges(12))
		total = 0.
		for i in range(9): # every bin once, ring by ring: the rings add up to everything
			ex.set_direction_filter(bins=[(te[i], te[i + 1], pe[j], pe[j + 1]) for j in range(12)])
			total += sum(N.nansum(m.flux*ex._face_areas(e, m)) for m in e.meshes if m.flux is not None)
		self.assertAlmostEqual(total, 3., places=9)
		# A (theta 30) is in ring i (27.3-38.9 deg); phi 0 is the edge of two sectors: in one only.
		i = int(N.searchsorted(te, 30.)) - 1
		ex.set_direction_filter(bins=[(te[i], te[i + 1], -30., 0.), (te[i], te[i + 1], 0., 30.)])
		self.assertAlmostEqual(ex.group_power([e]), 3.) # the absorbed power, whatever the filter
		got = sum(N.nansum(m.flux*ex._face_areas(e, m)) for m in e.meshes)
		self.assertAlmostEqual(got, 1., places=9)
		ex.set_direction_filter(bins=[(te[i], te[i + 1], 0., 30.)])
		one = sum(N.nansum(m.flux*ex._face_areas(e, m)) for m in e.meshes)
		ex.set_direction_filter(bins=[(te[i], te[i + 1], -30., 0.)])
		other = sum(N.nansum(m.flux*ex._face_areas(e, m)) for m in e.meshes)
		self.assertAlmostEqual(one + other, 1., places=9)
		self.assertEqual(directional.filter_text(dict(bins=[(0., .1, -N.pi, N.pi)])), '\u03b8 0-5.73\u00b0')

	def test_power_per_cell(self):
		ex, e = self.ex, self.e
		ex.click(e)
		ex.show_group([e])
		flux = e.meshes[0].flux.copy()
		ex.set_flux_quantity('power')
		N.testing.assert_allclose(e.meshes[0].flux, flux*ex._face_areas(e, e.meshes[0]))
		self.assertEqual(ex.label, 'Power per cell (W)')
		self.assertAlmostEqual(N.sum(e.meshes[0].flux), 3.)
		self.assertAlmostEqual(ex.group_power(), 3.)
		from tracer.CoIn_rendering import spectral
		ex.set_bands(spectral.Bands.parse('450:950:100', 'bands', 'nm'))
		ex.show_flux_view('band', band=0)
		self.assertIn('(W)', ex.label)
		self.assertAlmostEqual(N.sum(e.meshes[0].flux), 1.) # A: 1 W at 500 nm
		ex.set_resolution([e], 6) # rebuilt: still per cell
		e = ex.registry[0]
		self.assertAlmostEqual(N.sum(e.meshes[0].flux), 1.)
		ex.set_flux_quantity('flux')
		ex.show_flux_view('total')
		self.assertAlmostEqual(N.sum(e.meshes[0].flux*ex._face_areas(e, e.meshes[0])), 3.)

	def test_3d_plot_and_panels(self):
		import os
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestDirectionBins.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering.qt_panel import DirectionPanel, AnalysisPanel, ExplorerPanel, HeightGrip
		ex = self.ex
		ex.click(self.e)
		shown = []
		class View(QtWidgets.QWidget): # stands for the Coin3D view (no GL here)
			def __init__(self, ex, on_pick=None):
				QtWidgets.QWidget.__init__(self)
				self.on_pick = on_pick
			def show_values(self, te, pe, Q, inside=None, label=''):
				shown.append((len(te) - 1, len(pe) - 1, inside is not None))
		p = DirectionPanel(ex)
		p.VIEW_3D = View
		p.n_theta.setValue(120)
		p.n_phi.setValue(240)
		p.plot_mode.setCurrentIndex(p.plot_mode.findData('3d'))
		p.refresh(force=True)
		self.assertEqual(shown[-1], (120, 240, False))
		self.assertTrue(p.canvas.isHidden() and not p.view3d.isHidden())
		# A click on a bin of the 3D view selects it (Shift: adds).
		p.view3d.on_pick((40, 7), None)
		self.assertEqual(len(ex.direction_filter['bins']), 1)
		p.view3d.on_pick((40, 8), 'shift')
		self.assertEqual(len(ex.direction_filter['bins']), 2)
		p.refresh() # (shown: on each change)
		self.assertEqual(shown[-1][2], True) # redrawn with the filter
		ex.set_direction_filter()
		p.plot_mode.setCurrentIndex(0)
		p.refresh(force=True)
		self.assertEqual(p.figure.axes[0].name, 'polar')
		self.assertTrue(p.view3d.isHidden() and not p.canvas.isHidden())
		# The map's handle resizes it.
		grip = p.findChildren(HeightGrip)[0]
		self.assertIs(grip.target, p.canvas)
		class Ev(object):
			def __init__(self, y): self.y = y
			def globalPos(self): return type('P', (), {'y': lambda s, y=self.y: y})()
		grip.mousePressEvent(Ev(100))
		grip.mouseMoveEvent(Ev(250))
		self.assertEqual(p.canvas.height(), 340 + 150)
		grip.mouseReleaseEvent(None)
		self.assertEqual(grip.height(), 6) # as the splitter handle
		grip.grab() # paints
		# Map ticks: phi every 30 deg (signed), theta every 15 deg, the whole disc kept.
		p.refresh(force=True)
		ax = p.figure.axes[0]
		self.assertEqual(len(ax.get_xticks()), 12)
		self.assertIn('-90\u00b0', [t.get_text() for t in ax.get_xticklabels()])
		self.assertEqual(len(ax.get_yticks()), 6)
		self.assertAlmostEqual(ax.get_xlim()[1] - ax.get_xlim()[0], 2.*N.pi)
		# Selection and Surfaces first in the Analysis tab.
		panel = ExplorerPanel(ex)
		a = AnalysisPanel(ex, top=(panel.surf_box, panel.flux_box))
		lay = a.widget().layout()
		self.assertEqual([lay.itemAt(k).widget().header.text() for k in (0, 1)], ['Mesh', 'Surfaces'])
		self.assertIsNot(panel.surf_box.parent(), panel)
		panel.quantity_combo.setCurrentIndex(1)
		self.assertEqual(ex.flux_quantity, 'power')

class TestHemisphere3D(unittest.TestCase):
	"""The 3D directions plot's Coin scene (hemisphere3d.py)."""
	def test_origin_fixed(self):
		"""A camera move that would shift the origin (a pan) is undone: the pivot stays on it."""
		import types
		from tracer.CoIn_rendering.qt_panel import Hemisphere3D
		cam = coin.SoPerspectiveCamera()
		cam.position = (0., -5., 0.)
		cam.pointAt(coin.SbVec3f(0., 0., 0.), coin.SbVec3f(0., 0., 1.))
		cam.focalDistance = 5.
		view = types.SimpleNamespace(camera=cam)
		self.assertAlmostEqual(Hemisphere3D.origin_offset(view), 0., 6)
		cam.position = (1., -5., .5) # panned
		self.assertGreater(Hemisphere3D.origin_offset(view), .5)
		Hemisphere3D._recentre(view)
		self.assertAlmostEqual(Hemisphere3D.origin_offset(view), 0., 6)
		N.testing.assert_allclose(cam.position.getValue().getValue(), (0., -5., 0.), atol=1e-5)

	def test_mesh_and_pick(self):
		import matplotlib
		from matplotlib import colors
		from tracer.CoIn_rendering import hemisphere3d as h3, directional
		te, pe = directional.theta_edges(4), directional.phi_edges(6)
		Q = N.ones((4, 6))
		Q[1, 2] = 3.
		X, quads, bins = h3.hemisphere_mesh(te, pe, Q, points=(8, 12))
		self.assertEqual(len(quads), 8*12)
		N.testing.assert_allclose(N.linalg.norm(X[:13], axis=1), 1.) # the pole ring: all ones around it
		self.assertEqual(sorted(set(map(tuple, bins))), [(i, j) for i in range(4) for j in range(6)])
		# Uniform values: a hemisphere of that radius.
		X1, _, _ = h3.hemisphere_mesh(te, pe, N.full((4, 6), 2.), points=(8, 12))
		N.testing.assert_allclose(N.linalg.norm(X1, axis=1), 2.)
		norm = colors.Normalize(1., 3.)
		cmap = matplotlib.colormaps['viridis']
		rgb = h3.face_colors(Q, bins, cmap, norm)
		N.testing.assert_allclose(rgb[(bins[:, 0] == 1) & (bins[:, 1] == 2)][0], cmap(1.)[:3])
		node, b2 = h3.hemisphere_scene(te, pe, Q, cmap, norm)
		# Pick straight down the normal from above: a face of the first ring.
		vp = coin.SbViewportRegion(200, 200)
		root = coin.SoSeparator()
		cam = coin.SoOrthographicCamera()
		cam.position = (0., 0., 10.)
		cam.height = 4.
		root.addChild(cam)
		root.addChild(node)
		pa = coin.SoRayPickAction(vp)
		pa.setPoint(coin.SbVec2s(103, 100))
		pa.apply(root)
		self.assertEqual(h3.picked_bin(pa.getPickedPoint(), b2)[0], 0)
		pa.setPoint(coin.SbVec2s(5, 5)) # outside: the frame's lines are not pickable
		pa.apply(root)
		self.assertIsNone(h3.picked_bin(pa.getPickedPoint(), b2))

class TestWheelBlock(unittest.TestCase):
	"""
	Wheel events over the 3D directions view end there (accepted), so that Qt does not hand
	them on to the scroll area around it. (Checked live with real X wheel events.)
	"""
	def test_wheel_stops(self):
		import types
		from PySide2 import QtWidgets, QtCore, QtGui
		from tracer.CoIn_rendering.qt_panel import Hemisphere3D
		app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
		f = Hemisphere3D._wheel_filter(types.SimpleNamespace())
		c = QtCore.QPointF(5., 5.)
		ev = QtGui.QWheelEvent(c, c, QtCore.QPoint(), QtCore.QPoint(0, -120), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
			QtCore.Qt.ScrollUpdate, False)
		ev.ignore()
		self.assertTrue(f.eventFilter(None, ev))
		self.assertTrue(ev.isAccepted())
		self.assertFalse(f.eventFilter(None, QtGui.QMouseEvent(QtCore.QEvent.MouseMove, c, QtCore.Qt.NoButton,
			QtCore.Qt.NoButton, QtCore.Qt.NoModifier)))

class TestAnalysis(TestDirections):
	"""Spectra by direction, and the Analysis tab."""
	def test_spectra_by_directions(self):
		from tracer.CoIn_rendering import spectral
		ex, e = self.ex, self.e
		ex.click(e)
		ex.set_bands(spectral.Bands.parse('450:950:100', 'bands', 'nm'))
		ex.show_group([e])
		before = e.meshes[0].flux.copy()
		filters = [dict(theta=tuple(N.radians([0., 45.])), phi=None), dict(theta=tuple(N.radians([45., 90.])), phi=None)]
		(l1, a), (l2, b) = ex.spectra_by_directions(filters, native=False)
		self.assertEqual(l1, '\u03b8 0-45\u00b0')
		N.testing.assert_allclose(a['power'], [1., 0., 0., 0., 0.]) # A: 1 W at 500 nm
		N.testing.assert_allclose(b['power'], [0., 0., 0., 2., 0.]) # B: 2 W at 800 nm
		every = ex.selection_spectrum(native=False)
		N.testing.assert_allclose(a['average'] + b['average'], every['average'])
		# Nothing else changed: no filter, the fluxmap as it was.
		self.assertIsNone(ex.direction_filter)
		N.testing.assert_array_equal(e.meshes[0].flux, before)
		# With a filter set, the curves keep their own directions.
		ex.set_direction_filter(theta=(50., 90.))
		(l1, a2), = ex.spectra_by_directions(filters[:1], native=False)
		N.testing.assert_allclose(a2['power'], a['power'])
		self.assertAlmostEqual(ex.selection_spectrum(native=False)['total'], 2.)

	def test_analysis_tab(self):
		import os, tempfile
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestAnalysis.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering.qt_panel import AnalysisPanel
		from tracer.CoIn_rendering import spectral
		ex = self.ex
		ex.set_bands(spectral.Bands.parse('450:950:100', 'bands', 'nm'))
		a = AnalysisPanel(ex)
		self.assertEqual(sorted(a.sections), ['directions', 'spectrum'])
		p = a.spectrum
		ex.click(self.e)
		p.curve_mode.setCurrentIndex(p.curve_mode.findData('directions'))
		self.assertFalse(p.dir_ranges.isHidden())
		p.dir_ranges.setText('0-45; 45-90 / 60-120')
		p.refresh(force=True)
		self.assertEqual([c[0] for c in p.spectrum['curves']], ['\u03b8 0-45\u00b0', '\u03b8 45-90\u00b0, \u03c6 60-120\u00b0'])
		N.testing.assert_allclose(p.spectrum['curves'][1][1]*4., [0., 0., 0., 2., 0.]) # W/m2 per band x 4 m2
		self.assertIn('each direction range', p.info.text())
		# Ctrl+click on the map's bin (4, 9): added to the ranges.
		d = a.directions
		d.refresh(force=True)
		class Ev(object):
			key = 'control'
		ev = Ev()
		ev.inaxes = d.figure.axes[0]
		ev.xdata, ev.ydata = N.radians(100.), N.sqrt(2.)*N.sin(N.radians(30.))
		d._clicked(ev)
		self.assertIsNone(ex.direction_filter) # not a filter
		self.assertTrue(p.dir_ranges.text().endswith('; %.4g-%.4g / 90-120' % tuple(N.degrees(
			__import__('tracer.CoIn_rendering.directional', fromlist=['x']).theta_edges(9)[4:6]))))
		self.assertEqual(len(p.spectrum['curves']), 3)
		with tempfile.TemporaryDirectory() as dd:
			path = os.path.join(dd, 's.csv')
			spectral.write_csv(path, p.spectrum, ex.spectral_quantity, 'nm')
			head = open(path).read().splitlines()[2]
		self.assertIn('\u03b8 0-45\u00b0', head)
		p.dir_ranges.setText('0-95')
		p.refresh(force=True)
		self.assertIn('theta from 0 to 90', ex.message)

class TestQtPanel(unittest.TestCase):
	"""The Qt side panel follows and drives the Explorer (offscreen, no viewer)."""
	setUp_scene, tearDown, entry = TestExplorer.setUp, TestExplorer.tearDown, TestExplorer.entry

	@classmethod
	def setUpClass(cls):
		import os
		from PySide2 import QtWidgets
		import tempfile
		from PySide2 import QtCore
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			cls.app = QtWidgets.QApplication([])
		# Folded panel sections are kept in QSettings: not in the user's settings here.
		cls.settings_dir = tempfile.TemporaryDirectory()
		QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat, QtCore.QSettings.UserScope, cls.settings_dir.name)

	@classmethod
	def tearDownClass(cls):
		cls.settings_dir.cleanup()

	def setUp(self):
		self.setUp_scene()
		from tracer.CoIn_rendering.qt_panel import ExplorerPanel
		self.panel = ExplorerPanel(self.ex)

	def test_lighting_controls(self):
		p, ex = self.panel, self.ex
		self.assertEqual(p.light_combo.currentData(), 'shaded')
		self.assertEqual(p.shading_spin.value(), 40)
		p.shading_spin.setValue(70)
		self.assertAlmostEqual(ex.shading, .7)
		p.light_combo.setCurrentIndex(p.light_combo.findData('flat'))
		self.assertEqual(ex.lighting, 'flat')
		self.assertFalse(p.shading_spin.isEnabled())

	def test_export_button(self):
		import os, tempfile
		from unittest import mock
		from PySide2 import QtWidgets
		from ray_trace_utils import mesh_io
		with tempfile.TemporaryDirectory() as d:
			# No extension typed: the chosen filter's.
			with mock.patch.object(QtWidgets.QFileDialog, 'getSaveFileName',
					return_value=(os.path.join(d, 'view'), 'glTF binary (colours, scalars as attributes, metadata) (*.glb)')):
				self.panel.export_3d()
			doc, binary = mesh_io.read_glb(os.path.join(d, 'view.glb'))
			self.assertEqual(len(doc['meshes']), sum(len(e.meshes) for e in self.ex.registry))
			self.assertIn('written to', self.ex.message)

	def test_sections_fold_and_remember(self):
		from tracer.CoIn_rendering.qt_panel import ExplorerPanel, Section
		p = self.panel
		titles = [x.header.text() for x in p.sections]
		self.assertEqual(titles, ['Information', 'Surfaces', 'Geometry', 'Mesh', 'Scene', 'Exploded view', 'Rays',
			'Keys (in the 3D view)'])
		self.assertIsNone(p.view_box) # no viewer
		rays = p.sections[6]
		self.assertTrue(rays.is_open())
		rays.header.click()
		self.assertFalse(rays.is_open())
		self.assertTrue(rays.content.isHidden())
		again = ExplorerPanel(self.ex)
		self.assertFalse(again.sections[6].is_open()) # remembered
		self.assertFalse(again.sections[7].is_open()) # keys: folded by default
		again.sections[6].set_open(True)

	def test_boxes_and_explode_controls(self):
		p, ex = self.panel, self.ex
		self.assertEqual(sorted(p.box_checks), []) # no Kd-tree here, no boundary box option
		p.explode_sliders['surfaces'].setValue(100)
		self.assertEqual(ex.explode['surfaces'], 1.)
		t = ex._explode_nodes[id(self.side)]
		N.testing.assert_allclose(tuple(t.translation.getValue()), (1., 0., 0.), atol=1e-6)
		ex.set_explode(surfaces=0.)
		self.assertEqual(p.explode_sliders['surfaces'].value(), 0) # follows the Explorer

	def test_cells_colours_transparency_flux(self):
		"""Selected cells: Geometry colours and transparency per cell, fluxmap and Information on the cells."""
		p, ex = self.panel, self.ex
		e = next(x for x in ex.registry if x.surface is self.plate)
		m = e.meshes[0]
		n = ex.n_faces(m)
		self.assertGreater(n, 4)
		ex.selection, ex.current = [e], e
		ex.click_cell(e, m, 0)
		ex.click_cell(e, m, 3, add=True)
		p.sync()
		self.assertIn('2 selected cells', p.trans_what.text())
		plain1 = tuple(ex.cell_appearance(e, m, 1)[0])
		p.appearance_color.changed.emit((0., 0., 1.))
		rgb = ex.face_rgb(m)
		self.assertEqual(len(rgb), n)
		N.testing.assert_allclose(rgb[[0, 3]], [[0., 0., 1.]]*2)
		N.testing.assert_allclose(rgb[1], plain1) # not selected: as before
		p.trans_slider.setValue(60)
		alpha = [x for x in m.material.transparency.getValues()]
		self.assertAlmostEqual(alpha[0], .6, 6)
		self.assertAlmostEqual(alpha[1], ex.transparency_of(e), 6)
		p.sync()
		self.assertEqual(p.appearance_combo.currentData(), 'single')
		# Information: the cells first.
		lines = ex.info_lines()
		self.assertEqual(lines[0], '2 cells selected on 1 surface')
		self.assertTrue(any(l.startswith('  power:') for l in lines))
		# The fluxmap shows the selected cells only: their range and power.
		ex.show_group([e])
		self.assertEqual(ex.data_range(), (float(m.flux[[0, 3]].min()), float(m.flux[[0, 3]].max())))
		areas = ex._face_areas(e, m)
		self.assertAlmostEqual(ex.group_power(), float((N.asarray(getattr(m, 'flux_total', m.flux))*areas)[[0, 3]].sum()))
		rgb = ex.face_rgb(m)
		N.testing.assert_allclose(rgb[1], plain1) # not a selected cell: no flux colour
		self.assertFalse(N.allclose(rgb[0], (0., 0., 1.))) # flux colour over the cell's own
		ex.clear_cells()
		self.assertEqual(ex.data_range(), (float(m.flux.min()), float(m.flux.max()))) # all the cells again
		self.assertFalse(N.allclose(ex.face_rgb(m)[1], plain1))
		# 'Optics colours' on a cell gives it back its surface's colour.
		ex.show_group([])
		ex.click_cell(e, m, 0)
		p._set_colors('optics')
		rgb = ex.face_rgb(m)
		N.testing.assert_allclose(rgb[0], plain1)
		N.testing.assert_allclose(rgb[3], (0., 0., 1.))
		# A new resolution: other cells, the cells' settings dropped.
		new = ex.set_resolution([e], 6)[0]
		self.assertFalse(ex.cell_colors.get(ex._cell_key(new, new.meshes[0])))
		self.assertFalse(ex.cell_alpha.get(ex._cell_key(new, new.meshes[0])))

	def test_node_spacing(self):
		from tracer.geometry_manager import Nodes
		p, ex = self.panel, self.ex
		plate = lambda: next(x for x in ex.registry if x.surface is self.plate) # entries are rebuilt
		e = plate()
		total = e.meshes[0].flux.sum()*.25 # 4 x 4 cells of 0.5 x 0.5
		ex.click(e)
		self.assertTrue(p.law_rows[0][0].isVisibleTo(p))
		# Cosine along x, from the panel (directions not linked).
		p.res_link.setChecked(False)
		p.law_boxes[0].setCurrentIndex(p.law_boxes[0].findData('cosine'))
		e = plate()
		self.assertEqual(ex.nodes_of(e), (Nodes(4, 'cosine'), Nodes(4)))
		self.assertEqual(ex.resolution_text(ex.resolution_of(e)), '4 cosine x 4')
		sep = e.meshes[0].sep
		coords = next(sep.getChild(i) for i in range(sep.getNumChildren())
			if sep.getChild(i).isOfType(coin.SoCoordinate3.getClassTypeId()))
		x = N.reshape(N.array(coords.point.getValues()), (5, 5, 3))[:, 0, 0]
		N.testing.assert_allclose(x, -1. + 2.*(1. - N.cos(N.pi*N.linspace(0., 1., 5)))/2., atol=1e-6)
		areas = e.surface.get_geometry_manager().cell_areas(ex.nodes_of(e))
		N.testing.assert_allclose((e.meshes[0].flux*areas).sum(), total, rtol=1e-9) # the same energy
		# Counts keep the spacing: spin boxes, x2, the Scene tab.
		p.res_spins[0].setValue(6)
		p._apply_resolution()
		self.assertEqual(ex.nodes_of(plate()), (Nodes(6, 'cosine'), Nodes(4)))
		p._refine(0, 2.)
		self.assertEqual(ex.nodes_of(plate()), (Nodes(12, 'cosine'), Nodes(4)))
		from tracer.CoIn_rendering.qt_panel import SceneTree
		st = SceneTree(ex)
		self.assertEqual(st.items[id(self.plate)].text(4), 'cosine x uniform')
		st.items[id(self.plate)].setText(2, '3')
		self.assertEqual(ex.nodes_of(plate()), (Nodes(12, 'cosine'), Nodes(3)))
		# Finer at the end along y, then custom nodes along y.
		ex.click(plate())
		p.law_ratios[1].setValue(9.)
		p.law_boxes[1].setCurrentIndex(p.law_boxes[1].findData('end'))
		self.assertEqual(ex.nodes_of(plate())[1], Nodes(3, 'end', 9.))
		p.law_boxes[1].setCurrentIndex(p.law_boxes[1].findData('custom'))
		self.assertTrue(p.law_rows[1][1].isVisibleTo(p))
		p.law_fractions[1].setText('0, 0.5, 0.9, 1')
		p._apply_law(1)
		self.assertEqual(ex.nodes_of(plate())[1], Nodes(law='custom', fractions=[0., .5, .9, 1.]))
		p.law_fractions[1].setText('0, 0.5, 0.4, 1')
		p._apply_law(1)
		self.assertIn('nodes:', ex.message)
		# Uniform again: a plain pair.
		for k in (0, 1):
			p.law_boxes[k].setCurrentIndex(p.law_boxes[k].findData('uniform'))
		self.assertEqual(ex.resolution_of(plate()), (12, 3))
		# Linked: both directions; the context menu's numbers keep the spacing too.
		p.res_link.setChecked(True)
		p.law_boxes[0].setCurrentIndex(p.law_boxes[0].findData('cosine'))
		self.assertEqual(ex.nodes_of(plate()), (Nodes(12, 'cosine'), Nodes(3, 'cosine')))
		dict(ex.menu_items(plate()))
		ex.set_counts([plate()], 5)
		self.assertEqual(ex.nodes_of(plate()), (Nodes(5, 'cosine'), Nodes(5, 'cosine')))
		self.assertEqual(ex.resolution_of(plate()), (Nodes(5, 'cosine'), Nodes(5, 'cosine')))

	def test_scene_tree(self):
		from tracer.CoIn_rendering.qt_panel import SceneTree
		ex = self.ex
		st = SceneTree(ex)
		self.assertEqual(st.tree.topLevelItemCount(), 1) # the top assembly
		from PySide2 import QtWidgets
		hd = st.tree.header() # columns resized with the mouse
		self.assertTrue(all(hd.sectionResizeMode(k) == QtWidgets.QHeaderView.Interactive for k in range(hd.count())))
		top = st.tree.topLevelItem(0)
		self.assertIn('top Assembly', top.text(0))
		self.assertEqual(sorted(top.child(k).text(0) for k in range(top.childCount())),
			sorted(["Assembly 0", "AssembledObject 0 'box'"]))
		plate = st.items[id(self.plate)]
		self.assertEqual((plate.text(0), plate.text(1), plate.text(2), plate.text(3)), ('plate', '4', '4', 'x x y'))
		# Tree -> viewer selection; an object row selects its surfaces.
		box = st.containers[id(self.box)]
		box.setSelected(True)
		self.assertEqual(set(id(e.surface) for e in ex.selection), {id(self.plate), id(self.side)})
		# Viewer -> tree.
		ex.click(self.entry(self.dark))
		self.assertTrue(st.items[id(self.dark)].isSelected())
		self.assertFalse(plate.isSelected())
		# Editing bins: a surface, then an object row (both its surfaces).
		plate.setText(2, '7')
		e = self.entry_now(self.plate)
		self.assertEqual(e.meshes[0].shape, (5, 8))
		self.assertEqual(st.items[id(self.plate)].text(2), '7')
		box.setText(1, '3')
		self.assertEqual(self.entry_now(self.plate).meshes[0].shape, (4, 8))
		self.assertEqual(self.entry_now(self.side).meshes[0].shape, (4, 5))
		self.assertEqual(box.text(1), '3')
		self.assertEqual(box.text(2), '') # mixed: 8 and 5 points
		box.setText(1, '') # default (the scene's 4)
		self.assertEqual(self.entry_now(self.plate).meshes[0].shape, (5, 5))
		# Filter.
		st.filter.setText("'box'") # an object: its surfaces shown
		self.assertFalse(plate.isHidden())
		self.assertFalse(st.items[id(self.side)].isHidden())
		self.assertTrue(st.items[id(self.dark)].isHidden())
		st.filter.setText('')
		self.assertFalse(st.items[id(self.dark)].isHidden())

	def entry_now(self, s):
		return [e for e in self.ex.registry if e.surface is s][0]

	def test_view_section(self):
		# With a (stub) viewer: mode button, perspective and standard views.
		from tracer.CoIn_rendering.qt_panel import ExplorerPanel, look
		calls = []
		class Viewer(object):
			viewing = True
			def __init__(self): self.cam = coin.SoPerspectiveCamera()
			def isViewing(self): return self.viewing
			def setViewing(self, v): self.viewing = v
			def getCamera(self): return self.cam
			def viewAll(self): calls.append('all')
			def toggleCameraType(self):
				self.cam = coin.SoOrthographicCamera() if self.cam.isOfType(coin.SoPerspectiveCamera.getClassTypeId()) \
					else coin.SoPerspectiveCamera()
			def resetToHomePosition(self): calls.append('home')
			def saveHomePosition(self): pass
			seek = False
			def setSeekMode(self, on):
				self.seek = on
				calls.append('seek')
			def isSeekMode(self): return self.seek
		ex = self.ex
		ex.viewer = Viewer()
		p = ExplorerPanel(ex)
		self.assertIsNotNone(p.view_box)
		self.assertFalse(p.mode_button.isChecked())
		p.mode_button.click()
		self.assertFalse(ex.viewing)
		ex.toggle_viewing()
		self.assertFalse(p.mode_button.isChecked()) # follows Tab
		self.assertTrue(p.persp_check.isChecked())
		p.persp_check.setChecked(False)
		self.assertTrue(ex.viewer.cam.isOfType(coin.SoOrthographicCamera.getClassTypeId()))
		# Looking along +y from -y, z up: the camera's -z is +y and its +y is +z.
		look(ex.viewer, (0., 1., 0.), (0., 0., 1.))
		rot = ex.viewer.cam.orientation.getValue()
		N.testing.assert_allclose(rot.multVec(coin.SbVec3f(0., 0., -1.)).getValue(), (0., 1., 0.), atol=1e-6)
		N.testing.assert_allclose(rot.multVec(coin.SbVec3f(0., 1., 0.)).getValue(), (0., 0., 1.), atol=1e-6)
		self.assertEqual(calls[-1], 'all')
		# Seek mode: the button and the s key, in view mode, the button following the viewer.
		ex.toggle_viewing() # selection mode
		p.seek_button.click()
		self.assertTrue(ex.seeking and ex.viewing and p.seek_button.isChecked())
		p.seek_button.click()
		self.assertFalse(ex.seeking)
		self.assertTrue(ex.key('s'))
		self.assertTrue(p.seek_button.isChecked())
		ex.key('s')
		self.assertFalse(ex.seeking or p.seek_button.isChecked())
		# The flight: the camera ends looking at the point, at half its distance.
		cam = coin.SoPerspectiveCamera()
		cam.position = (0., 0., 10.)
		ex.viewer.cam = cam
		ex.seek_to((3., 0., 6.), steps=0)
		N.testing.assert_allclose(cam.position.getValue().getValue(), (1.5, 0., 8.), atol=1e-6)
		look_dir = cam.orientation.getValue().multVec(coin.SbVec3f(0., 0., -1.)).getValue()
		N.testing.assert_allclose(look_dir, N.r_[3., 0., -4.]/5., atol=1e-6)
		self.assertAlmostEqual(cam.focalDistance.getValue(), 2.5, places=6)
		ex.viewer = None

	def test_follows_explorer(self):
		p, ex = self.panel, self.ex
		self.assertEqual(p.sel_label.text(), 'No surface selected')
		self.assertFalse(p.surf_box.isEnabled())
		ex.click(self.entry(self.plate))
		ex.key('f')
		self.assertTrue(p.flux_check.isChecked())
		self.assertIn("Surface 'plate'", p.info.toPlainText())
		self.assertEqual(float(p.vmax_ctl.field.text()), float('%.5g' % ex.vmax))
		ex.set_rays(style='points')
		self.assertEqual(p.ray_style_combo.currentText(), 'Points')

	def test_controls(self):
		p, ex = self.panel, self.ex
		ex.click(self.entry(self.plate))
		p.flux_check.setChecked(True)
		self.assertEqual(ex.group, ex.selection)
		lo, hi = ex.vmin, ex.vmax
		p.vmax_ctl.slider.setValue(500)
		self.assertAlmostEqual(ex.vmax, lo + .5*(hi - lo))
		p.vmin_ctl.field.setText('2.5')
		p.vmin_ctl.field.editingFinished.emit()
		self.assertEqual(ex.vmin, 2.5)
		p.trans_slider.setValue(30)
		self.assertAlmostEqual(ex.transparency_of(ex.current), .3)
		# Geometry: fixed colours instead of the optics' (surfaces without fluxmap).
		# The colours follow the selection: a colour picked for one surface changes it only.
		plain = [e for e in ex.registry if id(e) not in ex._colored]
		self.assertGreaterEqual(len(plain), 2)
		m, other = plain[0].meshes[0], plain[1].meshes[0]
		before = ex.face_rgb(other).copy()
		sel = ex.selection
		ex.selection = [plain[0]]
		p.sync()
		p.appearance_color.changed.emit((1., 0., 0.))
		self.assertEqual(ex.appearance_of(plain[0]), ('single', (1., 0., 0.)))
		N.testing.assert_allclose(ex.face_rgb(m), [[1., 0., 0.]])
		N.testing.assert_allclose(ex.face_rgb(other), before) # not selected: unchanged
		p.sync()
		self.assertEqual(p.appearance_combo.currentData(), 'single')
		self.assertIn('1 selected surface', p.trans_what.text())
		# Nothing selected: for all (and the colours set per surface are dropped).
		ex.selection = []
		p.sync()
		i = p.appearance_combo.findData('objects')
		p.appearance_combo.setCurrentIndex(i)
		p.appearance_combo.activated.emit(i)
		self.assertEqual(ex.appearance_of(plain[0])[0], 'objects')
		N.testing.assert_allclose(ex.face_rgb(m)[0], ex.fixed_color(plain[0]))
		N.testing.assert_allclose(ex.face_rgb(other)[0], ex.fixed_color(plain[1]))
		ex.set_appearance('optics')
		N.testing.assert_allclose(ex.face_rgb(other), before)
		ex.selection = sel
		self.assertAlmostEqual(ex.transparency_of(ex.current), .3) # kept
		p.res_spin.setValue(8)
		p._apply_resolution()
		self.assertEqual(len(ex.current.meshes[0].flux), 64)
		p.cmap_combo.setCurrentText('magma')
		self.assertEqual(ex.cmap, 'magma')
		p.ray_color_combo.setCurrentIndex(1)
		self.assertEqual(ex.ray_settings['color'], 'energy')
		p.ray_count.setValue(20)
		self.assertEqual(ex.ray_settings['max_rays'], 20)
		p.rays_check.setChecked(False)
		self.assertFalse(ex.rays_shown)
		p.bg_button.changed.emit((0., 0., 0.))
		self.assertEqual(ex.background, (0., 0., 0.))
		p.flux_check.setChecked(False)
		self.assertEqual(ex.group, [])

	def test_resolution_controls(self):
		p, ex = self.panel, self.ex
		ex.click(self.entry(self.plate))
		self.assertEqual([l.text() for l in p.res_labels], ['x', 'y'])
		self.assertFalse(p.res_rows[1].isHidden())
		self.assertTrue(p.res_link.isChecked())
		self.assertIn('4 x 4 cells (x x y)', p.res_cells.text())
		p.res_link.setChecked(False)
		p.res_spins[0].setValue(6)
		p.res_spins[1].setValue(3)
		p._apply_resolution()
		self.assertEqual(ex.current.meshes[0].shape, (7, 4))
		self.assertFalse(p.res_link.isChecked()) # synced from the pair
		self.assertEqual((p.res_spins[0].value(), p.res_spins[1].value()), (6, 3))
		p._refine(1, 2.)
		self.assertEqual(ex.current.meshes[0].shape, (7, 7))
		self.assertIn('6 x 6 cells', p.res_cells.text())
		p.res_link.setChecked(True)
		p._refine(0, .5) # linked: both
		self.assertEqual(ex.current.meshes[0].shape, (4, 4))

	def test_qt_events(self):
		# The GL widget's event filter: keys and mouse straight from Qt events (no pivy
		# conversion, which crashes on key events with shiboken2), with a stub viewer.
		from PySide2 import QtCore, QtGui, QtWidgets
		ex = self.ex
		class Viewport(object):
			def getViewportSizePixels(self): return (800, 600)
		class Viewer(object):
			viewing = True
			def getViewportRegion(self): return Viewport()
			def isViewing(self): return self.viewing
			def setViewing(self, v): self.viewing = v
		ex.viewer = Viewer()
		ex._qt = (QtCore, QtWidgets)
		ex._gl_widget = QtWidgets.QWidget()
		ex._gl_widget.resize(800, 600)
		ex._pick = lambda pixel: self.entry(self.plate)
		key = lambda k, text='': QtGui.QKeyEvent(QtCore.QEvent.KeyPress, k, QtCore.Qt.NoModifier, text)
		self.assertTrue(ex._on_qt_event(None, key(QtCore.Qt.Key_Tab)))
		self.assertFalse(ex.viewing)
		self.assertTrue(ex._on_qt_event(None, key(QtCore.Qt.Key_Escape)))
		self.assertFalse(ex._on_qt_event(None, key(QtCore.Qt.Key_K, 'k')))
		mouse = lambda t, x, y, b: QtGui.QMouseEvent(t, QtCore.QPointF(x, y), b, b, QtCore.Qt.NoModifier)
		menus = []
		ex.hooks['menu'] = menus.append
		self.assertTrue(ex._on_qt_event(None, mouse(QtCore.QEvent.MouseButtonPress, 400, 300, QtCore.Qt.RightButton)))
		self.assertTrue(menus and "Surface 'plate'" in menus[0][0][0])
		# Qt's top-down pixels to normalised coordinates: the colour bar at the right edge.
		ex.click(self.entry(self.plate)); ex.key('f')
		x = (.88 + 1.)/2.*800
		self.assertTrue(ex._on_qt_event(None, mouse(QtCore.QEvent.MouseButtonPress, x, 300, QtCore.Qt.LeftButton)))
		self.assertTrue(ex._on_qt_event(None, mouse(QtCore.QEvent.MouseMove, x - 80, 240, QtCore.Qt.LeftButton)))
		N.testing.assert_allclose(ex.bar_offset, (-.2, .2), atol=.01)

	def test_info_html(self):
		from tracer.CoIn_rendering.qt_panel import info_html
		h = info_html(['Surface <a>', '  x = 1', '    y'])
		self.assertIn('<b>Surface &lt;a&gt;</b>', h)
		self.assertIn('margin-left:12px">x = 1', h)
		self.assertIn('margin-left:24px">y', h)

if __name__ == '__main__':
	unittest.main()
