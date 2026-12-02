# Tests for the Kd-tree acceleration structure (tracer/accel_tree.py) and the
# accelerated paths of TracerEngine.ray_tracer.
#
# Strategy: the brute-force trace (accel=False) is the oracle. The Kd tree may only
# change how fast intersections are found, never which ones are found.

import unittest
from unittest import mock
import numpy as N

from tracer.tracer_engine import TracerEngine
from tracer.accel_tree import KdTree
from tracer.ray_bundle import RayBundle
from tracer.assembly import Assembly
from tracer.object import AssembledObject
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.boundary_shape import BoundaryBox
from tracer.spatial_geometry import translate, rotx, roty
import tracer.optics_callables as opt

DECIMALS = 8


def make_scene(n=4, bounds_per_obj=1, add_unbounded=True, seed=0):
	"""
	n x n grid of slightly tilted, randomly raised square mirrors, each with a
	BoundaryBox (optionally split into two halves), plus optionally a large
	unbounded mirror floor (exercises the 'always_relevant' path of the tree).
	"""
	rng = N.random.default_rng(seed)
	asm = Assembly()
	half = 0.4
	if bounds_per_obj == 1:
		boxes = [[[-half-0.01, -half-0.01, -0.01], [half+0.01, half+0.01, 0.01]]]
	elif bounds_per_obj == 2:
		boxes = [[[-half-0.01, -half-0.01, -0.01], [0., half+0.01, 0.01]],
			[[0., -half-0.01, -0.01], [half+0.01, half+0.01, 0.01]]]
	else:
		raise ValueError(bounds_per_obj)

	for i in range(n):
		for j in range(n):
			tr = translate(i - (n-1)/2., j - (n-1)/2., rng.uniform(0., 0.5))
			tr = N.dot(tr, N.dot(rotx(rng.uniform(-0.3, 0.3)), roty(rng.uniform(-0.3, 0.3))))
			obj = AssembledObject(
				surfs=[Surface(RectPlateGM(2*half, 2*half), opt.perfect_mirror)],
				bounds=[BoundaryBox(b) for b in boxes],
				transform=tr)
			asm.add_object(obj)

	if add_unbounded:
		floor = AssembledObject(
			surfs=[Surface(RectPlateGM(4.*n, 4.*n), opt.Reflective(0.5))],
			transform=translate(0, 0, -1.))
		asm.add_object(floor)
	return asm


def make_rays(n=4, nrays=500, seed=1):
	"""Downward rays over the grid, plus a few axis-aligned and in-box origins."""
	rng = N.random.default_rng(seed)
	pos = N.vstack((rng.uniform(-n/2., n/2., nrays), rng.uniform(-n/2., n/2., nrays), N.full(nrays, 3.)))
	dirs = N.vstack((rng.uniform(-0.4, 0.4, nrays), rng.uniform(-0.4, 0.4, nrays), -N.ones(nrays)))
	# Axis aligned rays (inverse direction contains inf):
	pos[:, :5] = N.array([[0.1, 0.2, 3.]]*5).T + N.arange(5)*0.3
	dirs[:, :5] = N.array([0., 0., -1.])[:, None]
	# Origins inside the scene bounding box:
	pos[2, 5:15] = 0.25
	dirs /= N.linalg.norm(dirs, axis=0)
	return RayBundle(pos, dirs, energy=N.ones(nrays))


def kd_tree(asm, **kwargs):
	nsurf = len(asm.get_surfaces())
	return KdTree(asm, 8 + 1.3*N.log(nsurf), **kwargs)


def canon(bund):
	"""Ray-order-independent representation of a bundle."""
	v = N.round(bund.get_vertices(), DECIMALS)
	d = N.round(bund.get_directions(), DECIMALS)
	e = N.round(bund.get_energy(), DECIMALS)
	data = N.vstack((v, d, e[None]))
	order = N.lexsort(data[::-1])
	return data[:, order]


def trace(asm, bund, reps, **kwargs):
	engine = TracerEngine(asm)
	engine.ray_tracer(bund, reps=reps, min_energy=1e-10, tree=True, **kwargs)
	return engine


class TestIntersectBounds(unittest.TestCase):
	def test_known_values(self):
		bounds = N.array([[0., 0., 0.], [1., 1., 1.]])
		poss = N.array([
			[-1., 0.5, 0.5],  # hits through x faces
			[-1., 2., 0.5],   # parallel to box, outside in y: miss
			[0.5, 0.5, 0.5],  # origin inside the box
			[2., 0.5, 0.5],   # pointing away: miss
			]).T
		dirs = N.array([
			[1., 0., 0.],
			[1., 0., 0.],
			[0., 0., 1.],
			[1., 0., 0.],
			]).T
		with N.errstate(divide='ignore', invalid='ignore'):
			inters, t_mins, t_maxs = KdTree.intersect_bounds(None, poss, dirs, 1./dirs, bounds)
		N.testing.assert_array_equal(inters, [True, False, True, False])
		N.testing.assert_allclose(t_mins[[0, 2]], [1., 0.])
		N.testing.assert_allclose(t_maxs[[0, 2]], [2., 0.5])


class TestTreeStructure(unittest.TestCase):
	def test_tree_invariants(self):
		asm = make_scene()
		tree = kd_tree(asm)
		nsurf = len(asm.get_surfaces())
		seen = set()
		self.assertGreater(len(tree.nodes), 1)
		for k, node in enumerate(tree.nodes):
			self.assertIn(node.flag, (0, 1, 2, 3))
			if node.flag == 3:
				self.assertIsInstance(node.surfaces_idxs, N.ndarray, 'leaf %i surfaces_idxs is not an array' % k)
				self.assertTrue(N.issubdtype(node.surfaces_idxs.dtype, N.integer))
				self.assertTrue(((node.surfaces_idxs >= 0) & (node.surfaces_idxs < nsurf)).all())
				seen.update(node.surfaces_idxs.tolist())
			else:
				self.assertLess(node.child + 1, len(tree.nodes))
		bounded = set(range(nsurf)) - set(N.atleast_1d(tree.always_relevant).tolist())
		self.assertEqual(bounded - seen, set(), 'surfaces never referenced by any leaf')

	def test_build_all_objects_bounded(self):
		"""No unbounded object: always_relevant is empty, build must not fail."""
		kd_tree(make_scene(add_unbounded=False))


class TestTraversal(unittest.TestCase):
	def _check_conservative(self, asm):
		bund = make_rays()
		surfaces = asm.get_surfaces()
		nrays = bund.get_num_rays()
		engine = TracerEngine(asm)
		earliest, _ = engine.intersect_ray(bund, surfaces, N.ones((len(surfaces), nrays), dtype=bool))
		for s in surfaces:
			s.done()
		self.assertTrue((earliest >= 0).any(), 'test scene produced no hits')

		tree = kd_tree(asm)
		with N.errstate(divide='ignore', invalid='ignore'):
			_, rel = tree.traversal(bund)
		self.assertEqual(len(rel), len(surfaces))
		dense = N.zeros((len(surfaces), nrays), dtype=bool) # expand the sparse relevancy
		for k, r in enumerate(rel):
			if r is None:
				dense[k] = True
			else:
				self.assertTrue((N.diff(r) > 0).all(), 'ray indices must be sorted and unique')
				dense[k, r] = True
		hit = N.nonzero(earliest >= 0)[0]
		missed = hit[~dense[earliest[hit], hit]]
		self.assertEqual(len(missed), 0, 'Kd tree hides the true first hit of rays %s' % missed[:20])

	def test_conservative_one_bound_per_object(self):
		self._check_conservative(make_scene(bounds_per_obj=1))

	def test_conservative_two_bounds_per_object(self):
		self._check_conservative(make_scene(bounds_per_obj=2))


class TestAccelMatchesBruteForce(unittest.TestCase):
	def _compare(self, reps, accel, **scene_kw):
		ref = trace(make_scene(**scene_kw), make_rays(), reps)
		with N.errstate(divide='ignore', invalid='ignore'):
			acc = trace(make_scene(**scene_kw), make_rays(), reps, accel=accel)
		self.assertEqual(ref.tree.num_bunds(), acc.tree.num_bunds())
		for level in range(ref.tree.num_bunds()):
			N.testing.assert_allclose(canon(acc.tree[level]), canon(ref.tree[level]),
				atol=10**-DECIMALS, err_msg='tree level %i differs' % level)

	def _all_cases(self, reps, accel):
		for bpo in (1, 2):
			for unbounded in (True, False):
				with self.subTest(bounds_per_obj=bpo, add_unbounded=unbounded):
					self._compare(reps, accel, bounds_per_obj=bpo, add_unbounded=unbounded)

	def test_single_bounce(self):
		self._all_cases(1, True)

	def test_multi_bounce(self):
		self._all_cases(10, True)

	def test_fast_build_matches_bruteforce(self):
		self._all_cases(10, 'fast')

	def test_invalid_accel_rejected(self):
		with self.assertRaises(ValueError):
			TracerEngine(make_scene()).ray_tracer(make_rays(), reps=1, accel='lightweight')

	def test_prebuilt_tree_reuse(self):
		asm = make_scene()
		tree = kd_tree(asm)
		with N.errstate(divide='ignore', invalid='ignore'):
			a = trace(asm, make_rays(), 5, accel=True, Kd_Tree=tree)
			b = trace(make_scene(), make_rays(), 5, accel=True)
		self.assertEqual(a.tree.num_bunds(), b.tree.num_bunds())
		for level in range(a.tree.num_bunds()):
			N.testing.assert_allclose(canon(a.tree[level]), canon(b.tree[level]), atol=10**-DECIMALS)


class TestAllRaysMiss(unittest.TestCase):
	def test_terminates_after_one_traversal(self):
		"""Rays leaving the scene: one traversal, then stop (no wasted reps)."""
		# No unbounded object, otherwise it is 'always relevant' and traversal reports a hit.
		asm = make_scene(add_unbounded=False)
		pos = N.tile(N.array([[0.], [0.], [5.]]), (1, 50))
		dirs = N.tile(N.array([[0.], [0.], [1.]]), (1, 50))
		bund = RayBundle(pos, dirs, energy=N.ones(50))
		orig = KdTree.traversal
		with mock.patch.object(KdTree, 'traversal', autospec=True, side_effect=orig) as trav:
			with N.errstate(divide='ignore', invalid='ignore'):
				engine = trace(asm, bund, 10, accel=True)
		self.assertEqual(trav.call_count, 1)
		self.assertEqual(engine.tree.num_bunds(), 1)  # only the source bundle


if __name__ == '__main__':
	unittest.main()
