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
from tracer.sphere_surface import SphericalGM
from tracer.cylinder import FiniteCylinder
from tracer.paraboloid import ParabolicDishGM
from tracer.models.triangulated_surface import TriangulatedSurface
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


def bumpy_sphere(n_theta=10, n_phi=16, seed=2):
	"""Closed triangle mesh: a UV sphere of radius about 1 with radial noise."""
	rng = N.random.default_rng(seed)
	th = N.linspace(0., N.pi, n_theta+1)[1:-1]
	ph = N.linspace(0., 2*N.pi, n_phi, endpoint=False)
	T, P = N.meshgrid(th, ph, indexing='ij')
	r = 1. + rng.uniform(-0.1, 0.1, T.shape)
	v = N.vstack((N.c_[r.ravel()*N.sin(T.ravel())*N.cos(P.ravel()), r.ravel()*N.sin(T.ravel())*N.sin(P.ravel()),
		r.ravel()*N.cos(T.ravel())], [[0., 0., 1.], [0., 0., -1.]]))
	top, bottom = len(v)-2, len(v)-1
	idx = lambda i, j: i*n_phi + j%n_phi
	f = []
	for j in range(n_phi):
		f += [[top, idx(0, j), idx(0, j+1)], [bottom, idx(n_theta-2, j+1), idx(n_theta-2, j)]]
		for i in range(n_theta-2):
			f += [[idx(i, j), idx(i+1, j), idx(i+1, j+1)], [idx(i, j), idx(i+1, j+1), idx(i, j+1)]]
	return v, N.array(f)


def curved_object(cover='all'):
	"""
	One object of 6 curved surfaces (spheres, finite cylinders, parabolic dishes), each
	with its own box (cover='all'), the first 4 only (cover='part'), or one box for
	the whole object (cover='object').
	"""
	surfs, boxes = [], []
	for k, x in enumerate((-2., 0., 2.)):
		surfs.append(Surface(SphericalGM(0.5), opt.Reflective(0.1), location=N.r_[x, -1., 0.5]))
		boxes.append([[x-0.51, -1.51, -0.01], [x+0.51, -0.49, 1.01]])
	surfs.append(Surface(FiniteCylinder(0.6, 1.5), opt.Reflective(0.1), location=N.r_[-1., 1., 0.75]))
	boxes.append([[-1.31, 0.69, -0.01], [-0.69, 1.31, 1.51]])
	surfs.append(Surface(FiniteCylinder(0.6, 1.5), opt.Reflective(0.1), location=N.r_[1., 1., 0.75],
		rotation=rotx(N.pi/2)[:3, :3]))
	boxes.append([[0.69, 0.24, 0.44], [1.31, 1.76, 1.06]])
	surfs.append(Surface(ParabolicDishGM(1.5, 1.), opt.Reflective(0.1), location=N.r_[0., 2.5, 0.]))
	boxes.append([[-0.76, 1.74, -0.01], [0.76, 3.26, 0.16]])
	if cover == 'object':
		bounds = [BoundaryBox([[-3., -2., -0.1], [3., 3.5, 2.]])]
	else:
		n = len(boxes) if cover == 'all' else 4
		bounds = [BoundaryBox(boxes[k], surfaces=[k]) for k in range(n)]
	return AssembledObject(surfs=surfs, bounds=bounds)


def subset_scenes():
	"""Scenes using boundaries on subsets of an object's surfaces, with the matching rays."""
	def mesh(face_bounds):
		v, f = bumpy_sphere()
		return Assembly(objects=[TriangulatedSurface(v, f, opt.Reflective(0.1),
			transform=translate(0., 0., 1.2), face_bounds=face_bounds),
			AssembledObject(surfs=[Surface(RectPlateGM(6., 6.), opt.Reflective(0.5))],
				bounds=[BoundaryBox([[-3.01, -3.01, -0.01], [3.01, 3.01, 0.01]])])])
	def rays(n=600, seed=3):
		rng = N.random.default_rng(seed)
		pos = N.vstack((rng.uniform(-3., 3., (2, n)), N.full(n, 5.)))
		dirs = N.vstack((rng.uniform(-0.3, 0.3, (2, n)), -N.ones(n)))
		return RayBundle(pos, dirs/N.linalg.norm(dirs, axis=0), energy=N.ones(n))
	return {'mesh': (mesh, rays), 'curved': (lambda c: Assembly(objects=[curved_object(c)]), rays)}


class TestSubsetBoundaries(unittest.TestCase):
	"""Boundaries enclosing a subset of their object's surfaces (BoundaryBox(surfaces=...))."""
	def _compare(self, make, rays, reps=10):
		ref = trace(make(), rays(), reps)
		with N.errstate(divide='ignore', invalid='ignore'):
			acc = trace(make(), rays(), reps, accel=True)
		self.assertGreater(ref.tree.num_bunds(), 2, 'test scene produced no multiple bounces')
		self.assertEqual(ref.tree.num_bunds(), acc.tree.num_bunds())
		for level in range(ref.tree.num_bunds()):
			N.testing.assert_allclose(canon(acc.tree[level]), canon(ref.tree[level]),
				atol=10**-DECIMALS, err_msg='tree level %i differs' % level)

	def test_face_bounds_match_bruteforce(self):
		make, rays = subset_scenes()['mesh']
		for fb in (False, True):
			with self.subTest(face_bounds=fb):
				self._compare(lambda: make(fb), rays)

	def test_curved_surface_bounds_match_bruteforce(self):
		make, rays = subset_scenes()['curved']
		for cover in ('object', 'all', 'part'):
			with self.subTest(cover=cover):
				self._compare(lambda: make(cover), rays)

	def test_face_bounds_resolve_mesh(self):
		v, f = bumpy_sphere()
		mesh = TriangulatedSurface(v, f, opt.perfect_mirror, face_bounds=True)
		nf = len(mesh.get_surfaces())
		self.assertEqual(len(mesh.get_boundaries()), nf)
		tree = kd_tree(Assembly(objects=[mesh]))
		counts = N.diff(tree.leaf_ptr)[tree.node_flag == 3]
		self.assertEqual(len(tree.always_relevant), 0)
		self.assertLess(counts.max(), nf/10)

	def test_uncovered_surfaces_always_relevant(self):
		tree = kd_tree(Assembly(objects=[curved_object('part')]))
		N.testing.assert_array_equal(tree.always_relevant, [4, 5])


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


class TestKdTreeCache(unittest.TestCase):
	"""The engine keeps its Kd tree while the scene's boundaries are unchanged."""
	def test_reused_until_the_scene_changes(self):
		assembly = make_scene()
		engine = TracerEngine(assembly)
		tree = engine.build_kd_tree()
		self.assertIs(engine.build_kd_tree(), tree)
		self.assertIsNot(engine.build_kd_tree('fast'), tree) # other options: another tree
		tree = engine.build_kd_tree()
		self.assertIsNot(engine.build_kd_tree(force=True), tree)
		tree = engine.Kd_Tree
		obj = assembly.get_objects()[0]
		obj.set_transform(translate(5., 0., 0.))
		moved = engine.build_kd_tree()
		self.assertIsNot(moved, tree)
		self.assertIs(engine.build_kd_tree(), moved)

	def test_user_tree_is_not_cached(self):
		assembly = make_scene()
		engine = TracerEngine(assembly)
		own = KdTree(assembly, 10)
		engine.ray_tracer(RayBundle(N.c_[[0., 0., 10.]], N.c_[[0., 0., -1.]], energy=N.ones(1)), reps=2, accel=True, Kd_Tree=own)
		self.assertIsNot(engine.build_kd_tree(), own)

if __name__ == '__main__':
	unittest.main()

class TestNoDuplicates(unittest.TestCase):
	def test_touching_boxes(self):
		"""
		Spheres in a row of boxes touching face to face: a box touching a split plane goes to its own side
		only (before: to both, each split at a shared face doubling a box), and every hit is still found.
		"""
		objs = []
		for k in range(64):
			x = float(k)
			objs.append(AssembledObject(surfs=[Surface(SphericalGM(.5), opt.Reflective(0.), location=N.r_[x + .5, .5, .5])],
				bounds=[BoundaryBox(N.array([[x, 0., 0.], [x + 1., 1., 1.]]))]))
		asm = Assembly(objects=objs)
		kd = KdTree(asm, 30)
		self.assertEqual(N.diff(kd.leaf_ptr).sum(), 64)
		# rays along the row and across it, some exactly in the shared faces: the hits of the full search
		rng = N.random.default_rng(5)
		n = 4000
		v = N.vstack((rng.uniform(-1., 65., n), rng.uniform(-.5, 1.5, n), rng.uniform(-.5, 1.5, n)))
		v[0,:1000] = N.round(v[0,:1000]) # in the planes x = k
		d = rng.normal(size=(3, n)); d[0,:500] = 0.; d /= N.linalg.norm(d, axis=0)
		b = RayBundle(vertices=v, directions=d, energy=N.ones(n))
		engine = TracerEngine(asm)
		ref = engine._intersect_ray(b, asm.get_surfaces(), [None]*64)[0]
		engine.Kd_Tree = kd
		any_inter, rel = kd.traversal(b)
		N.testing.assert_array_equal(engine._intersect_ray(b, asm.get_surfaces(), rel)[0], ref)
