"""
TracerEngine.ray_tracer(backend='warp'): the same ray tree, bit for bit, as backend='numpy', on
the CPU and (if available) a GPU, with every flat aperture and quadric in the kernel, and the
surfaces it does not support (subclasses, clipping other than a box) left to NumPy.
"""
import unittest
import logging

import numpy as N

try:
	import warp as wp
except ImportError:
	wp = None

from tracer.surface import Surface
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.ray_bundle import RayBundle
from tracer.tracer_engine import TracerEngine
from tracer.optics_callables import Reflective
from tracer.boundary_shape import BoundaryBox
from tracer.spatial_geometry import generate_transform
from tracer.flat_surface import FlatGeometryManager, RectPlateGM, RoundPlateGM, StraightCutRoundPlateGM, \
	PerforatedRectPlateGM, ExtrudedRectPlateGM
from tracer.triangular_face import TriangularFace
from tracer.polygon import FlatSimplePolygonGM, PerforatedPolygonGM
from tracer.sphere_surface import SphericalGM, HemisphereGM, SphericalRectFacet
from tracer.cylinder import InfiniteCylinder, FiniteCylinder, RectCutCylinder
from tracer.cone import FiniteCone, RectCutCone, ConicalFrustum, RectCutConicalFrustum
from tracer.paraboloid import ParabolicDishGM, RectangularParabolicDishGM, HexagonalParabolicDishGM, ParabolicTroughGM
from tracer.ellipsoid import Ellipsoid, EllipsoidGM
from tracer.sphere_surface import CutSphereGM
from tracer.paraboloid import Paraboloid
from tracer.quadratic_surface import RectFlatQuadricSurfaceGM
from tracer.boundary_shape import BoundarySphere, BoundaryCylinder, BoundaryPlane
from tracer.clipping import clipped, Clip, Hexagon, Hole, Disc, Rectangle, Sector, Slab, Polygon, Transformed
from tracer.spatial_geometry import rotx

class SubclassedRect(RectPlateGM):
	"""A subclass that redefines its aperture test: intersected by NumPy."""
	def _in_aperture(self, x, y):
		return RectPlateGM._in_aperture(self, x, y) & (x + y < .5)

class Diagonal(Clip):
	"""A clip of the user's own: intersected by NumPy."""
	def inside(self, x, y, z, gm=None):
		return x + y < .3

def star(n=5, r_out=.6, r_in=.25):
	ang = N.linspace(0., 2.*N.pi, 2*n + 1)[:-1]
	rad = N.where(N.arange(2*n) % 2, r_in, r_out)
	return N.vstack((rad*N.cos(ang), rad*N.sin(ang)))

def geometries():
	"""One of each supported geometry, and UNSUPPORTED unsupported ones last, all within 0.8 of the origin."""
	sq = N.array([[-.5, -.5, .5, .5], [-.5, .5, .5, -.5]])
	return [RectPlateGM(1., .8), RoundPlateGM(.6), RoundPlateGM(.6, .2), StraightCutRoundPlateGM(.6, .3),
		TriangularFace(N.array([[.6, -.3], [.1, .5], [0., 0.]])), FlatSimplePolygonGM(star()),
		PerforatedPolygonGM(sq, N.array([[.1, .1], [-.25, -.2]]), N.r_[.15, .1]),
		PerforatedRectPlateGM(1., 1., N.array([[0., 0.], [.3, .3]]), N.r_[.2, .1]),
		ExtrudedRectPlateGM(1., 1., N.c_[[.1, -.1]], .4, .3),
		SphericalGM(.4), HemisphereGM(.5), SphericalRectFacet(.8, .6, .5),
		FiniteCylinder(.6, .8), RectCutCylinder(1., .8, .8, .8),
		FiniteCone(.4, .6), RectCutCone(.5, .6, .6, .6), ConicalFrustum(-.3, .2, .3, .5),
		RectCutConicalFrustum(-.3, .3, .3, .5, .6, .6),
		ParabolicDishGM(1., .5), RectangularParabolicDishGM(.8, .6, .5), ParabolicTroughGM(.8, .4, 1.),
		Ellipsoid(.4, .3, .2), EllipsoidGM(.5, .3, .4, zlim=[-.2, .3]),
		FiniteCylinder(.6, .8, ang_range=[0., N.pi]), FiniteCylinder(.6, .8, ang_range=[.4, 5.]),
		HexagonalParabolicDishGM(1., .5),
		RectangularParabolicDishGM(.6, .5, .5, off_axis_normal=N.r_[.2, .1, 1.]/N.linalg.norm([.2, .1, 1.])),
		CutSphereGM(.5, BoundarySphere(N.r_[.3, 0., 0.], .5)), CutSphereGM(.5, BoundaryBox([[-.6, -.3, -.2], [.6, .6, .6]])),
		CutSphereGM(.5, BoundaryCylinder(.6)), CutSphereGM(.5, BoundaryPlane(N.r_[0., 0., .1], rotx(.4)[:3,:3])),
		RectFlatQuadricSurfaceGM(.8, .6, 1., -.5, .3, .1, -.2, 0.),
		clipped(Paraboloid(1., 1.), Hexagon(.6), Hole(Disc(.2, (.05, 0.), strict=True))),
		clipped(SphericalGM(.5), Transformed(Rectangle(.3, .2, strict=True), rotx(.5)[:3,:3], [0., .1, -.1]), Slab(2, low=-.3)),
		clipped(RoundPlateGM(.6), Sector(1., 4.), Hole(Polygon(star(4, .3, .1)))),
		SubclassedRect(.9, .9), clipped(RoundPlateGM(.6), Diagonal())]

UNSUPPORTED = 2 # the last two geometries
CYL_FRAME = generate_transform(N.r_[1., 2., .5]/N.linalg.norm([1., 2., .5]), .7, N.c_[[.3, -.2, .5]])

def scene(seed=0, n_random=150):
	rng = N.random.default_rng(seed)
	objs = []
	# Closed specular box, 10 m; its floor is an infinite plane (no bounds: tested by every ray).
	floor = AssembledObject(Surface(FlatGeometryManager(), Reflective(.05)))
	floor.set_location(N.r_[0., 0., -5.])
	objs.append(floor)
	for axis, ang, loc in ((N.r_[1., 0., 0.], N.pi, N.r_[0., 0., 5.]), (N.r_[0., 1., 0.], N.pi/2., N.r_[-5., 0., 0.]),
			(N.r_[0., 1., 0.], -N.pi/2., N.r_[5., 0., 0.]), (N.r_[1., 0., 0.], -N.pi/2., N.r_[0., -5., 0.]),
			(N.r_[1., 0., 0.], N.pi/2., N.r_[0., 5., 0.])):
		o = AssembledObject(Surface(RectPlateGM(10., 10.), Reflective(.05)), bounds=BoundaryBox([[-5., -5., -1e-3], [5., 5., 1e-3]]),
			transform=generate_transform(axis, ang, loc[:,None]))
		objs.append(o)
	# Rotated infinite cylinder (no bounds), with rays along its axis below.
	objs.append(AssembledObject(Surface(InfiniteCylinder(1.), Reflective(.2)), transform=CYL_FRAME))
	kinds = geometries()
	for k in range(n_random): # random orientations
		gm = geometries()[k % len(kinds)]
		axis = rng.normal(size=3)
		o = AssembledObject(Surface(gm, Reflective(.2)), bounds=BoundaryBox([[-.8]*3, [.8]*3]),
			transform=generate_transform(axis/N.linalg.norm(axis), rng.uniform(0., N.pi), rng.uniform(-4., 4., (3, 1))))
		objs.append(o)
	for k, gm in enumerate(geometries()): # axis-aligned, on the grid of the grid rays below
		o = AssembledObject(Surface(gm, Reflective(.2)), bounds=BoundaryBox([[-.8]*3, [.8]*3]),
			transform=generate_transform(N.r_[0., 0., 1.], 0., N.c_[[-3.5 + 1.75*(k % 5), -3.5 + 1.75*(k // 5), -3.]]))
		objs.append(o)
	return Assembly(objects=objs)

def rays(seed=1, n=4000):
	rng = N.random.default_rng(seed)
	v = rng.uniform(-4.5, 4.5, (3, n))
	d = rng.normal(size=(3, n))
	d /= N.linalg.norm(d, axis=0)
	# Straight down on a grid through edges, vertices and centres of the axis-aligned surfaces
	g = N.arange(-4.5, 4.51, .05)
	gx, gy = [a.ravel() for a in N.meshgrid(g, g)]
	v = N.hstack((v, N.vstack((gx, gy, N.full(gx.shape, 4.9)))))
	d = N.hstack((d, N.tile(N.c_[[0., 0., -1.]], (1, len(gx)))))
	# Along the axis of the rotated infinite cylinder, inside it: A is only rounding, no hit
	m = 200
	loc = N.vstack((rng.uniform(-.4, .4, (2, m)), rng.uniform(-1., 1., m)))
	R, t = CYL_FRAME[:3,:3], CYL_FRAME[:3,3][:,None]
	v = N.hstack((v, N.dot(R, loc) + t))
	d = N.hstack((d, N.tile(R[:,2:3], (1, m))*rng.choice([-1., 1.], m)))
	return RayBundle(v, d, energy=N.ones(v.shape[1]))

def stress_rays(kd, shift, n=20000, seed=2):
	"""Rays from points exactly on the Kd tree's split planes, and from far away, towards the scene."""
	rng = N.random.default_rng(seed)
	inner = N.flatnonzero(kd.node_flag < 3)
	nodes = rng.choice(inner, n)
	axis = kd.node_flag[nodes].astype(int)
	v = rng.uniform(-4.5, 4.5, (3, n)) + shift
	v[axis, N.arange(n)] = kd.node_split[nodes] # on the plane, bitwise
	d = rng.normal(size=(3, n))
	kind = rng.integers(0, 6, n)
	d[axis[kind == 1], N.flatnonzero(kind == 1)] = 0. # in the plane
	d[:, kind == 2] = 0. # along another axis
	other = (axis[kind == 2] + 1) % 3
	d[other, N.flatnonzero(kind == 2)] = rng.choice([-1., 1.], len(other))
	tiny = N.flatnonzero(kind == 3) # a component below float32's range, or in its subnormals
	d[axis[tiny], tiny] = rng.choice([1e-300, -1e-300, 1e-40, -1e-40, 1e-45], len(tiny))
	d /= N.linalg.norm(d, axis=0)
	far = N.flatnonzero(kind == 4) # from 1e4 away, aimed at the scene
	target = rng.uniform(-4., 4., (3, len(far))) + shift
	v[:, far] = target - 1e4*d[:, far]
	return RayBundle(v, d, energy=N.ones(n))

def devices():
	return ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])

@unittest.skipIf(wp is None, 'warp-lang not installed')
class TestWarpBackend(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		cls.asm = scene()
		cls.bundle = rays()
		engine = TracerEngine(cls.asm, loglevel=logging.NOTSET)
		engine.ray_tracer(cls.bundle, reps=12, min_energy=1e-9, tree=True, accel=True)
		cls.ref, cls.kd = engine.tree, engine.Kd_Tree

	def test_unsupported_surfaces(self):
		from tracer.warp_backend import WarpClosestHit
		ch = WarpClosestHit(self.asm.get_surfaces(), self.kd, 'cpu')
		gms = [s.get_geometry_manager() for s in self.asm.get_surfaces()]
		unsupported = [type(g) for g in geometries()[-UNSUPPORTED:]]
		self.assertEqual(set(type(gms[s]) for s in ch.unsupported), set(unsupported))
		supported = set(range(len(gms))) - set(ch.unsupported.tolist())
		self.assertEqual(set(type(gms[s]) for s in supported), set(type(g) for g in geometries()[:-UNSUPPORTED])
			| {FlatGeometryManager, RectPlateGM, InfiniteCylinder})

	def test_same_tree(self):
		self.assertGreater(self.ref.num_bunds(), 5)
		for dev in devices():
			with self.subTest(device=dev):
				engine = TracerEngine(self.asm, loglevel=logging.NOTSET)
				engine.ray_tracer(self.bundle, reps=12, min_energy=1e-9, tree=True, accel=True, Kd_Tree=self.kd,
					backend='warp', device=dev)
				self.assertEqual(engine.tree.num_bunds(), self.ref.num_bunds())
				for level in range(self.ref.num_bunds()):
					a, b = self.ref[level], engine.tree[level]
					for get in ('get_vertices', 'get_directions', 'get_energy') + (('get_parents',) if level else ()):
						N.testing.assert_array_equal(getattr(b, get)(), getattr(a, get)(), err_msg='level %i %s' % (level, get))

	def test_stress_rays(self):
		"""
		The kernel finds the hits of NumPy's traversal (no early exit) on rays made to stress the Kd
		tree traversal: origins exactly on split planes, with directions random, axis-aligned, in
		the plane, or with a component that underflows float32; origins far from the scene; and the
		same in a scene moved far from the origin.
		"""
		from tracer.warp_backend import WarpClosestHit
		for offset in (None, N.r_[1.2e5, -3.4e4, 2.1e3]):
			if offset is None:
				asm, kd = self.asm, self.kd
			else:
				asm = Assembly(subassemblies=[scene()])
				asm.set_location(offset)
				engine = TracerEngine(asm, loglevel=logging.NOTSET)
				engine.ray_tracer(rays(), reps=1, accel=True)
				kd = engine.Kd_Tree
			stress = stress_rays(kd, N.zeros((3, 1)) if offset is None else offset[:,None])
			engine = TracerEngine(asm, loglevel=logging.NOTSET)
			surfs = asm.get_surfaces()
			np_surf, _, np_t = engine._intersect_ray(stress, surfs, kd.traversal(stress)[1])
			for surf in surfs:
				surf.done()
			for dev in devices():
				with self.subTest(device=dev, offset=offset is not None):
					ch = WarpClosestHit(surfs, kd, dev)
					# Rays whose first hit is a surface the kernel supports (or none)
					sup = (np_surf < 0) | (ch.kinds[N.maximum(np_surf, 0)] >= 0)
					self.assertGreater((np_surf[sup] >= 0).sum(), len(np_surf)//2) # many hits
					got = ch.closest_hit(stress)
					N.testing.assert_array_equal(got[0][sup], np_surf[sup])
					N.testing.assert_array_equal(got[1][sup], np_t[sup])

	def test_needs_accel(self):
		engine = TracerEngine(self.asm, loglevel=logging.NOTSET)
		with self.assertRaises(ValueError):
			engine.ray_tracer(self.bundle, reps=1, backend='warp')

if __name__ == '__main__':
	unittest.main()

@unittest.skipIf(wp is None, 'warp-lang not installed')
class TestSinglePrecision(unittest.TestCase):
	def test_generated(self):
		"""tracer/warp_single.py is the current single-precision copy of the kernel source."""
		import os
		import tracer.warp_backend as wb
		with open(os.path.join(os.path.dirname(wb.__file__), 'warp_single.py')) as f:
			self.assertEqual(f.read(), wb.single_source(), 'regenerate tracer/warp_single.py from warp_backend.single_source()')

	@unittest.skipIf(wp is None or not wp.is_cuda_available(), 'no GPU')
	def test_hits(self):
		"""
		A sphere tessellated in triangles and curved surfaces: the single-precision search chooses the
		double-precision hit (same surface, the same distance and normal) but for ties within rounding
		and hits closer than t_off.
		"""
		from tracer.models.triangulated_surface import TriangulatedSurface
		from tracer.warp_backend import WarpClosestHit
		rng = N.random.default_rng(3)
		th, ph = N.meshgrid(N.linspace(.05, N.pi - .05, 30), N.linspace(0., 2.*N.pi, 61)[:-1], indexing='ij')
		V = N.c_[N.sin(th.ravel())*N.cos(ph.ravel()), N.sin(th.ravel())*N.sin(ph.ravel()), N.cos(th.ravel())]*3.
		idx = N.arange(30*60).reshape(30, 60)
		F = N.concatenate([N.c_[idx[:-1,:].ravel(), idx[1:,:].ravel(), N.roll(idx[1:,:], -1, 1).ravel()],
			N.c_[idx[:-1,:].ravel(), N.roll(idx[1:,:], -1, 1).ravel(), N.roll(idx[:-1,:], -1, 1).ravel()]])
		objs = [TriangulatedSurface(V, F, Reflective(0.), face_bounds=True)]
		for k in range(6):
			c = rng.uniform(-1.5, 1.5, 3)
			objs.append(AssembledObject(surfs=[Surface(SphericalGM(.3), Reflective(0.), location=c)],
				bounds=[BoundaryBox(N.array([c - .31, c + .31]))]))
		engine = TracerEngine(Assembly(objects=objs))
		kd = engine.build_kd_tree()
		hit = WarpClosestHit(engine._asm.get_surfaces(), kd, 'cuda:0')
		n = 200000
		d = rng.normal(size=(3, n)); d /= N.linalg.norm(d, axis=0)
		b = RayBundle(vertices=rng.uniform(-1., 1., (3, n)), directions=d, energy=N.ones(n))
		s64, t64, _, n64 = hit.closest_hit(b, normals=True)
		hit.single = True
		s32, t32, _, n32 = hit.closest_hit(b, normals=True)
		same = s32 == s64
		self.assertGreater(same.mean(), .999)
		N.testing.assert_array_equal(t32[same], t64[same])
		N.testing.assert_array_equal(n32[:,same], n64[:,same])
		diff = ~same
		# the others: ties (the same distance to single-precision rounding) or a double hit closer than t_off
		tie = N.abs(t32[diff] - t64[diff]) <= 1e-5*t64[diff]
		near = t64[diff] < 2.*hit.t_off # (t_off, with the rounding of the offset start)
		bad = ~(tie | near)
		self.assertTrue(N.all(tie | near), (diff.sum(), bad.sum(), t32[diff][bad][:5], t64[diff][bad][:5], s32[diff][bad][:5], s64[diff][bad][:5]))

class TestCompiledKept(unittest.TestCase):
	"""The compiled search is kept across traces while the surfaces are unchanged, and rebuilt when one moves or changes."""
	def test_kept_and_invalidated(self):
		plates = [Surface(clipped(RectPlateGM(1., 1.), Disc(.4)), Reflective(0.), location=N.r_[0., 0., z]) for z in (1., 2.)]
		objs = [AssembledObject(surfs=[p], bounds=[BoundaryBox([[-.6, -.6, z - .1], [.6, .6, z + .1]])])
			for p, z in zip(plates, (1., 2.))]
		engine = TracerEngine(Assembly(objects=objs), loglevel=logging.NOTSET)
		def trace(backend='warp'):
			rays = RayBundle(vertices=N.tile(N.c_[[.3, 0., 0.]], (1, 4)), directions=N.tile(N.c_[[0., 0., 1.]], (1, 4)),
				energy=N.ones(4))
			engine.ray_tracer(rays, reps=1, accel=True, tree=True, backend=backend, device='cpu')
			return engine.compiled_hit, engine.tree._bunds[1].get_vertices()[2]
		first, z = trace()
		self.assertIs(trace()[0], first) # unchanged: kept
		N.testing.assert_array_equal(z, 1.)
		objs[0].set_transform(generate_transform(N.r_[1., 0., 0.], 0., N.c_[[0., 0., .5]])) # moved up by .5
		moved, z = trace()
		self.assertIsNot(moved, first)
		N.testing.assert_array_equal(z, 1.5)
		plates[0].get_geometry_manager().added_clips[0].radius = .2 # nested clip changed: the ray at x=.3 now misses it
		changed, z = trace()
		self.assertIsNot(changed, moved)
		N.testing.assert_array_equal(z, 2.)
		N.testing.assert_array_equal(z, trace('numpy')[1])
