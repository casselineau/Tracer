"""
TracerEngine.ray_tracer(backend='warp'): the same ray tree, bit for bit, as backend='numpy', on
the CPU and (if available) a GPU, with every flat aperture in the kernel, and the surfaces it
does not support (curved, flat subclasses) left to NumPy.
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
from tracer.sphere_surface import SphericalGM

class SubclassedRect(RectPlateGM):
	"""A subclass may redefine its aperture: intersected by NumPy."""

def star(n=5, r_out=.6, r_in=.25):
	ang = N.linspace(0., 2.*N.pi, 2*n + 1)[:-1]
	rad = N.where(N.arange(2*n) % 2, r_in, r_out)
	return N.vstack((rad*N.cos(ang), rad*N.sin(ang)))

def geometries():
	"""One of each supported aperture (and two unsupported surfaces), all within radius 0.7."""
	sq = N.array([[-.5, -.5, .5, .5], [-.5, .5, .5, -.5]])
	return [RectPlateGM(1., .8), RoundPlateGM(.6), RoundPlateGM(.6, .2), StraightCutRoundPlateGM(.6, .3),
		TriangularFace(N.array([[.6, -.3], [.1, .5], [0., 0.]])), FlatSimplePolygonGM(star()),
		PerforatedPolygonGM(sq, N.array([[.1, .1], [-.25, -.2]]), N.r_[.15, .1]),
		PerforatedRectPlateGM(1., 1., N.array([[0., 0.], [.3, .3]]), N.r_[.2, .1]),
		ExtrudedRectPlateGM(1., 1., N.c_[[.1, -.1]], .4, .3), SphericalGM(.4), SubclassedRect(.9, .9)]

def scene(seed=0, n_random=60):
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
	kinds = geometries()
	for k in range(n_random): # random orientations
		gm = geometries()[k % len(kinds)]
		axis = rng.normal(size=3)
		o = AssembledObject(Surface(gm, Reflective(.2)), bounds=BoundaryBox([[-.8]*3, [.8]*3]),
			transform=generate_transform(axis/N.linalg.norm(axis), rng.uniform(0., N.pi), rng.uniform(-4., 4., (3, 1))))
		objs.append(o)
	for k, gm in enumerate(geometries()): # axis-aligned, on the grid of the grid rays below
		o = AssembledObject(Surface(gm, Reflective(.2)), bounds=BoundaryBox([[-.8]*3, [.8]*3]),
			transform=generate_transform(N.r_[0., 0., 1.], 0., N.c_[[-3. + 2.*(k % 4), -3. + 2.*(k // 4), -3.]]))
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
	return RayBundle(v, d, energy=N.ones(v.shape[1]))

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
		self.assertEqual([type(gms[s]) for s in ch.unsupported], [SphericalGM, SubclassedRect]*(len(ch.unsupported)//2))
		self.assertGreater(len(ch.unsupported), 0)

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

	def test_needs_accel(self):
		engine = TracerEngine(self.asm, loglevel=logging.NOTSET)
		with self.assertRaises(ValueError):
			engine.ray_tracer(self.bundle, reps=1, backend='warp')

if __name__ == '__main__':
	unittest.main()
