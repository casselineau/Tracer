"""
Backward tracing with the surfaces sharing an optical function processed together (AdjointGroup):
the same estimates as surface by surface.
"""
import unittest
import numpy as N

from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM, RoundPlateGM
from tracer.sphere_surface import SphericalGM
from tracer.object import AssembledObject
from tracer.boundary_shape import BoundaryBox
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.spatial_geometry import rotx
from tracer import optics_callables as oc
from tracer.backward import SurfaceSensor, SurfaceEmitter, PinholeCamera, backward_trace
from tracer.backward.emitters import PointEmitter
from tracer.backward.nee import NEE
from tracer.backward.wrappers import AdjointGroup

def box(c, h):
	c = N.asarray(c, dtype=float)
	return BoundaryBox(N.array([c - h, c + h]))

def scene(shared_lamp=True):
	"""Two lamps (sharing their optics), a floor, a receiver, spheres and plates sharing optics."""
	lamp_opt = oc.LambertianReceiver(1.)
	lamps = [Surface(RoundPlateGM(.3), lamp_opt if shared_lamp else oc.LambertianReceiver(1.), location=N.r_[x, 0., 3.])
		for x in (-1., 1.)]
	floor = Surface(RectPlateGM(12., 12.), oc.Lambertian(.4))
	receiver = Surface(RectPlateGM(.8, .8), oc.LambertianReceiver(1.), location=N.r_[.5, .5, 2.])
	objs = [AssembledObject(surfs=[s], bounds=[box(s._temp_frame[:3,3], [.35, .35, .05])]) for s in lamps]
	objs.append(AssembledObject(surfs=[floor], bounds=[box([0., 0., 0.], [6., 6., .05])]))
	objs.append(AssembledObject(surfs=[receiver], bounds=[box([.5, .5, 2.], [.45, .45, .05])]))
	grey, mirror = oc.Lambertian(.5), oc.Reflective(.2)
	one_sided = oc.Lambertian(.6)
	one_sided.one_sided = True
	rng = N.random.default_rng(3)
	for k in range(24):
		c = N.r_[rng.uniform(-2., 2.), rng.uniform(-2., 2.), rng.uniform(.5, 1.5)]
		if k % 3 == 2:
			s = Surface(RectPlateGM(.5, .5), one_sided, location=c, rotation=rotx(rng.uniform(-.5, .5))[:3,:3])
			objs.append(AssembledObject(surfs=[s], bounds=[box(c, [.3, .3, .3])]))
		else:
			s = Surface(SphericalGM(.2), grey if k % 3 == 0 else mirror, location=c)
			objs.append(AssembledObject(surfs=[s], bounds=[box(c, [.21, .21, .21])]))
	return Assembly(objects=objs), lamps, receiver

def batches(run, n):
	vals = N.array([run() for _ in range(n)])
	return vals.mean(0), vals.std(0, ddof=1)/N.sqrt(n)

class TestBackwardGrouped(unittest.TestCase):
	def test_grouped(self):
		"""Groups are formed: one per shared optical function."""
		asm, lamps, receiver = scene()
		engine = TracerEngine(asm)
		made = []
		orig = AdjointGroup.__init__
		def spy(self, *a, **k):
			made.append(type(a[0]).__name__)
			orig(self, *a, **k)
		AdjointGroup.__init__ = spy
		try:
			backward_trace(engine, SurfaceSensor(receiver, 200, side='back'), [SurfaceEmitter(l, exitance=1e3, side='back')
				for l in lamps], nee=True, accel=True, reps=5)
		finally:
			AdjointGroup.__init__ = orig
		self.assertEqual(len(made), 6) # one per distinct optical function, used by one or more surfaces

	def test_one_surface_reached(self):
		"""A shared function with one surface reached: the same steps, the same numbers."""
		lamp = Surface(RoundPlateGM(.5), oc.LambertianReceiver(1.), location=N.r_[0., 0., 3.])
		receiver = Surface(RectPlateGM(.8, .8), oc.LambertianReceiver(1.), location=N.r_[.5, .5, 2.])
		floor_opt = oc.Lambertian(.4)
		floor = Surface(RectPlateGM(12., 12.), floor_opt)
		twin = Surface(RectPlateGM(1., 1.), floor_opt, location=N.r_[1e4, 0., 0.])
		objs = [AssembledObject(surfs=[lamp], bounds=[box([0., 0., 3.], [.55, .55, .05])]),
			AssembledObject(surfs=[receiver], bounds=[box([.5, .5, 2.], [.45, .45, .05])]),
			AssembledObject(surfs=[floor], bounds=[box([0., 0., 0.], [6., 6., .05])]),
			AssembledObject(surfs=[twin], bounds=[box([1e4, 0., 0.], [.6, .6, .05])])]
		engine = TracerEngine(Assembly(objects=objs))
		res = []
		for group in (False, True):
			N.random.seed(5)
			res.append(backward_trace(engine, SurfaceSensor(receiver, 3000, side='back'),
				[SurfaceEmitter(lamp, exitance=1e3, side='back'), PointEmitter(N.r_[-1., 1., 2.5], 50.)],
				nee=True, accel=True, reps=4, roulette=.1, group_optics=group).values)
		self.assertGreater(res[0].sum(), 0.)
		N.testing.assert_array_equal(res[1], res[0])

	def test_same_estimate(self):
		"""Shared optics (lamps too), NEE with surface and point lights, roulette: statistically the same."""
		asm, lamps, receiver = scene()
		engine = TracerEngine(asm)
		ems = [SurfaceEmitter(l, exitance=1e3, side='back') for l in lamps] + [PointEmitter(N.r_[-1., 1., 2.5], 50.)]
		calls = {}
		orig = NEE.connect
		def count(self, *a, **k):
			calls[key] = calls.get(key, 0) + 1
			return orig(self, *a, **k)
		NEE.connect = count
		res = {}
		try:
			for key in (False, True):
				N.random.seed(7)
				res[key] = batches(lambda: backward_trace(engine, SurfaceSensor(receiver, 4000, side='back'), ems,
					nee=True, accel=True, reps=20, roulette=.05, group_optics=key).values.ravel(), 12)
		finally:
			NEE.connect = orig
		(a, sa), (b, sb) = res[False], res[True]
		self.assertGreater(a.sum(), 0.)
		self.assertLess(abs(b.sum() - a.sum()), 4.*N.hypot(sa, sb).sum() + 1e-12)
		self.assertLess(calls[True], calls[False]/2.)

	def test_caustics_split(self):
		"""Light-traced caustics (no photon map) with grouped backward paths."""
		asm, lamps, receiver = scene()
		engine = TracerEngine(asm)
		ems = [SurfaceEmitter(l, exitance=1e3, side='back') for l in lamps]
		cam = PinholeCamera(N.r_[0., -3.5, 2.5], N.r_[0., 0., .8], up=(0., 0., 1.), resolution=(4, 3), spp=300, ref_index=1.)
		res = []
		for group in (False, True):
			N.random.seed(11)
			res.append(batches(lambda: backward_trace(engine, cam, ems, nee=True, accel=True, reps=20, caustics=3000,
				group_optics=group).values.ravel(), 10))
		(a, sa), (b, sb) = res
		self.assertGreater(a.sum(), 0.)
		self.assertLess(abs(b.sum() - a.sum()), 4.*N.hypot(sa, sb).sum())

if __name__ == '__main__':
	unittest.main()
