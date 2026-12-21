"""Backward tracing with backend='warp': the trace and its shadow rays (NEE, caustics) find the same hits."""
import unittest
import numpy as N

from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM, RoundPlateGM
from tracer.sphere_surface import SphericalGM
from tracer.paraboloid import HexagonalParabolicDishGM
from tracer.object import AssembledObject
from tracer.boundary_shape import BoundaryBox
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.spatial_geometry import rotx
from tracer.clipping import Clip, clipped
from tracer import optics_callables as oc
from tracer.backward import SurfaceSensor, SurfaceEmitter, PinholeCamera, backward_trace
from tracer.backward.emitters import PointEmitter
from tracer.backward.nee import NEE

try:
	import warp as wp
	DEVICES = ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])
except ImportError:
	wp, DEVICES = None, []
warp = wp
try:
	import cupy
	HAVE_CUPY = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
	HAVE_CUPY = False

class Diagonal(Clip):
	"""A clip of the user's own: its surface is intersected by NumPy."""
	def inside(self, x, y, z, gm=None):
		return x + y < .2

def occluders_scene():
	lamp = Surface(RoundPlateGM(.3), oc.LambertianReceiver(1.), location=N.r_[0., 0., 3.])
	floor = Surface(RectPlateGM(12., 12.), oc.Lambertian(.4))
	receiver = Surface(RectPlateGM(.5, .5), oc.LambertianReceiver(1.), location=N.r_[1., .5, 2.])
	objs = [AssembledObject(surfs=[s]) for s in (lamp, floor, receiver)]
	for k, x in enumerate(N.linspace(-2., 2., 5)):
		for j, y in enumerate(N.linspace(-2., 2., 5)):
			gm = [RectPlateGM(.6, .6), HexagonalParabolicDishGM(.6, .5), clipped(RoundPlateGM(.3), Diagonal())][(k + j) % 3]
			p = Surface(gm, oc.Lambertian(.5), location=N.r_[x, y, 1.])
			objs.append(AssembledObject(surfs=[p], bounds=[BoundaryBox(N.array([[x-.31, y-.31, .9], [x+.31, y+.31, 1.1]]))]))
	return Assembly(objects=objs), lamp, receiver

@unittest.skipIf(wp is None, 'warp-lang not installed')
class TestBackwardWarp(unittest.TestCase):
	def same(self, run):
		ref = run('numpy', None)
		self.assertGreater(N.abs(ref).sum(), 0.)
		for dev in DEVICES:
			with self.subTest(device=dev):
				N.testing.assert_array_equal(run('warp', dev), ref)

	def test_nee_shadow_rays(self):
		"""Surface and point lights through occluders, one of them intersected by NumPy."""
		asm, lamp, receiver = occluders_scene()
		engine = TracerEngine(asm)
		ems = [SurfaceEmitter(lamp, exitance=1000., side='back'), PointEmitter(N.r_[-1., 1., 2.5], 50.)]
		def run(backend, device):
			N.random.seed(44)
			from tracer.backward import backward_trace
			return backward_trace(engine, SurfaceSensor(receiver, 3000, side='back'), ems, nee=True, accel=True,
				reps=10, backend=backend, device=device).values
		self.same(run)

	def test_shadow_rays_through_panes(self):
		"""
		Next-event estimation through stacks of filter panes (pass-through surfaces, one search per
		pane crossed): 3 and 12 panes, and beyond nee.MAX_PASSES (70: blocked) - the NumPy results
		exactly.
		"""
		from tracer import reflectance as rf
		from tracer.backward import backward_trace
		grid = N.linspace(400e-9, 700e-9, 5)
		for panes in (3, 12, 70):
			lamp = Surface(RoundPlateGM(.5), oc.LambertianReceiver(1.), location=N.r_[0., 0., 3.])
			receiver = Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(1.))
			objs = [AssembledObject(surfs=[lamp], bounds=[BoundaryBox([[-.6, -.6, 2.9], [.6, .6, 3.1]])]),
				AssembledObject(surfs=[receiver], bounds=[BoundaryBox([[-.6, -.6, -.1], [.6, .6, .1]])])]
			filt = oc.Filter(rf.Spectral(N.r_[400e-9, 700e-9], N.r_[.01, .05]))
			for z in N.linspace(.5, 2.5, panes):
				objs.append(AssembledObject(surfs=[Surface(RectPlateGM(3., 3.), filt, location=N.r_[0., 0., z])],
					bounds=[BoundaryBox([[-1.6, -1.6, z - .01], [1.6, 1.6, z + .01]])]))
			engine = TracerEngine(Assembly(objects=objs))
			ems = [SurfaceEmitter(lamp, exitance=1000., side='back'), PointEmitter(N.r_[.3, .2, 2.8], 50.)]
			def run(backend, device):
				N.random.seed(45)
				return backward_trace(engine, SurfaceSensor(receiver, 3000, side='front', spectral_grid=grid), ems,
					nee=True, accel=True, reps=3, backend=backend, device=device).spectral
			with self.subTest(panes=panes):
				if panes == 70:
					run_ = run
					run = lambda b, d: (self.assertEqual(N.abs(run_(b, d)).sum(), 0.), N.zeros(1))[1] + 1.
				self.same(run)

	def test_kernel_used(self):
		"""During a warp trace, the shadow rays go through the trace's compiled search."""
		asm, lamp, receiver = occluders_scene()
		engine = TracerEngine(asm)
		calls = []
		orig = NEE._compiled_first_hits
		def spy(self, closest, bundle):
			calls.append(len(closest.unsupported))
			return orig(self, closest, bundle)
		NEE._compiled_first_hits = spy
		try:
			from tracer.backward import backward_trace
			backward_trace(engine, SurfaceSensor(receiver, 500, side='back'), [SurfaceEmitter(lamp, exitance=1000., side='back')],
				nee=True, accel=True, reps=5, backend='warp', device=DEVICES[0])
		finally:
			NEE._compiled_first_hits = orig
		self.assertTrue(calls)
		self.assertEqual(set(calls), {8}) # the Diagonal-clipped plates

	def test_scene_compiled_once(self):
		"""
		A render compiles the scene once for its batches, bands and shadow rays, and the next render of
		the unchanged scene not at all: the same image as compiling each trace.
		"""
		import contextlib
		from tracer import warp_backend
		from tracer.backward.render import render
		asm, lamp, receiver = occluders_scene()
		engine = TracerEngine(asm)
		cam = PinholeCamera(N.r_[0., -4., 2.5], N.r_[0., 0., 1.], up=(0., 0., 1.), resolution=(12, 8), spp=4)
		ems = [SurfaceEmitter(lamp, exitance=1000., side='back')]
		builds = []
		orig = warp_backend.WarpClosestHit.__init__
		def counted(self, surfaces, kd_tree, device=None):
			builds.append(device)
			orig(self, surfaces, kd_tree, device)
		def run():
			del builds[:]
			return render(engine, cam, ems, 3, band_rows=4, seed=5, nee=True, accel=True, reps=6, backend='warp', device=DEVICES[-1]).radiance
		warp_backend.WarpClosestHit.__init__ = counted
		try:
			once = run()
			self.assertEqual(builds.count(DEVICES[-1]), 1)
			self.assertEqual(N.abs(run() - once).max(), 0.)
			self.assertEqual(builds.count(DEVICES[-1]), 0) # kept from the first render
			from tracer import tracer_engine
			fixed, fp = TracerEngine.fixed_scene, tracer_engine._scene_fingerprint
			TracerEngine.fixed_scene = lambda self: contextlib.nullcontext(self) # compiled for each trace
			tracer_engine._scene_fingerprint = lambda surfaces: object() # never the same
			try:
				each = run()
			finally:
				TracerEngine.fixed_scene, tracer_engine._scene_fingerprint = fixed, fp
			self.assertEqual(builds.count(DEVICES[-1]), 6) # 3 batches of 2 bands
		finally:
			warp_backend.WarpClosestHit.__init__ = orig
		self.assertGreater(once.sum(), 0.)
		N.testing.assert_array_equal(once, each)

	def test_caustics(self):
		"""Light tracing (and its shadow rays to the camera) and the backward paths."""
		lamp = Surface(RoundPlateGM(.9), oc.LambertianReceiver(1.), location=N.r_[0., 0., 2.])
		floor = Surface(RectPlateGM(6., 6.), oc.Lambertian(.3))
		ball = Surface(SphericalGM(.4), oc.Reflective(.1), location=N.r_[.6, 0., .5])
		glass = Surface(SphericalGM(.35), oc.RefractiveHomogenous(1., 1.5), location=N.r_[-.6, 0., .45])
		wall = Surface(RectPlateGM(6., 3.), oc.Reflective(.1), location=N.r_[0., 1.5, 1.5], rotation=rotx(N.pi/2.)[:3,:3])
		boxes = [[[-.95, -.95, 1.95], [.95, .95, 2.05]], [[-3.1, -3.1, -.05], [3.1, 3.1, .05]], [[.15, -.45, .05], [1.05, .45, .95]],
			[[-1., -.4, .05], [-.2, .4, .85]], [[-3.1, 1.45, -.05], [3.1, 1.55, 3.05]]]
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s], bounds=[BoundaryBox(N.array(b))])
			for s, b in zip((lamp, floor, ball, glass, wall), boxes)]))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		cam = PinholeCamera(N.r_[0., -2.5, 1.6], N.r_[0., 0., .5], up=(0., 0., 1.), resolution=(8, 6), spp=50, ref_index=1.)
		def run(backend, device):
			N.random.seed(49)
			from tracer.backward import backward_trace
			return backward_trace(engine, cam, [em], nee=True, reps=30, roulette=.05, caustics=5000, accel=True,
				backend=backend, device=device).values
		self.same(run)

if __name__ == '__main__':
	unittest.main()

@unittest.skipUnless(HAVE_CUPY and warp is not None, 'needs CuPy, Warp and a CUDA GPU')
class TestRenderSingle(unittest.TestCase):
	"""
	mode='render' on a GPU: the rays kept in single precision between bounces but their vertices
	(search in single precision, hits in double), on curved mirror and glass surfaces with next-event estimation: the
	image of the exact mode within the noise.
	"""
	def test_against_exact(self):
		import logging
		from tracer.ray_bundle import RayBundle
		def box(lo, hi):
			return [BoundaryBox([lo, hi])]
		lamp = Surface(RoundPlateGM(.9), oc.LambertianReceiver(1.), location=N.r_[0., 0., 2.])
		floor = Surface(RectPlateGM(6., 6.), oc.Lambertian(.3))
		ball = Surface(SphericalGM(.4), oc.Reflective(.1), location=N.r_[.6, 0., .5])
		glass = Surface(SphericalGM(.35), oc.RefractiveHomogenous(1., 1.5), location=N.r_[-.6, 0., .45])
		wall = Surface(RectPlateGM(6., 3.), oc.Reflective(.1), location=N.r_[0., 1.5, 1.5], rotation=rotx(N.pi/2.)[:3,:3])
		bnds = [box([-.91, -.91, 1.99], [.91, .91, 2.01]), box([-3.01, -3.01, -.01], [3.01, 3.01, .01]),
			box([.19, -.41, .09], [1.01, .41, .91]), box([-.96, -.36, .09], [-.24, .36, .81]),
			box([-3.01, 1.49, -.01], [3.01, 1.51, 3.01])]
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s], bounds=b)
			for s, b in zip((lamp, floor, ball, glass, wall), bnds)]), loglevel=logging.NOTSET)
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		cam = PinholeCamera(N.r_[0., -2.5, 1.6], N.r_[0., 0., .5], up=(0., 0., 1.), resolution=(16, 12), spp=1000, ref_index=1.)
		dtypes = set()
		orig = RayBundle.to_single
		def spy(self):
			out = orig(self)
			dtypes.add((str(self.get_vertices().dtype), str(self.get_directions().dtype)))
			return out
		RayBundle.to_single = spy
		res = []
		try:
			for mode in ('exact', 'render'):
				N.random.seed(5)
				imgs = N.array([backward_trace(engine, cam, [em], nee=True, reps=30, roulette=.05, accel=True, backend='warp',
					device='cuda:0', optics_device='cuda', mode=mode).values for k in range(8)])
				res.append((imgs.mean(0), imgs.std(0, ddof=1)/N.sqrt(len(imgs))))
		finally:
			RayBundle.to_single = orig
		self.assertEqual(dtypes, {('float64', 'float32')})
		(a, sa), (b, sb) = res
		ok = (sa > 0.) | (sb > 0.)
		z = (b - a)[ok]/N.hypot(sa, sb)[ok]
		self.assertLess(N.mean(N.abs(z) > 3.5), .03) # (sigma from 8 batches: heavy tails)
		self.assertAlmostEqual(b.sum()/a.sum(), 1., delta=4.*N.sqrt((sa**2 + sb**2).sum())/a.sum())

class TestQuasi(unittest.TestCase):
	"""
	Quasi-Monte Carlo draws in render mode (tracer.qmc): used for the camera, diffuse directions,
	light samples and roulette; the image of the exact mode within the noise; refused in exact mode.
	"""
	def scene(self):
		def box(lo, hi):
			return [BoundaryBox([lo, hi])]
		lamp = Surface(RoundPlateGM(.9), oc.LambertianReceiver(1.), location=N.r_[0., 0., 2.])
		floor = Surface(RectPlateGM(6., 6.), oc.Lambertian(.3))
		ball = Surface(SphericalGM(.4), oc.Reflective(.1), location=N.r_[.6, 0., .5])
		glass = Surface(SphericalGM(.35), oc.RefractiveHomogenous(1., 1.5), location=N.r_[-.6, 0., .45])
		wall = Surface(RectPlateGM(6., 3.), oc.Lambertian(.6), location=N.r_[0., 1.5, 1.5], rotation=rotx(N.pi/2.)[:3,:3])
		bnds = [box([-.91, -.91, 1.99], [.91, .91, 2.01]), box([-3.01, -3.01, -.01], [3.01, 3.01, .01]),
			box([.19, -.41, .09], [1.01, .41, .91]), box([-.96, -.36, .09], [-.24, .36, .81]),
			box([-3.01, 1.49, -.01], [3.01, 1.51, 3.01])]
		import logging
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s], bounds=b)
			for s, b in zip((lamp, floor, ball, glass, wall), bnds)]), loglevel=logging.NOTSET)
		ems = [SurfaceEmitter(lamp, exitance=1000., side='back'), PointEmitter(N.r_[1., -1., 2.5], 300.)]
		return engine, ems

	def test_against_exact(self):
		from tracer import qmc
		engine, ems = self.scene()
		cam = PinholeCamera(N.r_[0., -2.5, 1.6], N.r_[0., 0., .5], up=(0., 0., 1.), resolution=(16, 12), spp=16, ref_index=1.)
		used = []
		orig = qmc.uniform2
		def spy(n, xp=N):
			r = orig(n, xp)
			if r is not None:
				used.append(qmc._context[1])
			return r
		qmc.uniform2 = spy
		res = []
		try:
			for mode in ('exact', 'render'):
				N.random.seed(9)
				imgs = N.array([backward_trace(engine, cam, ems, nee=True, reps=30, roulette=.05, accel=True,
					mode=mode).values for k in range(24)])
				res.append((imgs.mean(0), imgs.std(0, ddof=1)/N.sqrt(len(imgs))))
		finally:
			qmc.uniform2 = orig
		self.assertEqual(set(used), {qmc.CAMERA, qmc.BSDF, qmc.LIGHT, qmc.ROULETTE})
		(a, sa), (b, sb) = res
		ok = (sa > 0.) | (sb > 0.)
		z = (b - a)[ok]/N.hypot(sa, sb)[ok]
		self.assertLess(N.mean(N.abs(z) > 3.5), .03)
		self.assertAlmostEqual(b.sum()/a.sum(), 1., delta=4.*N.sqrt((sa**2 + sb**2).sum())/a.sum())

	def test_options(self):
		engine, ems = self.scene()
		cam = PinholeCamera(N.r_[0., -2.5, 1.6], N.r_[0., 0., .5], up=(0., 0., 1.), resolution=(4, 3), spp=6, ref_index=1.)
		with self.assertRaises(ValueError): # not a power of two
			backward_trace(engine, cam, ems, nee=True, reps=3, mode='render', quasi=True)
		cam.spp = 4
		with self.assertRaises(ValueError): # exact mode
			backward_trace(engine, cam, ems, nee=True, reps=3, quasi=True)
		self.assertEqual(backward_trace(engine, cam, ems, nee=True, reps=3, mode='render', quasi=True).mode, 'render')

	def test_nets(self):
		"""Each pixel's samples stratified in every elementary box of each 2D dimension; NumPy and CuPy the same."""
		from tracer import qmc
		s = qmc.Sampler(16, 3)
		u = s.points(N.arange(16*500), 7, N)
		for a in range(5):
			cells = (N.floor(u[0]*2**a)*2**(4 - a) + N.floor(u[1]*2**(4 - a))).astype(int).reshape(-1, 16)
			self.assertTrue(all(len(set(r)) == 16 for r in cells))
		self.assertTrue(((u >= 0.) & (u < 1.)).all())
		if HAVE_CUPY:
			import cupy
			N.testing.assert_array_equal(s.points(cupy.arange(16*500), 7, cupy).get(), u)

class TestAdaptive(unittest.TestCase):
	"""Adaptive samples per pixel (render(adaptive=True), PinholeCamera.spp_map): unbiased."""
	def test_spp_map(self):
		"""Each pixel's samples, as many as its count, weighted 1/count; quasi draws a net per pixel."""
		from tracer import qmc
		cam = PinholeCamera(N.r_[0., -2.5, 1.6], N.r_[0., 0., .5], up=(0., 0., 1.), resolution=(5, 4), spp=4, ref_index=1.)
		cam.spp_map = 2**(N.arange(20).reshape(4, 5) % 5)
		start = cam.generate()
		pix = start.tally.bin_of_sample
		N.testing.assert_array_equal(N.bincount(pix, minlength=20), cam.spp_map.ravel())
		N.testing.assert_allclose(N.bincount(pix, weights=start.bundle.get_energy(), minlength=20), 1.)
		s = qmc.Sampler(16, 5)
		k = N.arange(len(pix)) - N.searchsorted(pix, pix)
		qmc.samples.__globals__['_sampler'] = s
		try:
			qmc.samples(pix, k)
		finally:
			qmc.samples.__globals__['_sampler'] = None
		u = s.points(N.arange(len(pix)), 3, N)
		for p, c in enumerate(cam.spp_map.ravel()):
			b, m = u[:, pix == p], int(N.log2(c))
			for a in range(m + 1):
				self.assertEqual(len(set(N.floor(b[0]*2**a)*2**(m - a) + N.floor(b[1]*2**(m - a)))), c)

	def test_against_uniform(self):
		from tracer.backward.render import render
		engine, ems = TestQuasi.scene(None)
		res = []
		for adaptive in (False, True):
			cam = PinholeCamera(N.r_[0., -2.5, 1.6], N.r_[0., 0., .5], up=(0., 0., 1.), resolution=(16, 12), spp=8, ref_index=1.)
			r = render(engine, cam, ems, 16, seed=11, nee=True, reps=30, roulette=.05, accel=True, mode='render', adaptive=adaptive)
			res.append((r.radiance, r.radiance_se, r.spp))
		(a, sa, _), (b, sb, spp) = res
		self.assertAlmostEqual(spp.mean(), 8.*14/16 + 8.*2/16, delta=1.5) # the budget kept (within the rounding)
		self.assertGreater(spp.max(), 2.*spp.min()) # samples moved
		ok = (sa > 0.) | (sb > 0.)
		z = (b - a)[ok]/N.hypot(sa, sb)[ok]
		self.assertLess(N.mean(N.abs(z) > 3.5), .03)
		self.assertAlmostEqual(b.sum()/a.sum(), 1., delta=4.*N.sqrt((sa**2 + sb**2).sum())/a.sum())
		with self.assertRaises(ValueError):
			render(engine, cam, ems, 3, nee=True, reps=3, mode='render', adaptive=True, processes=2)
