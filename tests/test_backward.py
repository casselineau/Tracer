"""Backward (adjoint) tracing: tracer.backward, the engine escape hook, area sampling, estimator."""
import unittest
import warnings
import logging
import numpy as N
from math import erf, sqrt
from scipy.stats import t as student_t

from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM, RoundPlateGM, ExtrudedRectPlateGM
from tracer.polygon import FlatSimplePolygonGM
from tracer.cylinder import FiniteCylinder
from tracer.sphere_surface import SphericalGM, HemisphereGM
from tracer.cone import FiniteCone, ConicalFrustum
from tracer.paraboloid import ParabolicDishGM
from tracer.object import AssembledObject
from tracer.boundary_shape import BoundaryBox
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.ray_bundle import RayBundle
from tracer.spatial_geometry import rotx
from tracer import optics_callables as oc
from tracer.backward import SurfaceSensor, SurfaceEmitter, DirectionalEmitter, EnvironmentEmitter, \
	backward_trace, Tally, Guide, PointEmitter, PinholeCamera, OrthographicCamera, Target, register_adapter
from tracer.backward import bsdf
from ray_trace_utils.estimator import Estimator

logging.disable(logging.CRITICAL)

def batches(fun, n_batches):
	"""Between-batch estimate: mean and 3-sigma-equivalent Student-t CI."""
	est = Estimator(relative_CI=False)
	for _ in range(n_batches):
		values, n = fun()
		est.update(N.atleast_1d(values), n)
	return est.mean, est.get_CI()

def agree(test, a, ci_a, b, ci_b):
	test.assertTrue(N.all(N.abs(a - b) <= N.hypot(ci_a, ci_b)), '%s +- %s vs %s +- %s' % (a, ci_a, b, ci_b))

class TestEscapeHook(unittest.TestCase):
	def setUp(self):
		plate = Surface(RectPlateGM(1., 1.), oc.Reflective(0.))
		box = BoundaryBox(N.array([[-.6, -.6, -.1], [.6, .6, .1]]))
		self.engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[plate], bounds=[box])]))
		# Ray 0 misses, ray 1 hits the plate and is reflected upwards, then escapes.
		self.bundle = RayBundle(vertices=N.array([[5., 0.], [0., 0.], [1., 1.]]),
			directions=N.array([[0., 0.], [0., 0.], [-1., -1.]]), energy=N.ones(2), sample_id=N.r_[0, 1])

	def check(self, accel):
		escaped = []
		self.engine.ray_tracer(self.bundle, reps=5, accel=accel, escape=lambda b: escaped.append(b.get_sample_id()))
		N.testing.assert_array_equal(N.sort(N.hstack(escaped)), [0, 1])

	def test_escape(self):
		self.check(False)

	def test_escape_accel(self):
		self.check(True)

	def test_trace_unchanged(self):
		# The hook only observes: same random sequence, same results with and without it.
		plate = Surface(RectPlateGM(1., 1.), oc.Lambertian(.2))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[plate])]))
		bundle = RayBundle(vertices=N.tile(N.c_[[0., 0., 1.]], (1, 100)), directions=N.tile(N.c_[[0., 0., -1.]], (1, 100)),
			energy=N.ones(100), sample_id=N.arange(100))
		N.random.seed(1)
		engine.ray_tracer(bundle, reps=5)
		d1 = engine.tree[-1].get_directions()
		N.random.seed(1)
		engine.ray_tracer(bundle, reps=5, escape=lambda b: None)
		N.testing.assert_array_equal(d1, engine.tree[-1].get_directions())

class TestAreaSampling(unittest.TestCase):
	def test_areas_and_on_surface(self):
		cases = [(RectPlateGM(2., 3.), 6.), (RoundPlateGM(1., .5), N.pi*.75),
			(ExtrudedRectPlateGM(2., 2., N.r_[0., 0.], 1., 1.), 3.),
			(FlatSimplePolygonGM(N.array([[0., 0., 1.], [0., 1., 0.]])), .5),
			(FiniteCylinder(2., 3.), 2.*N.pi*3.), (FiniteCylinder(2., 3., [0., N.pi]), N.pi*3.),
			(SphericalGM(2.), 16.*N.pi), (HemisphereGM(1.), 2.*N.pi),
			(FiniteCone(1., 2.), N.pi*N.sqrt(5.)), (ConicalFrustum(0., 1., 2., 2.), 3.*N.pi*N.sqrt(5.))]
		for g, area in cases:
			p, n, a = g.sample(2000)
			self.assertAlmostEqual(a, area, delta=area*5e-3, msg=type(g).__name__)
			N.testing.assert_allclose(N.sum(n**2, axis=0), 1.)
			self.assertTrue(g._on_surface(p).all())
			# On the surface: a ray from just above the point along -normal hits it right away.
			prm = g._intersect_local(p + 1e-3*n, -n)
			N.testing.assert_allclose(prm, 1e-3, atol=1e-6, err_msg=type(g).__name__)

	def test_uniform(self):
		# The disc: uniform in area means r**2 uniform; the frustum: area density ~ r.
		p, _, _ = RoundPlateGM(1.).sample(200000)
		h = N.histogram(N.sum(p[:2]**2, axis=0), bins=10, range=(0., 1.))[0]
		self.assertLess(N.abs(h/2e4 - 1.).max(), .05)
		p, _, _ = ConicalFrustum(0., 1., 2., 3.).sample(200000)
		h = N.histogram(p[2], bins=10, range=(0., 2.))[0]
		r = 1. + N.arange(.1, 2., .2)
		N.testing.assert_allclose(h/h.sum(), r/r.sum(), rtol=.05)

	def test_surface_global(self):
		s = Surface(RectPlateGM(1., 1.), oc.Reflective(0.), location=N.r_[0., 0., 2.], rotation=rotx(N.pi/2.)[:3,:3])
		p, n, a = s.sample(100)
		N.testing.assert_allclose(p[1], 0., atol=1e-12)
		N.testing.assert_allclose(N.abs(n[1]), 1.)

class TestEstimator(unittest.TestCase):
	def test_student_factor(self):
		c = erf(3./sqrt(2.))
		for B in (2, 10):
			est = Estimator(relative_CI=False)
			normal = Estimator(relative_CI=False, student=False)
			for v in N.arange(B):
				est.update(N.r_[float(v)], 10)
				normal.update(N.r_[float(v)], 10)
			N.testing.assert_allclose(est.get_CI()/normal.get_CI(), student_t.ppf(1. - (1. - c)/2., B - 1)/3.)
		self.assertAlmostEqual(Estimator()._factor(1e6), 3., places=3)

	def test_student_false_is_former(self):
		est = Estimator(relative_CI=False, student=False)
		vals = [1., 2., 4.]
		for v in vals:
			est.update(N.r_[v], 5)
		n, n2 = 15., 75.
		M2 = sum(5*(v - N.mean(vals))**2 for v in vals)
		N.testing.assert_allclose(est.get_CI(), 3.*N.sqrt(M2/(n - n2/n))/N.sqrt(n**2/n2))

	def test_coverage(self):
		# Batches of normal samples with a known mean: the 3-sigma-equivalent interval from 5
		# batches must cover the truth about 99.73% of the time.
		N.random.seed(0)
		trials, cover_t, cover_n = 4000, 0, 0
		for _ in range(trials):
			t, n = Estimator(relative_CI=False), Estimator(relative_CI=False, student=False)
			for v in N.random.normal(size=5):
				t.update(N.r_[v], 1)
				n.update(N.r_[v], 1)
			cover_t += abs(t.mean[0]) <= t.get_CI()[0]
			cover_n += abs(n.mean[0]) <= n.get_CI()[0]
		self.assertGreater(cover_t/trials, .99)
		self.assertLess(cover_n/trials, .98)

	def test_merge(self):
		N.random.seed(1)
		x = N.random.normal(size=(2, 300))
		pooled = Estimator(relative_CI=False)
		for k in range(3):
			part = x[:,k*100:(k+1)*100]
			m = part.mean(axis=1)
			pooled.merge(m, ((part - m[:,None])**2).sum(axis=1), 100)
		N.testing.assert_allclose(pooled.mean, x.mean(axis=1))
		N.testing.assert_allclose(pooled.M2, ((x - x.mean(axis=1)[:,None])**2).sum(axis=1))
		std = x.std(axis=1, ddof=1)
		factor = student_t.ppf(1. - (1. - erf(3./sqrt(2.)))/2., 299)
		N.testing.assert_allclose(pooled.get_CI(), factor*std/N.sqrt(300.))

class TestTally(unittest.TestCase):
	def test_path_totals(self):
		# Paths A (0) and C (2) in bin 0, B (1) and D (3) in bin 1. A scores 2 at two bounces.
		tally = Tally(N.r_[0, 1, 0, 1], 2)
		tally.score(N.r_[0, 2], N.r_[2., 4.])
		tally.score(N.r_[0], N.r_[2.])
		b = tally.batch(N.r_[1., 1.], (2,))
		N.testing.assert_allclose(b.flux, [8., 0.])
		# Y_s = N*X_s in the bin: bin 0 has [16, 0, 16, 0], mean 8, M2 = 4*64 = 256.
		N.testing.assert_allclose(b.mean, [8., 0.])
		N.testing.assert_allclose(b.M2, [256., 0.])
		self.assertEqual(b.n, 4)

def two_discs(r1=1., r2=.5, H=1.):
	emit = Surface(RoundPlateGM(r1), oc.LambertianReceiver(1.))
	engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[emit])]))
	sensor_surface = Surface(RoundPlateGM(r2), oc.Lambertian(), location=N.r_[0., 0., H])
	R1, R2 = r1/H, r2/H
	X = 1. + (1. + R2**2)/R1**2
	F12 = .5*(X - N.sqrt(X**2 - 4.*(R2/R1)**2))
	return engine, emit, sensor_surface, F12

class TestViewFactor(unittest.TestCase):
	def test_discs(self):
		"""Lambertian disc emitter to a coaxial disc: flux = M*A1*F12."""
		N.random.seed(2)
		engine, emit, sensor_surface, F12 = two_discs()
		em = SurfaceEmitter(emit, exitance=100.)
		sensor = SurfaceSensor(sensor_surface, 20000, side='back')
		for guide in (None, .5):
			def run():
				b = backward_trace(engine, sensor, [em], guide=guide)
				return b.flux.ravel(), b.n
			mean, ci = batches(run, 10)
			agree(self, mean, ci, 100.*N.pi*F12, 0.)

	def test_within_batch(self):
		"""Within-batch (merge) and between-batch intervals agree on an i.i.d. sensor."""
		N.random.seed(3)
		engine, emit, sensor_surface, F12 = two_discs()
		em = SurfaceEmitter(emit, exitance=100.)
		sensor = SurfaceSensor(sensor_surface, 20000, side='back')
		# Normal intervals, 40 batches: the between-batch error estimate is within ~11% (1 sigma).
		between, within = Estimator(relative_CI=False, student=False), Estimator(relative_CI=False, student=False)
		for _ in range(40):
			b = backward_trace(engine, sensor, [em])
			between.update(b.flux.ravel(), b.n)
			within.merge(b.mean, b.M2, b.n)
		N.testing.assert_allclose(within.mean, between.mean)
		N.testing.assert_allclose(within.get_CI(), between.get_CI(), rtol=.35)
		agree(self, within.mean, within.get_CI(), 100.*N.pi*F12, 0.)

	def test_forward_bundle(self):
		"""The emitter's forward rays give the same flux on the disc."""
		N.random.seed(4)
		engine, emit, sensor_surface, F12 = two_discs()
		em = SurfaceEmitter(emit, exitance=100.)
		bund = em.forward_bundle(200000)
		# Unbiased weights (exact density over tabulated one): the total is exact to ~1e-6.
		self.assertAlmostEqual(bund.get_energy().sum()/(100.*N.pi), 1., places=5)
		# Fraction of the rays crossing the sensor disc, by direct intersection.
		prm = sensor_surface.register_incoming(bund)
		hit = N.isfinite(prm)
		flux = bund.get_energy()[hit].sum()
		self.assertAlmostEqual(flux, 100.*N.pi*F12, delta=4.*N.sqrt(F12*(1 - F12)/2e5)*100.*N.pi)

def reflector_scene(reflector_optics):
	"""Small Lambertian lamp above a diffuse floor; receiver seeing the floor from above."""
	lamp = Surface(RoundPlateGM(.1), oc.LambertianReceiver(1.), location=N.r_[0., 0., 1.])
	floor = Surface(RectPlateGM(3., 3.), reflector_optics)
	receiver = Surface(RectPlateGM(.4, .4), oc.BiFacial(oc.LambertianReceiver(1.), oc.LambertianReceiver(1.)),
		location=N.r_[.8, 0., .5])
	asm = Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, floor, receiver)])
	return TracerEngine(asm), lamp, floor, receiver

class TestForwardBackward(unittest.TestCase):
	def forward(self, engine, source, receiver, n, n_batches):
		def run():
			engine._asm.reset_all_optics() if hasattr(engine._asm, 'reset_all_optics') else None
			for o in (receiver.get_optics_manager().OpticsCallable_back,):
				o.reset()
			engine.ray_tracer(source(n), reps=50, tree=False)
			absorbed = receiver.get_optics_manager().OpticsCallable_back.get_all_hits()[0]
			return N.sum(absorbed), n
		return batches(run, n_batches)

	def lamp_floor(self, floor_optics, adjoint=True, guide=None, **kw):
		engine, lamp, floor, receiver = reflector_scene(floor_optics)
		em = SurfaceEmitter(lamp, exitance=1000., side='back') # emits downwards
		fwd = self.forward(engine, lambda n: em.forward_bundle(n), receiver, 100000, 8)
		sensor = SurfaceSensor(receiver, 20000, side='back') # light from below
		def run():
			b = backward_trace(engine, sensor, [em], guide=guide, adjoint=adjoint, **kw)
			return b.flux.ravel(), b.n
		bwd = batches(run, 8)
		return fwd, bwd

	def test_lambertian_floor(self):
		N.random.seed(5)
		(f, cf), (b, cb) = self.lamp_floor(oc.Lambertian(.3), guide=.5)
		agree(self, f, cf, b, cb)

	def test_guiding_reduces_variance(self):
		N.random.seed(6)
		engine, lamp, floor, receiver = reflector_scene(oc.Lambertian(.3))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		sensor = SurfaceSensor(receiver, 20000, side='back')
		res = {}
		for guide in (None, .5):
			def run():
				b = backward_trace(engine, sensor, [em], guide=guide)
				return b.flux.ravel(), b.n
			res[guide] = batches(run, 8)
		agree(self, res[None][0], res[None][1], res[.5][0], res[.5][1])
		self.assertLess(res[.5][1][0], res[None][1][0]/2.)
		self.assertIsNone(floor.get_optics_manager().guide) # restored after the trace

	def test_adjoint_correction(self):
		"""Angle-dependent absorptance: forward and backward agree only with the adjoint correction."""
		N.random.seed(7)
		optics = oc.Lambertian(.95, ang_var='absorptance', IAM=(.15, 1.))
		(f, cf), (b, cb) = self.lamp_floor(optics, guide=.5)
		agree(self, f, cf, b, cb)
		N.random.seed(8)
		(f2, cf2), (b2, cb2) = self.lamp_floor(optics, adjoint=False, guide=.5)
		self.assertGreater(N.abs(f2 - b2)[0], 2.*N.hypot(cf2, cb2)[0])

	def test_dish(self):
		"""Directional emitter, parabolic dish focusing on a receiver: forward and backward agree."""
		N.random.seed(9)
		dish = Surface(ParabolicDishGM(2., 1.), oc.Reflective(.1))
		receiver = Surface(RectPlateGM(.15, .15), oc.BiFacial(oc.LambertianReceiver(1.), oc.LambertianReceiver(1.)),
			location=N.r_[0., 0., 1.])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (dish, receiver)]))
		em = DirectionalEmitter(N.r_[0., 0., -1.], 1000., half_angle=.03)
		aperture = Surface(RoundPlateGM(1.05), oc.Reflective(0.), location=N.r_[0., 0., 2.])
		f, cf = self.forward(engine, lambda n: em.forward_bundle(n, aperture), receiver, 100000, 8)
		sensor = SurfaceSensor(receiver, 50000, side='back')
		def run():
			b = backward_trace(engine, sensor, [em])
			return b.flux.ravel(), b.n
		b, cb = batches(run, 8)
		agree(self, f, cf, b, cb)
		self.assertGreater(f[0], 0.)

	def test_environment(self):
		"""Uniform environment of radiance L seen by an unobstructed disc: flux = pi*L*A."""
		N.random.seed(10)
		s = Surface(RoundPlateGM(1.), oc.LambertianReceiver(1.), location=N.r_[0., 0., 5.])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[Surface(RoundPlateGM(.01), oc.Reflective(1.))])]))
		b = backward_trace(engine, SurfaceSensor(s, 1000), [EnvironmentEmitter(2.)])
		self.assertAlmostEqual(b.flux[0], N.pi*2.*N.pi, places=6)

	def test_refractive_keeps_ids(self):
		"""sample_id survives refractive optics splitting rays."""
		N.random.seed(11)
		slab = Surface(RectPlateGM(2., 2.), oc.RefractiveHomogenous(1., 1.5, single_ray=False), location=N.r_[0., 0., .5])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[slab])]))
		s = Surface(RoundPlateGM(.2), oc.Reflective(0.))
		sensor = SurfaceSensor(s, 1000, ref_index=1.)
		b = backward_trace(engine, sensor, [EnvironmentEmitter(1.)])
		# Refraction and reflection split the energy without loss: flux = pi*L*A.
		self.assertAlmostEqual(b.flux[0], N.pi*N.pi*.04, places=6)

class TestNEE(unittest.TestCase):
	def plain_and(self, **kw):
		engine, lamp, floor, receiver = reflector_scene(oc.Lambertian(.3))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		sensor = SurfaceSensor(receiver, 20000, side='back')
		res = []
		for opts in ({}, kw):
			def run():
				b = backward_trace(engine, sensor, [em], **opts)
				return b.flux.ravel(), b.n
			res.append(batches(run, 8))
		return res

	def test_nee(self):
		"""NEE with MIS: same flux as plain paths, much lower variance."""
		N.random.seed(20)
		(a, ca), (b, cb) = self.plain_and(nee=True)
		agree(self, a, ca, b, cb)
		self.assertLess(cb[0], ca[0]/5.)

	def test_roulette(self):
		N.random.seed(21)
		(a, ca), (b, cb) = self.plain_and(nee=True, roulette=.2)
		agree(self, a, ca, b, cb)

	def test_nee_adjoint(self):
		"""NEE uses the adjoint BSDF: angle-dependent absorptance agrees with forward."""
		N.random.seed(22)
		(f, cf), (b, cb) = TestForwardBackward().lamp_floor(oc.Lambertian(.95, ang_var='absorptance', IAM=(.15, 1.)), nee=True)
		agree(self, f, cf, b, cb)

	def test_nee_directional_cone(self):
		"""Directional emitter with an angular extent, diffuse floor, receiver: forward and NEE agree."""
		N.random.seed(23)
		engine, lamp, floor, receiver = reflector_scene(oc.LambertianSpecular(.2, .3))
		em = DirectionalEmitter(N.r_[.2, 0., -1.], 1000., half_angle=.05)
		aperture = Surface(RectPlateGM(5., 5.), oc.Reflective(0.), location=N.r_[0., 0., 2.])
		f, cf = TestForwardBackward().forward(engine, lambda n: em.forward_bundle(n, aperture), receiver, 100000, 8)
		sensor = SurfaceSensor(receiver, 20000, side='back')
		def run():
			b = backward_trace(engine, sensor, [em], nee=True)
			return b.flux.ravel(), b.n
		b, cb = batches(run, 8)
		agree(self, f, cf, b, cb)

	def test_point_emitter(self):
		"""Isotropic point above a disc: flux = 2*pi*I*(1 - h/sqrt(h**2 + a**2))."""
		N.random.seed(24)
		I, h, a = 10., 1., .5
		disc = Surface(RoundPlateGM(a), oc.LambertianReceiver(1.))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[disc])]))
		pt = PointEmitter(N.r_[0., 0., h], intensity=I)
		def run():
			b = backward_trace(engine, SurfaceSensor(disc, 5000), [pt], nee=True)
			return b.flux.ravel(), b.n
		mean, ci = batches(run, 8)
		agree(self, mean, ci, 2.*N.pi*I*(1. - h/N.hypot(h, a)), 0.)
		# Without nee a delta emitter is never reached.
		with warnings.catch_warnings(record=True) as w:
			warnings.simplefilter('always')
			self.assertEqual(backward_trace(engine, SurfaceSensor(disc, 100), [pt]).flux[0], 0.)
			self.assertTrue(any('nee' in str(x.message) for x in w))

	def test_collimated(self):
		"""Collimated beam on a tilted disc: flux = E*A*cos, exactly."""
		disc = Surface(RoundPlateGM(.5), oc.LambertianReceiver(1.))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[disc])]))
		col = DirectionalEmitter(N.r_[0., N.sin(.3), -N.cos(.3)], 1000.)
		b = backward_trace(engine, SurfaceSensor(disc, 1000), [col], nee=True)
		self.assertAlmostEqual(b.flux[0], 1000.*N.pi*.25*N.cos(.3), places=8)

	def test_adapters(self):
		self.assertIsInstance(bsdf.adapter_for(oc.Reflective(.1)), bsdf.DeltaAdapter)
		self.assertIsInstance(bsdf.adapter_for(oc.Lambertian_IAM(.5, .2)), bsdf.LambertianAdapter)
		self.assertFalse(bsdf.adapter_for(oc.RefractiveHomogenous(1., 1.5)).nee)
		class MyDiffuse(oc.Lambertian):
			pass
		self.assertFalse(bsdf.adapter_for(MyDiffuse()).nee) # subclasses are not assumed
		register_adapter(MyDiffuse, bsdf.LambertianAdapter)
		self.assertTrue(bsdf.adapter_for(MyDiffuse()).nee)

class TestCameras(unittest.TestCase):
	def setUp(self):
		self.lamp = Surface(RoundPlateGM(.3), oc.LambertianReceiver(1.), location=N.r_[0., 0., .5])
		floor = Surface(RectPlateGM(4., 4.), oc.Lambertian(.4))
		self.engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[x]) for x in (self.lamp, floor)]))
		self.emitters = [SurfaceEmitter(self.lamp, radiance=50.), DirectionalEmitter(N.r_[0., 0., -1.], 100.)]

	def test_pinhole(self):
		N.random.seed(25)
		cam = PinholeCamera(N.r_[0., 0., 5.], N.r_[0., 0., 0.], up=(0., 1., 0.), height_angle=.8, resolution=(40, 30), spp=2)
		img = backward_trace(self.engine, cam, self.emitters, nee=True).radiance
		self.assertEqual(img.shape, (30, 40))
		self.assertAlmostEqual(img[15, 20], 50.) # the lamp, seen face on
		self.assertAlmostEqual(img[15, 12], .6*100./N.pi) # the floor, lit by the beam
		self.assertEqual(img[0, 0], 0.) # beyond the floor

	def test_orthographic(self):
		N.random.seed(26)
		cam = OrthographicCamera(N.r_[1., 0., 5.], N.r_[1., 0., 0.], height=2., up=(0., 1., 0.), resolution=(20, 20), spp=1)
		img = backward_trace(self.engine, cam, self.emitters, nee=True).radiance
		# Lamp edge at x = .3: the left columns (x < .3) see it, the others the floor.
		self.assertAlmostEqual(img[10, 0], 50.)
		N.testing.assert_allclose(img[:, 10:], .6*100./N.pi)

class TestSpectral(unittest.TestCase):
	def test_collimated_spectrum(self):
		"""Spectral flux = E*A*s(lambda) on the sensor grid; a grey emitter spreads like the sensor."""
		wl = N.linspace(400e-9, 800e-9, 5)
		s = N.r_[1., 2., 3., 2., 1.]
		disc = Surface(RoundPlateGM(.5), oc.LambertianReceiver(1.))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[disc])]))
		grid = N.linspace(400e-9, 800e-9, 9)
		col = DirectionalEmitter(N.r_[0., 0., -1.], 1000., spectrum=(wl, s))
		b = backward_trace(engine, SurfaceSensor(disc, 500, spectral_grid=grid), [col], nee=True)
		self.assertAlmostEqual(b.flux[0], 1000.*N.pi*.25)
		N.testing.assert_allclose(b.spectral[0], 1000.*N.pi*.25*N.interp(grid, wl, s)/N.trapezoid(s, wl))
		grey = DirectionalEmitter(N.r_[0., 0., -1.], 1000.)
		b = backward_trace(engine, SurfaceSensor(disc, 500, spectral_grid=grid), [grey], nee=True)
		N.testing.assert_allclose(b.spectral[0], 1000.*N.pi*.25/400e-9)

	def test_spectral_mirror(self):
		"""Light from a cone reflected by a mirror with spectral absorptance, onto a virtual sensor."""
		N.random.seed(27)
		wl = N.linspace(400e-9, 800e-9, 5)
		mirror = Surface(RectPlateGM(10., 10.), oc.Reflective_spectral(N.r_[.1, .5, .9, .5, .1], wl))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[mirror])]))
		sensor = SurfaceSensor(Surface(RoundPlateGM(.1), oc.Reflective(0.), location=N.r_[0., 0., 1.]), 50000,
			side='back', spectral_grid=N.linspace(400e-9, 800e-9, 3))
		col = DirectionalEmitter(N.r_[0., 0., -1.], 1000., half_angle=.2, spectrum=(wl, N.ones(5)))
		def run():
			return backward_trace(engine, sensor, [col]).spectral.ravel(), 50000
		mean, ci = batches(run, 8)
		agree(self, mean, ci, 1000.*N.pi*.01*N.r_[.9, .1, .9]/400e-9, 0.)

	def test_forward_spectrum(self):
		wl = N.linspace(400e-9, 800e-9, 5)
		col = DirectionalEmitter(N.r_[0., 0., -1.], 1000., spectrum=(wl, N.r_[1., 2., 3., 2., 1.]))
		aperture = Surface(RoundPlateGM(1.), oc.Reflective(0.), location=N.r_[0., 0., 1.])
		b = col.forward_bundle(100, aperture, spectral_grid=N.linspace(400e-9, 800e-9, 3))
		self.assertEqual(len(b.spectral_grid), 5) # refined with the emitter's wavelengths
		self.assertAlmostEqual(b.get_energy().sum(), 1000.*N.pi)

class TestForwardTarget(unittest.TestCase):
	def test_target_guiding(self):
		"""Forward rays guided at the diffuse floor towards the receiver: same flux, lower variance."""
		N.random.seed(28)
		res = []
		for guided in (False, True):
			floor_optics = oc.Lambertian(.3)
			engine, lamp, floor, receiver = reflector_scene(floor_optics)
			if guided:
				floor_optics.guide = Guide([Target(receiver)], .5)
			em = SurfaceEmitter(lamp, exitance=1000., side='back')
			res.append(TestForwardBackward().forward(engine, lambda n: em.forward_bundle(n), receiver, 20000, 8))
		agree(self, res[0][0], res[0][1], res[1][0], res[1][1])
		self.assertLess(res[1][1][0], res[0][1][0]*.75)

if __name__ == '__main__':
	unittest.main()
