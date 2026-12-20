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
from tracer import brdf
from tracer.backward.color import cie_xyz, srgb, xyz_image, xyz_to_rgb, encode, K_M
from tracer.sphere_surface import SphericalGM
from ray_trace_utils.estimator import Estimator, SequentialEstimator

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

	def test_exact_samplers(self):
		"""
		Geometries sampled exactly (directly or on their area element): the areas of closed forms,
		points on the surface, and their first and second moments those of a fine triangle mesh.
		"""
		from tracer.triangular_face import TriangularFace
		from tracer.paraboloid import HexagonalParabolicDishGM, RectangularParabolicDishGM, ParabolicTroughGM
		from tracer.ellipsoid import EllipsoidGM
		from tracer.quadratic_surface import RectFlatQuadricSurfaceGM
		from tracer.sphere_surface import CutSphereGM
		from tracer.boundary_shape import BoundarySphere
		f, R = 1., 1. # dish: z = r**2/(4 f)
		dish = 8.*N.pi*f**2/3.*((1. + R**2/(4.*f**2))**1.5 - 1.)
		k = 1. # trough z = x**2/(4*.5), half aperture 1: arc length of z = x**2/2 over [-1, 1]
		trough = (N.sqrt(1. + k**2) + N.arcsinh(k)/k)*3.
		e = N.sqrt(1. - .5**2) # prolate spheroid, semi axes .5, .5, 1
		spheroid = 2.*N.pi*.5**2*(1. + 1./(.5*e)*N.arcsin(e))
		from scipy.integrate import dblquad
		from tracer.area_sampling import gauss_legendre_area
		from tracer.boundary_shape import BoundaryPlane
		def graph_area(element, w, h): # independent quadrature of an area element over a rectangle
			return gauss_legendre_area(element, [(-w, w, lambda x: N.full(x.shape, -h), lambda x: N.full(x.shape, h))])
		def quadric_area(a, b, c, d, e):
			return graph_area(lambda x, y: N.sqrt(1. + (2*a*x + c*y + d)**2 + (2*b*y + c*x + e)**2), 1., .5)
		def dish_element(f):
			return lambda x, y: N.sqrt(1. + (x**2 + y**2)/(4.*f**2))
		ap = N.sqrt(3.)/2.
		hexagon = gauss_legendre_area(dish_element(.6), [(-ap, 0., lambda x: -(1. + x/N.sqrt(3.)), lambda x: 1. + x/N.sqrt(3.)),
			(0., ap, lambda x: -(1. - x/N.sqrt(3.)), lambda x: 1. - x/N.sqrt(3.))])
		band = dblquad(lambda phi, u: N.sqrt((1. - u**2)*.25*((2.*N.cos(phi))**2 + N.sin(phi)**2) + (2.*u)**2),
			-.4, 1., 0., 2.*N.pi, epsabs=0., epsrel=1e-13)[0] # semi-axes 1, 2, .5 cut at z = -.2, .5
		quadrics = [dict(a=.3, b=-.2, c=.4, d=.1, e=.2, f=.1), dict(a=.5, b=0., c=0., d=.2, e=.3, f=0.),
			dict(a=1., b=-1e-12, c=1e-9, d=3., e=2., f=0.), dict(a=.3, b=.2, c=.1, d=30., e=-20., f=0.),
			dict(a=0., b=0., c=0., d=.3, e=.4, f=1.)]
		cases = [(TriangularFace(N.array([[1., .2], [.3, 1.5], [0, 0]])), .72, 60),
			(ParabolicDishGM(2.*R, f), dish, 200), (HexagonalParabolicDishGM(2., 1e6), 1.5*N.sqrt(3.), 100),
			(HexagonalParabolicDishGM(2., .6), hexagon, 200),
			(RectangularParabolicDishGM(1.5, 2., .7), graph_area(dish_element(.7), .75, 1.), 200),
			(ParabolicTroughGM(2., .5, 3.), trough, 200),
			(EllipsoidGM(.5, .5, 1.), spheroid, 200), (EllipsoidGM(2., 2., 2.), 16.*N.pi, 100),
			(EllipsoidGM(1., 1., 1., zlim=[-.3, .5]), 2.*N.pi*.8, None),
			(EllipsoidGM(1., 2., .5, zlim=[-.2, .5]), band, None), # its mesh ignores truncations
			(EllipsoidGM(1., 2., .5, xlim=[-.5, .9], ylim=[-1., 1.5]), None, None)] + \
			[(RectFlatQuadricSurfaceGM(2., 1., **q), quadric_area(*(q[k] for k in 'abcde')), 200) for q in quadrics] + \
			[(CutSphereGM(1., BoundarySphere(N.r_[0., 0., .8], .9)), 2.*N.pi*(1. - (1. + .64 - .81)/1.6), None),
			(CutSphereGM(1., BoundaryPlane(N.r_[0., 0., .3])), 2.*N.pi*.7, None),
			(CutSphereGM(1., BoundaryBox([[-.5, -.6, -2.], [.7, .4, .5]])), None, None)]
		N.random.seed(3)
		n = 400000
		for g, area, res in cases:
			name = type(g).__name__
			g._working_frame = N.eye(4) # local = global, for the clips by bounding volume
			p, q, a = g.sample(n)
			if area is not None:
				self.assertAlmostEqual(a, area, delta=area*1e-12, msg=name)
				self.assertEqual(a, g.area())
			self.assertTrue(g._on_surface(p).all(), name)
			N.testing.assert_allclose(N.sum(q**2, axis=0), 1.)
			prm = g._intersect_local(p + 1e-3*q, -q)
			N.testing.assert_allclose(prm, 1e-3, atol=1e-6, err_msg=name)
			if res is None:
				continue
			x, y, z = g.mesh(res)
			P = N.stack((x, y, z))
			corners = P[:,:-1,:-1], P[:,1:,:-1], P[:,1:,1:], P[:,:-1,1:]
			total, m1, m2 = 0., 0., 0.
			for u, v, w in ((corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])):
				t = N.linalg.norm(N.cross(v - u, w - u, axis=0), axis=0)/2.
				total += t.sum()
				m1 = m1 + ((u + v + w)/3.*t).reshape(3, -1).sum(1)
				m2 = m2 + ((u**2 + v**2 + w**2 + u*v + v*w + w*u)/6.*t).reshape(3, -1).sum(1)
			self.assertAlmostEqual(a, total, delta=total*1e-3, msg=name)
			for m, mesh in ((p, m1/total), (p**2, m2/total)):
				dev = N.abs(m.mean(axis=1) - mesh)/N.maximum(m.std(axis=1)/N.sqrt(n), 1e-12)
				self.assertLess(dev.max(), 5., name)

	def test_cut_sphere_frame(self):
		"""
		A cut sphere's samples follow its surface frame: a BoundaryBox clips with the global box, so
		the kept part depends on the rotation; spherical and plane volumes move with the surface.
		"""
		from tracer.sphere_surface import CutSphereGM
		from tracer.boundary_shape import BoundarySphere, BoundaryPlane
		from tracer.spatial_geometry import general_axis_rotation
		rot = general_axis_rotation(N.r_[1., 2., .5]/N.linalg.norm([1., 2., .5]), .7)
		N.random.seed(4)
		for b in (BoundarySphere(N.r_[.3, -.2, .6], .9), BoundaryPlane(N.r_[0., 0., .3], rotation=general_axis_rotation(N.r_[1., 0., 0.], .4)),
				BoundaryBox([[-.5, -.6, -2.], [.7, .4, .5]])):
			s = Surface(CutSphereGM(1., b), oc.Reflective(0.), location=N.r_[1., 2., 3.], rotation=rot)
			p, _, a = s.sample(100000)
			local = N.dot(rot.T, p - N.c_[[1., 2., 3.]])
			self.assertTrue(s._geom._on_surface(local).all()) # by the trace's own clip, in this frame
			u = N.random.normal(size=(3, 1000000))
			u /= N.sqrt(N.sum(u**2, axis=0))
			frac = s._geom._on_surface(u).mean()
			self.assertAlmostEqual(a, 4.*N.pi*frac, delta=4.*N.pi*5.*N.sqrt(frac*(1. - frac)/1e6))

	def test_weighted_sampling(self):
		"""
		Geometries of estimated area sampled by importance on a covering parametrisation: the mean
		weight an unbiased area (against an independent estimate), the weights the inverse
		densities, 0 off the surface; geometries of exact area: uniform, weights the area.
		"""
		from tracer.sphere_surface import CutSphereGM, SphericalRectFacet
		from tracer.ellipsoid import EllipsoidGM
		from tracer.cylinder import RectCutCylinder
		from tracer.clipping import clipped, Disc
		N.random.seed(6)
		n = 200000
		sphere = lambda: Surface(SphericalGM(1.), oc.Reflective(0.)).get_geometry_manager()
		cases = [CutSphereGM(1., BoundaryBox([[-.5, -.6, -2.], [.7, .4, .5]])), SphericalRectFacet(1., .8, .6),
			EllipsoidGM(1., 2., .5, xlim=[-.5, .9], ylim=[-1., 1.5]), RectCutCylinder(2., 2., 1.6, 2.4),
			clipped(SphericalGM(1.), Disc(.5, (.2, .1)))]
		for g in cases:
			name = type(g).__name__
			g._working_frame = N.eye(4)
			self.assertFalse(g._area_is_exact(), name)
			p, q, w = g.sample_weighted(n)
			on = g._in_surface(p)
			N.testing.assert_array_equal(w > 0., on)
			N.testing.assert_allclose(g.density(p[:,on])*w[on], 1., rtol=1e-9, err_msg=name)
			N.testing.assert_allclose(N.sum(q**2, axis=0), 1.)
			# independent area: uniform points of the whole parent kept by the clips
			parent = g._sample_parent(2000000)
			ref = parent[2]*g._in_surface(parent[0]).mean()
			err = N.hypot(w.std()/N.sqrt(n), ref*N.sqrt(1./2e6))
			self.assertLess(abs(w.mean() - ref), 5.*err, name)
			self.assertLess(abs(g.area() - ref), 5.*err, name)
			self.assertGreater(on.mean(), .6, name) # the proposal follows the surface
		for g, area in ((SphericalGM(2.), 16.*N.pi), (RoundPlateGM(1., .5), N.pi*.75)):
			p, q, w = g.sample_weighted(1000)
			N.testing.assert_array_equal(w, area)
			N.testing.assert_allclose(g.density(p), 1./area)

	def test_weighted_sensor_and_emitter(self):
		"""
		A sphere clipped by a box (global, so in a rotated frame): as a sensor in a uniform
		environment it receives pi L A; as an emitter of exitance M inside an absorbing sphere it
		delivers M A, also with next-event estimation (densities of the clipped surface).
		"""
		from tracer.sphere_surface import CutSphereGM
		from tracer.spatial_geometry import general_axis_rotation
		rot = general_axis_rotation(N.r_[1., 2., .5]/N.linalg.norm([1., 2., .5]), .7)
		box = BoundaryBox([[-.5, -.6, -2.], [.7, .4, .5]])
		cut = lambda: Surface(CutSphereGM(1., box), oc.LambertianReceiver(1.), location=N.r_[.2, -.1, .3], rotation=rot)
		s = cut()
		g = s.get_geometry_manager()
		g._working_frame = s._temp_frame
		rng = N.random.default_rng(5)
		u = rng.normal(size=(3, 4000000))
		u /= N.sqrt(N.sum(u**2, axis=0))
		f = g._in_surface(u).mean()
		A, dA = 4.*N.pi*f, 4.*N.pi*N.sqrt(f*(1. - f)/4e6)
		def runs(trace, k=6):
			v = N.array([trace() for _ in range(k)])
			return v.mean(), v.std(ddof=1)/N.sqrt(k)
		N.random.seed(7)
		far = Surface(SphericalGM(.001), oc.Reflective(1.), location=N.r_[50., 0., 0.])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[far])]))
		m, e = runs(lambda: backward_trace(engine, SurfaceSensor(cut(), 50000), [EnvironmentEmitter(2.)]).flux[0]/(2.*N.pi))
		self.assertLess(abs(m - A), 5.*N.hypot(e, dA))
		for nee in (False, True):
			lamp, recv = cut(), Surface(SphericalGM(4.), oc.LambertianReceiver(1.))
			engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[lamp, recv])]))
			em = SurfaceEmitter(lamp, exitance=3.)
			m, e = runs(lambda: backward_trace(engine, SurfaceSensor(recv, 50000, side='back'), [em], nee=nee).flux[0]/3.)
			self.assertLess(abs(m - A), 5.*N.hypot(e, dA), msg='nee=%s' % nee)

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

	def test_unequal_batches(self):
		"""Batches of unequal sizes fixed in advance: unbiased mean, interval of the right width."""
		rng = N.random.default_rng(1)
		M = 20000 # independent quantities
		sizes = [10, 1000, 50, 200, 10, 500, 30, 100]
		est = Estimator(relative_CI=False)
		for n in sizes:
			est.update(rng.exponential(size=(n, M)).mean(axis=0), n)
		self.assertLess(abs(N.mean(est.mean) - 1.), 4.*N.std(est.mean)/N.sqrt(M))
		true_se = 1./N.sqrt(sum(sizes))
		factor = student_t.ppf(1. - (1. - erf(3./sqrt(2.)))/2., len(sizes) - 1)
		self.assertAlmostEqual(N.median(est.get_CI())/factor/true_se, 1., delta=.06)
		cover = N.mean(N.abs(est.mean - 1.) <= est.get_CI())
		self.assertGreater(cover, .99)
		with self.assertRaises(ValueError):
			est.update(N.zeros(M), N.ones(M))
		with self.assertRaises(ValueError):
			est.merge(N.zeros(M), N.zeros(M), 5)

	def test_sequential(self):
		"""Sizes replanned after every batch from the intervals, per quantity: unbiased, weights sum to 1;
		the same as size weights when the plan holds."""
		rng = N.random.default_rng(2)
		M, B = 20000, 8
		def rays(n): # mild fireflies: 1 ray in 20 worth 10, mean .975
			r = N.where(rng.uniform(size=(int(n.max()), M)) < 1/20., 10., .5)
			return (r*(N.arange(int(n.max()))[:,None] < n[None,:])).sum(axis=0)/n
		mu = .975
		seq, naive = SequentialEstimator(relative_CI=False), Estimator(relative_CI=False)
		n = N.full(M, 10)
		xs, ns = [], []
		for b in range(B):
			seq.weight(n, 210.*(B - 1 - b))
			x = rays(n)
			seq.update(x)
			xs.append(x); ns.append(n)
			if b >= 1: # replan: rays in proportion to the interval width
				ci = N.array(xs).std(axis=0, ddof=1)
				n = N.clip(N.round(10 + 200*ci/ci.mean()), 10, 1000).astype(int)
		self.assertTrue(seq.complete)
		self.assertLess(abs(N.mean(seq.mean) - mu), 4.*N.std(seq.mean)/N.sqrt(M))
		w = (N.array(ns)*N.array(xs)).sum(axis=0)/N.array(ns).sum(axis=0) # size weights: biased
		self.assertGreater(abs(N.mean(w) - mu), 10.*N.std(w)/N.sqrt(M))
		cover = N.mean(N.abs(seq.mean - mu) <= seq.get_CI())
		self.assertGreater(cover, .97)
		# a plan that holds (sizes fixed in advance): the same estimate as size weights
		sizes = [10, 1000, 50, 200]
		seq2, size = SequentialEstimator(relative_CI=False), Estimator(relative_CI=False)
		for k, m in enumerate(sizes):
			seq2.weight(m, sum(sizes[k + 1:]))
			x = rng.exponential(size=(m, 50)).mean(axis=0)
			seq2.update(x)
			size.update(x, m)
		N.testing.assert_allclose(seq2.mean, size.mean)
		N.testing.assert_allclose(seq2.get_CI(), size.get_CI())
		with self.assertRaises(ValueError):
			SequentialEstimator().update(N.zeros(3))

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

	def test_cook_torrance_floor(self):
		"""Rough metal floor (Cook-Torrance), BSDF sampling only: forward and backward agree."""
		N.random.seed(37)
		(f, cf), (b, cb) = self.lamp_floor(oc.CookTorrance(m=.5+3j, alpha=.4))
		self.assertGreater(f, 0.)
		agree(self, f, cf, b, cb)

	def brdf_floors(self):
		ti, tr, ph = N.radians(N.arange(0., 91., 10.)), N.linspace(0., N.pi/2., 19), N.linspace(0., N.pi, 13)
		ct = brdf.CookTorranceBRDF(m=.5+3j, alpha=.4, R_lam=.1)
		lobe = N.full((3, 90, 90, 180), 300.)
		lobe[:, :12] = 6000. # peak about the specular direction
		return {
			'Cook-Torrance': oc.CookTorrance(m=.5+3j, alpha=.4, R_lam=.1),
			'Cook-Torrance alpha(theta_i)': oc.CookTorrance(m=.5+3j, alpha=lambda t: .1 + .25*t),
			'table, other theta_i grid': oc.TabulatedBRDF(table=brdf.BRDFTable.from_model(ct, ti[::2], tr, ph)),
			'table, nodes': oc.TabulatedBRDF(table=brdf.BRDFTable.from_model(ct, ti, tr, ph, interpolation='nodes')),
			'MERL sampler': oc.TabulatedBRDF(table=brdf.MERLSampler(data=lobe, theta_i_step=N.radians(5.))),
			'BSDF table': oc.TabulatedBSDF(table=brdf.BSDFTable.from_model(brdf.RoughDielectricBSDF(1., 1.5, .3), ti, tr, ph)),
		}

	def test_brdf_nee(self):
		"""BRDFs with next-event estimation: forward and backward agree."""
		N.random.seed(38)
		for name, optics in self.brdf_floors().items():
			with self.subTest(name):
				(f, cf), (b, cb) = self.lamp_floor(optics, nee=True)
				self.assertGreater(f, 0.)
				agree(self, f, cf, b, cb)

	def test_non_reciprocal_optics(self):
		"""
		SemiDiffuse and specularity tables (the incidence angle chooses between diffuse and specular):
		backward rays sampled from the physical BRDF agree with forward ones (20-30% off before).
		"""
		from tracer import reflectance as rf
		N.random.seed(43)
		table = N.r_[0., .2, .9, 1.], N.r_[0., .5, 1., N.pi/2.]
		for name, optics in (
				('SemiLambertian', oc.SemiLambertian(.3, N.radians(40.))),
				('SemiDiffuse with a cone', oc.Reflector(.3, rf.SemiDiffuse(N.radians(40.), N.radians(60.)))),
				('specularity table', oc.LambertianSpecular(.3, table[0], thetas=table[1]))):
			for nee in (False, True):
				with self.subTest(name, nee=nee):
					with warnings.catch_warnings():
						warnings.simplefilter('error') # no non-reciprocity warning any more
						(f, cf), (b, cb) = self.lamp_floor(optics, nee=nee)
					agree(self, f, cf, b, cb)

	def test_brdf_nee_reduces_variance(self):
		N.random.seed(39)
		engine, lamp, floor, receiver = reflector_scene(oc.CookTorrance(m=.5+3j, alpha=.4, R_lam=.1))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		sensor = SurfaceSensor(receiver, 20000, side='back')
		res = {}
		for nee in (False, True):
			def run():
				b = backward_trace(engine, sensor, [em], nee=nee)
				return b.flux.ravel(), b.n
			res[nee] = batches(run, 8)
		agree(self, res[False][0], res[False][1], res[True][0], res[True][1])
		self.assertLess(res[True][1][0], res[False][1][0]/5.)

	def test_brdf_reciprocity(self):
		"""Known reciprocal BRDFs keep their weights; the others get f(w, -d)/f(-d, w)."""
		ti, tr, ph = N.linspace(0., N.pi/2., 7), N.linspace(0., N.pi/2., 7), N.linspace(0., N.pi, 7)
		ct = brdf.CookTorranceBRDF(m=.5+3j, alpha=.3)
		self.assertTrue(bsdf.reciprocal(ct))
		self.assertFalse(bsdf.reciprocal(brdf.CookTorranceBRDF(m=.5+3j, alpha=lambda t: .1 + t)))
		self.assertTrue(bsdf.reciprocal(brdf.BRDFTable.from_model(ct, ti, tr, ph)))
		self.assertFalse(bsdf.reciprocal(brdf.BRDFTable.from_model(ct, ti[::2], tr, ph)))
		self.assertTrue(bsdf.reciprocal(brdf.BRDFTable.from_model(ct, ti[::2], tr, ph, exact_weights=True)))
		a = bsdf.adapter_for(oc.CookTorrance(m=.5+3j, alpha=lambda t: .1 + .3*t))
		d = N.array([[.6, -.3], [0., .4], [-.8, -N.sqrt(1. - .25)]])
		d = d/N.sqrt(N.sum(d**2, axis=0))
		w = N.array([[-.2, .5], [.1, -.2], [N.sqrt(.95), N.sqrt(.71)]])
		n = N.tile(N.c_[[0., 0., 1.]], (1, 2))
		f = lambda din, dout: a._brdf_value(din, dout, n, None)
		N.testing.assert_allclose(a.adjoint_ratio(d, w, n), f(-w, -d)/f(d, w))
		self.assertEqual(bsdf.adapter_for(oc.CookTorrance(m=.5+3j, alpha=.3)).adjoint_ratio(d, w, n), 1.)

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
		faces = [Surface(RectPlateGM(2000., 2000.), oc.RefractiveHomogenous(1., 1.5, single_ray=False), location=N.r_[0., 0., z])
			for z in (.5, .6)]
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=faces)]))
		s = Surface(RoundPlateGM(.2), oc.Reflective(0.))
		sensor = SurfaceSensor(s, 1000, ref_index=1.)
		b = backward_trace(engine, sensor, [EnvironmentEmitter(1.)])
		# A slab in air: refraction and reflection split the energy without loss, flux = pi*L*A.
		self.assertAlmostEqual(b.flux[0], N.pi*N.pi*.04, places=5)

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

class TestNEEAccel(unittest.TestCase):
	def test_kd_tree_shadow_rays(self):
		"""Shadow rays through the engine's Kd-tree: the same scores as testing every surface."""
		objs = []
		lamp = Surface(RoundPlateGM(.3), oc.LambertianReceiver(1.), location=N.r_[0., 0., 3.])
		floor = Surface(RectPlateGM(12., 12.), oc.Lambertian(.4))
		receiver = Surface(RectPlateGM(.5, .5), oc.LambertianReceiver(1.), location=N.r_[1., .5, 2.])
		objs = [AssembledObject(surfs=[s]) for s in (lamp, floor, receiver)]
		for x in N.linspace(-2., 2., 5):
			for y in N.linspace(-2., 2., 5):
				p = Surface(RectPlateGM(.6, .6), oc.Lambertian(.5), location=N.r_[x, y, 1.])
				objs.append(AssembledObject(surfs=[p], bounds=[BoundaryBox(N.array([[x-.31, y-.31, .99], [x+.31, y+.31, 1.01]]))]))
		engine = TracerEngine(Assembly(objects=objs))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		res = []
		for accel in (False, True):
			N.random.seed(44)
			b = backward_trace(engine, SurfaceSensor(receiver, 3000, side='back'), [em], nee=True, accel=accel, reps=10)
			res.append(b.flux)
		self.assertGreater(res[0][0], 0.)
		N.testing.assert_allclose(res[1], res[0], rtol=1e-12)

class TestOneSided(unittest.TestCase):
	def test_one_sided_nee(self):
		"""A one-sided floor reflects no light on its back side, with or without NEE."""
		from tracer.reflectance import Diffuse
		N.random.seed(41)
		for z, side, expect_zero in ((-1., 'front', True), (1., 'back', False)):
			lamp = Surface(RoundPlateGM(.1), oc.LambertianReceiver(1.), location=N.r_[0., 0., z])
			floor = Surface(RectPlateGM(3., 3.), oc.Reflector(.3, Diffuse(), one_sided=True))
			receiver = Surface(RectPlateGM(.4, .4), oc.LambertianReceiver(1.), location=N.r_[.8, 0., z/2.])
			engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, floor, receiver)]))
			em = SurfaceEmitter(lamp, exitance=1000., side='front' if z < 0. else 'back')
			res = {}
			for nee in (False, True):
				sensor = SurfaceSensor(receiver, 20000, side=side)
				res[nee] = batches(lambda: (backward_trace(engine, sensor, [em], nee=nee).flux.ravel(), 20000), 4)
			if expect_zero:
				self.assertEqual(res[True][0][0], 0.)
				self.assertEqual(res[False][0][0], 0.)
			else:
				self.assertGreater(res[True][0][0], 0.)
				agree(self, res[False][0], res[False][1], res[True][0], res[True][1])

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

class TestRefraction(unittest.TestCase):
	def test_rough_glass_nee(self):
		"""Lamp in air above a rough glass interface, receiver in the glass: forward and backward agree."""
		n = 1.5
		lamp = Surface(RoundPlateGM(.2), oc.LambertianReceiver(1.), location=N.r_[0., 0., .5])
		interface = Surface(RectPlateGM(4., 4.), oc.RoughRefractiveHomogenous(1., n, .3))
		receiver = Surface(RectPlateGM(.3, .3), oc.LambertianReceiver(1.), location=N.r_[.4, 0., -.3])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, interface, receiver)]))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		def fwd():
			receiver.get_optics_manager().reset()
			b = em.forward_bundle(100000)
			b.set_ref_index(N.ones(b.get_num_rays()))
			engine.ray_tracer(b, reps=50, tree=False)
			return N.r_[N.sum(receiver.get_optics_manager().get_all_hits()[0])], 100000
		N.random.seed(42)
		f, cf = batches(fwd, 8)
		sensor = SurfaceSensor(receiver, 20000, ref_index=n)
		b, cb = batches(lambda: (backward_trace(engine, sensor, [em], nee=True).flux.ravel(), 20000), 8)
		agree(self, f, cf, b, cb)

	def test_sky_into_glass(self):
		"""
		Sensor in glass (n) under a flat interface, uniform sky of radiance L: by conservation of
		L/n**2 (etendue), E = 2*pi*L*int(T(u)*u du), T the Fresnel transmittance from air.
		Without the (n_sensor/n_emitter)**2 factor the result would be n**2 times lower.
		"""
		N.random.seed(29)
		n, L = 1.5, 100.
		u = N.linspace(0., 1., 200001)
		st = N.sqrt(1. - u**2)/n
		ct = N.sqrt(1. - st**2)
		T = 1. - (((u - n*ct)/(u + n*ct))**2 + ((ct - n*u)/(ct + n*u))**2)/2.
		ref = 2.*N.pi*L*N.trapezoid(T*u, u)
		interface = Surface(RectPlateGM(2000., 2000.), oc.RefractiveHomogenous(1., n), location=N.r_[0., 0., .1])
		floor = Surface(RectPlateGM(2000., 2000.), oc.LambertianReceiver(1.), location=N.r_[0., 0., -.01])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[interface, floor])]))
		sensor = SurfaceSensor(Surface(RoundPlateGM(.05), oc.Reflective(0.)), 10000, ref_index=n)
		def run():
			return backward_trace(engine, sensor, [EnvironmentEmitter(L)], reps=50).irradiance.ravel(), 10000
		mean, ci = batches(run, 8)
		agree(self, mean, ci, ref, 0.)

class TestColor(unittest.TestCase):
	def test_matching_functions(self):
		"""The CIE 1931 functions all integrate to 106.857 nm: equal-energy white at x = y = 1/3."""
		wl = N.linspace(360e-9, 830e-9, 4701)
		integrals = N.trapezoid(cie_xyz(wl), wl*1e9, axis=1)
		N.testing.assert_allclose(integrals, 106.857, rtol=2e-3)
		N.testing.assert_allclose(integrals[:2]/integrals.sum(), 1./3., atol=1e-3)

	def test_srgb(self):
		N.testing.assert_allclose(srgb(N.linalg.solve(color_matrix(), N.ones(3)), exposure=1.), 1., atol=1e-3)
		for nm, channel in ((460, 2), (530, 1), (610, 0)):
			linear = N.dot(color_matrix(), cie_xyz(nm*1e-9))
			self.assertEqual(N.argmax(linear), channel)

	def test_spectral_camera(self):
		"""A camera filled by a red emitter: luminance Y = 683*L*int(s*y), red image."""
		wl = N.linspace(380e-9, 780e-9, 41)
		s = N.exp(-.5*((wl - 615e-9)/15e-9)**2)
		lamp = Surface(RoundPlateGM(10.), oc.LambertianReceiver(1.))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[lamp])]))
		em = SurfaceEmitter(lamp, radiance=5., spectrum=(wl, s))
		cam = PinholeCamera(N.r_[0., 0., 1.], N.r_[0., 0., 0.], up=(0., 1., 0.), resolution=(4, 3), spp=1, spectral_grid=wl)
		xyz = xyz_image(backward_trace(engine, cam, [em]))
		Y = 683.*5.*N.trapezoid(s*cie_xyz(wl)[1], wl)/N.trapezoid(s, wl)
		N.testing.assert_allclose(xyz[..., 1], Y, rtol=1e-9)
		rgb = srgb(xyz)
		self.assertTrue(N.all(rgb[..., 0] > .9) and N.all(rgb[..., 1:] < .5))

def color_matrix():
	from tracer.backward.color import XYZ_TO_SRGB
	return XYZ_TO_SRGB

class TestRenderReferences(unittest.TestCase):
	"""
	Rendered images against analytic references (Smits and Jensen, "Global illumination test
	scenes", Univ. of Utah UUCS-00-013, 2000; Szirmay-Kalos et al., "Testing Monte-Carlo global
	illumination methods with analytically computable scenes", WSCG 2001).
	"""
	def pixel_reference(self, cam, value, sub=6):
		"""Pixel averages of value(origins, directions) over a sub by sub grid, and whether all the
		sub-samples of a pixel see the same class (value returns (radiance, class))."""
		W, H = cam.resolution
		f, r, u = cam._frame()
		x = (N.arange(W*sub) + .5)/(W*sub)*2. - 1.
		y = 1. - (N.arange(H*sub) + .5)/(H*sub)*2.
		X, Y = N.meshgrid(x, y)
		L, cls = value(*cam._rays(X.ravel(), Y.ravel(), f, r, u))
		L, cls = L.reshape(H, sub, W, sub), cls.reshape(H, sub, W, sub)
		return L.mean(axis=(1, 3)), N.where(cls.min(axis=(1, 3)) == cls.max(axis=(1, 3)), cls[:, 0, :, 0], -1)

	def render(self, engine, cam, emitters, n_batches, **kw):
		est = Estimator(relative_CI=False)
		for _ in range(n_batches):
			b = backward_trace(engine, cam, emitters, **kw)
			est.update(b.radiance.ravel(), b.n)
		H, W = b.radiance.shape
		return est.mean.reshape(H, W), est.get_CI().reshape(H, W)

	def check(self, image, ci, ref, pixels):
		z = (image - ref)[pixels]/(ci[pixels]/3. + 1e-300)
		self.assertLess(N.mean(N.abs(z) > 3.), .02) # 3-sigma equivalent CIs: ~0.3% expected
		self.assertAlmostEqual(image[pixels].sum()/ref[pixels].sum(), 1., delta=.01)

	def test_integrating_sphere(self):
		"""
		Inside a Lambertian sphere of reflectance rho, the irradiance anywhere on the wall is the mean
		exitance B, whatever its distribution: with a cap of area fraction a emitting L_e, B = pi*L_e*a/
		(1 - rho). The wall is seen with radiance rho*B/pi, the cap with L_e + rho*B/pi.
		"""
		R, h, rho, Le = 1., .6, .6, 10.
		class Cap(SphericalGM):
			def _inside_local(self, c):
				return c[:, 2] <= -h
			def area(self):
				return 2.*N.pi*R*(R - h)
		class Wall(SphericalGM):
			def _inside_local(self, c):
				return c[:, 2] > -h
			def area(self):
				return 2.*N.pi*R*(R + h)
		cap, wall = Surface(Cap(R), oc.Lambertian(1. - rho)), Surface(Wall(R), oc.Lambertian(1. - rho))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[cap, wall])]))
		emitters = [SurfaceEmitter(cap, radiance=Le, side='back')]
		Lw = rho*Le*(R - h)/(2.*R)/(1. - rho)
		cam = PinholeCamera(N.r_[0., 0., 0.], N.r_[0., .6, -1.], up=(0., 1., 0.), height_angle=1.6, resolution=(32, 24), spp=4)
		ref, cls = self.pixel_reference(cam, lambda o, d: (N.where(d[2] <= -h, Le + Lw, Lw), (d[2] <= -h).astype(int)))
		pixels = cls >= 0
		self.assertTrue(N.any(cls == 0) and N.any(cls == 1))
		N.random.seed(30)
		plain = self.render(engine, cam, emitters, 6, reps=200)
		self.check(plain[0], plain[1], ref, pixels)
		nee = self.render(engine, cam, emitters, 6, reps=200, nee=True, roulette=.1)
		self.check(nee[0], nee[1], ref, pixels)
		self.assertLess(N.median(nee[1][cls == 0]), N.median(plain[1][cls == 0])/3.)

	def test_polygon_light(self):
		"""
		A floor lit by a rectangular emitter (black on its back): the irradiance is given exactly by
		Lambert's polygon formula E = L/2*sum(theta_i*n.g_i), the floor radiance is rho*E/pi.
		"""
		a, b, z, Le, rho = .4, .25, 1., 20., .5
		corners = [N.r_[-a, -b, z], N.r_[a, -b, z], N.r_[a, b, z], N.r_[-a, b, z]]
		def irradiance(points):
			E = N.zeros(points.shape[1])
			for k in range(4):
				r1 = corners[k][:, None] - points
				r2 = corners[(k + 1) % 4][:, None] - points
				r1 /= N.sqrt(N.sum(r1**2, axis=0))
				r2 /= N.sqrt(N.sum(r2**2, axis=0))
				g = N.cross(r1.T, r2.T).T
				E += N.arccos(N.clip(N.sum(r1*r2, axis=0), -1., 1.))*g[2]/N.sqrt(N.sum(g**2, axis=0))
			return Le*N.abs(E)/2.
		self.assertAlmostEqual(irradiance(N.c_[[0., 0., z - 1e-7]])[0], N.pi*Le, places=4)
		lamp = Surface(RectPlateGM(2.*a, 2.*b), oc.LambertianReceiver(1.), location=N.r_[0., 0., z])
		floor = Surface(RectPlateGM(6., 6.), oc.Lambertian(1. - rho))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[lamp, floor])]))
		emitters = [SurfaceEmitter(lamp, radiance=Le, side='back')]
		cam = PinholeCamera(N.r_[2., -2., .8], N.r_[0., 0., .45], resolution=(40, 30), height_angle=1., spp=16)
		def value(o, d):
			with N.errstate(divide='ignore', invalid='ignore'):
				t_lamp, t_floor = (z - o[2])/d[2], -o[2]/d[2]
			p_lamp, p_floor = o + t_lamp*d, o + t_floor*d
			on_lamp = (t_lamp > 0.) & (N.abs(p_lamp[0]) <= a) & (N.abs(p_lamp[1]) <= b)
			on_floor = (t_floor > 0.) & N.all(N.abs(p_floor[:2]) <= 3., axis=0) & ~on_lamp
			L = N.where(on_lamp, Le, 0.)
			L[on_floor] = rho/N.pi*irradiance(p_floor[:, on_floor])
			return L, N.where(on_lamp, 1, N.where(on_floor, 2, 0))
		ref, cls = self.pixel_reference(cam, value)
		N.random.seed(31)
		image, ci = self.render(engine, cam, emitters, 6, nee=True)
		self.check(image, ci, ref, cls == 2)
		# Background (away from features thinner than the reference sub-grid): nothing seen.
		bg = N.pad(cls == 0, 1, constant_values=True)
		bg = N.all([bg[1+i:bg.shape[0]-1+i, 1+j:bg.shape[1]-1+j] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
		self.assertTrue(bg.sum() > 100)
		N.testing.assert_array_equal(image[bg], 0.)

class TestColorRender(unittest.TestCase):
	def test_coloured_integrating_sphere(self):
		"""
		Integrating sphere with spectral wall reflectance rho(lambda) and a cap emitting L_e*s(lambda):
		the wall radiance is L_e*s*a*rho/(1 - rho) at each wavelength (interreflections saturate the
		colour). The linear RGB of the batches, averaged with uncertainties, agrees with its colour.
		"""
		R, h, Le = 1., .6, 10.
		class Cap(SphericalGM):
			def _inside_local(self, c):
				return c[:, 2] <= -h
			def area(self):
				return 2.*N.pi*R*(R - h)
		class Wall(SphericalGM):
			def _inside_local(self, c):
				return c[:, 2] > -h
			def area(self):
				return 2.*N.pi*R*(R + h)
		wl = N.linspace(380e-9, 780e-9, 41)
		rho = .15 + .7/(1. + N.exp(-(wl - 560e-9)/20e-9)) # reflects the red
		def optics():
			return oc.Lambertian_directional_axisymmetric_piecewise_spectral(N.r_[0., N.pi/2.], N.vstack([1. - rho]*2), wl)
		cap, wall = Surface(Cap(R), optics()), Surface(Wall(R), optics())
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[cap, wall])]))
		em = SurfaceEmitter(cap, radiance=Le, side='back', spectrum=(wl, N.ones(len(wl))))
		Lw = Le/(wl[-1] - wl[0])*(R - h)/(2.*R)*rho/(1. - rho)
		ref = xyz_to_rgb(K_M*N.trapezoid(Lw*cie_xyz(wl), wl, axis=1))
		# Looking up: only the wall is seen.
		cam = PinholeCamera(N.r_[0., 0., 0.], N.r_[0., 0., 1.], up=(0., 1., 0.), height_angle=1., resolution=(16, 12),
			spp=4, spectral_grid=wl)
		N.random.seed(33)
		cis = []
		for kw in ({'roulette': .1}, {'nee': True, 'roulette': .1}): # NEE with the spectral reflectance of the walls
			est = Estimator(relative_CI=False)
			for _ in range(8):
				b = backward_trace(engine, cam, [em], reps=300, **kw)
				self.assertEqual(b.rgb.shape, (12, 16, 3))
				N.testing.assert_allclose(b.rgb.reshape(-1, 3).mean(axis=0), xyz_to_rgb(xyz_image(b).reshape(-1, 3).mean(axis=0)))
				est.update(b.rgb.reshape(-1, 3).mean(axis=0), b.n)
			agree(self, est.mean, est.get_CI(), ref, 0.)
			cis.append(est.get_CI())
		self.assertLess(cis[1][0], cis[0][0]/2.)
		self.assertGreater(ref[0], 5.*ref[1]) # saturated red-orange
		display = encode(est.mean[None, :])
		self.assertTrue(N.all((display >= 0.) & (display <= 1.)))

	def test_color_only(self):
		"""color_only=True: the XYZ accumulated during the trace equal those of the full spectra, same paths."""
		wl = N.linspace(380e-9, 780e-9, 41)
		walls = oc.Lambertian_directional_axisymmetric_piecewise_spectral(N.r_[0., N.pi/2.],
			N.vstack([.3 + .5*(wl > 550e-9)]*2), wl)
		floor = Surface(RectPlateGM(4., 4.), walls)
		lamp = Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(1.), location=N.r_[0., 0., 1.])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[floor, lamp])]))
		em = SurfaceEmitter(lamp, radiance=10., side='back', spectrum=(wl, 1. + (wl - 380e-9)/400e-9))
		def render(color_only):
			cam = PinholeCamera(N.r_[0., -2., .8], N.r_[0., 0., 0.], height_angle=1., resolution=(12, 8), spp=4,
				spectral_grid=wl, color_only=color_only)
			N.random.seed(36)
			return backward_trace(engine, cam, [em], reps=20, nee=True)
		full, colour = render(False), render(True)
		self.assertIsNone(colour.spectral)
		self.assertEqual(colour.xyz.shape, (8, 12, 3))
		N.testing.assert_allclose(colour.xyz, full.xyz, rtol=1e-10, atol=1e-12*full.xyz.max())
		N.testing.assert_allclose(colour.rgb, full.rgb, rtol=1e-10, atol=1e-12*N.abs(full.rgb).max())
		N.testing.assert_allclose(xyz_image(colour), full.xyz, rtol=1e-10, atol=1e-12*full.xyz.max())
		N.testing.assert_array_equal(colour.values, full.values)
		with self.assertRaises(ValueError):
			PinholeCamera(N.r_[0., -2., .8], N.r_[0., 0., 0.], color_only=True)

class TestSinglePrecision(unittest.TestCase):
	def test_float32_spectra(self):
		"""Single-precision spectra: the same results to rounding; the spectra stay float32."""
		from tracer.ray_bundle import concatenate_rays
		wl = N.linspace(400e-9, 700e-9, 7)
		rho = N.linspace(.2, .8, 7)
		floor = oc.Lambertian_directional_axisymmetric_piecewise_spectral(N.r_[0., N.pi/2.], N.vstack([1. - rho]*2), wl)
		engine, lamp, f, receiver = reflector_scene(floor)
		em = SurfaceEmitter(lamp, exitance=1000., side='back', spectrum=(wl, N.ones(7)))
		res = {}
		for dtype in (float, N.float32):
			N.random.seed(45)
			res[dtype] = backward_trace(engine, SurfaceSensor(receiver, 5000, side='back', spectral_grid=wl,
				spectra_dtype=dtype), [em], nee=True)
		N.testing.assert_allclose(res[N.float32].spectral, res[float].spectral, rtol=1e-5)
		# dtype kept through inherit, set_spectra and joining bundles on different grids
		b = SurfaceSensor(receiver, 10, spectral_grid=wl, spectra_dtype=N.float32).generate().bundle
		self.assertEqual(b.get_spectra().dtype, N.float32)
		c = b.inherit(N.arange(5), spectra=b.get_spectra()[:,:5]*2.)
		self.assertEqual(c.get_spectra().dtype, N.float32)
		c.set_spectra(c.get_spectra()*N.ones(5))
		self.assertEqual(c.get_spectra().dtype, N.float32)
		d = SurfaceSensor(receiver, 3, spectral_grid=N.linspace(400e-9, 700e-9, 4)).generate().bundle
		self.assertEqual(concatenate_rays([b, d]).get_spectra().dtype, N.float32)

class TestCaustics(unittest.TestCase):
	"""Caustic split: light tracing to the camera, photons for caustics seen through delta surfaces."""
	def mirror_scene(self):
		"""Lamp, vertical mirror at x = 1 (R = 0.9), Lambertian floor: the caustic is the floor lit by the
		lamp's mirror image."""
		from tracer.spatial_geometry import roty
		lamp = Surface(RoundPlateGM(.2), oc.LambertianReceiver(1.), location=N.r_[.5, 0., 1.])
		floor = Surface(RectPlateGM(2., 2.), oc.Lambertian(.3))
		mirror = Surface(RectPlateGM(6., 6.), oc.Reflective(.1), location=N.r_[1., 0., 0.], rotation=roty(-N.pi/2.)[:3,:3])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, floor, mirror)]))
		return engine, floor, SurfaceEmitter(lamp, exitance=1000., side='back')

	def virtual_lamp_image(self, cam):
		"""Exact reference: the floor lit directly by the mirrored lamp (exitance x 0.9), NEE with MIS."""
		lamp = Surface(RoundPlateGM(.2), oc.LambertianReceiver(1.), location=N.r_[1.5, 0., 1.])
		floor = Surface(RectPlateGM(2., 2.), oc.Lambertian(.3))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, floor)]))
		em = SurfaceEmitter(lamp, exitance=900., side='back')
		N.random.seed(46)
		return N.mean([backward_trace(engine, cam, [em], nee=True, reps=2).values for k in range(3)], axis=0)

	def test_states(self):
		from tracer.backward import caustics as C
		s = N.array([C.START, C.START, C.PRE, C.PRE, C.DIRECT_C, C.DIRECT_C, C.CAUSTIC_C, C.CAUSTIC_C,
			C.DIRECT_M, C.DIRECT_M, C.CAUSTIC_M, C.CAUSTIC_M])
		delta = N.tile([True, False], 6)
		N.testing.assert_array_equal(C.next_state(s, delta), [C.PRE, C.DIRECT_C, C.PRE, C.DIRECT_M, C.CAUSTIC_C,
			C.DIRECT_C, C.CAUSTIC_C, C.DIRECT_C, C.CAUSTIC_M, C.DIRECT_M, C.CAUSTIC_M, C.DIRECT_M])
		every = N.arange(7)
		N.testing.assert_array_equal(C.Split().dropped(every), every == C.CAUSTIC_C)
		N.testing.assert_array_equal(C.Split(object()).dropped(every), (every == C.CAUSTIC_C) | (every == C.CAUSTIC_M))

	def test_light_tracing_normalisation(self):
		"""Light-traced caustic of a flat mirror = direct light of the mirrored lamp (both camera kinds)."""
		from tracer.backward.caustics import CausticTracer
		from tracer.backward.tally import Tally
		engine, floor, em = self.mirror_scene()
		for cam in (PinholeCamera(N.r_[-1.5, -1.5, 2.], N.r_[0., 0., 0.], up=(0., 0., 1.), resolution=(10, 8), spp=400),
				OrthographicCamera(N.r_[-1.5, -1.5, 2.], N.r_[0., 0., 0.], 2., up=(0., 0., 1.), resolution=(10, 8), spp=400)):
			N.random.seed(47)
			imgs = []
			for k in range(5):
				t = Tally(N.zeros(1, dtype=int), 80)
				CausticTracer(engine, cam, [em], t, 100000, reps=2).run()
				imgs.append(t.direct.reshape(8, 10))
			ref = self.virtual_lamp_image(cam)
			ok = ref > .05*ref.max()
			ratio = N.mean(imgs, axis=0)[ok].sum()/ref[ok].sum()
			self.assertAlmostEqual(ratio, 1., delta=.012)

	def test_photon_normalisation(self):
		"""Photon radiance on the floor = direct light of the mirrored lamp, within the kernel blur."""
		from tracer.backward.caustics import CausticTracer, PhotonMap
		from tracer.backward.tally import Tally
		from tracer.backward.bsdf import adapter_for
		engine, floor, em = self.mirror_scene()
		cam = PinholeCamera(N.r_[-1.5, -1.5, 2.], N.r_[0., 0., 0.], up=(0., 0., 1.), resolution=(10, 8), spp=20)
		N.random.seed(48)
		pm = PhotonMap(50)
		CausticTracer(engine, cam, [em], Tally(N.zeros(1, dtype=int), 80), 300000, reps=2, photon_map=pm).run()
		start = cam.generate()
		b = start.bundle
		v, d = b.get_vertices(), b.get_directions()
		p = v - v[2]/d[2]*d # on the floor z = 0
		ok = (N.abs(p[0]) < 1.) & (N.abs(p[1]) < 1.)
		a = adapter_for(floor.get_optics_manager())
		a.prepare(b.inherit(N.flatnonzero(ok)), N.arange(ok.sum()))
		L = pm.radiance(id(floor), p[:,ok], d[:,ok], N.tile(N.c_[[0., 0., 1.]], (1, ok.sum())), a)
		pix = start.tally.bin_of_sample[ok]
		cnt = N.bincount(pix, minlength=80)
		img = (N.bincount(pix, L, 80)/N.maximum(cnt, 1)).reshape(8, 10)
		ref = self.virtual_lamp_image(PinholeCamera(N.r_[-1.5, -1.5, 2.], N.r_[0., 0., 0.], up=(0., 0., 1.),
			resolution=(10, 8), spp=400))
		inside = (ref > .05*ref.max()) & (cnt.reshape(8, 10) == 20) # pixels entirely on the floor
		self.assertAlmostEqual(img[inside].sum()/ref[inside].sum(), 1., delta=.03)

	def test_split_unbiased(self):
		"""
		Mirror and glass balls, mirror wall, large lamp (backward paths find the caustics): backward
		tracing alone and the split (light tracing; with photons) give the same image.
		"""
		from tracer.spatial_geometry import rotx
		lamp = Surface(RoundPlateGM(.9), oc.LambertianReceiver(1.), location=N.r_[0., 0., 2.])
		floor = Surface(RectPlateGM(6., 6.), oc.Lambertian(.3))
		ball = Surface(SphericalGM(.4), oc.Reflective(.1), location=N.r_[.6, 0., .5])
		glass = Surface(SphericalGM(.35), oc.RefractiveHomogenous(1., 1.5), location=N.r_[-.6, 0., .45])
		wall = Surface(RectPlateGM(6., 3.), oc.Reflective(.1), location=N.r_[0., 1.5, 1.5], rotation=rotx(N.pi/2.)[:3,:3])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, floor, ball, glass, wall)]))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		cam = PinholeCamera(N.r_[0., -2.5, 1.6], N.r_[0., 0., .5], up=(0., 0., 1.), resolution=(8, 6), spp=200, ref_index=1.)
		res = []
		for kw in ({}, dict(caustics=20000), dict(caustics=20000, photons=30, mode='render')):
			N.random.seed(49 + len(res))
			imgs = N.array([backward_trace(engine, cam, [em], nee=True, reps=30, roulette=.05, **kw).values for k in range(16)])
			res.append((imgs.mean(0), imgs.std(0, ddof=1)/4.))
		(a, sa) = res[0]
		for b, sb in res[1:]:
			z = (b - a)/N.hypot(sa, sb)
			self.assertLess(N.mean(N.abs(z) > 3.5), .03)
			self.assertAlmostEqual(b.sum()/a.sum(), 1., delta=3.*N.sqrt((sa**2 + sb**2).sum())/a.sum())

	def test_rejected(self):
		engine, floor, em = self.mirror_scene()
		with self.assertRaises(ValueError):
			backward_trace(engine, SurfaceSensor(floor, 10), [em], caustics=100)
		with self.assertRaises(ValueError):
			backward_trace(engine, PinholeCamera(N.r_[0., 0., 2.], N.r_[0., 0., 0.], up=(0., 1., 0.)), [em], photons=10, mode='render')

	def test_exact_mode(self):
		"""Photons are biased: refused in the default exact mode, allowed and recorded in rendering mode."""
		engine, floor, em = self.mirror_scene()
		cam = PinholeCamera(N.r_[0., 0., 2.], N.r_[0., 0., 0.], up=(0., 1., 0.), resolution=(4, 4), spp=2)
		with self.assertRaises(ValueError):
			backward_trace(engine, cam, [em], nee=True, caustics=100, photons=10)
		with self.assertRaises(ValueError):
			backward_trace(engine, cam, [em], mode='pretty')
		self.assertEqual(backward_trace(engine, cam, [em], nee=True, caustics=100).mode, 'exact')
		self.assertEqual(backward_trace(engine, cam, [em], nee=True, caustics=100, photons=10, mode='render').mode, 'render')

class TestDispersion(unittest.TestCase):
	"""
	Dispersive glass sphere (indices from material callables, see tracer.dispersion) on a lit floor:
	one hyperspectral camera against monochromatic cameras at each node of its grid.
	"""
	GRID = N.linspace(400e-9, 700e-9, 4)

	class Glass(object):
		def m(self, wl):
			w = N.asarray(wl, dtype=float)*1e6
			return (1.6 + .06/w**2) + 0j

	class Air(object):
		def m(self, wl):
			return N.ones(N.shape(wl), dtype=complex)

	def scene(self, glass):
		"""Glass ball over a floor of emitting strips (sharp edges, seen through the ball), lamp above."""
		spec = (self.GRID, N.ones(len(self.GRID)))
		lamp = Surface(RoundPlateGM(.3), oc.LambertianReceiver(1.), location=N.r_[-.6, 0., 2.])
		ball = Surface(SphericalGM(.4), glass, location=N.r_[0., 0., .45])
		surfs = [lamp, ball]
		ems = [SurfaceEmitter(lamp, exitance=1000., side='back', spectrum=spec)]
		for k in range(-6, 7):
			strip = Surface(RectPlateGM(.15, 3.), oc.Lambertian(.3), location=N.r_[.15*k, 0., 0.])
			surfs.append(strip)
			if k % 2 == 0:
				ems.append(SurfaceEmitter(strip, radiance=50., spectrum=spec))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in surfs]))
		return engine, ems

	def camera(self, **kw):
		"""The ball fills the frame."""
		return PinholeCamera(N.r_[0., -.9, 1.6], N.r_[0., 0., .45], up=(0., 0., 1.), height_angle=.45,
			resolution=(6, 4), spp=120, ref_index=1., **kw)

	def check(self, glass, seed, cam_kw={}, **kw):
		engine, ems = self.scene(glass)
		nb = 10
		N.random.seed(seed)
		P = N.array([backward_trace(engine, self.camera(spectral_grid=self.GRID, **cam_kw), ems, nee=True, reps=30,
			roulette=.05, **kw).spectral for i in range(nb)])
		pm, ps = P.mean(0), P.std(0, ddof=1)/N.sqrt(nb)
		ref = []
		for k, lam in enumerate(self.GRID):
			M = N.array([backward_trace(engine, self.camera(wavelength=lam), ems, nee=True, reps=30, roulette=.05).radiance
				for i in range(nb)])
			mm, ms = M.mean(0), M.std(0, ddof=1)/N.sqrt(nb)
			ref.append((mm, ms))
			z = (pm[..., k] - mm)/N.hypot(ps[..., k], ms)
			self.assertLessEqual(N.sum(N.abs(z) > 3.5), 1, (k, kw))
			self.assertAlmostEqual(pm[..., k].sum()/mm.sum(), 1., delta=4.*N.sqrt((ps[..., k]**2).sum() + (ms**2).sum())/mm.sum())
		# the nodes differ (the test sees dispersion): first and last node apart somewhere
		(a, sa), (b, sb) = ref[0], ref[-1]
		self.assertGreater(N.max(N.abs(a - b)/N.hypot(sa, sb)), 5.)
		return ps

	def test_smooth_stratified(self):
		"""
		Stratified collapse (the camera's rays of a pixel collapse in different shares of the spectrum):
		the same images as per-node monochromatic cameras, with lower per-node noise than independent draws.
		"""
		glass = oc.Refractive(self.Air(), self.Glass())
		s = self.check(glass, 65, cam_kw=dict(stratified=True))
		engine, ems = self.scene(glass)
		N.random.seed(66)
		P = N.array([backward_trace(engine, self.camera(spectral_grid=self.GRID), ems, nee=True, reps=30,
			roulette=.05).spectral for i in range(10)])
		ps = P.std(0, ddof=1)/N.sqrt(10)
		self.assertLess(N.mean(s**2), .8*N.mean(ps**2), (N.mean(s**2), N.mean(ps**2)))

	def test_smooth(self):
		self.check(oc.Refractive(self.Air(), self.Glass()), 61)

	def test_rough(self):
		self.check(oc.RoughRefractive(self.Air(), self.Glass(), alpha=.2), 62)

	def test_rough_caustics(self):
		"""Caustic split through rough dispersive glass (light traced connections per node)."""
		self.check(oc.RoughRefractive(self.Air(), self.Glass(), alpha=.2), 63, caustics=20000)

	def test_adapter_pdf(self):
		"""The adapter's density is the optics' mixture density: MIS weights see what was sampled."""
		opt = oc.RoughRefractive(self.Air(), self.Glass(), alpha=.3)
		a = bsdf.adapter_for(opt)
		self.assertIsInstance(a, bsdf.DispersiveRoughAdapter)
		from tracer.sources import make_hyperspectral
		n = 200000
		d = N.tile(N.c_[[N.sin(.5), 0., -N.cos(.5)]], (1, n))
		b = RayBundle(N.tile(N.c_[[0., 0., 1.]], (1, n)), d, energy=N.ones(n), ref_index=N.ones(n, dtype=complex))
		make_hyperspectral(b, self.GRID, N.r_[1., 2., 1.5, .5])
		from tracer.flat_surface import FlatGeometryManager
		gm = FlatGeometryManager()
		gm.find_intersections(N.eye(4), b)
		sel = N.arange(n)
		gm.select_rays(sel)
		N.random.seed(64)
		out = opt(gm, b, sel)
		a.prepare(b, sel)
		normals = N.tile(N.c_[[0., 0., 1.]], (1, n))
		w = out.get_directions()
		ok = out.get_energy() > 0.
		# importance weights f_cos/pdf per node reproduce the optics' spectra, once the radiance
		# factor of f_cos for transmission, (n_a/n_light)**2, is taken out
		fc = a.f_cos(d, w, normals)
		p = a.pdf(d, w, normals)
		eta_o = self.Glass().m(self.GRID).real[:,None]
		fc = N.where(w[2] < 0., fc*eta_o**2, fc)
		N.testing.assert_allclose((b.get_spectra()*fc/p)[:, ok], out.get_spectra()[:, ok], rtol=1e-9)

class TestRender(unittest.TestCase):
	def test_bands(self):
		"""Banded renders cover the whole image: a camera seeing an emitter of radiance L gets L everywhere."""
		from tracer.backward import render
		lamp = Surface(RectPlateGM(10., 10.), oc.LambertianReceiver(1.))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[lamp])]))
		wl = N.linspace(400e-9, 700e-9, 4)
		em = SurfaceEmitter(lamp, radiance=7., spectrum=(wl, N.ones(4)))
		for color_only in (False, True):
			cam = PinholeCamera(N.r_[0., 0., 1.], N.r_[0., 0., 0.], up=(0., 1., 0.), resolution=(6, 7), spp=2,
				spectral_grid=wl, color_only=color_only)
			r = render(engine, cam, [em], 3, band_rows=3, seed=1)
			N.testing.assert_allclose(r.radiance, 7.)
			N.testing.assert_allclose(r.radiance_se, 0., atol=1e-12)
			self.assertEqual(r.rgb.shape, (7, 6, 3))
			self.assertTrue(N.all(r.xyz[..., 1] > 0.))
			self.assertEqual(r.spectral is None, color_only)
			self.assertIsNone(cam.rows) # restored

	def test_processes(self):
		"""Batches in worker processes: the same results as in this process (seeded)."""
		from tracer.backward import render, trace_batches
		engine, lamp, floor, receiver = reflector_scene(oc.Lambertian(.3))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		cam = PinholeCamera(N.r_[0., -2., 1.5], N.r_[0., 0., 0.], up=(0., 0., 1.), resolution=(8, 6), spp=4)
		a = render(engine, cam, [em], 3, band_rows=4, seed=3, nee=True)
		b = render(engine, cam, [em], 3, band_rows=4, seed=3, nee=True, processes=2)
		N.testing.assert_array_equal(a.radiance, b.radiance)
		N.testing.assert_array_equal(a.radiance_se, b.radiance_se)
		sensor = SurfaceSensor(receiver, 2000, side='back')
		s1 = trace_batches(engine, sensor, [em], 3, seed=5, nee=True)
		s2 = trace_batches(engine, sensor, [em], 3, seed=5, nee=True, processes=3)
		for x, y in zip(s1, s2):
			N.testing.assert_array_equal(x.values, y.values)
		self.assertFalse(N.array_equal(s1[0].values, s1[1].values))

	def test_bands_agree(self):
		"""A lit Lambertian floor: banded and whole-image renders agree within their errors."""
		from tracer.backward import render
		engine, lamp, floor, receiver = reflector_scene(oc.Lambertian(.3))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		cam = PinholeCamera(N.r_[0., -2., 1.5], N.r_[0., 0., 0.], up=(0., 0., 1.), resolution=(8, 6), spp=64)
		a = render(engine, cam, [em], 6, band_rows=2, seed=10, nee=True)
		b = render(engine, cam, [em], 6, seed=100, nee=True)
		ok = a.radiance > 0.
		self.assertGreater(ok.mean(), .5)
		z = N.abs(a.radiance - b.radiance)/N.hypot(a.radiance_se, b.radiance_se).clip(1e-12)
		self.assertLess(N.median(z[ok]), 1.5)
		self.assertLess(N.mean(z[ok] > 4.), .05)

class TestMonochromatic(unittest.TestCase):
	"""Sensors at one wavelength: spectral densities, with the emitters' spectra applied."""
	wl = N.linspace(400e-9, 800e-9, 5)

	def disc_engine(self):
		disc = Surface(RoundPlateGM(.5), oc.LambertianReceiver(1.))
		return disc, TracerEngine(Assembly(objects=[AssembledObject(surfs=[disc])]))

	def test_collimated(self):
		s = N.r_[1., 2., 3., 2., 1.]
		disc, engine = self.disc_engine()
		col = DirectionalEmitter(N.r_[0., 0., -1.], 1000., spectrum=(self.wl, s))
		for lam in (450e-9, 600e-9, 900e-9):
			b = backward_trace(engine, SurfaceSensor(disc, 200, wavelength=lam), [col], nee=True)
			self.assertAlmostEqual(b.flux[0]*1e-9, 1000.*N.pi*.25*N.interp(lam, self.wl, s, left=0., right=0.)
				/N.trapezoid(s, self.wl)*1e-9)
		# The same as the spectral sensor at its nodes.
		b = backward_trace(engine, SurfaceSensor(disc, 200, spectral_grid=self.wl), [col], nee=True)
		m = backward_trace(engine, SurfaceSensor(disc, 200, wavelength=self.wl[2]), [col], nee=True)
		self.assertAlmostEqual(m.flux[0]/b.spectral[0, 2], 1.)

	def test_spectral_brdf(self):
		"""
		Spectral Cook-Torrance floor with NEE: hyperspectral and monochromatic sensors agree with a
		grey Cook-Torrance floor with the refractive index of the wavelength.
		"""
		class Material(object):
			def m(self, w):
				w = N.asarray(w, dtype=float)
				return N.interp(w, [400e-9, 800e-9], [1.5, .2]) + 1j*N.interp(w, [400e-9, 800e-9], [1.9, 4.8])
		gold = Material()
		N.random.seed(40)
		engine, lamp, floor, receiver = reflector_scene(oc.CookTorrance(material=gold, alpha=.3, R_lam=.05))
		em = SurfaceEmitter(lamp, exitance=1000., side='back', spectrum=(self.wl, N.ones(5)))
		sensor = SurfaceSensor(receiver, 20000, side='back', spectral_grid=self.wl)
		poly, cpoly = batches(lambda: (backward_trace(engine, sensor, [em], nee=True).spectral.ravel(), 20000), 8)
		width = self.wl[-1] - self.wl[0]
		for k in (0, 4):
			mono_sensor = SurfaceSensor(receiver, 20000, side='back', wavelength=self.wl[k])
			mono, cm = batches(lambda: (backward_trace(engine, mono_sensor, [em], nee=True).flux.ravel(), 20000), 8)
			e2, l2, f2, r2 = reflector_scene(oc.CookTorrance(m=gold.m(self.wl[k]), alpha=.3, R_lam=.05))
			grey_sensor = SurfaceSensor(r2, 20000, side='back')
			grey_em = SurfaceEmitter(l2, exitance=1000., side='back')
			grey, cg = batches(lambda: (backward_trace(e2, grey_sensor, [grey_em], nee=True).flux.ravel(), 20000), 8)
			agree(self, poly[k]*width, cpoly[k]*width, grey, cg)
			agree(self, mono*width, cm*width, grey, cg)

	def test_grey_emitter_rejected(self):
		disc, engine = self.disc_engine()
		with self.assertRaises(ValueError):
			backward_trace(engine, SurfaceSensor(disc, 10, wavelength=500e-9), [DirectionalEmitter(N.r_[0., 0., -1.], 1000.)], nee=True)
		with self.assertRaises(ValueError):
			SurfaceSensor(disc, 10, wavelength=500e-9, spectral_grid=self.wl)

	def test_spectral_mirror(self):
		"""Reflective_spectral evaluated at the sensor wavelength."""
		N.random.seed(34)
		mirror = Surface(RectPlateGM(10., 10.), oc.Reflective_spectral(N.r_[.1, .5, .9, .5, .1], self.wl))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[mirror])]))
		col = DirectionalEmitter(N.r_[0., 0., -1.], 1000., half_angle=.2, spectrum=(self.wl, N.ones(5)))
		sensor = SurfaceSensor(Surface(RoundPlateGM(.1), oc.Reflective(0.), location=N.r_[0., 0., 1.]), 20000,
			side='back', wavelength=500e-9)
		def run():
			return backward_trace(engine, sensor, [col]).flux.ravel(), 20000
		mean, ci = batches(run, 8)
		agree(self, mean, ci, 1000.*N.pi*.01*.5/400e-9, 0.)

	def test_coloured_sphere(self):
		"""Spectral Lambertian walls at one wavelength, with NEE: L = L_e*s*a*rho/(1 - rho) there."""
		R, h, Le = 1., .6, 10.
		class Cap(SphericalGM):
			def _inside_local(self, c):
				return c[:, 2] <= -h
			def area(self):
				return 2.*N.pi*R*(R - h)
		class Wall(SphericalGM):
			def _inside_local(self, c):
				return c[:, 2] > -h
			def area(self):
				return 2.*N.pi*R*(R + h)
		wl = N.linspace(380e-9, 780e-9, 41)
		rho = .15 + .7/(1. + N.exp(-(wl - 560e-9)/20e-9))
		def optics():
			return oc.Lambertian_directional_axisymmetric_piecewise_spectral(N.r_[0., N.pi/2.], N.vstack([1. - rho]*2), wl)
		cap, wall = Surface(Cap(R), optics()), Surface(Wall(R), optics())
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[cap, wall])]))
		em = SurfaceEmitter(cap, radiance=Le, side='back', spectrum=(wl, N.ones(len(wl))))
		N.random.seed(35)
		for lam in (500e-9, 650e-9):
			r = N.interp(lam, wl, rho)
			ref = Le/(wl[-1] - wl[0])*(R - h)/(2.*R)*r/(1. - r)
			cam = PinholeCamera(N.r_[0., 0., 0.], N.r_[0., 0., 1.], up=(0., 1., 0.), height_angle=1., resolution=(16, 12),
				spp=4, wavelength=lam)
			def run():
				b = backward_trace(engine, cam, [em], reps=300, nee=True, roulette=.1)
				return N.r_[b.radiance.mean()], b.n
			mean, ci = batches(run, 8)
			agree(self, mean, ci, ref, 0.)

class TestMedia(unittest.TestCase):
	"""
	Scattering media (optics_callables.Scattering) and dispersive media at sensors and emitters
	(Tally.index_factor, dispersion.Media).
	"""
	GRID = N.linspace(400e-9, 700e-9, 4)
	Glass, Air = TestDispersion.Glass, TestDispersion.Air

	def slab(self, optics_factory):
		"""Lamp above a scattering slab (20 x 20 m, 0.2 m thick), small receiver below it."""
		lamp = Surface(RoundPlateGM(.2), oc.LambertianReceiver(1.), location=N.r_[0., 0., .5])
		top = Surface(RectPlateGM(20., 20.), optics_factory())
		bottom = Surface(RectPlateGM(20., 20.), optics_factory(), location=N.r_[0., 0., -.2])
		receiver = Surface(RectPlateGM(.3, .3), oc.LambertianReceiver(1.), location=N.r_[.1, 0., -.4])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, top, bottom, receiver)]))
		return engine, lamp, receiver

	def test_scattering_slab(self):
		"""Light through a scattering glass slab (optical depth 1, g = 0.5): forward and backward agree."""
		engine, lamp, receiver = self.slab(lambda: oc.RefractiveScatteringHomogenous(1., 1.5, 0., 5., 0., .5))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		def fwd():
			receiver.get_optics_manager().reset()
			b = em.forward_bundle(100000)
			b.set_ref_index(N.ones(b.get_num_rays()))
			b._create_property('scat_coeff', N.zeros(b.get_num_rays()))
			engine.ray_tracer(b, reps=200, tree=False)
			return N.r_[N.sum(receiver.get_optics_manager().get_all_hits()[0])], 100000
		N.random.seed(11)
		f, cf = batches(fwd, 8)
		sensor = SurfaceSensor(receiver, 20000, ref_index=1.)
		b, cb = batches(lambda: (backward_trace(engine, sensor, [em], nee=True, reps=200).flux.ravel(), 20000), 8)
		self.assertGreater(f[0], 10.*cf[0])
		agree(self, f, cf, b, cb)

	def test_media_slab(self):
		"""The scattering slab declared with media (Refractor), the rays started in air by medium=."""
		from tracer.refraction import Refractor
		from tracer.media import Medium, HenyeyGreenstein
		air, fog_glass = Medium(1.), Medium(1.5, scattering=HenyeyGreenstein(5., .5))
		engine, lamp, receiver = self.slab(lambda: Refractor((air, fog_glass)))
		em = SurfaceEmitter(lamp, exitance=1000., side='back')
		def fwd():
			receiver.get_optics_manager().reset()
			b = em.forward_bundle(100000)
			b.set_medium(air)
			engine.ray_tracer(b, reps=200, tree=False)
			return N.r_[N.sum(receiver.get_optics_manager().get_all_hits()[0])], 100000
		N.random.seed(13)
		f, cf = batches(fwd, 8)
		sensor = SurfaceSensor(receiver, 20000, medium=air)
		b, cb = batches(lambda: (backward_trace(engine, sensor, [em], nee=True, reps=200).flux.ravel(), 20000), 8)
		self.assertGreater(f[0], 10.*cf[0])
		agree(self, f, cf, b, cb)

	def test_dispersive_scattering_slab(self):
		"""Scattering slab of dispersive glass: hyperspectral sensor vs monochromatic ones per node."""
		engine, lamp, receiver = self.slab(lambda: oc.RefractiveScattering(self.Air(), self.Glass(), 0., 5., 0., .5))
		em = SurfaceEmitter(lamp, exitance=1000., side='back', spectrum=(self.GRID, N.ones(len(self.GRID))))
		N.random.seed(12)
		poly = SurfaceSensor(receiver, 20000, ref_index=1., spectral_grid=self.GRID)
		p, cp = batches(lambda: (backward_trace(engine, poly, [em], nee=True, reps=200).spectral.ravel(), 20000), 8)
		for k, lam in enumerate(self.GRID):
			mono = SurfaceSensor(receiver, 20000, ref_index=1., wavelength=lam)
			m, cm = batches(lambda: (backward_trace(engine, mono, [em], nee=True, reps=200).flux.ravel(), 20000), 8)
			agree(self, p[k], cp[k], m, cm)

	def test_sensor_in_dispersive_glass(self):
		"""
		Sensor in dispersive glass under a flat interface, uniform sky: at each node,
		E = 2*pi*L*int(T(u)*u du) with the Fresnel transmittance at that node's index (as
		TestRefraction.test_sky_into_glass), which needs the sensor's index per node.
		"""
		N.random.seed(13)
		L = 100.
		interface = Surface(RectPlateGM(2000., 2000.), oc.Refractive(self.Air(), self.Glass()), location=N.r_[0., 0., .1])
		floor = Surface(RectPlateGM(2000., 2000.), oc.LambertianReceiver(1.), location=N.r_[0., 0., -.01])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[interface, floor])]))
		r = .05
		sensor = SurfaceSensor(Surface(RoundPlateGM(r), oc.Reflective(0.)), 20000, ref_index=self.Glass(),
			spectral_grid=self.GRID)
		sky = EnvironmentEmitter(L, spectrum=(self.GRID, N.ones(len(self.GRID))))
		band = self.GRID[-1] - self.GRID[0] # flat spectrum: the spectral density is E/band at each node
		mean, ci = batches(lambda: (backward_trace(engine, sensor, [sky], reps=50).spectral.ravel()*band/(N.pi*r**2), 20000), 8)
		u = N.linspace(0., 1., 200001)
		for k, lam in enumerate(self.GRID):
			n = self.Glass().m(lam).real
			st = N.sqrt(1. - u**2)/n
			ct = N.sqrt(1. - st**2)
			T = 1. - (((u - n*ct)/(u + n*ct))**2 + ((ct - n*u)/(ct + n*u))**2)/2.
			agree(self, mean[k], ci[k], 2.*N.pi*L*N.trapezoid(T*u, u), 0.)

	def test_emitter_in_dispersive_glass(self):
		"""
		Lamp inside dispersive glass under a rough interface (RoughRefractive keeps the whole spectrum,
		so the rays reaching the lamp are not collapsed): hyperspectral vs monochromatic sensors per
		node, which needs the rays' medium index per node (dispersion.Media).
		"""
		N.random.seed(14)
		interface = Surface(RectPlateGM(20., 20.), oc.RoughRefractive(self.Air(), self.Glass(), alpha=.3))
		lamp = Surface(RectPlateGM(20., 20.), oc.LambertianReceiver(1.), location=N.r_[0., 0., -.3])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (interface, lamp)]))
		em = SurfaceEmitter(lamp, radiance=10., spectrum=(self.GRID, N.ones(len(self.GRID))))
		aperture = Surface(RoundPlateGM(.1), oc.Reflective(0.), location=N.r_[0., 0., .2])
		poly = SurfaceSensor(aperture, 20000, side='back', ref_index=1., spectral_grid=self.GRID)
		p, cp = batches(lambda: (backward_trace(engine, poly, [em], nee=True).spectral.ravel(), 20000), 8)
		for k, lam in enumerate(self.GRID):
			mono = SurfaceSensor(aperture, 20000, side='back', ref_index=1., wavelength=lam)
			m, cm = batches(lambda: (backward_trace(engine, mono, [em], nee=True).flux.ravel(), 20000), 8)
			agree(self, p[k], cp[k], m, cm)

	def test_scattering_caustic_split(self):
		"""
		Scattering ball (smooth boundary) over a floor, lamp above, camera: the image with the caustic
		split (light through the ball onto the floor is light traced, scattering counting as delta on
		both sides) agrees with the backward-only image, pixel group by pixel group.
		"""
		lamp = Surface(RoundPlateGM(.3), oc.LambertianReceiver(1.), location=N.r_[0., 0., 1.6])
		ball = Surface(SphericalGM(.3), oc.RefractiveScatteringHomogenous(1., 1.5, 0., 4., 0., .3), location=N.r_[0., 0., .5])
		floor = Surface(RectPlateGM(3., 3.), oc.Lambertian(.3))
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in (lamp, ball, floor)]))
		em = SurfaceEmitter(lamp, exitance=2000., side='back')
		cam = PinholeCamera(N.r_[0., -2., 1.4], N.r_[0., 0., .3], up=(0., 0., 1.), resolution=(8, 6), spp=300, ref_index=1.)
		N.random.seed(15)
		res = []
		for split in (None, 30000):
			imgs = [backward_trace(engine, cam, [em], nee=True, reps=100, caustics=split).values.ravel() for k in range(10)]
			res.append((N.mean(imgs, axis=0), 3.*N.std(imgs, axis=0, ddof=1)/N.sqrt(10)))
		(a, ca), (b, cb) = res
		self.assertGreater(a.sum(), 0.)
		# halves of the image (pixel groups) and the whole
		for sel in (slice(0, 24), slice(24, 48), slice(None)):
			agree(self, a[sel].sum(), N.sqrt(N.sum(ca[sel]**2)), b[sel].sum(), N.sqrt(N.sum(cb[sel]**2)))

	def test_media_node_indices(self):
		"""dispersion.Media: per-node indices of collapsed and non-collapsed rays, and of other media."""
		from tracer import dispersion
		g, grid = self.Glass(), self.GRID
		media = dispersion.Media([self.Air(), g])
		spectra = N.ones((len(grid), 3))
		spectra[:,1] = 0.
		spectra[2,1] = 1. # collapsed at node 2
		tags = N.r_[g.m(grid[0]), g.m(grid[2]), 1.33]
		nn = media.node_indices(tags, spectra, grid)
		N.testing.assert_allclose(nn[:,0], g.m(grid).real)
		N.testing.assert_allclose(nn[:,1], g.m(grid).real)
		N.testing.assert_allclose(nn[:,2], 1.33)

if __name__ == '__main__':
	unittest.main()

class TestPassThroughNEE(unittest.TestCase):
	"""Shadow rays through Transparent and Filter surfaces (tracer.backward.nee.NEE.visible)."""
	def scene(self, pane_optics, floor=True):
		"""Lamp above a pane above a diffuse floor; a receiver under the pane, facing up."""
		lamp = Surface(RoundPlateGM(.2), oc.LambertianReceiver(1.), location=N.r_[0., 0., 2.])
		pane = Surface(RectPlateGM(6., 6.), pane_optics, location=N.r_[0., 0., 1.])
		recv = Surface(RectPlateGM(.4, .4), oc.LambertianReceiver(1.), location=N.r_[.3, 0., .4])
		surfs = [lamp, pane, recv] + ([Surface(RectPlateGM(4., 4.), oc.Lambertian(.5))] if floor else [])
		return TracerEngine(Assembly(objects=[AssembledObject(surfs=[s]) for s in surfs])), lamp, recv

	def flux(self, engine, recv, emitters, nee, n_batches=12, n=20000, **sensor_kw):
		return batches(lambda: (lambda b: (b.values.sum(), b.n))(backward_trace(engine, SurfaceSensor(recv, n, **sensor_kw),
			emitters, nee=nee, reps=20)), n_batches)

	def test_nee_and_paths_agree(self):
		"""Through a pane, NEE (with MIS) and the paths alone estimate the same flux: area lamp and sun."""
		N.random.seed(71)
		for name, pane in (('transparent', oc.Transparent()), ('filter', oc.Filter(.3))):
			engine, lamp, recv = self.scene(pane)
			for light, ems in (('lamp', [SurfaceEmitter(lamp, exitance=1000., side='back')]),
					('sun', [DirectionalEmitter((.2, 0., -1.), 1000., half_angle=.05)])):
				with self.subTest(pane=name, light=light):
					(a, ca), (b, cb) = self.flux(engine, recv, ems, True), self.flux(engine, recv, ems, False)
					self.assertGreater(a, 0.)
					agree(self, a, ca, b, cb)

	def test_transmittance(self):
		"""Direct sun through filters: the flux without the pane times the transmittance (grey and spectral)."""
		N.random.seed(72)
		sun = [DirectionalEmitter((.2, 0., -1.), 1000., half_angle=.01)]
		# the panes draw no random numbers: the same draws with and without the filter, the same paths
		engine, lamp, recv = self.scene(oc.Transparent(), floor=False)
		(ref, _) = self.flux(engine, recv, sun, True, n_batches=2)
		N.random.seed(72)
		engine, lamp, recv = self.scene(oc.Filter(.3), floor=False)
		(f, _) = self.flux(engine, recv, sun, True, n_batches=2)
		self.assertAlmostEqual(float(f[0]/ref[0]), .7, places=12)
		# spectral filter, hyperspectral sensor: transmittance per wavelength
		from tracer import reflectance as rf
		grid = N.linspace(400e-9, 700e-9, 7)
		filt = rf.Spectral(N.r_[400e-9, 700e-9], N.r_[.9, .1]) # absorptance from 0.9 to 0.1
		engine, lamp, recv = self.scene(oc.Filter(filt), floor=False)
		N.random.seed(72)
		b = backward_trace(engine, SurfaceSensor(recv, 20000, spectral_grid=grid), sun, nee=True, reps=5)
		engine0, lamp, recv0 = self.scene(oc.Transparent(), floor=False)
		N.random.seed(72)
		b0 = backward_trace(engine0, SurfaceSensor(recv0, 20000, spectral_grid=grid), sun, nee=True, reps=5)
		ratio = b.spectral.reshape(-1, len(grid)).sum(0)/b0.spectral.reshape(-1, len(grid)).sum(0)
		N.testing.assert_allclose(ratio, 1. - N.interp(grid, filt.wavelengths, filt.absorptances), rtol=1e-12)

	def test_batched_per_bounce(self):
		"""
		The hits of a bounce connected together (NEE.open_bounce/flush) or one surface at a time: with a
		point light (no light draw) and a spectral filter pane, the same scores to rounding.
		"""
		from tracer import reflectance as rf
		from tracer.backward.nee import NEE
		from tracer.backward.emitters import PointEmitter
		grid = N.linspace(400e-9, 700e-9, 7)
		engine, lamp, recv = self.scene(oc.Filter(rf.Spectral(N.r_[400e-9, 700e-9], N.r_[.8, .2])))
		ems = [PointEmitter(N.r_[.5, .2, 1.6], 100., spectrum=(grid, N.linspace(1., 2., 7)))]
		def run():
			N.random.seed(74)
			return backward_trace(engine, SurfaceSensor(recv, 20000, spectral_grid=grid), ems, nee=True, reps=10).spectral
		batched = run()
		calls = []
		orig, orig_open = NEE._connect, NEE.open_bounce
		NEE.open_bounce = lambda self: None # pending stays None: each request connected at once
		NEE._connect = lambda self, reqs: (calls.append(len(reqs)), orig(self, reqs))[1]
		try:
			each = run()
		finally:
			NEE.open_bounce, NEE._connect = orig_open, orig
		self.assertEqual(max(calls), 1)
		self.assertGreater(N.abs(batched).sum(), 0.)
		N.testing.assert_allclose(batched, each, rtol=1e-12, atol=1e-12*N.abs(each).max())

	def test_bifacial_blocks(self):
		"""A BiFacial pane with a Transparent side blocks the shadow rays and is a delta event for the paths: consistent."""
		N.random.seed(73)
		engine, lamp, recv = self.scene(oc.BiFacial(oc.Transparent(), oc.Transparent()))
		ems = [SurfaceEmitter(lamp, exitance=1000., side='back')]
		(a, ca), (b, cb) = self.flux(engine, recv, ems, True), self.flux(engine, recv, ems, False)
		agree(self, a, ca, b, cb)
