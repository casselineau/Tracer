"""
Optics shared by several surfaces (optics_callables: Receiver(), accounted(), copy_optical_manager())
and their hits processed in one call per iteration (TracerEngine.ray_tracer(group_optics=True)).
Deterministic optics: the same ray tree and the same record of each surface as one call per surface.
"""
import unittest
from tests.draws import shared_draws
import logging

import numpy as N
from tracer.array_module import to_numpy

from tracer.surface import Surface
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.ray_bundle import RayBundle
from tracer.tracer_engine import TracerEngine
from tracer.boundary_shape import BoundaryBox
from tracer.spatial_geometry import generate_transform
from tracer.flat_surface import RectPlateGM, RoundPlateGM, FlatGeometryManager
from tracer.sphere_surface import SphericalGM
from tracer.cone import FiniteCone
from tracer.paraboloid import ParabolicDishGM
from tracer.cylinder import FiniteCylinder
import tracer.optics_callables as oc

try:
	import warp
except ImportError:
	warp = None
try:
	import cupy
	HAVE_CUPY = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
	HAVE_CUPY = False

def scene(stochastic=False):
	"""
	One specular receiver (each surface with its own record of locations, absorbed energy,
	directions and normals) shared by plates, discs and by spheres, cones and dishes of different
	sizes (their normals evaluated together), and by half cylinders (not supported by the Warp
	kernel: normals evaluated apart); plates sharing a one-sided mirror; plates sharing a mirror
	with different accountants (counted surface by surface); unshared spheres; under a specular
	ceiling. Or the same with Lambertian receivers.
	"""
	rng = N.random.default_rng(3)
	shared = oc.accounted(oc.Lambertian(.3) if stochastic else oc.Reflective(.3), 'Location', 'Absorber',
		'Directional', 'Normal')
	mirror = oc.Reflective(.2)
	one_sided = oc.OneSidedReflective(.1)
	objs = []
	ceiling = AssembledObject(Surface(FlatGeometryManager(), oc.Reflective(.5)),
		transform=generate_transform(N.r_[1., 0., 0.], N.pi, N.c_[[0., 0., 6.]]))
	objs.append(ceiling)
	for k in range(80):
		axis = rng.normal(size=3)
		frame = generate_transform(axis/N.linalg.norm(axis), rng.uniform(0., N.pi), rng.uniform(-3., 3., (3, 1)))
		size = rng.uniform(.2, .5)
		kind = k % 7
		if k >= 70:
			if k % 2:
				surf = Surface(RectPlateGM(.8, .8), oc.accounted(mirror, *(('Absorber',) if k % 4 == 1 else ('Receiver',))))
			else:
				surf = Surface(FiniteCylinder(2.*size, .8, ang_range=[0., N.pi]), oc.copy_optical_manager(shared))
		elif kind == 0:
			surf = Surface(RectPlateGM(1., .8), one_sided)
		elif kind == 1:
			surf = Surface(SphericalGM(.3), oc.LambertianReceiver(.4) if stochastic else oc.ReflectiveReceiver(.4))
		else:
			gm = (RectPlateGM(1., .8), RoundPlateGM(size), SphericalGM(size), FiniteCone(size, size*1.5),
				ParabolicDishGM(2.*size, .5))[kind - 2]
			surf = Surface(gm, oc.copy_optical_manager(shared))
		objs.append(AssembledObject(surf, bounds=BoundaryBox([[-.8]*3, [.8]*3]), transform=frame))
	return Assembly(objects=objs)

def rays(n=20000):
	rng = N.random.default_rng(4)
	v = N.vstack((rng.uniform(-3., 3., (2, n)), N.full(n, 5.5)))
	d = N.vstack((rng.normal(0., .3, (2, n)), -N.ones(n)))
	d /= N.linalg.norm(d, axis=0)
	return RayBundle(v, d, energy=N.ones(n))

def rays_in(medium, n=20000):
	"""rays(n) put in a medium."""
	b = rays(n)
	b.set_medium(medium)
	return b

def records(asm):
	"""Every array of every surface's accountants (get_all_hits), flattened, in surface order."""
	out = []
	def flat(x):
		if isinstance(x, (tuple, list)):
			for y in x:
				flat(y)
		elif x is not None:
			out.append(N.ravel(N.asarray(x, dtype=float)))
	for surf in asm.get_surfaces():
		flat(surf.get_optics_manager().get_all_hits())
	return out

class gpu_for_all_calls(object):
	"""Optics calls of any size on the GPU (TracerEngine.optics_gpu_min = 0), for tests with few rays."""
	def __enter__(self):
		self.saved, TracerEngine.optics_gpu_min = TracerEngine.optics_gpu_min, 0
	def __exit__(self, *exc):
		TracerEngine.optics_gpu_min = self.saved

def trace(asm, **kw):
	for s in asm.get_surfaces():
		opt = s.get_optics_manager()
		if hasattr(opt, 'reset'):
			opt.reset()
	N.random.seed(5)
	e = TracerEngine(asm, loglevel=logging.NOTSET)
	e.ray_tracer(rays(), reps=20, min_energy=1e-9, tree=True, accel=True, **kw)
	records = [s.get_optics_manager().get_all_hits() if hasattr(s.get_optics_manager(), 'get_all_hits') else None
		for s in asm.get_surfaces()]
	return e.tree, records

def assert_same(test, a, b, rtol=0.):
	"""Same trees and records: identical, or within rtol (e.g. arithmetic on the GPU instead of the CPU)."""
	same = N.testing.assert_array_equal if rtol == 0. else \
		(lambda x, y, err_msg: N.testing.assert_allclose(x, y, rtol=rtol, atol=1e-15, err_msg=err_msg))
	tree_a, rec_a = a
	tree_b, rec_b = b
	test.assertEqual(tree_a.num_bunds(), tree_b.num_bunds())
	for level in range(tree_a.num_bunds()):
		for get in ('get_vertices', 'get_directions', 'get_energy') + (('get_parents',) if level else ()):
			x, y = getattr(tree_b[level], get)(), getattr(tree_a[level], get)()
			if get == 'get_parents':
				N.testing.assert_array_equal(x, y, err_msg='level %i %s' % (level, get))
			else:
				same(x, y, err_msg='level %i %s' % (level, get))
	for s, (ra, rb) in enumerate(zip(rec_a, rec_b)):
		if ra is None:
			continue
		for da, db in zip(ra, rb):
			same(db, da, err_msg='record of surface %i' % s)

class TestSharedOptics(unittest.TestCase):
	def test_object_based_receiver(self):
		a, b = oc.LambertianReceiver(.3), oc.Receiver(oc.Lambertian(.3))
		self.assertEqual([type(x) for x in a.accountants], [type(x) for x in b.accountants])
		self.assertEqual([type(x) for x in oc.accounted(oc.Lambertian(.3), 'Location', 'Absorber').accountants],
			[type(x) for x in a.accountants])
		with self.assertRaises(ValueError):
			oc.accounted(oc.Lambertian(.3), 'Nonsense')
		with self.assertRaises(ValueError):
			oc.Receiver(oc.RefractiveHomogenous(1., 1.5))

	def test_copies_share_the_function(self):
		a = oc.LambertianReceiver(.3)
		b = oc.copy_optical_manager(a)
		self.assertIs(b.get_optics(), a.get_optics())
		self.assertTrue(all(x is not y for x, y in zip(a.accountants, b.accountants)))
		self.assertIs(oc.shared_optics(b), a.get_optics())

	def test_what_is_grouped(self):
		self.assertIsNotNone(oc.shared_optics(oc.Reflective(.1)))
		self.assertIsNotNone(oc.shared_optics(oc.Transparent()))
		self.assertIsNotNone(oc.shared_optics(oc.RefractiveHomogenous(1., 1.5))) # outgoing rays in hit order
		self.assertIsNotNone(oc.shared_optics(oc.LambertianAbsorbant(.1, 1.)))
		self.assertIsNotNone(oc.shared_optics(oc.ScatteringAbsorbantPeriodicBoundary(2., .3, .5, .2)))
		self.assertIsNone(oc.shared_optics(oc.RefractiveHomogenous(1., 1.5, single_ray=False))) # two rays per hit
		class Own(oc.Reflector):
			def __call__(self, geometry, rays, selector):
				return oc.Reflector.__call__(self, geometry, rays, selector)
		self.assertIsNone(oc.shared_optics(Own())) # overrides the call

class TestGroupedTrace(unittest.TestCase):
	def test_same_as_one_call_per_surface(self):
		asm = scene()
		ref = trace(asm, group_optics=False)
		self.assertGreater(ref[0].num_bunds(), 3)
		self.assertTrue(any(len(r[0]) for r in ref[1] if r is not None)) # receivers were hit
		assert_same(self, ref, trace(asm, group_optics=True))

	def test_media_same_as_one_call_per_surface(self):
		"""
		Plates sharing an absorbing periodic boundary (two outgoing rays per hit, attenuations per
		outgoing ray): the same ray tree and records grouped or not (no random draws).
		"""
		from tracer.periodic import Periodic
		from tracer.media import Medium
		shared = oc.accounted(Periodic(.05, Medium(1., attenuation=.4)), 'Location', 'Attenuator', 'Scatterer')
		mixed = oc.accounted(shared.get_optics(), 'Attenuator') # other accountants: counted per surface
		rng = N.random.default_rng(6)
		objs = []
		for k in range(40):
			frame = generate_transform(N.r_[1., 0., 0.], rng.uniform(-.3, .3), N.c_[rng.uniform(-2., 2., 2).tolist() + [3. - .12*k]])
			opt = oc.copy_optical_manager(mixed if k % 9 == 0 else shared)
			objs.append(AssembledObject(Surface(RectPlateGM(1.5, 1.5), opt), bounds=BoundaryBox([[-.8, -.8, -.3], [.8, .8, .3]]),
				transform=frame))
		asm = Assembly(objects=objs)
		ref = trace(asm, group_optics=False)
		self.assertTrue(any(len(r[0]) for r in ref[1] if r is not None)) # attenuations recorded
		assert_same(self, ref, trace(asm, group_optics=True))

	def test_refraction_same_totals(self):
		"""Glass spheres sharing an absorbing Refractor: the same attenuated energy within its noise."""
		from tracer.refraction import Refractor
		from tracer.media import Medium
		shared = oc.accounted(Refractor((Medium(1.), Medium(1.5, attenuation=.8))), 'Location', 'Attenuator', 'Scatterer')
		rng = N.random.default_rng(7)
		objs = [AssembledObject(Surface(SphericalGM(.4), oc.copy_optical_manager(shared)), bounds=BoundaryBox([[-.5]*3, [.5]*3]),
			transform=generate_transform(N.r_[0., 0., 1.], 0., N.c_[rng.uniform(-2.5, 2.5, 3)])) for k in range(40)]
		asm = Assembly(objects=objs)
		tot = []
		for group in (False, True):
			N.random.seed(5)
			e = TracerEngine(asm, loglevel=logging.NOTSET)
			for s in asm.get_surfaces():
				s.get_optics_manager().reset()
			b = rays()
			b.set_ref_index(N.ones(b.get_num_rays()))
			e.ray_tracer(b, reps=30, min_energy=1e-9, tree=False, accel=True, group_optics=group)
			recs = [s.get_optics_manager().get_all_hits() for s in asm.get_surfaces()]
			for att, out, loc in recs: # per surface: one attenuation and one outgoing ray per hit
				self.assertEqual(loc.shape[-1], len(att))
				self.assertEqual(len(att), len(out))
			tot.append(sum(r[0].sum() for r in recs))
		self.assertGreater(tot[0], 100.)
		self.assertLess(abs(tot[1] - tot[0])/tot[0], .03)

	@unittest.skipIf(warp is None, 'warp-lang not installed')
	def test_warp_grouped_same_as_numpy(self):
		"""Also the normals given by the Warp kernel, on the CPU and the GPU."""
		asm = scene()
		ref = trace(asm, group_optics=False)
		for device in ['cpu'] + (['cuda:0'] if warp.is_cuda_available() else []):
			assert_same(self, ref, trace(asm, group_optics=True, backend='warp', device=device))

	def test_stochastic_same_totals(self):
		"""Lambertian receivers: other random draws, the same absorbed energy within its noise."""
		asm = scene(stochastic=True)
		tot = []
		for group in (False, True):
			_, rec = trace(asm, group_optics=group)
			tot.append(sum(r[0].sum() for r in rec if r is not None))
		self.assertNotEqual(tot[0], tot[1]) # the draws differ
		self.assertLess(abs(tot[1] - tot[0])/tot[0], .02)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_optics_same_totals(self):
		"""
		Optics on the GPU (CuPy, its own random numbers): the same absorbed energy within its noise. Not
		comparable draw for draw: with optics on the GPU every surface is a group (of one if its optics
		are its own), processed after the surface loop, so the draws come in another order.
		(test_backend_coverage.TestOptics.test_optics_on_gpu compares each model with the same draws.)
		"""
		import cupy
		asm = scene(stochastic=True)
		_, rec = trace(asm)
		ref = sum(r[0].sum() for r in rec if r is not None)
		cupy.random.seed(3)
		with gpu_for_all_calls():
			_, rec = trace(asm, optics_device='cuda')
		self.assertLess(abs(sum(r[0].sum() for r in rec if r is not None) - ref)/ref, .02)
		with self.assertRaises(ValueError):
			trace(asm, optics_device='gpu')

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_alone_and_threshold(self):
		"""
		A surface with optics of its own runs them on the GPU too (group of one), for calls of at least
		TracerEngine.optics_gpu_min hits; smaller calls stay on the CPU.
		"""
		mirror = oc.Reflector(oc.rf.Constant(.2), oc.rf.Diffuse())
		asm = Assembly(objects=[AssembledObject(Surface(RectPlateGM(4., 4.), mirror), bounds=BoundaryBox([[-2., -2., -.1], [2., 2., .1]]))])
		seen = []
		orig = oc.Reflector.__call__
		def spy(self, geometry, rays, selector):
			seen.append((len(selector), getattr(geometry, 'xp', None) is not None))
			return orig(self, geometry, rays, selector)
		oc.Reflector.__call__ = spy
		try:
			n = rays().get_num_rays()
			for lowest, on_gpu in ((0, True), (n + 1, False)):
				seen.clear()
				TracerEngine.optics_gpu_min, saved = lowest, TracerEngine.optics_gpu_min
				try:
					trace(asm, optics_device='cuda')
				finally:
					TracerEngine.optics_gpu_min = saved
				self.assertTrue(seen)
				self.assertEqual(set(g for _, g in seen), {on_gpu})
		finally:
			oc.Reflector.__call__ = orig

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_parts_same_values(self):
		"""The deterministic parts give the same values on CuPy arrays as on NumPy arrays."""
		import cupy
		from tracer import reflectance as rf, optics
		from tracer.spatial_geometry import rotation_to_z
		rng = N.random.default_rng(4)
		d = rng.normal(size=(3, 500)); d /= N.sqrt((d**2).sum(axis=0))
		n = rng.normal(size=(3, 500)); n /= N.sqrt((n**2).sum(axis=0))
		n[:,0] = [0., 0., 1.] # singular case of rotation_to_z
		tab = rf.Angular(thetas=N.linspace(0., N.pi/2., 5), values=N.linspace(.1, .6, 5))
		iam = rf.Angular(.9, IAM=(.2, 1.5))
		for f in (lambda d, n: optics.reflections(d, n), lambda d, n: rotation_to_z(n.T),
				lambda d, n: tab.fraction(abs((d*n).sum(axis=0))), lambda d, n: iam.fraction(abs((d*n).sum(axis=0)))):
			N.testing.assert_allclose(cupy.asnumpy(f(cupy.asarray(d), cupy.asarray(n))), f(d, n), rtol=1e-13, atol=1e-15)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_spectral_parts_same_values(self):
		"""Absorptances depending on wavelength: the same values on the GPU (materials evaluated on the CPU)."""
		import cupy
		from tracer import reflectance as rf
		class Metal(object):
			def m(self, wl):
				wl = N.asarray(wl, dtype=float)
				return 1.2 + 2e-3*wl + 1j*(3. + 1e-3*wl)
		rng = N.random.default_rng(5)
		nr = 2000
		d = rng.normal(size=(3, nr)); d /= N.sqrt((d**2).sum(axis=0))
		nrm = N.tile(N.c_[[0., 0., 1.]], nr)
		d[2] = -N.abs(d[2])
		wl = rng.uniform(400., 1000., nr)
		b = RayBundle(N.zeros((3, nr)), d, energy=N.ones(nr), wavelengths=wl)
		class G(object):
			def get_normals(self):
				return nrm
		hit = rf.Hit(G(), b, N.arange(nr))
		parts = (rf.Spectral(N.r_[400., 700., 1000.], N.r_[.1, .5, .3]),
			rf.AngularSpectral(N.linspace(0., N.pi/2., 4), N.r_[400., 1000.], N.linspace(.1, .9, 8)),
			rf.FresnelConductor(Metal()), rf.FresnelConductor(1.5 + 2j))
		for part in parts:
			N.testing.assert_allclose(cupy.asnumpy(part.reflected_fraction(hit.on(cupy))), part.reflected_fraction(hit),
				rtol=1e-12, atol=1e-14, err_msg=type(part).__name__)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_samplers_same_statistics(self):
		"""SemiDiffuse and the adjoint samplers: the same mean direction and weight on the GPU (other draws)."""
		import cupy
		from tracer import reflectance as rf
		rng = N.random.default_rng(6)
		nr = 200000
		d = rng.normal(size=(3, nr)); d /= N.sqrt((d**2).sum(axis=0))
		d[2] = -N.abs(d[2])
		nrm = N.tile(N.c_[[0., 0., 1.]], nr)
		b = RayBundle(N.zeros((3, nr)), d, energy=N.ones(nr))
		class G(object):
			def get_normals(self):
				return nrm
		hit = rf.Hit(G(), b, N.arange(nr))
		semi = rf.SemiDiffuse(angular_range=.8, ang_range=1.2)
		table = rf.SpecularDiffuse(N.r_[.2, .9], thetas=N.r_[0., N.pi/2.])
		for dist in (semi, rf.AdjointSemiDiffuse(semi), rf.AdjointSpecularDiffuse(table)):
			stats = []
			for h, n_ in ((hit, nrm), (hit.on(cupy), cupy.asarray(nrm))):
				w_dirs, w = dist.sample(h, n_)
				w_dirs = cupy.asnumpy(w_dirs)
				w = N.ones(nr) if w is None else cupy.asnumpy(w)
				stats.append((w_dirs[2].mean(), w.mean(), w_dirs[2].std()/N.sqrt(nr), w.std()/N.sqrt(nr)))
			(z0, w0, sz0, sw0), (z1, w1, sz1, sw1) = stats
			self.assertLess(abs(z1 - z0), 5.*N.hypot(sz0, sz1), type(dist).__name__)
			self.assertLess(abs(w1 - w0), 5.*N.hypot(sw0, sw1) + 1e-12, type(dist).__name__)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_tables_same_statistics(self):
		"""Tabulated BRDFs and BSDFs (exact weights included) and the MERL sampler: same statistics on the GPU."""
		import cupy
		from tracer import reflectance as rf, brdf
		rng = N.random.default_rng(7)
		nr = 100000
		d = rng.normal(size=(3, nr)); d /= N.sqrt((d**2).sum(axis=0))
		d[2] = -N.abs(d[2])
		nrm = N.tile(N.c_[[0., 0., 1.]], nr)
		b = RayBundle(N.zeros((3, nr)), d, energy=N.ones(nr), wavelengths=rng.uniform(400., 1000., nr))
		class G(object):
			def get_normals(self):
				return nrm
		hit = rf.Hit(G(), b, N.arange(nr))
		ti, tr, ph = N.radians(N.arange(0., 90., 10.)), N.radians(N.linspace(0., 90., 19)), N.radians(N.linspace(0., 180., 19))
		ct = brdf.CookTorranceBRDF(m=1.5 + 3j, alpha=.3, R_lam=.1)
		th_h = N.linspace(0., 1., 90)[:,None,None]
		lobe = N.broadcast_to(1500.*(.1 + N.exp(-(th_h/.2)**2)), (3, 90, 90, 180)).copy()
		dists = {'table': brdf.BRDFTable.from_model(ct, ti, tr, ph),
			'exact weights': brdf.BRDFTable.from_model(ct, ti, tr, ph, exact_weights=True),
			'spectral': brdf.BRDFTable.from_model(lambda a, b_, c, wavelength: (1. + 1e-3*wavelength)*N.cos(b_)/N.pi*.3 + 0.*a,
				ti, tr, ph, wavelengths=N.r_[400., 700., 1000.]),
			'bsdf': brdf.BSDFTable.from_model(brdf.RoughDielectricBSDF(1., 1.5, .3), ti, tr, ph),
			'merl': brdf.MERLSampler(data=lobe, theta_i_step=N.radians(10.))}
		for name, dist in dists.items():
			stats = []
			for h, n_ in ((hit, nrm), (hit.on(cupy), cupy.asarray(nrm))):
				o, w = (cupy.asnumpy(a) for a in dist.sample(h, n_))
				stats.append((w, o[2]*w))
			for (a, b_) in zip(*stats):
				self.assertLess(abs(a.mean() - b_.mean()), 5.*N.hypot(a.std(), b_.std())/N.sqrt(nr) + 1e-12, name)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_brdf_values(self):
		"""BRDF values (tables through cupyx.scipy's interpolator, Cook-Torrance): the CPU values on the GPU."""
		import cupy
		from tracer import brdf
		rng = N.random.default_rng(8)
		n = 5000
		ti, tr, ph, wl = rng.uniform(0., 1.5, n), rng.uniform(0., 1.5, n), rng.uniform(-6., 6., n), rng.uniform(400., 1000., n)
		ct = brdf.CookTorranceBRDF(m=1.5 + 3j, alpha=.3, R_lam=.1)
		g = (N.radians(N.arange(0., 90., 10.)), N.radians(N.linspace(0., 90., 19)), N.radians(N.linspace(0., 180., 19)))
		grey = brdf.BRDFTable.from_model(ct, *g)
		spec = brdf.BRDFTable.from_model(lambda a, b, c, wavelength: (1. + 1e-3*wavelength)*N.cos(b) + 0.*a, *g,
			wavelengths=N.r_[400., 700., 1000.])
		for f, args in ((ct.evaluate, (ti, tr, ph)), (grey.evaluate, (ti, tr, ph)), (spec.evaluate, (ti, tr, ph, wl)),
				(grey.DHR, (ti,)), (spec.DHR, (ti, wl))):
			N.testing.assert_allclose(cupy.asnumpy(f(*[cupy.asarray(a) for a in args])), f(*args), rtol=1e-12, atol=1e-15)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_nee_and_spectral_functions(self):
		"""
		Functions run with rays kept on the GPU, on the same inputs as on the CPU (draws given): BRDF
		and BSDF values and densities (next-event estimation), the adapters' spectral reflectances,
		spectral resampling, wavelength collapse, the rough dispersive mixture, the tally's bins.
		"""
		import cupy
		from tracer import brdf, spectral, dispersion, reflectance as rf
		from tracer.backward.bsdf import ReflectorAdapter
		from tracer.backward.tally import Tally
		from tracer.refraction import Refractor, Rough
		from tracer.media import Medium
		on, host = cupy.asarray, cupy.asnumpy
		def same(gpu, cpu, msg):
			N.testing.assert_allclose(host(gpu), cpu, rtol=1e-11, atol=1e-14, err_msg=msg)
		class Metal(object):
			def m(self, wl):
				wl = N.asarray(wl, dtype=float)
				return (.2 + wl/2000.) + 1j*(2. + wl/400.)
		class Glass(object):
			def m(self, wl):
				return 1.45 + 4e3/N.asarray(wl, dtype=float)**2
		rng = N.random.default_rng(9)
		n, grid = 3000, N.linspace(400., 800., 9)
		ti = rng.uniform(0., 1.4, n)
		o = rng.normal(size=(3, n)); o /= N.sqrt((o**2).sum(axis=0))
		up = o.copy(); up[2] = N.abs(up[2])
		wl = rng.uniform(400., 800., n)
		th = N.linspace(0., N.pi/2., 7)
		ct = brdf.CookTorranceBRDF(Metal(), alpha=.3, R_lam=.1)
		models = (('Cook-Torrance', ct, wl), ('Cook-Torrance grey', brdf.CookTorranceBRDF(m=1.5 + 3j, alpha=lambda t: .2 + .1*t), None),
			('table spectral, exact weights', brdf.BRDFTable.from_model(ct, th, th, N.linspace(0., N.pi, 7), wavelengths=grid,
				exact_weights=True), wl),
			('table of a function', brdf.BRDFTable.from_model(lambda a, b, c: N.cos(b)/N.pi + 0.*a, th, th, N.linspace(0., N.pi, 7),
				exact_weights=True, interpolation='nodes'), None),
			('BSDF table', brdf.BSDFTable.from_model(lambda a, b, c: N.abs(N.cos(b))/N.pi + 0.*a, th, th,
				N.linspace(0., N.pi, 7)), None),
			('MERL sampler', brdf.MERLSampler(data=N.full((3, 90, 90, 180), 1500./N.pi), channel='red', theta_i_step=N.radians(5.)), None))
		for name, m, w in models:
			args = (ti, up if name != 'BSDF table' else o)
			same(m.value(*[on(a) for a in args], None if w is None else on(w)), m.value(*args, w), name + ' value')
			same(m.pdf(*[on(a) for a in args], None if w is None else on(w)), m.pdf(*args, w), name + ' pdf')
		same(models[0][1].pdf(on(ti), on(up), grid, True), models[0][1].pdf(ti, up, grid, True), 'Cook-Torrance pdf, hyperspectral')
		rd = brdf.RoughDielectricBSDF(1., 1.5, .2)
		eta = N.where(rng.uniform(size=n) < .5, 1., 1.5)
		for f in (rd.value, rd.pdf):
			same(f(on(ti), on(o), on(eta)), f(ti, o, eta), 'rough dielectric ' + f.__name__)
		# adapters' reflectances, per ray (one wavelength each) and per node of a grid
		d = -up; nrm = N.tile(N.c_[[0., 0., 1.]], n)
		for a in (rf.Spectral(N.r_[380., 600., 820.], N.r_[.2, .7, .4]),
				rf.AngularSpectral(N.linspace(0., N.pi/2., 4), N.r_[400., 800.], N.linspace(.1, .9, 8)), rf.FresnelConductor(Metal())):
			ad = ReflectorAdapter(oc.Reflector(a, rf.Diffuse()))
			for wl_kind in (('mono', wl), ('grid', grid)):
				gpu_wl = (wl_kind[0], on(wl_kind[1]) if wl_kind[0] == 'mono' else wl_kind[1])
				same(ad._reflectance(on(d), on(nrm), gpu_wl), ad._reflectance(d, nrm, wl_kind), type(a).__name__ + ' ' + wl_kind[0])
		# spectra: resampling, integration, wavelength collapse with given draws
		S = rng.uniform(0., 1., (len(grid), n)); S[:, :50] = 0.; S[3, :50] = 2. # collapsed rays
		fine = spectral.merge_grids(grid, N.r_[455., 612.5])
		same(spectral.resample(on(S), grid, fine), spectral.resample(S, grid, fine), 'resample')
		same(spectral.integrate(on(S), grid), spectral.integrate(S, grid), 'integrate')
		u = rng.uniform(size=n)
		for k, (a, b) in enumerate(zip(dispersion.collapse(on(S), grid, on(u)), dispersion.collapse(S, grid, u))):
			same(a, b, 'collapse %d' % k)
		same(dispersion.tag_wavelengths(on(S), grid), dispersion.tag_wavelengths(S, grid), 'tag wavelengths')
		media = dispersion.Media([Glass()])
		ref = N.where(rng.uniform(size=n) < .5, 1., Glass().m(grid[0]))
		same(media.node_indices(on(ref), on(S), grid), media.node_indices(ref, S, grid), 'media node indices')
		# rough dispersive mixture (Refractor's hyperspectral sampling and its adapter)
		refr = Refractor((Medium(1.), Medium(Glass())), Rough(.2))
		side = (rng.uniform(size=n) < .5).astype(int)
		ei, eo = (N.array([N.real(Glass().m(grid))*0. + 1., N.real(Glass().m(grid))])[k].T for k in (side, 1 - side))
		c = dispersion.node_probabilities(S, grid)
		same(refr.mixture_pdf(on(ti), on(o), on(ei), on(eo), on(c)), refr.mixture_pdf(ti, o, ei, eo, c), 'mixture pdf')
		same(refr.node_values(on(ti), on(o), on(ei), on(eo)), refr.node_values(ti, o, ei, eo), 'node values')
		# tally: spectral and colour bins summed on the GPU, read at batch()
		bins = rng.integers(0, 7, n)
		for color in (False, True):
			t_cpu, t_gpu = (Tally(bins, 7, grid, color=color) for k in range(2))
			ids = rng.integers(0, n, 400)
			t_cpu._bin_spectra(ids, S[:, :400]); t_gpu._bin_spectra(on(ids), on(S[:, :400]))
			t_gpu._gather()
			N.testing.assert_allclose(t_gpu.xyz if color else t_gpu.spectral, t_cpu.xyz if color else t_cpu.spectral, rtol=1e-12,
				err_msg='tally color=%s' % color)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_photon_map(self):
		"""Photon map trees on the GPU (cupyx.scipy.spatial.KDTree): the same radiance estimates."""
		import cupy
		from tracer.backward.caustics import PhotonMap
		rng = N.random.default_rng(9)
		class Lambert(object): # adapter: f cos = cos/pi
			def f_cos(self, d, w, normals):
				return N.abs(N.sum(w*normals, axis=0))/N.pi
		maps = [PhotonMap(10, xp=xp) for xp in (N, cupy)]
		pts = N.vstack((rng.uniform(-1., 1., (2, 5000)), N.zeros(5000)))
		dirs = N.tile(N.c_[[0., .6, -.8]], 5000)
		power = rng.uniform(0., 1., 5000)
		for m in maps:
			m.add('s', pts, dirs, power)
			m.build()
		q = N.vstack((rng.uniform(-.8, .8, (2, 300)), N.zeros(300)))
		d = N.tile(N.c_[[0., 0., -1.]], 300)
		nrm = N.tile(N.c_[[0., 0., 1.]], 300)
		a, b = (m.radiance('s', q, d, nrm, Lambert()) for m in maps)
		N.testing.assert_allclose(b, a, rtol=1e-12)

	@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
	def test_gpu_emitters(self):
		"""Emitters on CuPy arrays: the CPU densities; samples towards the emitter with their density."""
		import cupy
		from tracer.surface import Surface
		from tracer.flat_surface import RoundPlateGM
		from tracer.sphere_surface import SphericalGM
		from tracer.backward import SurfaceEmitter
		from tracer.backward.emitters import DirectionalEmitter
		from tracer.backward.guiding import Guide, guided_cosine_directions
		rng = N.random.default_rng(10)
		n = 50000
		points = N.vstack((rng.uniform(-2., 2., (2, n)), N.zeros(n)))
		lamp = Surface(RoundPlateGM(1.), oc.LambertianReceiver(1.), location=N.r_[0., 0., 4.])
		ball = Surface(SphericalGM(.5), oc.LambertianReceiver(1.), location=N.r_[1., 0., 2.])
		ems = [SurfaceEmitter(lamp, exitance=10., side='back'), SurfaceEmitter(ball, exitance=5.),
			DirectionalEmitter(N.r_[0., .3, -1.], 1000., half_angle=.05)]
		def not_grazing(e, w):
			"""Directions not grazing a surface emitter: its density goes as 1/cos, amplifying rounding."""
			if not hasattr(e, 'surface'):
				return slice(None)
			g, R, t = e._geometry()
			v, d = N.dot(R.T, points - t[:,None]), N.dot(R.T, w)
			return N.abs(N.sum(g._outward_normals(v + g._intersect_local(v, d)*d)*d, axis=0)) > 1e-2
		for e in ems:
			w, p = e.sample_from(points)
			a, b = e.pdf(points, w), cupy.asnumpy(e.pdf(cupy.asarray(points), cupy.asarray(w)))
			ok = not_grazing(e, w)
			N.testing.assert_allclose(b[ok], a[ok], rtol=1e-9)
			w_gpu, p_gpu = (cupy.asnumpy(a) for a in e.sample_from(cupy.asarray(points)))
			ok = not_grazing(e, w_gpu) # on the emitter, with its density
			N.testing.assert_allclose(p_gpu[ok], e.pdf(points, w_gpu)[ok], rtol=1e-9)
			N.testing.assert_allclose((w_gpu**2).sum(axis=0), 1.)
		up = N.tile(N.c_[[0., 0., 1.]], n)
		d, wt = guided_cosine_directions(points, up, N.pi/2., Guide(ems, .5))
		d_gpu, wt_gpu = (cupy.asnumpy(a) for a in guided_cosine_directions(cupy.asarray(points), cupy.asarray(up), N.pi/2., Guide(ems, .5)))
		# unbiased weights: E[weight * g(direction)] the same, for g = cos
		a, b = wt*d[2], wt_gpu*d_gpu[2]
		self.assertLess(abs(a.mean() - b.mean()), 5.*N.hypot(a.std(), b.std())/N.sqrt(n))

if __name__ == '__main__':
	unittest.main()

def FOG():
	from tracer.media import Medium, HenyeyGreenstein
	return Medium(1., attenuation=.05, scattering=HenyeyGreenstein(.04, .5))

def media_scene(fog=True):
	"""
	In a scattering medium (FOG): glass spheres sharing a refractive optics, plates sharing a diffuse
	reflector seen through the medium, and a floor sharing a Lambertian receiver: the first two need
	the host.
	"""
	from tracer.media import Medium, HenyeyGreenstein
	from tracer.refraction import Refractor
	glass, around = Medium(1.5), FOG() if fog else Medium(1.)
	medium = around if fog else None # without fog: rays untagged (legacy, ref_index only)
	lens = oc.accounted(Refractor((around, glass)), *(('Location', 'Attenuator') if fog else ('Location',)))
	foggy = oc.accounted(oc.Reflector(oc.rf.Constant(.3), oc.rf.Diffuse(), medium=medium), 'Location')
	floor = oc.accounted(oc.Reflector(oc.rf.Constant(.4), oc.rf.Diffuse(), medium=medium), 'Absorber')
	rng = N.random.default_rng(8)
	objs = [AssembledObject(Surface(RectPlateGM(10., 10.), floor), bounds=BoundaryBox([[-5., -5., -.1], [5., 5., .1]]),
		transform=generate_transform(N.r_[1., 0., 0.], 0., N.c_[[0., 0., -3.5]]))]
	for k in range(30):
		pos = N.c_[[-3. + 1.2*(k % 6), -3. + 1.2*(k//6), rng.uniform(-1., 2.)]] # apart: no object inside another
		if k % 2:
			surf = Surface(SphericalGM(.4), oc.copy_optical_manager(lens))
		else:
			surf = Surface(RectPlateGM(.8, .8), oc.copy_optical_manager(foggy))
		objs.append(AssembledObject(surf, bounds=BoundaryBox([[-.6]*3, [.6]*3]), transform=generate_transform(N.r_[0., 0., 1.], 0., pos)))
	return Assembly(objects=objs)

@unittest.skipUnless(HAVE_CUPY and warp is not None, 'needs CuPy, Warp and a CUDA GPU')
class TestRaysOnDevice(unittest.TestCase):
	"""
	Rays kept on the GPU between bounces (TracerEngine.keep_rays_on_device): the same trees, records
	and escaping rays as rays copied to the host at each bounce, with the same kernel and the same
	optics and random numbers on the GPU. Groups whose optics or accountants need the host (different
	accountants on one function, refraction, media) are processed there and their rays brought back.
	"""
	def run_both(self, asm, media=None, small=0, host_groups=None, rtol=0.):
		import cupy
		from tracer.warp_backend import WarpClosestHit
		from tracer.media import Medium
		calls = []
		orig = TracerEngine._device_groups
		def spy(self, *args):
			calls.append(1)
			return orig(self, *args)
		saved = WarpClosestHit.SMALL, TracerEngine.keep_rays_on_device, TracerEngine.device_group_min
		WarpClosestHit.SMALL = small # 0: every bounce on the GPU, whatever its size
		TracerEngine.device_group_min = 0 # every group on the GPU, whatever its size
		TracerEngine._device_groups = spy
		out = []
		try:
			for keep in (False, True):
				TracerEngine.keep_rays_on_device = keep
				escaped = []
				def escape(b):
					self.assertIs(type(b.get_energy()), N.ndarray)
					escaped.append(b.get_energy().sum())
				for s in asm.get_surfaces():
					if hasattr(s.get_optics_manager(), 'reset'):
						s.get_optics_manager().reset()
				cupy.random.seed(2)
				N.random.seed(5)
				b = rays()
				if media == 'fog':
					b.set_medium(FOG())
				elif media == 'legacy':
					b.set_ref_index(N.ones(b.get_num_rays()))
				e = TracerEngine(asm, loglevel=logging.NOTSET)
				with gpu_for_all_calls():
					e.ray_tracer(b, reps=20, min_energy=1e-9, tree=True, accel=True, escape=escape,
						backend='warp', device='cuda:0', optics_device='cuda')
				records = [s.get_optics_manager().get_all_hits() if hasattr(s.get_optics_manager(), 'get_all_hits') else None
					for s in asm.get_surfaces()]
				out.append(((e.tree, records), escaped, len(calls)))
				if keep and host_groups is not None:
					self.assertEqual(e.host_groups, host_groups)
				calls.clear()
		finally:
			WarpClosestHit.SMALL, TracerEngine.keep_rays_on_device, TracerEngine.device_group_min = saved
			TracerEngine._device_groups = orig
		(host, esc_host, n_host), (dev, esc_dev, n_dev) = out
		self.assertEqual(n_host, 0)
		self.assertGreater(n_dev, 0) # the bounces ran with the rays on the GPU
		for level in range(dev[0].num_bunds()):
			self.assertIs(type(dev[0][level].get_vertices()), N.ndarray) # the tree is on the host
		assert_same(self, host, dev, rtol)
		N.testing.assert_allclose(esc_dev, esc_host, rtol=rtol, atol=0.)
		self.assertTrue(len(esc_dev))

	def test_shared_and_own_optics(self):
		"""Specular and Lambertian scenes: shared, unshared, one-sided, mixed accountants."""
		for stochastic in (False, True):
			with self.subTest(stochastic=stochastic):
				self.run_both(scene(stochastic))

	def test_back_to_host(self):
		"""Bundles falling below WarpClosestHit.SMALL rays continue on the host."""
		self.run_both(scene(True), small=15000)

	def test_media(self):
		"""Refraction, scattering media, attenuation: processed with the rays on the GPU."""
		# attenuations now computed on the GPU (other rounding): within 1e-12
		self.run_both(media_scene(), media='fog', host_groups=0, rtol=1e-12)

	def test_untagged_rays(self):
		"""Untagged rays (ref_index only): their sides found from their values on the host."""
		self.run_both(media_scene(fog=False), media='legacy', host_groups=0, rtol=1e-12)

	def test_periodic(self):
		"""Periodic boundaries in a scattering medium, keeping the path left to the next scattering."""
		from tracer.periodic import Periodic
		fog = FOG()
		walls = oc.accounted(Periodic(4., fog), 'Location')
		floor = oc.accounted(oc.Reflector(oc.rf.Constant(.4), oc.rf.Diffuse(), medium=fog), 'Absorber')
		objs = [AssembledObject(Surface(RectPlateGM(4., 4.), floor), bounds=BoundaryBox([[-2., -2., -.1], [2., 2., .1]]),
			transform=generate_transform(N.r_[1., 0., 0.], 0., N.c_[[0., 0., -3.5]]))]
		for k, (axis, pos) in enumerate(((N.r_[0., 1., 0.], [2., 0., -1.5]), (N.r_[0., 1., 0.], [-2., 0., -1.5]),
				(N.r_[1., 0., 0.], [0., 2., -1.5]), (N.r_[1., 0., 0.], [0., -2., -1.5]))):
			sign = 1. if k % 2 == 0 else -1.
			objs.append(AssembledObject(Surface(RectPlateGM(4., 4.), oc.copy_optical_manager(walls)),
				bounds=BoundaryBox([[-2.1]*3, [2.1]*3]), transform=generate_transform(axis, sign*N.pi/2., N.c_[pos])))
		self.exact_both(Assembly(objects=objs), lambda: rays_in(FOG()), rtol=1e-12)
		# every group small: processed on host copies of its rays only, the same records
		self.exact_both(Assembly(objects=objs), lambda: rays_in(FOG()), rtol=1e-12, group_min=10**9)

	def exact_both(self, asm, make_rays, rtol, group_min=0):
		"""
		Rays kept on the GPU and rays copied to the host at each bounce, with the same draws
		(shared_draws): every record of every surface the same to rounding, no group on the host
		(group_min > 0: groups with fewer hits processed on a host copy of their rays, see
		TracerEngine.device_group_min).
		"""
		from tracer.warp_backend import WarpClosestHit
		saved = WarpClosestHit.SMALL, TracerEngine.keep_rays_on_device, TracerEngine.device_group_min
		WarpClosestHit.SMALL = 0
		TracerEngine.device_group_min = group_min
		res = []
		try:
			for keep in (False, True):
				TracerEngine.keep_rays_on_device = keep
				for surf in asm.get_surfaces():
					surf.get_optics_manager().reset()
				e = TracerEngine(asm, loglevel=logging.NOTSET)
				with shared_draws(3), gpu_for_all_calls():
					e.ray_tracer(make_rays(), reps=40, min_energy=1e-9, tree=False, accel=True, backend='warp', device='cuda:0',
						optics_device='cuda')
				res.append(records(asm))
				# no bundle left on the surfaces after the trace (GPU memory released)
				self.assertEqual([s for s in asm.get_surfaces() if hasattr(s, '_current_bundle')], [])
			self.assertEqual(e.host_groups, 0)
			if group_min:
				self.assertGreater(e.small_groups, 0)
		finally:
			WarpClosestHit.SMALL, TracerEngine.keep_rays_on_device, TracerEngine.device_group_min = saved
		a, b = res
		self.assertEqual([len(x) for x in a], [len(x) for x in b])
		self.assertGreater(sum(x.size for x in a), 0)
		for k, (x, y) in enumerate(zip(a, b)):
			# relative to the record's scale (hit coordinates and energies near 0 differ by rounding only)
			N.testing.assert_allclose(y, x, rtol=rtol, atol=rtol*N.abs(x).max(initial=0.), err_msg='record %d' % k)

	def test_hyperspectral(self):
		"""
		Hyperspectral rays kept on the GPU (spectra there): dispersive absorbing glass (wavelength
		collapse), smooth and rough, and a reflector with angle- and wavelength-dependent absorptance.
		"""
		from tracer.refraction import Refractor, Rough
		from tracer.media import Medium
		from tracer import spectral, reflectance as rf
		class Glass(object):
			# weakly absorbing (optical depths ~1e-9): the attenuated energy E (1 - exp(-tau)) is computed
			# without cancellation (media.attenuate), so the CPU and GPU agree to rounding here too
			def m(self, wl):
				wl = N.asarray(wl, dtype=float)
				return 1.45 + 4e3/wl**2 + 1j*(2e-7 + 1e-10*wl)
		K = 9
		grid = N.linspace(400., 1400., K)
		def hrays():
			b = rays(20000)
			S = N.random.uniform(.5, 1., (K, 20000))
			b = RayBundle(b.get_vertices(), b.get_directions(), energy=spectral.integrate(S, grid), spectra=S,
				spectral_grid=grid, ref_index=N.ones(20000))
			b.set_medium(Medium(1.))
			return b
		air, glass = Medium(1.), Medium(Glass())
		reflector = oc.Reflector(rf.AngularSpectral(N.linspace(0., N.pi/2., 4), N.linspace(400., 1400., 5),
			N.random.default_rng(2).uniform(.1, .9, 20)), rf.Diffuse())
		cases = (('smooth glass', oc.accounted(Refractor((air, glass)), 'Attenuator', 'HyperspectralAttenuator')),
			('rough glass', oc.accounted(Refractor((air, glass), Rough(.2)), 'Attenuator', 'HyperspectralAttenuator')),
			('reflector', oc.accounted(reflector, 'Absorber', 'HyperspectralAbsorber')))
		for label, shared in cases:
			with self.subTest(label):
				rng = N.random.default_rng(7)
				asm = Assembly(objects=[AssembledObject(Surface(SphericalGM(.2), oc.copy_optical_manager(shared)),
					bounds=BoundaryBox([[-.3]*3, [.3]*3]), transform=generate_transform(N.r_[0., 0., 1.], 0.,
					N.c_[rng.uniform(-2.8, 2.8, 3)])) for k in range(60)])
				# arccos near normal incidence (angular absorptance) amplifies the rounding of cos
				self.exact_both(asm, hrays, rtol=1e-9)

	def test_bifacial(self):
		"""BiFacial plates (accounted optics on each side) with the rays on the GPU: the same records to rounding."""
		rng = N.random.default_rng(11)
		objs = []
		for k in range(40):
			axis = rng.normal(size=3)
			front = oc.LambertianReceiver(.4)
			back = oc.accounted(oc.Reflector(oc.rf.Constant(.3), oc.rf.Specular()), 'Location', 'Absorber')
			objs.append(AssembledObject(Surface(RectPlateGM(1., 1.), oc.BiFacial(front, back)),
				bounds=BoundaryBox([[-.8]*3, [.8]*3]),
				transform=generate_transform(axis/N.linalg.norm(axis), rng.uniform(0., N.pi), N.c_[rng.uniform(-2.5, 2.5, 3)])))
		self.assertTrue(objs[0].get_surfaces()[0].get_optics_manager().on_device_rays())
		self.exact_both(Assembly(objects=objs), rays, rtol=1e-12)

	def test_small_group_parents(self):
		"""Groups processed on host copies of their rays give the parents (indices in the bundle) of the GPU groups."""
		from tracer.warp_backend import WarpClosestHit
		parents = {0: [], 10**9: []}
		orig = TracerEngine._group_outgoing
		saved = WarpClosestHit.SMALL, TracerEngine.device_group_min
		WarpClosestHit.SMALL = 0
		try:
			for group_min in parents:
				TracerEngine.device_group_min = group_min
				def spy(self, bundle, rays_mins, surfaces, groups, record, *a):
					n = len(record)
					orig(self, bundle, rays_mins, surfaces, groups, record, *a)
					parents[group_min].extend(to_numpy(r.get_parents()) for r in record[n:])
				TracerEngine._group_outgoing = spy
				asm = scene()
				e = TracerEngine(asm, loglevel=logging.NOTSET)
				with shared_draws(4), gpu_for_all_calls():
					e.ray_tracer(rays(20000), reps=10, min_energy=1e-9, tree=False, accel=True, backend='warp',
						device='cuda:0', optics_device='cuda')
		finally:
			TracerEngine._group_outgoing = orig
			WarpClosestHit.SMALL, TracerEngine.device_group_min = saved
		a, b = parents[0], parents[10**9]
		self.assertGreater(len(a), 2)
		self.assertEqual(len(a), len(b))
		for x, y in zip(a, b):
			N.testing.assert_array_equal(x, y)

	def test_host_groups(self):
		"""A function shared with different accountants: processed on the host, its rays brought back."""
		self.run_both(scene())

@unittest.skipUnless(HAVE_CUPY and warp is not None, 'needs CuPy, Warp and a CUDA GPU')
class TestBackwardRaysOnDevice(unittest.TestCase):
	"""
	Backward tracing with the rays on the GPU (sensor rays drawn there, adjoint optics, next-event
	estimation, roulette and scores there): the flux of rays copied to the host at each bounce, within
	the noise, with no group processed on the host.
	"""
	def test_flux(self):
		from tracer.backward import SurfaceSensor, SurfaceEmitter, backward_trace
		from tracer.backward.emitters import PointEmitter
		lamp = Surface(RoundPlateGM(1.), oc.LambertianReceiver(1.), location=N.r_[0., 0., 4.])
		floor = Surface(RectPlateGM(20., 20.), oc.Lambertian(.4))
		receiver = Surface(RectPlateGM(6., 6.), oc.LambertianReceiver(1.), location=N.r_[0., 0., .01])
		objs = [AssembledObject(surfs=[lamp], bounds=[BoundaryBox([[-1.1, -1.1, 3.9], [1.1, 1.1, 4.1]])]),
			AssembledObject(surfs=[floor], bounds=[BoundaryBox([[-10., -10., -.1], [10., 10., .1]])]),
			AssembledObject(surfs=[receiver], bounds=[BoundaryBox([[-3., -3., 0.], [3., 3., .02]])])]
		rng = N.random.default_rng(0)
		shared = oc.Lambertian(.5)
		for k in range(30):
			x, y, z = rng.uniform(-4., 4.), rng.uniform(-4., 4.), rng.uniform(.5, 3.)
			objs.append(AssembledObject(surfs=[Surface(SphericalGM(.3), shared, location=N.r_[x, y, z])],
				bounds=[BoundaryBox([[x - .31, y - .31, z - .31], [x + .31, y + .31, z + .31]])]))
		engine = TracerEngine(Assembly(objects=objs), loglevel=logging.NOTSET)
		emitters = [SurfaceEmitter(lamp, exitance=1000., side='back'), PointEmitter(N.r_[2., 2., 3.5], 500.)]
		self.compare(engine, lambda: SurfaceSensor(receiver, 20000, side='front'), emitters)

	def test_pass_through(self):
		"""Shadow rays through filter panes (grey and spectral) and a transparent one, hyperspectral rays."""
		from tracer.backward import SurfaceSensor, SurfaceEmitter
		from tracer import reflectance as rf
		grid = N.linspace(400., 800., 9)
		lamp = Surface(RoundPlateGM(1.), oc.LambertianReceiver(1.), location=N.r_[0., 0., 4.])
		floor = Surface(RectPlateGM(20., 20.), oc.Lambertian(.4))
		receiver = Surface(RectPlateGM(6., 6.), oc.LambertianReceiver(1.), location=N.r_[0., 0., .01])
		objs = [AssembledObject(surfs=[lamp], bounds=[BoundaryBox([[-1.1, -1.1, 3.9], [1.1, 1.1, 4.1]])]),
			AssembledObject(surfs=[floor], bounds=[BoundaryBox([[-10., -10., -.1], [10., 10., .1]])]),
			AssembledObject(surfs=[receiver], bounds=[BoundaryBox([[-3., -3., 0.], [3., 3., .02]])])]
		panes = [oc.Filter(.2), oc.Filter(rf.Spectral(N.r_[400., 800.], N.r_[.8, .1])), oc.Transparent()]
		for k, z in enumerate((1., 2., 3.)):
			for j in range(4): # several surfaces per pane optics: grouped
				x = -3. + 2.*j
				objs.append(AssembledObject(surfs=[Surface(RectPlateGM(2., 6.), panes[k], location=N.r_[x + 1., 0., z])],
					bounds=[BoundaryBox([[x, -3., z - .01], [x + 2., 3., z + .01]])]))
		engine = TracerEngine(Assembly(objects=objs), loglevel=logging.NOTSET)
		emitters = [SurfaceEmitter(lamp, exitance=1000., side='back', spectrum=(grid, N.linspace(1., 2., 9)))]
		self.compare(engine, lambda: SurfaceSensor(receiver, 20000, side='front', spectral_grid=grid), emitters, spectral=True)

	def compare(self, engine, sensor, emitters, spectral=False):
		"""
		Rays kept on the GPU and rays copied to the host at each bounce, with the same draws
		(shared_draws): the same values (and spectral values) to rounding, no group on the host.
		"""
		from tracer.backward import backward_trace
		from tracer.warp_backend import WarpClosestHit
		saved = WarpClosestHit.SMALL, TracerEngine.keep_rays_on_device, TracerEngine.device_group_min
		WarpClosestHit.SMALL = TracerEngine.device_group_min = 0
		res = []
		try:
			for keep in (False, True):
				TracerEngine.keep_rays_on_device = keep
				with shared_draws(5), gpu_for_all_calls():
					b = backward_trace(engine, sensor(), emitters, nee=True, accel=True, reps=20, roulette=.05, backend='warp',
						device='cuda:0', optics_device='cuda')
				res.append(N.r_[b.values.ravel(), b.spectral.ravel()] if spectral else b.values.ravel())
			self.assertEqual(engine.host_groups, 0)
		finally:
			WarpClosestHit.SMALL, TracerEngine.keep_rays_on_device, TracerEngine.device_group_min = saved
		a, b = res
		self.assertGreater(a[0], 0.)
		N.testing.assert_allclose(b, a, rtol=1e-11, atol=1e-11*N.abs(a).max())

	def test_hyperspectral(self):
		"""
		Spectral sensor (hyperspectral rays), a spectral absorptance, spectral Cook-Torrance and a
		spectral BRDF table with exact weights (next-event estimation through both), a spectral lamp.
		"""
		from tracer.backward import SurfaceSensor, SurfaceEmitter
		from tracer import brdf, reflectance as rf
		class Metal(object):
			def m(self, wl):
				wl = N.asarray(wl, dtype=float)
				return (.2 + wl/2000.) + 1j*(2. + wl/400.)
		grid = N.linspace(400., 800., 9)
		lamp = Surface(RoundPlateGM(1.), oc.LambertianReceiver(1.), location=N.r_[0., 0., 4.])
		floor = Surface(RectPlateGM(20., 20.), oc.Reflector(rf.Spectral(N.r_[380., 600., 820.], N.r_[.2, .7, .4]), rf.Diffuse()))
		receiver = Surface(RectPlateGM(6., 6.), oc.LambertianReceiver(1.), location=N.r_[0., 0., .01])
		objs = [AssembledObject(surfs=[lamp], bounds=[BoundaryBox([[-1.1, -1.1, 3.9], [1.1, 1.1, 4.1]])]),
			AssembledObject(surfs=[floor], bounds=[BoundaryBox([[-10., -10., -.1], [10., 10., .1]])]),
			AssembledObject(surfs=[receiver], bounds=[BoundaryBox([[-3., -3., 0.], [3., 3., .02]])])]
		ct = brdf.CookTorranceBRDF(Metal(), alpha=.3, R_lam=.1)
		th = N.linspace(0., N.pi/2., 7)
		table = brdf.BRDFTable.from_model(ct, th, th, N.linspace(0., N.pi, 7), wavelengths=grid, exact_weights=True)
		rng = N.random.default_rng(0)
		for k, model in enumerate([ct, table]*10):
			x, y, z = rng.uniform(-4., 4.), rng.uniform(-4., 4.), rng.uniform(.5, 3.)
			objs.append(AssembledObject(surfs=[Surface(SphericalGM(.3), oc.Reflector(rf.Constant(0.), model), location=N.r_[x, y, z])],
				bounds=[BoundaryBox([[x - .31, y - .31, z - .31], [x + .31, y + .31, z + .31]])]))
		engine = TracerEngine(Assembly(objects=objs), loglevel=logging.NOTSET)
		emitters = [SurfaceEmitter(lamp, exitance=1000., side='back', spectrum=(N.r_[400., 800.], N.r_[1., 2.]))]
		self.compare(engine, lambda: SurfaceSensor(receiver, 20000, side='front', spectral_grid=grid), emitters, spectral=True)

	def test_rough_refraction(self):
		"""Rough glass spheres (Refractor, next-event estimation through the interface): clear and dispersive."""
		from tracer.backward import SurfaceSensor, SurfaceEmitter
		from tracer.refraction import Refractor, Rough
		from tracer import reflectance as rf
		from tracer.media import Medium
		class Glass(object):
			def m(self, wl):
				return 1.45 + 4e3/N.asarray(wl, dtype=float)**2
		grid = N.linspace(400., 800., 9)
		for dispersive in (False, True):
			with self.subTest(dispersive=dispersive):
				air = Medium(1.)
				glass = Medium(Glass()) if dispersive else Medium(1.5)
				lamp = Surface(RoundPlateGM(1.), oc.LambertianReceiver(1.), location=N.r_[0., 0., 4.])
				floor = Surface(RectPlateGM(20., 20.), oc.Reflector(rf.Constant(.6), rf.Diffuse()))
				receiver = Surface(RectPlateGM(6., 6.), oc.LambertianReceiver(1.), location=N.r_[0., 0., .01])
				objs = [AssembledObject(surfs=[lamp], bounds=[BoundaryBox([[-1.1, -1.1, 3.9], [1.1, 1.1, 4.1]])]),
					AssembledObject(surfs=[floor], bounds=[BoundaryBox([[-10., -10., -.1], [10., 10., .1]])]),
					AssembledObject(surfs=[receiver], bounds=[BoundaryBox([[-3., -3., 0.], [3., 3., .02]])])]
				shared = Refractor((air, glass), Rough(.2))
				rng = N.random.default_rng(1)
				for k in range(20):
					x, y, z = rng.uniform(-4., 4.), rng.uniform(-4., 4.), rng.uniform(.5, 3.)
					objs.append(AssembledObject(surfs=[Surface(SphericalGM(.3), shared, location=N.r_[x, y, z])],
						bounds=[BoundaryBox([[x - .31, y - .31, z - .31], [x + .31, y + .31, z + .31]])]))
				engine = TracerEngine(Assembly(objects=objs), loglevel=logging.NOTSET)
				emitters = [SurfaceEmitter(lamp, exitance=1000., side='back')]
				sensor = (lambda: SurfaceSensor(receiver, 20000, side='front', medium=air, spectral_grid=grid)) if dispersive \
					else (lambda: SurfaceSensor(receiver, 20000, side='front', medium=air))
				self.compare(engine, sensor, emitters, spectral=dispersive)
