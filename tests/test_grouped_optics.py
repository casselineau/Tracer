"""
Optics shared by several surfaces (optics_callables: Receiver(), accounted(), copy_optical_manager())
and their hits processed in one call per iteration (TracerEngine.ray_tracer(group_optics=True)).
Deterministic optics: the same ray tree and the same record of each surface as one call per surface.
"""
import unittest
import logging

import numpy as N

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

def assert_same(test, a, b):
	tree_a, rec_a = a
	tree_b, rec_b = b
	test.assertEqual(tree_a.num_bunds(), tree_b.num_bunds())
	for level in range(tree_a.num_bunds()):
		for get in ('get_vertices', 'get_directions', 'get_energy') + (('get_parents',) if level else ()):
			N.testing.assert_array_equal(getattr(tree_b[level], get)(), getattr(tree_a[level], get)(), err_msg='level %i %s' % (level, get))
	for s, (ra, rb) in enumerate(zip(rec_a, rec_b)):
		if ra is None:
			continue
		for da, db in zip(ra, rb):
			N.testing.assert_array_equal(db, da, err_msg='record of surface %i' % s)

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
		"""Optics on the GPU (CuPy, its own random numbers): the same absorbed energy within its noise."""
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

if __name__ == '__main__':
	unittest.main()
