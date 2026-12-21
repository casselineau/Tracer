"""
Usage: python benchmarks/speed/warp_engine.py [n_rays [plates|field|tubes ...]]  (with this repository first on PYTHONPATH)

Whole traces with TracerEngine.ray_tracer(accel=True), backend='numpy' against backend='warp' on
the CPU and the GPU, on the Stage 0 plates and heliostat field scenes, and on a quadric scene
(tubes: 400 finite cylinders under 400 spheres). The same seed is used for
each run, so stochastic optics draw the same numbers: the ray trees must be identical.
The Kd tree is built once per scene, and its build time is reported apart.
Each scene is traced as built (one receiver per surface) and with one optical function shared by
the receivers of equal parameters (copy_optical_manager: one optics call per iteration for all
of them, each surface keeping its own record); shared optical functions are also run on the GPU
(optics_device='cuda'), compared with NumPy in energy.
"""
import sys, os, time, logging, importlib.util
import numpy as N
from scipy.constants import degree

spec = importlib.util.spec_from_file_location('stage0', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stage0_profile.py'))
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.accel_tree import KdTree
from tracer.sources import buie_sunshape, disk_bundle
from tracer.spatial_geometry import rotx
from tracer.models.heliostat_field import HeliostatField, solar_vector
from tracer.models.one_sided_mirror import one_sided_receiver

def plates(nrays):
	asm = s0.plates_scene()
	N.random.seed(0)
	bund = disk_bundle(nrays, N.c_[[0., 0., 20.]], N.r_[0.3, 0.2, -1.]/N.linalg.norm([0.3, 0.2, -1.]), 6., 4.65e-3, 1000.)
	return asm, bund

def tubes(nrays, n=20):
	from tracer.surface import Surface
	from tracer.object import AssembledObject
	from tracer.boundary_shape import BoundaryBox
	from tracer.cylinder import FiniteCylinder
	from tracer.sphere_surface import SphericalGM
	from tracer.flat_surface import RectPlateGM
	from tracer.optics_callables import LambertianReceiver
	from tracer.spatial_geometry import generate_transform
	objs = []
	floor = AssembledObject(Surface(RectPlateGM(n + 2., n + 2.), LambertianReceiver(0.5)),
		bounds=BoundaryBox([[-n/2. - 1, -n/2. - 1, -1e-3], [n/2. + 1, n/2. + 1, 1e-3]]))
	objs.append(floor)
	for i in range(n):
		for j in range(n):
			x, y = i + .5 - n/2., j + .5 - n/2.
			tube = AssembledObject(Surface(FiniteCylinder(.6, 1.), LambertianReceiver(0.7)),
				bounds=BoundaryBox([[-.3, -.3, -.5], [.3, .3, .5]]),
				transform=generate_transform(N.r_[1., 0., 0.], N.pi/2., N.c_[[x, y, 1.]]))
			ball = AssembledObject(Surface(SphericalGM(.35), LambertianReceiver(0.7)),
				bounds=BoundaryBox([[-.35]*3, [.35]*3]), transform=generate_transform(N.r_[0., 0., 1.], 0., N.c_[[x + .5, y + .5, 2.5]]))
			objs += [tube, ball]
	asm = Assembly(objects=objs)
	N.random.seed(0)
	bund = disk_bundle(nrays, N.c_[[0., 0., 20.]], N.r_[0.3, 0.2, -1.]/N.linalg.norm([0.3, 0.2, -1.]), n/2., 4.65e-3, 1000.)
	return asm, bund

def field(nrays):
	pos = N.loadtxt(os.path.join(s0.REPO, 'examples', 'sandia_hstat_coordinates.csv'), delimiter=',')
	pos[:, 1] -= 4.
	fld = HeliostatField(pos, 6.1, 6.1, 0.04, 1e-3)
	th = 60.
	fld.set_aim_height(th)
	fld.track_sun(0., 35.05*degree, aim_points=N.tile(N.r_[0., 0., th], (len(pos), 1)))
	rec = one_sided_receiver(11., 11.)
	tr = rotx(N.pi/-2); tr[2, 3] = th
	rec.set_transform(tr)
	plant = Assembly(objects=[rec], subassemblies=[fld])
	sv = solar_vector(0., 35.05*degree)
	t = pos.T
	cent = N.r_[(t[0].min()+t[0].max())/2, (t[1].min()+t[1].max())/2, 0.]
	radius = 1.1*N.sqrt(((t[0].max()-t[0].min())/2)**2 + ((t[1].max()-t[1].min())/2)**2)
	N.random.seed(0)
	bund = buie_sunshape(nrays, N.c_[300*sv + cent], N.array(-sv), radius, CSR=0.01, flux=1000., pre_process_CSR=False)
	return plant, bund

def share_optics(asm):
	"""Optics with identical parameters (same class, same pickled state) share one optical function."""
	import pickle
	import tracer.optics_callables as oc
	first = {}
	for surf in asm.get_surfaces():
		opt = surf.get_optics_manager()
		model = opt.get_optics() if isinstance(opt, oc.AccountedOptics) else opt
		key = (type(opt).__name__, pickle.dumps(model))
		if key in first:
			surf._opt = oc.copy_optical_manager(first[key]) if isinstance(opt, oc.AccountedOptics) else first[key]
		else:
			first[key] = opt
	return len(first)

def trace(asm, bund, kd, **kw):
	e = TracerEngine(asm, loglevel=logging.NOTSET)
	N.random.seed(1)
	t0 = time.perf_counter()
	e.ray_tracer(bund, reps=100, min_energy=1e-6, tree=True, accel=True, Kd_Tree=kd, **kw)
	return time.perf_counter() - t0, e.tree

def same(a, b):
	if a.num_bunds() != b.num_bunds():
		return False
	return all(N.array_equal(getattr(a[l], g)(), getattr(b[l], g)()) for l in range(a.num_bunds())
		for g in ('get_vertices', 'get_directions', 'get_energy') + (('get_parents',) if l else ()))

if __name__ == '__main__':
	import warp as wp
	nrays = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
	devices = ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])
	scenes = {'plates': plates, 'field': field, 'tubes': tubes}
	names = sys.argv[2:] or list(scenes)
	for name, make in ((k, scenes[k]) for k in names):
		asm, bund = make(nrays)
		t0 = time.perf_counter()
		n = len(asm.get_surfaces())
		kd = KdTree(asm, 8 + 1.3*N.log(n), loglevel=logging.NOTSET, min_leaf=1)
		t_kd = time.perf_counter() - t0
		from tracer.warp_backend import WarpClosestHit
		unsup = len(WarpClosestHit(asm.get_surfaces(), kd, 'cpu').unsupported)
		print(f'{name}: {n} surfaces ({unsup} intersected with NumPy), {nrays} rays, Kd tree build {t_kd:.2f}s')
		t_base = None
		for optics in ('one per surface', 'shared'):
			if optics == 'shared':
				print(f'  {share_optics(asm)} shared optical functions:')
			else:
				print(f'  one optics per surface:')
			t_np, ref = trace(asm, bund, kd)
			t_base = t_base or t_np
			print(f'    numpy        {t_np:7.3f}s  ({t_base/t_np:.1f}x) ({ref.num_bunds()} bundles)')
			for dev in devices:
				trace(asm, bund, kd, backend='warp', device=dev) # compile / load, warm-up
				t_w, tr = trace(asm, bund, kd, backend='warp', device=dev)
				print(f'    warp {dev:7s} {t_w:7.3f}s  ({t_base/t_w:.1f}x), identical tree: {same(ref, tr)}')
			if optics == 'shared' and 'cuda:0' in devices:
				# Optics on the GPU too (CuPy): same distributions, other random numbers
				import cupy
				cupy.random.seed(1)
				trace(asm, bund, kd, backend='warp', device='cuda:0', optics_device='cuda') # warm-up
				t_g, tr = trace(asm, bund, kd, backend='warp', device='cuda:0', optics_device='cuda')
				reflected = lambda t: [t[l].get_energy().sum() for l in range(1, min(4, t.num_bunds())) if ref[l].get_energy().sum() > 0.]
				dev = N.max(N.abs(N.array(reflected(tr))/reflected(ref) - 1.))
				print(f'    + GPU optics  {t_g:7.3f}s  ({t_base/t_g:.1f}x), energy of bounces 1-3 within {100*dev:.2f}% of numpy')
