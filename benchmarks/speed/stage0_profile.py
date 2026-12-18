"""
Stage 0 baseline: profile three forward scenes (Kd-tree plates, Sandia field, scattering slab).
Usage: python benchmarks/speed/stage0_profile.py [plates] [field] [slab]
The slab scene needs tests/rt_benchmarks.py (not tracked yet): taken from this repository if present,
else from the directory in the RT_BENCHMARKS_DIR environment variable.
"""
import cProfile, pstats, time, sys, logging, importlib.util, json
import numpy as N
from scipy.constants import degree

from tracer.assembly import Assembly
from tracer.object import AssembledObject
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.boundary_shape import BoundaryBox
from tracer.optics_callables import LambertianReceiver
from tracer.tracer_engine import TracerEngine
from tracer.ray_bundle import RayBundle
from tracer.sources import buie_sunshape, disk_bundle
from tracer.spatial_geometry import rotx
from tracer.models.heliostat_field import HeliostatField, solar_vector
from tracer.models.one_sided_mirror import one_sided_receiver

import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RT_DIR = os.path.join(REPO, 'tests') if os.path.exists(os.path.join(REPO, 'tests', 'rt_benchmarks.py')) else os.environ.get('RT_BENCHMARKS_DIR', '')

def plates_scene(n=10):
	objs = []
	for z in (0., -1.):
		w = (n+1)*1.
		s = Surface(RectPlateGM(w, w), LambertianReceiver(0.6))
		o = AssembledObject(s, bounds=BoundaryBox([[-w/2, -w/2, 0.], [w/2, w/2, 0.]]))
		o.set_location(N.r_[0., 0., z])
		objs.append(o)
	for k in range(n):
		for i in range(n):
			for j in range(n):
				s = Surface(RectPlateGM(.8, .8), LambertianReceiver(0.9))
				o = AssembledObject(s, bounds=BoundaryBox([[-.4, -.4, 0.], [.4, .4, 0.]]))
				o.set_location(N.r_[i+.5-n/2., j+.5-n/2., k+1.])
				objs.append(o)
	return Assembly(objects=objs)

def run_plates(nrays):
	asm = plates_scene()
	bund = disk_bundle(nrays, N.c_[[0., 0., 20.]], N.r_[0.3, 0.2, -1.]/N.linalg.norm([0.3, 0.2, -1.]), 6., 4.65e-3, 1000.)
	e = TracerEngine(asm, loglevel=logging.NOTSET)
	e.ray_tracer(bund, reps=100, min_energy=1e-6, tree=False, accel=True)
	return len(asm.get_surfaces())

def run_field(nrays):
	pos = N.loadtxt(os.path.join(REPO, 'examples', 'sandia_hstat_coordinates.csv'), delimiter=',')
	pos[:, 1] -= 4.
	field = HeliostatField(pos, 6.1, 6.1, 0.04, 1e-3)
	th = 60.
	field.set_aim_height(th)
	field.track_sun(0., 35.05*degree, aim_points=N.tile(N.r_[0., 0., th], (len(pos), 1)))
	recobj = one_sided_receiver(11., 11.)
	tr = rotx(N.pi/-2); tr[2, 3] = th
	recobj.set_transform(tr)
	plant = Assembly(objects=[recobj], subassemblies=[field])
	sv = solar_vector(0., 35.05*degree)
	t = pos.T
	cent = N.r_[(t[0].min()+t[0].max())/2, (t[1].min()+t[1].max())/2, 0.]
	radius = 1.1*N.sqrt(((t[0].max()-t[0].min())/2)**2 + ((t[1].max()-t[1].min())/2)**2)
	bund = buie_sunshape(nrays, N.c_[300*sv + cent], N.array(-sv), radius, CSR=0.01, flux=1000., pre_process_CSR=False)
	e = TracerEngine(plant, loglevel=logging.NOTSET)
	e.ray_tracer(bund, reps=100, min_energy=1e-6, tree=False, accel=True)
	return len(plant.get_surfaces())

def run_slab(nrays):
	spec = importlib.util.spec_from_file_location('rt_benchmarks', os.path.join(RT_DIR, 'rt_benchmarks.py'))
	rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
	slab = rb.Slab(1., mu_a=0.1, mu_s=5., g=0.8, n=1.5)
	slab.trace_engine(nrays, incidence='diffuse', min_energy=1e-9, reps=5000)
	return 4

KEYS = {
	'kd_traversal': ('accel_tree.py', 'traversal'),
	'intersection': ('surface.py', 'register_incoming'),
	'select_rays': ('surface.py', 'select_rays'),
	'optics': ('surface.py', 'get_outgoing'),
	'inherit': ('ray_bundle.py', 'inherit'),
	'concatenate': ('ray_bundle.py', 'concatenate_rays'),
	'ray_tracer': ('tracer_engine.py', 'ray_tracer'),
}

def profile(name, fn, nrays):
	N.random.seed(0)
	pr = cProfile.Profile()
	t0 = time.perf_counter()
	pr.enable(); nsurf = fn(nrays); pr.disable()
	wall = time.perf_counter() - t0
	st = pstats.Stats(pr)
	out = {'scene': name, 'rays': nrays, 'surfaces': nsurf, 'wall_s': round(wall, 2)}
	for k, (f, fn_name) in KEYS.items():
		cum, calls = 0., 0
		for (file, line, func), (cc, nc, tt, ct, callers) in st.stats.items():
			if file.endswith(f) and func == fn_name:
				cum += ct; calls += nc
		out[k] = (round(cum, 2), calls)
	# top functions by own time
	rows = sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:12]
	out['top_tottime'] = [('%s:%s' % (fl.split('/')[-1], fn_), nc, round(tt, 2)) for (fl, ln, fn_), (cc, nc, tt, ct, _) in rows]
	print(json.dumps(out, indent=1)); sys.stdout.flush()

if __name__ == '__main__':
	which = sys.argv[1:] or ['plates', 'field', 'slab']
	runs = {'plates': (run_plates, 200000), 'field': (run_field, 200000), 'slab': (run_slab, 20000)}
	for w in which:
		fn, n = runs[w]
		profile(w, fn, n)
