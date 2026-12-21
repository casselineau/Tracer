"""
Usage: python benchmarks/speed/warp_closest_hit.py [n_rays]  (with this repository first on PYTHONPATH)

Prototype: fused closest-hit kernel (Kd traversal + flat rectangular plates) in Warp, CPU and CUDA,
compared with the Tracer NumPy path (KdTree.traversal + TracerEngine._intersect_ray).
"""
import sys, time, logging, importlib.util
import numpy as N
import warp as wp

import os
spec = importlib.util.spec_from_file_location('stage0', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stage0_profile.py'))
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)
from tracer.accel_tree import KdTree
from tracer.tracer_engine import TracerEngine
from tracer.ray_bundle import RayBundle
from tracer.sources import disk_bundle

wp.config.quiet = True
wp.init()

STACK = 64
stack_i = wp.types.vector(length=STACK, dtype=wp.int32)
stack_f = wp.types.vector(length=STACK, dtype=wp.float64)

@wp.func
def plate_hit(o: wp.vec3d, d: wp.vec3d, R: wp.mat33d, p: wp.vec3d, half: wp.vec2d) -> wp.float64:
	# Same steps as GeometryManager._to_local + FlatGeometryManager/FiniteFlatGM/RectPlateGM._intersect_local
	q = o - p
	vz = R[0, 2]*q[0] + R[1, 2]*q[1] + R[2, 2]*q[2]
	dz = R[0, 2]*d[0] + R[1, 2]*d[1] + R[2, 2]*d[2]
	inf = wp.float64(wp.inf)
	if wp.abs(dz) <= wp.float64(1e-7):
		return inf
	t = -vz/dz
	if t < wp.float64(1e-7):
		return inf
	vx = R[0, 0]*q[0] + R[1, 0]*q[1] + R[2, 0]*q[2]
	vy = R[0, 1]*q[0] + R[1, 1]*q[1] + R[2, 1]*q[2]
	dx = R[0, 0]*d[0] + R[1, 0]*d[1] + R[2, 0]*d[2]
	dy = R[0, 1]*d[0] + R[1, 1]*d[1] + R[2, 1]*d[2]
	x = vx + t*dx
	y = vy + t*dy
	if wp.abs(x) <= half[0] and wp.abs(y) <= half[1]:
		return t
	return inf

@wp.kernel
def closest_hit(orig: wp.array(dtype=wp.vec3d), dirs: wp.array(dtype=wp.vec3d),
		rot: wp.array(dtype=wp.mat33d), pos: wp.array(dtype=wp.vec3d), half: wp.array(dtype=wp.vec2d),
		always: wp.array(dtype=wp.int32),
		bmin: wp.vec3d, bmax: wp.vec3d,
		flag: wp.array(dtype=wp.int32), split: wp.array(dtype=wp.float64), child: wp.array(dtype=wp.int32),
		leaf_ptr: wp.array(dtype=wp.int32), leaf_surfs: wp.array(dtype=wp.int32),
		out_surf: wp.array(dtype=wp.int32), out_t: wp.array(dtype=wp.float64)):
	r = wp.tid()
	o = orig[r]
	d = dirs[r]
	best_t = wp.float64(wp.inf)
	best_s = wp.int32(-1)
	for k in range(always.shape[0]):
		s = always[k]
		t = plate_hit(o, d, rot[s], pos[s], half[s])
		if t < best_t or (t == best_t and s < best_s):
			best_t = t
			best_s = s
	inv = wp.vec3d(wp.float64(1.)/d[0], wp.float64(1.)/d[1], wp.float64(1.)/d[2])
	# root box (KdTree.intersect_bounds)
	t_min = wp.float64(0.)
	t_max = wp.float64(wp.inf)
	for i in range(3):
		lo = bmin[i]
		hi = bmax[i]
		if d[i] < wp.float64(0.):
			lo = bmax[i]
			hi = bmin[i]
		a = (lo - o[i])*inv[i]
		b = (hi - o[i])*inv[i]
		if a > b:
			tmp = a
			a = b
			b = tmp
		t_min = wp.max(t_min, a)
		t_max = wp.min(t_max, b)
	if t_max > wp.float64(0.) and not (t_min > t_max):
		st_node = stack_i()
		st_min = stack_f()
		st_max = stack_f()
		sp = int(0)
		node = int(0)
		while True:
			if best_t < t_min: # every remaining leaf starts beyond the best hit (ties still visited)
				break
			f = flag[node]
			if f != 3:
				sp_pos = split[node]
				pos_a = o[f]
				t_plane = (sp_pos - pos_a)*inv[f]
				c1 = child[node]
				c2 = c1 + 1
				if not ((pos_a < sp_pos) or (pos_a == sp_pos and d[f] <= wp.float64(0.))):
					c1 = c1 + 1
					c2 = c2 - 1
				if t_plane > t_max or t_plane <= wp.float64(0.):
					node = c1
				elif t_plane < t_min:
					node = c2
				else:
					st_node[sp] = c2
					st_min[sp] = t_plane
					st_max[sp] = t_max
					sp += 1
					node = c1
					t_max = t_plane
			else:
				for k in range(leaf_ptr[node], leaf_ptr[node + 1]):
					s = leaf_surfs[k]
					t = plate_hit(o, d, rot[s], pos[s], half[s])
					if t < best_t or (t == best_t and s < best_s):
						best_t = t
						best_s = s
				if sp == 0:
					break
				sp -= 1
				node = st_node[sp]
				t_min = st_min[sp]
				t_max = st_max[sp]
	out_surf[r] = best_s
	out_t[r] = best_t

def scene_arrays(asm, tree, device):
	surfs = asm.get_surfaces()
	F = N.array([s._temp_frame for s in surfs])
	half = N.array([s.get_geometry_manager()._half_dims[:, 0] for s in surfs])
	A = lambda x, dt: wp.array(N.ascontiguousarray(x), dtype=dt, device=device)
	return dict(rot=A(F[:, :3, :3], wp.mat33d), pos=A(F[:, :3, 3], wp.vec3d), half=A(half, wp.vec2d),
		always=A(tree.always_relevant.astype(N.int32), wp.int32),
		bmin=wp.vec3d(*map(float, tree.minpoint)), bmax=wp.vec3d(*map(float, tree.maxpoint)),
		flag=A(tree.node_flag.astype(N.int32), wp.int32), split=A(tree.node_split, wp.float64),
		child=A(tree.node_child.astype(N.int32), wp.int32), leaf_ptr=A(tree.leaf_ptr.astype(N.int32), wp.int32),
		leaf_surfs=A(tree.leaf_surfs.astype(N.int32), wp.int32))

def numpy_path(asm, tree, bund):
	engine = TracerEngine(asm, loglevel=logging.NOTSET)
	surfaces = asm.get_surfaces()
	t0 = time.perf_counter()
	with N.errstate(all='ignore'):
		_, rel = tree.traversal(bund)
	t1 = time.perf_counter()
	earliest, _, mins = engine._intersect_ray(bund, surfaces, rel)
	t2 = time.perf_counter()
	for s in surfaces:
		s.done()
	return earliest, mins, t1 - t0, t2 - t1

def warp_path(arrs, bund, device, reps=3):
	n = bund.get_num_rays()
	o = wp.array(N.ascontiguousarray(bund.get_vertices().T), dtype=wp.vec3d, device=device)
	d = wp.array(N.ascontiguousarray(bund.get_directions().T), dtype=wp.vec3d, device=device)
	out_s = wp.empty(n, dtype=wp.int32, device=device)
	out_t = wp.empty(n, dtype=wp.float64, device=device)
	ins = [o, d, arrs['rot'], arrs['pos'], arrs['half'], arrs['always'], arrs['bmin'], arrs['bmax'], arrs['flag'],
		arrs['split'], arrs['child'], arrs['leaf_ptr'], arrs['leaf_surfs']]
	wp.launch(closest_hit, dim=n, inputs=ins, outputs=[out_s, out_t], device=device) # compile + warm-up
	wp.synchronize_device(device)
	ts = []
	for _ in range(reps):
		t0 = time.perf_counter()
		wp.launch(closest_hit, dim=n, inputs=ins, outputs=[out_s, out_t], device=device)
		wp.synchronize_device(device)
		ts.append(time.perf_counter() - t0)
	return out_s.numpy(), out_t.numpy(), min(ts)

def transfer_time(bund, device, reps=3):
	ts = []
	for _ in range(reps):
		t0 = time.perf_counter()
		o = wp.array(N.ascontiguousarray(bund.get_vertices().T), dtype=wp.vec3d, device=device)
		d = wp.array(N.ascontiguousarray(bund.get_directions().T), dtype=wp.vec3d, device=device)
		out = wp.empty(bund.get_num_rays(), dtype=wp.float64, device=device)
		s = wp.empty(bund.get_num_rays(), dtype=wp.int32, device=device)
		out.numpy(); s.numpy()
		wp.synchronize_device(device)
		ts.append(time.perf_counter() - t0)
	return min(ts)

if __name__ == '__main__':
	asm = s0.plates_scene()
	n = len(asm.get_surfaces())
	tree = KdTree(asm, 8 + 1.3*N.log(n), loglevel=logging.NOTSET, min_leaf=1)
	nr = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
	N.random.seed(0)
	dd0 = N.r_[0.3, 0.2, -1.]/N.linalg.norm([0.3, 0.2, -1.])
	incoming = disk_bundle(nr, N.c_[[0., 0., 20.]], dd0, 6., 4.65e-3, 1000.)
	rng = N.random.default_rng(0)
	v = N.vstack((rng.uniform(-5, 5, nr), rng.uniform(-5, 5, nr), rng.uniform(0, 11, nr)))
	dd = rng.normal(size=(3, nr)); dd /= N.linalg.norm(dd, axis=0)
	inscene = RayBundle(v, dd, energy=N.ones(nr))
	arrs = {dev: scene_arrays(asm, tree, dev) for dev in ('cpu', 'cuda:0')}
	for name, b in (('incoming', incoming), ('in-scene isotropic', inscene)):
		e, m, t_trav, t_isec = numpy_path(asm, tree, b)
		print(f'{name}, {nr} rays: NumPy traversal {t_trav:.3f}s + intersection {t_isec:.3f}s = {t_trav + t_isec:.3f}s; hits {(e >= 0).sum()}')
		for dev in ('cpu', 'cuda:0'):
			s, t, tk = warp_path(arrs[dev], b, dev)
			same_s = (s == e).sum()
			fin = N.isfinite(m)
			rel = N.abs(t[fin] - m[fin])/m[fin] if fin.any() else N.zeros(1)
			tx = transfer_time(b, dev)
			print(f"  (transfers in+out {tx:.4f}s)")
			print(f'  warp {dev:6s}: {tk:.4f}s ({(t_trav + t_isec)/tk:.0f}x); same surface {same_s}/{nr}; max rel |dt| {rel.max():.1e}')
			bad = N.flatnonzero(s != e)
			if len(bad):
				print('    mismatches (ray, numpy surf/t, warp surf/t):', [(int(i), int(e[i]), float(m[i]), int(s[i]), float(t[i])) for i in bad[:5]])
