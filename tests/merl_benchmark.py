# -*- coding: utf-8 -*-
"""
Tracing measured MERL BRDFs (Matusik et al. 2003) with Tracer: is the measurement reproduced, and how
fast does each sampler converge?

Every sampler weights each ray with the measured value at its own direction (exact weights), so all
results are unbiased; the samplers differ only in the density directions are drawn from:
	MERLSampler - the data itself, on its own half-vector cells;
	tables on three grids with exact weights (BRDFTable.from_merl(..., exact_weights=True)).
References are integrals of the data at its native resolution: the directional-hemispherical
reflectance (DHR) by quadrature over half vectors with Gauss points inside each MERL theta_h bin, and
the energy reflected within rings around the mirror direction by quadrature over the polar angle about
the mirror direction. Quantities: DHR, cones of 0.2, 1 and 5 degrees around the mirror direction and
the band theta_r < 30 degrees, at theta_i = 10, 45, 70 and 80 degrees.

For each sampler, quantity and incidence: bias against the reference (z-score), relative variance per
ray v, time per ray t, and the time to reach a relative standard error of 1%: v t / 1e-4.

parts:
	all - every material of the directory (green channel), 10^6 rays per case;
	detail - a few materials: reflected energy maps, radial profiles around the mirror direction and
		convergence of running means, for the figures.

The MERL files are free for research use and not shipped with Tracer: download them from
https://people.csail.mit.edu/wojciech/BRDFDatabase/brdfs/ into one directory.
Not collected by pytest. Run from the repository root:
	OMP_NUM_THREADS=1 python -m tests.merl_benchmark <merl dir> <output dir> [--parts all detail] [--workers 6]
"""
import os, glob, json, time, argparse
from multiprocessing import Pool
import numpy as N

from tracer.brdf import BRDFTable, MERLBRDF, MERLSampler
from tracer import optics_callables as oc
from tests.test_optics_callables import incoming, hit

r = N.radians
THETAS = (10., 45., 70., 80.)
CONES = (.2, 1., 5.)
RAYS = 1000000
CHUNKS = 4
GRIDS = {
	'coarse table (θi 10°, θr 5°, φ 10°)': (r(N.arange(0., 90., 10.)), r(N.arange(0., 90.1, 5.)), r(N.arange(0., 180.1, 10.))),
	'medium table (θi 2°, θr 1°, φ packed 61)': (r(N.r_[N.arange(0., 88., 2.), 89.]), r(N.arange(0., 90.1, 1.)), N.pi*(1. - (1. - N.linspace(0., 1., 61))**2)),
	'fine table (θi 1°, θr 0.5°, φ packed 181)': (r(N.r_[N.arange(0., 89., 1.), 89.5]), r(N.arange(0., 90.01, .5)), N.pi*(1. - (1. - N.linspace(0., 1., 181))**2)),
}
DETAIL = ('white-diffuse-bball', 'gold-metallic-paint', 'red-specular-plastic', 'aluminium', 'chrome')
RING_EDGES = (0., .05, .1, .2, .35, .5, .75, 1., 1.5, 2., 3., 5., 7.5, 10., 15., 20., 30.)

# References ---------------------------------------------------------------------------------------

def _gauss(a, b, n):
	x, w = N.polynomial.legendre.leggauss(n)
	return (b - a)/2.*x + (a + b)/2., (b - a)/2.*w

def reference_dhr(merl, theta_i, sub_u=6, n_phi=720):
	"""DHR by quadrature over half vectors: Gauss points inside each MERL u = sqrt(theta_h/(pi/2)) bin."""
	xs, ws = _gauss(0., 1./90., sub_u)
	ph, wph = _gauss(0., N.pi, n_phi)
	i = N.array([N.sin(theta_i), 0., N.cos(theta_i)])
	total = 0.
	for x, wx in zip(xs, ws): # one Gauss point per bin at a time (memory)
		u = N.arange(90)/90. + x
		th = N.pi/2.*u**2
		T, P = N.meshgrid(th, ph, indexing='ij')
		W = (wx*N.sin(th)*N.pi*u)[:,None]*wph[None,:]*2.
		h = N.array([N.sin(T)*N.cos(P), N.sin(T)*N.sin(P), N.cos(T)])
		c = N.tensordot(i, h, axes=1)
		o = 2.*c*h - i[:,None,None]
		ok = (c > 0.) & (o[2] > 0.)
		f = merl.evaluate(N.full(T.shape, theta_i), N.arccos(N.clip(o[2], -1., 1.)), N.arctan2(o[1], o[0]))
		total += float(N.sum(N.where(ok, f*o[2]*4.*c, 0.)*W))
	return total

def reference_ring(merl, theta_i, inner, outer, n_a=120, n_psi=720):
	"""Energy reflected between the angles inner and outer (radians) from the mirror direction."""
	m = N.array([-N.sin(theta_i), 0., N.cos(theta_i)])
	e1 = N.array([N.cos(theta_i), 0., N.sin(theta_i)])
	e2 = N.array([0., 1., 0.])
	a, wa = _gauss(inner, outer, n_a)
	p, wp = _gauss(0., 2.*N.pi, n_psi)
	A, P = N.meshgrid(a, p, indexing='ij')
	o = N.cos(A)*m[:,None,None] + N.sin(A)*(N.cos(P)*e1[:,None,None] + N.sin(P)*e2[:,None,None])
	f = merl.evaluate(N.full(A.shape, theta_i), N.arccos(N.clip(o[2], -1., 1.)), N.arctan2(o[1], o[0]))
	return float(N.sum(N.where(o[2] > 0., f*o[2], 0.)*N.sin(A)*wa[:,None]*wp[None,:]))

def reference_band(merl, theta_i, theta_max, cone5, n_t=400, n_p=720):
	"""
	Energy reflected with theta_r < theta_max: quadrature over outgoing directions outside 5 degrees of
	the mirror direction, plus the exact 5 degree cone (cone5) when it lies inside the band.
	"""
	t, wt = _gauss(0., theta_max, n_t)
	p, wp = _gauss(0., 2.*N.pi, n_p)
	T, P = N.meshgrid(t, p, indexing='ij')
	f = merl.evaluate(N.full(T.shape, theta_i), T, P)
	o = N.array([N.sin(T)*N.cos(P), N.sin(T)*N.sin(P), N.cos(T)])
	mirror = N.array([-N.sin(theta_i), 0., N.cos(theta_i)])
	out = N.tensordot(mirror, o, axes=1) < N.cos(r(5.))
	inside = theta_i + r(5.) < theta_max
	return float(N.sum(N.where(out | ~inside, f, 0.)*N.cos(T)*N.sin(T)*wt[:,None]*wp[None,:])) + (cone5 if inside else 0.)

def references(merl, theta_i):
	rings = [reference_ring(merl, theta_i, r(a), r(b)) for a, b in zip((0.,) + CONES[:-1], CONES)]
	return dict(DHR=reference_dhr(merl, theta_i), **{'cone %g°' % c: float(sum(rings[:k+1])) for k, c in enumerate(CONES)},
		**{'θr < 30°': reference_band(merl, theta_i, r(30.), float(sum(rings)))})

# Tracing ------------------------------------------------------------------------------------------

def trace(dist, theta_i, n, seed):
	"""Weights and global directions of n rays reflected at theta_i (normal z, mirror (sin, 0, cos))."""
	N.random.seed(seed)
	bund = incoming(N.full(n, theta_i))[0]
	gm, sel = hit(bund)
	t0 = time.perf_counter()
	o = oc.TabulatedBRDF(table=dist)(gm, bund, sel)
	dt = time.perf_counter() - t0
	return o.get_energy()/bund.get_energy(), o.get_directions(), 1e6*dt/n

def tallies(w, d, theta_i):
	mirror = N.array([N.sin(theta_i), 0., N.cos(theta_i)])
	ang = N.arccos(N.clip(N.dot(mirror, d), -1., 1.))
	out = {'DHR': w}
	for c in CONES:
		out['cone %g°' % c] = w*(ang <= r(c))
	out['θr < 30°'] = w*(d[2] > N.cos(r(30.)))
	return out, ang

def samplers(filename):
	yield 'MERLSampler (the data)', lambda: MERLSampler(filename)
	for name, g in GRIDS.items():
		yield name, (lambda g: lambda: BRDFTable.from_merl(filename, *g, exact_weights=True))(g)

def material(filename):
	merl = MERLBRDF(filename)
	refs = {t: references(merl, r(t)) for t in THETAS}
	out = dict(reference={str(t): refs[t] for t in THETAS}, samplers={})
	for sname, build in samplers(filename):
		t0 = time.perf_counter()
		dist = build()
		res = dict(build_s=time.perf_counter() - t0, cases={})
		for j, t in enumerate(THETAS):
			parts, us = [], 0.
			for c in range(CHUNKS): # chunks keep the memory per worker below 0.5 GB
				w, d, u = trace(dist, r(t), RAYS//CHUNKS, 1000*j + 17 + 100*c)
				parts.append(tallies(w, d, r(t))[0])
				us += u/CHUNKS
			row = {'us': us}
			for q in parts[0]:
				y = N.concatenate([p[q] for p in parts])
				m, ref = float(y.mean()), refs[t][q]
				v = float(y.var()/ref**2) if ref > 0. else None
				row[q] = dict(mean=m, ref=ref, z=float((m - ref)/(y.std()/N.sqrt(RAYS))) if y.std() > 0. else 0.,
					v=v, t1=(v*us*1e-6/1e-4 if v is not None else None))
			res['cases'][str(t)] = row
		out['samplers'][sname] = res
		del dist
	print(os.path.basename(filename), ' '.join('%s %.2g s' % (s.split(' ')[0], out['samplers'][s]['cases']['45.0']['cone 1°']['t1'] or 0.)
		for s in out['samplers']), flush=True)
	return out

# Detail: maps, radial profiles, convergence --------------------------------------------------------

def detail(filename, theta_i=45., n=2000000, batches=40):
	merl = MERLBRDF(filename)
	ti = r(theta_i)
	edges = r(N.array(RING_EDGES))
	ring_ref = [reference_ring(merl, ti, a, b, n_a=60) for a, b in zip(edges[:-1], edges[1:])]
	solid = 2.*N.pi*(N.cos(edges[:-1]) - N.cos(edges[1:]))
	out = dict(theta_i=theta_i, ring_edges=list(RING_EDGES), ring_ref=(N.array(ring_ref)/solid).tolist(), samplers={})
	# reference maps: f cos(theta_o) on a projected-hemisphere grid and on a zoom of +-3 degrees about the mirror
	x = N.linspace(-1., 1., 241)
	X, Y = N.meshgrid(x, x, indexing='ij')
	Z = N.sqrt(N.clip(1. - X**2 - Y**2, 0., None))
	inside = X**2 + Y**2 < 1.
	# map convention: x along the mirror side of the plane of incidence (global x), y across it
	fmap = N.where(inside, merl.evaluate(N.full(X.shape, ti), N.arccos(Z), N.arctan2(Y, -X))*Z, N.nan)
	zx = r(N.linspace(-3., 3., 121))
	AX, AY = N.meshgrid(zx, zx, indexing='ij')
	m = N.array([N.sin(ti), 0., N.cos(ti)]); e1 = N.array([N.cos(ti), 0., -N.sin(ti)]); e2 = N.array([0., 1., 0.])
	oz = m[:,None,None] + AX*e1[:,None,None] + AY*e2[:,None,None]
	oz = oz/N.linalg.norm(oz, axis=0)
	zmap = merl.evaluate(N.full(AX.shape, ti), N.arccos(oz[2]), N.arctan2(oz[1], -oz[0]))*oz[2]
	out['map_ref'] = N.nan_to_num(fmap).tolist(); out['zoom_ref'] = zmap.tolist()
	refs = references(merl, ti)
	out['reference'] = refs
	for sname, build in samplers(filename):
		dist = build()
		w, d, us = trace(dist, ti, n, 5)
		ang = N.arccos(N.clip(N.dot(m, d), -1., 1.))
		prof = N.histogram(ang, edges, weights=w)[0]/n/solid
		res = dict(us=us, profile=prof.tolist())
		if sname.startswith('MERLSampler'):
			# traced maps: energy per solid angle in the same pixels
			px = 2./240.
			H = N.histogram2d(d[0], d[1], bins=[N.linspace(-1. - px/2., 1. + px/2., 242)]*2, weights=w)[0]
			res['map'] = (H/n/(px**2/N.where(inside, Z, 1.))*N.where(inside, 1., N.nan)).tolist()
			lx, ly = N.dot(e1, d)/N.dot(m, d), d[1]/N.dot(m, d)
			dz = zx[1] - zx[0]
			Hz = N.histogram2d(lx, ly, bins=[N.r_[zx - dz/2., zx[-1] + dz/2.]]*2, weights=w)[0]
			res['zoom'] = (Hz/n/(dz**2*N.cos(N.sqrt(AX**2 + AY**2))**3)).tolist()
		# convergence of running means: DHR and cones, against CPU time
		conv = {}
		for q, y in tallies(w, d, ti)[0].items():
			ref = refs[q]
			cs = N.cumsum(y.reshape(batches, -1).sum(axis=1))/(N.arange(1, batches + 1)*(n//batches))
			conv[q] = dict(err=(N.abs(cs/ref - 1.)).tolist(), ref=ref)
		res['convergence'] = conv
		res['time_per_batch_s'] = us*1e-6*(n//batches)
		out['samplers'][sname] = res
		del dist
	return out

if __name__ == '__main__':
	ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
	ap.add_argument('merl'); ap.add_argument('out')
	ap.add_argument('--parts', nargs='+', default=['all', 'detail'], choices=['all', 'detail'])
	ap.add_argument('--workers', type=int, default=4)
	args = ap.parse_args()
	os.makedirs(args.out, exist_ok=True)
	files = sorted(glob.glob(os.path.join(args.merl, '*.binary')))
	if 'detail' in args.parts and not os.path.exists(os.path.join(args.out, 'detail.json')):
		sel = [f for f in files if os.path.basename(f)[:-7] in DETAIL]
		with Pool(min(args.workers, len(sel), 3)) as pool:
			res = dict(zip([os.path.basename(f)[:-7] for f in sel], pool.map(detail, sel)))
		json.dump(res, open(os.path.join(args.out, 'detail.json'), 'w'))
	if 'all' in args.parts:
		with Pool(args.workers) as pool:
			res = dict(zip([os.path.basename(f)[:-7] for f in files], pool.map(material, files)))
		json.dump(res, open(os.path.join(args.out, 'all.json'), 'w'))
		z = [abs(c[q]['z']) for m in res.values() for s in m['samplers'].values() for c in s['cases'].values() for q in c if q != 'us']
		print('%i materials; |z| > 3 for %i of %i results (max %.1f)' % (len(res), sum(x > 3 for x in z), len(z), max(z)))
