# -*- coding: utf-8 -*-
"""
Cost and benefit of theta_sampling='newton' against 'linear' for BRDFTable, on surfaces with distinct
directional features (diffuse, glossy, sharp and very sharp specular, retroreflective, grazing sheen,
measured MERL samples), with the table used as the BRDF (as for measured data) and as a sampling
density with exact weights.

Benefit: the relative variance per ray, var(Y)/E(Y)^2, of four estimates made from the same rays,
Y = ray weight x indicator of a detector: the total reflectance (all rays), a 5-degree cone around
the specular direction, the band theta_r < 30 degrees and the band theta_r > 75 degrees.
Cost: time per ray of the optics call alone, and of a full Tracer bounce (one plate, engine overhead
included). Efficiency gain of Newton over 'linear' = (v t)_linear / (v t)_newton: above 1, Newton is
worth its cost for that estimate.

Not collected by pytest. Run from the repository root:
	python -m tests.theta_sampling_benchmark <output dir> [--merl <dir with MERL .binary files>]
"""
import sys, os, json, time, argparse
import numpy as N

from tracer import optics_callables as oc
from tracer.brdf import BRDFTable, CookTorranceBRDF
from tracer.tracer_engine import TracerEngine
from tracer.assembly import Assembly
from tracer.object import AssembledObject
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.ray_bundle import RayBundle
from tests.test_optics_callables import incoming, hit

r = N.radians
N_RAYS = 400000
REPEATS = 3
THETAS = (10., 45., 70.)
M = .4 + 2.5j

def retro(theta_i, theta_r, phi, sigma=r(4.)):
	"""Retroreflective Gaussian lobe (towards the source, phi = 0) of 4 degrees plus a diffuse floor."""
	c = N.sin(theta_r)*N.sin(theta_i)*N.cos(phi) + N.cos(theta_r)*N.cos(theta_i)
	ang = N.arccos(N.clip(c, -1., 1.))
	return .1/N.pi + .5/(2.*N.pi*sigma**2)*N.exp(-ang**2/(2.*sigma**2))

def sheen(theta_i, theta_r, phi):
	"""Forward grazing sheen: a peak at the horizon in the forward half (phi near pi) plus a diffuse floor."""
	return .3/N.pi + 1.5*N.exp(-((N.pi/2. - theta_r)/.12)**2)*N.exp(-((N.pi - N.abs(phi))/.6)**2)

def lambert(theta_i, theta_r, phi):
	return N.full(N.broadcast(theta_i, theta_r, phi).shape, .8/N.pi)

def grids(dense_phi=False):
	"""Fine (theta_r 2, phi 4 degrees) and coarse (theta_r 5, phi 10 degrees) grids, theta_i every 5 degrees."""
	ti = r(N.arange(0., 85.1, 5.))
	out = {}
	for name, dt, nph in (('fine', 2., 46), ('coarse', 5., 19)):
		u = N.linspace(0., 1., nph)
		ph = N.pi*(1. - (1. - u)**2) if dense_phi else N.pi*u
		out[name] = (ti, r(N.arange(0., 90.1, dt)), ph)
	return out

def cases(merl_dir=None):
	"""(name, kind, builder(grid, theta_sampling) -> BRDFTable)."""
	cs = [('Lambertian 0.8', lambda g, ts: BRDFTable.from_model(lambert, *g, theta_sampling=ts), False)]
	for a in (.4, .15, .05):
		ct = CookTorranceBRDF(m=M, alpha=a)
		cs.append(('Cook-Torrance α = %g' % a, (lambda ct: lambda g, ts: BRDFTable.from_model(ct, *g, theta_sampling=ts))(ct), a == .05))
	cs.append(('Retroreflector (4°)', lambda g, ts: BRDFTable.from_model(retro, *g, theta_sampling=ts), False))
	cs.append(('Grazing sheen', lambda g, ts: BRDFTable.from_model(sheen, *g, theta_sampling=ts), False))
	if merl_dir:
		for name in ('white-diffuse-bball', 'gold-metallic-paint'):
			fn = os.path.join(merl_dir, name + '.binary')
			if os.path.exists(fn):
				cs.append(('MERL ' + name, (lambda fn: lambda g, ts: BRDFTable.from_merl(fn, *g, theta_sampling=ts))(fn), False))
	ct = CookTorranceBRDF(m=M, alpha=.15)
	cs.append(('Cook-Torrance α = 0.15, exact weights', lambda g, ts: BRDFTable.from_model(ct, *g, theta_sampling=ts, exact_weights=True), False))
	return cs

def detectors(dirs, theta_i):
	"""Indicators (n,) of the four estimates for outgoing global directions (3, n)."""
	spec = N.array([N.sin(theta_i), 0., N.cos(theta_i)])
	cone = N.dot(spec, dirs) >= N.cos(r(5.))
	th = N.arccos(N.clip(dirs[2], -1., 1.))
	return {'total': N.ones(dirs.shape[1], bool), 'specular cone 5°': cone, 'θr < 30°': th < r(30.), 'θr > 75°': th > r(75.)}

def sample(tab, theta_i, seed):
	"""Weights and directions of N_RAYS rays, and the best time over REPEATS (s)."""
	opt = oc.TabulatedBRDF(table=tab)
	best, out = N.inf, None
	for k in range(REPEATS):
		N.random.seed(seed + k)
		bund = incoming(N.full(N_RAYS, theta_i))[0]
		gm, sel = hit(bund)
		t0 = time.perf_counter()
		o = opt(gm, bund, sel)
		best = min(best, time.perf_counter() - t0)
		if out is None:
			out = (o.get_energy()/bund.get_energy(), o.get_directions())
	return out[0], out[1], best

def trace_time(tab, theta_i, n=N_RAYS):
	"""Time per ray of a full engine bounce on a plate with this table (intersection, optics, bookkeeping)."""
	surf = Surface(RectPlateGM(100., 100.), oc.TabulatedBRDF(table=tab))
	obj = AssembledObject(); obj.add_surface(surf)
	asm = Assembly(); asm.add_object(obj)
	best = N.inf
	for k in range(REPEATS):
		N.random.seed(k)
		x = N.random.uniform(-1., 1., (2, n))
		pos = N.vstack((x - N.array([[N.tan(theta_i)], [0.]]), N.ones(n)))
		d = N.tile(N.array([[N.sin(theta_i)], [0.], [-N.cos(theta_i)]]), (1, n))
		bund = RayBundle(pos, d, energy=N.ones(n))
		eng = TracerEngine(asm)
		t0 = time.perf_counter()
		eng.ray_tracer(bund, 2, 1e-10)
		best = min(best, time.perf_counter() - t0)
	return best/n

def relvar(y):
	"""Relative variance per ray of the estimate mean(y), and its standard error."""
	m = y.mean()
	if m <= 0.:
		return None, None
	d = y - m
	v = N.mean(d**2)
	se = N.sqrt(max(N.mean(d**4) - v**2, 0.)/len(y))
	return float(v/m**2), float(se/m**2)

def run(merl_dir=None):
	rows = []
	seed = 1
	for name, build, dense in cases(merl_dir):
		for gname, g in grids(dense).items():
			tabs = {ts: build(g, ts) for ts in ('newton', 'linear')}
			for t in THETAS:
				res = {}
				for ts, tab in tabs.items():
					seed += 10
					w, dirs, dt = sample(tab, r(t), seed)
					res[ts] = dict(w=w, dirs=dirs, t_opt=1e6*dt/N_RAYS, t_trace=1e6*trace_time(tab, r(t)))
				for det in detectors(res['newton']['dirs'], r(t)):
					row = dict(case=name, grid=gname, theta_i=t, detector=det)
					for ts in ('newton', 'linear'):
						ind = detectors(res[ts]['dirs'], r(t))[det]
						y = res[ts]['w']*ind
						v, se = relvar(y)
						row[ts] = dict(mean=float(y.mean()), v=v, v_se=se, t_opt=res[ts]['t_opt'], t_trace=res[ts]['t_trace'])
					a, b = row['newton'], row['linear']
					if a['v'] is not None and b['v'] is not None:
						sd = N.sqrt(a['v']*a['mean']**2/N_RAYS + b['v']*b['mean']**2/N_RAYS)
						row['z_means'] = float((a['mean'] - b['mean'])/sd) if sd > 0. else 0.
						for key in ('t_opt', 't_trace'):
							row['gain_' + key] = float(b['v']*b[key]/(a['v']*a[key])) if a['v'] > 0. else float('inf')
					rows.append(row)
					print('%-40s %-6s θi %2d %-17s v_newton %.3e v_linear %.3e | gain optics %s trace %s' % (name, gname, t, det,
						a['v'] or 0., b['v'] or 0., '%.3f' % row.get('gain_t_opt', N.nan), '%.3f' % row.get('gain_t_trace', N.nan)), flush=True)
	return rows

if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('out')
	ap.add_argument('--merl', default=None)
	args = ap.parse_args()
	os.makedirs(args.out, exist_ok=True)
	json.dump(run(args.merl), open(os.path.join(args.out, 'theta_sampling.json'), 'w'))
