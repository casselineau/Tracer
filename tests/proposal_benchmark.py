# -*- coding: utf-8 -*-
"""
Tabulated sampling with exact weights against analytic sampling, for the Cook-Torrance BRDF.

1. Proposals: the table of the model is used only to sample directions (BRDFTable(exact_brdf=model)), each
   ray's weight being the exact model over the table's density; compared with the analytic GGX
   visible-normal sampler. Both are unbiased for the same exact BRDF: the comparison is the weight
   spread (noise per ray), the time per ray and their product (work-normalised variance).
2. Scaling: build time, memory and time per ray of tables up to tens of millions of values, as for
   full measured datasets.
3. Memory against precision: tables of growing size (uniform grids, and phi packed near the mirror)
   as sampling densities with exact weights; the memory at which they reach the analytic sampler's
   weight spread (precision per ray) and its work-normalised variance (precision per unit time).

Not collected by pytest. Run from the repository root:
	python -m tests.proposal_benchmark <output dir> [--parts proposals,spectral,scaling,memory]
"""
import sys, os, json, time, argparse
import numpy as N

from tracer import optics_callables as oc
from tracer.brdf import CookTorranceBRDF, BRDFTable
from tests.test_optics_callables import incoming, hit
from tracer.sources import make_hyperspectral

r = N.radians
M = .4 + 2.5j
N_RAYS = 200000
REPEATS = 3

GRIDS = {
	'coarse': (N.arange(0., 85.1, 10.), N.arange(0., 90.1, 5.), N.arange(0., 180.1, 10.)),
	'fine': (N.arange(0., 85.1, 5.), N.arange(0., 90.1, 2.), N.arange(0., 180.1, 4.)),
	'fine, φ dense': (N.arange(0., 85.1, 5.), N.arange(0., 90.1, 2.), 180.*(1. - (1. - N.linspace(0., 1., 46))**2)),
	'very fine': (N.arange(0., 85.1, 2.5), N.arange(0., 90.1, 1.), N.arange(0., 180.1, 1.)),
}

def run(opt, theta_i, n=N_RAYS, seed=0, poly=False):
	"""Weights (energy out / energy in, or spectra ratio) and the best time over REPEATS (s)."""
	best, out = N.inf, None
	for k in range(REPEATS):
		N.random.seed(seed + k)
		bund = incoming(N.full(n, theta_i))[0]
		if poly:
			make_hyperspectral(bund, N.linspace(400e-9, 1000e-9, 13), N.ones(13))
		gm, sel = hit(bund)
		t0 = time.perf_counter()
		o = opt(gm, bund, sel)
		dt = time.perf_counter() - t0
		if dt < best:
			best = dt
		if out is None:
			out = (o.get_spectra()/bund.get_spectra()) if poly and o.get_spectra().shape == bund.get_spectra().shape else o.get_energy()/bund.get_energy()
	return out, best

def stats(w, ref, dt):
	n = len(w)
	mean, sd = w.mean(), w.std()
	return dict(mean=float(mean), ref=float(ref), bias=float(mean/ref - 1.), z=float((mean - ref)/(sd/N.sqrt(n)) if sd > 0. else 0.),
		cv=float(sd/mean), us_per_ray=1e6*dt/n, work_var=float((sd/mean)**2*1e6*dt/n), max_w_over_mean=float(w.max()/mean))

def proposals():
	out = []
	for alpha in (.05, .15, .4):
		model = CookTorranceBRDF(m=M, alpha=alpha)
		tabs = {}
		for g, (ti, tr, ph) in GRIDS.items():
			tabs[g] = BRDFTable.from_model(model, r(ti), r(tr), r(ph), exact_weights=True)
		tabs['very fine, nodes + linear'] = BRDFTable.from_model(model, *[r(a) for a in GRIDS['very fine']], exact_weights=True,
			interpolation='nodes', theta_sampling='linear')
		tabs['fine, φ dense, nodes + linear'] = BRDFTable.from_model(model, *[r(a) for a in GRIDS['fine, φ dense']], exact_weights=True,
			interpolation='nodes', theta_sampling='linear')
		for t in (10., 45., 70., 80.):
			ref = float(model.DHR(r(t), n_theta=1200, n_phi=1200))
			w, dt = run(oc.CookTorrance(m=M, alpha=alpha), r(t))
			row = dict(alpha=alpha, theta_i=t, sampler='analytic (VNDF)', size=0, **stats(w, ref, dt))
			out.append(row)
			print('α %.2f θi %2d %-30s cv %.3f  %.2f µs  cv²t %.4f  bias %+.4f (z %+.1f)' % (alpha, t, row['sampler'], row['cv'], row['us_per_ray'],
				row['work_var'], row['bias'], row['z']), flush=True)
			for k, (g, tab) in enumerate(tabs.items()):
				w, dt = run(oc.TabulatedBRDF(table=tab), r(t), seed=1000*(k + 1)) # own seeds: no correlation between samplers
				row = dict(alpha=alpha, theta_i=t, sampler='table: ' + g, size=int(tab.f.size), **stats(w, ref, dt))
				out.append(row)
				print('α %.2f θi %2d %-30s cv %.3f  %.2f µs  cv²t %.4f  bias %+.4f (z %+.1f)  max w/mean %.1f' % (alpha, t, row['sampler'], row['cv'],
					row['us_per_ray'], row['work_var'], row['bias'], row['z'], row['max_w_over_mean']), flush=True)
	return out

class Gold(object):
	"""Gold-like conductor: dispersive complex index (smooth fit, 400-1000 nm)."""
	def m(self, wavelengths):
		x = (N.asarray(wavelengths, dtype=float) - 400e-9)/600e-9
		return (1.5 - 1.3*x) + 1j*(1.9 + 4.6*x)

def spectral():
	"""Hyperspectral rays, dispersive metal: the table of the model at one wavelength as the grey proposal."""
	out = []
	wl = N.linspace(400e-9, 1000e-9, 13)
	for alpha in (.15,):
		model = CookTorranceBRDF(material=Gold(), alpha=alpha)
		grey = CookTorranceBRDF(m=Gold().m(700e-9), alpha=alpha)
		for g in ('fine', 'fine, φ dense'):
			tab = BRDFTable.from_model(grey, *[r(a) for a in GRIDS[g]], exact_brdf=model)
			for t in (45., 80.):
				ref = N.array([model.DHR(r(t), wavelength=l, n_theta=800, n_phi=800) for l in wl])
				for name, opt in (('analytic (VNDF)', oc.CookTorrance(material=Gold(), alpha=alpha)), ('table: ' + g, oc.TabulatedBRDF(table=tab))):
					W, dt = run(opt, r(t), n=100000, poly=True)
					mean, sd = W.mean(axis=1), W.std(axis=1)
					row = dict(alpha=alpha, theta_i=t, sampler=name, max_bias=float(N.max(N.abs(mean/ref - 1.))),
						max_z=float(N.max(N.abs(mean - ref)/(sd/N.sqrt(W.shape[1])))), cv_mean=float(N.mean(sd/mean)),
						us_per_ray=1e6*dt/W.shape[1])
					out.append(row)
					print('poly α %.2f θi %2d %-22s cv %.3f  %.2f µs  max |bias| %.4f (z %.1f)' % (alpha, t, name, row['cv_mean'],
						row['us_per_ray'], row['max_bias'], row['max_z']), flush=True)
	return out

def nbytes(tab):
	"""Memory held by a table: its arrays, each buffer counted once (some are views of others)."""
	arrays = [tab.f] + [v for v in tab.tables.values() if isinstance(v, N.ndarray)]
	if hasattr(tab, 'proxy_tables'):
		arrays += [v for v in tab.proxy_tables.values() if isinstance(v, N.ndarray)]
	total, seen = 0, []
	for a in arrays:
		if not any(N.shares_memory(a, b) for b in seen):
			total += a.nbytes
		seen.append(a)
	return int(total)

def scaling():
	"""Tables of growing size (theta_i x theta_r x phi [x wavelength]) from the model: cost of measured datasets."""
	out = []
	model = CookTorranceBRDF(m=M, alpha=.15)
	sizes = [(10, 19, 19, 1), (18, 46, 46, 1), (33, 91, 181, 1), (65, 181, 361, 1), (91, 361, 721, 1), (33, 91, 181, 31)]
	for (ni, nt, npp, nl) in sizes:
		ti, tr, ph = N.linspace(0., r(85.), ni), N.linspace(0., N.pi/2., nt), N.linspace(0., N.pi, npp)
		TI, TR, PH = N.meshgrid(ti, tr, ph, indexing='ij')
		f = model.evaluate(TI, TR, PH)
		wl = None
		if nl > 1:
			wl = N.linspace(400e-9, 1000e-9, nl)
			f = f[...,None]*(1. + .5*N.sin(N.linspace(0., 3., nl)))
		t0 = time.perf_counter()
		tab = BRDFTable(ti, tr, ph, f, wl)
		build = time.perf_counter() - t0
		del f, TI, TR, PH
		w, dt = run(oc.TabulatedBRDF(table=tab), r(45.), poly=nl > 1, n=N_RAYS if nl == 1 else 50000)
		n = w.shape[-1]
		row = dict(shape=[ni, nt, npp, nl], values=int(ni*nt*npp*nl), build_s=build, memory_MB=nbytes(tab)/1e6, us_per_ray=1e6*dt/n)
		out.append(row)
		print('table %s: %.2e values, build %.2f s, memory %.0f MB, %.2f µs/ray' % (row['shape'], row['values'], build, row['memory_MB'], row['us_per_ray']), flush=True)
		del tab
	return out

def sweep_grid(n, family):
	"""Grid with n theta_r and n phi nodes, theta_i step from 10 to 2.5 degrees growing with n (radians)."""
	step = N.clip(90./(n - 1), 2.5, 10.)
	ti = N.linspace(0., 85., int(round(85./step)) + 1)
	tr = N.linspace(0., 90., n)
	u = N.linspace(0., 1., n)
	ph = 180.*u if family == 'uniform' else 180.*(1. - (1. - u)**2)
	return r(ti), r(tr), r(ph)

def crossover(mem, y, y_ref):
	"""Smallest memory (log-interpolated) at which y falls to y_ref, None if never."""
	mem, y = N.asarray(mem), N.maximum(N.asarray(y), 1e-300)
	below = N.nonzero(y <= y_ref)[0]
	if not len(below):
		return None
	k = below[0]
	if k == 0:
		return float(mem[0]) # already at the smallest table
	x0, x1, l0, l1 = N.log(mem[k-1]), N.log(mem[k]), N.log(y[k-1]), N.log(y[k])
	return float(N.exp(x0 + (N.log(y_ref) - l0)*(x1 - x0)/(l1 - l0)))

def memory():
	"""Weight spread and work-normalised variance against table memory, Cook-Torrance, exact weights."""
	sizes = (7, 10, 13, 19, 28, 46, 91, 181)
	thetas = (10., 45., 70., 80.)
	options = {'exact, newton': {}, 'nodes, linear': dict(interpolation='nodes', theta_sampling='linear')}
	points, analytic, cross = [], [], []
	seed = 20000
	for alpha in (.05, .15, .4):
		model = CookTorranceBRDF(m=M, alpha=alpha)
		refs = {t: float(model.DHR(r(t), n_theta=1200, n_phi=1200)) for t in thetas}
		for t in thetas:
			seed += 100
			w, dt = run(oc.CookTorrance(m=M, alpha=alpha), r(t), seed=seed)
			analytic.append(dict(alpha=alpha, theta_i=t, **stats(w, refs[t], dt)))
		for family in ('uniform', 'φ dense'):
			for n in sizes:
				grid = sweep_grid(n, family)
				for oname, kw in options.items():
					tab = BRDFTable.from_model(model, *grid, exact_weights=True, **kw)
					mb = nbytes(tab)/1e6
					for t in thetas:
						seed += 100
						w, dt = run(oc.TabulatedBRDF(table=tab), r(t), seed=seed)
						row = dict(alpha=alpha, theta_i=t, family=family, option=oname, n=n, values=int(tab.f.size), memory_MB=mb, **stats(w, refs[t], dt))
						points.append(row)
						print('α %.2f θi %2d %-8s %-13s n %3d %.2e values %7.2f MB: cv %.4f  %.2f µs  z %+.1f' % (alpha, t, family, oname, n,
							row['values'], mb, row['cv'], row['us_per_ray'], row['z']), flush=True)
		for t in thetas:
			an = [a for a in analytic if a['alpha'] == alpha and a['theta_i'] == t][0]
			for family in ('uniform', 'φ dense'):
				for oname in options:
					pts = sorted([p for p in points if p['alpha'] == alpha and p['theta_i'] == t and p['family'] == family and p['option'] == oname],
						key=lambda p: p['memory_MB'])
					mem = [p['memory_MB'] for p in pts]
					c = dict(alpha=alpha, theta_i=t, family=family, option=oname,
						cv_MB=crossover(mem, [p['cv'] for p in pts], an['cv']),
						work_MB=crossover(mem, [p['work_var'] for p in pts], an['work_var']))
					cross.append(c)
					print('crossover α %.2f θi %2d %-8s %-13s: equal spread at %s MB, equal work-variance at %s MB' % (alpha, t, family, oname,
						'%.3g' % c['cv_MB'] if c['cv_MB'] else 'never', '%.3g' % c['work_MB'] if c['work_MB'] else 'never'), flush=True)
	return dict(points=points, analytic=analytic, crossovers=cross)

if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('out')
	ap.add_argument('--parts', default='proposals,spectral,scaling')
	args = ap.parse_args()
	os.makedirs(args.out, exist_ok=True)
	fn = os.path.join(args.out, 'proposals.json')
	res = json.load(open(fn)) if os.path.exists(fn) else {}
	for part in args.parts.split(','):
		res[part] = {'proposals': proposals, 'spectral': spectral, 'scaling': scaling, 'memory': memory}[part]()
		json.dump(res, open(fn, 'w'))
