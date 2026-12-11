# -*- coding: utf-8 -*-
"""
Polychromatic proxies of BRDFTable compared by convergence speed and per-ray energy conservation.

Polychromatic rays get one direction for their whole spectrum, drawn from a wavelength-independent
proxy table, and a weight per wavelength f(lambda)/f_proxy times the proxy's DHR. Every proxy is
unbiased; they differ in the spread of the results and in cost. Proxies:
	'mean' - the spectral mean of the table;
	'incident' - per ray, the table weighted by the ray's own incident spectrum. Rays sharing a
		spectrum share one blended table, built once and cached ('incident'); with incident_cache=0
		every ray blends all the table's wavelengths ('incident, per-ray blend': what happens when
		the rays' spectra all differ, e.g. after coloured bounces);
	'source' - proxy=(wavelengths, spectrum): fixed weights from the source spectrum (equal to
		'incident' for rays carrying the source spectrum, at the cost of 'mean').

Part 'bounce' (one reflection; surfaces: coloured Lambertian, gold-like conductor, red paint =
diffuse base + grey coat, roughness falling with wavelength, red paint on 31 wavelengths; spectra:
flat, solar-like 5800 K, blue LED; theta_i 30 and 70 degrees). Metrics, per incident ray: reflected
energy in total, in a 5-degree cone about the specular direction, in theta_r < 30 degrees, and in the
spectral bands 400-500, 550-650 and 800-900 nm (all directions). For each: relative variance per ray
v, time per ray t (optics call), time to reach a 1% relative standard error v t / 1e-4. Per-ray
energy: the fraction of rays whose reflected energy exceeds their incident energy, the maximum ratio,
and the same per wavelength (a single wavelength can exceed 1 with any proxy).

Part 'cavity' (Tracer engine): a 1 m cube painted with a spectral table (the red paint under solar-like
light, and the surface whose roughness falls with wavelength under the blue LED) and a top with a
0.3 m square aperture through which rays enter at 20 degrees; they bounce until they escape through
the aperture (or fall below 1e-4 of their energy: the energy dropped is reported). Metrics: escaped energy in total and in the bands,
time to 1% (whole trace time), and the energy of the rays relative to their initial energy after k
bounces.

Not collected by pytest. Run from the repository root:
	OMP_NUM_THREADS=1 python -m tests.proxy_benchmark <output dir> [--parts bounce cavity]
"""
import os, json, time, argparse
import numpy as N

from tracer import optics_callables as oc, spectral
from tracer.brdf import BRDFTable, CookTorranceBRDF
from tracer.sources import make_polychromatic
from tracer.ray_bundle import RayBundle
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.spatial_geometry import rotx, roty
from tests.test_optics_callables import incoming, hit

r = N.radians
N_RAYS = 100000
REPEATS = 3
THETAS = (30., 70.)
GRID = N.linspace(400e-9, 1000e-9, 61) # spectral grid of the rays
BANDS = {'400-500 nm': (400e-9, 500e-9), '550-650 nm': (550e-9, 650e-9), '800-900 nm': (800e-9, 900e-9)}
PROXIES = ('mean', 'incident', 'incident, per-ray blend', 'source')

class GoldLike(object):
	"""Approximate gold-like dispersion: reflectance about 0.4 at 400 nm, 0.9 at 600 nm, 0.98 at 1000 nm."""
	wl = N.array([400e-9, 500e-9, 600e-9, 1000e-9])
	n = N.array([1.5, 1.0, .25, .25])
	k = N.array([1.9, 1.9, 3.0, 6.5])
	def m(self, wavelengths):
		w = N.asarray(wavelengths, dtype=float)
		return N.interp(w, self.wl, self.n) + 1j*N.interp(w, self.wl, self.k)

def table_grid():
	u = N.linspace(0., 1., 46)
	return r(N.arange(0., 85.1, 5.)), r(N.arange(0., 90.1, 2.)), N.pi*(1. - (1. - u)**2)

def red(wl):
	return .05 + .75/(1. + N.exp(-(wl - 600e-9)/25e-9))

def proxy_args(proxy, spectrum):
	if proxy == 'source':
		return dict(proxy=(GRID, spectrum))
	if proxy == 'incident, per-ray blend':
		return dict(proxy='incident', incident_cache=0)
	return dict(proxy=proxy)

def surfaces():
	g = table_grid()
	TI, TR, PH = N.meshgrid(*g, indexing='ij')
	out = {}
	def table(f, wl):
		return lambda proxy, spectrum: BRDFTable(*g, f, wl, **proxy_args(proxy, spectrum))
	wl13 = N.linspace(400e-9, 1000e-9, 13)
	out['Coloured Lambertian'] = table(N.broadcast_to(red(wl13)/N.pi, TI.shape + (13,)).copy(), wl13)
	gold = CookTorranceBRDF(material=GoldLike(), alpha=.15)
	out['Gold-like, α = 0.15'] = table(gold.evaluate(TI[...,None], TR[...,None], PH[...,None], wl13[None,None,None,:]), wl13)
	coat = CookTorranceBRDF(m=1.5, alpha=.1).evaluate(TI, TR, PH)
	paint = lambda wl: red(wl)[None,None,None,:]/N.pi*.96 + coat[...,None]
	out['Red paint (diffuse + coat)'] = table(paint(wl13), wl13)
	alphas = N.interp(wl13, [400e-9, 1000e-9], [.3, .05])
	out['Roughness falls with λ'] = table(N.stack([CookTorranceBRDF(m=.4 + 2.5j, alpha=a).evaluate(TI, TR, PH) for a in alphas], axis=-1), wl13)
	wl31 = N.linspace(400e-9, 1000e-9, 31)
	out['Red paint, 31 wavelengths'] = table(paint(wl31), wl31)
	return out

def spectra():
	h, c, kB = 6.626e-34, 2.998e8, 1.381e-23
	bb = 1./GRID**5/(N.exp(h*c/(GRID*kB*5800.)) - 1.)
	return {'flat': N.ones(len(GRID)), 'solar-like (5800 K)': bb, 'blue LED 450 nm': N.exp(-.5*((GRID - 450e-9)/10e-9)**2) + 1e-12}

def band_energy(spec, grid):
	"""Energy of spectra (len(grid), n) in each band: {band: (n,)}."""
	s = spectral.resample(spec, grid, GRID)
	out = {}
	for b, (lo, hi) in BANDS.items():
		sel = (GRID >= lo - 1e-15) & (GRID <= hi + 1e-15)
		out[b] = N.trapz(s[sel], GRID[sel], axis=0)
	return out

def stats(y, us):
	m = float(N.mean(y))
	v = float(N.var(y)/m**2) if m > 0. else None
	# reliability of the error estimate used as a stopping criterion: relative uncertainty of the
	# variance estimate, sqrt((m4/m2^2 - 1)/n) (large for heavy-tailed weights)
	d = y - m
	m2 = float(N.mean(d**2))
	v_unc = float(N.sqrt(max(N.mean(d**4)/m2**2 - 1., 0.)/len(y))) if m2 > 0. else None
	return dict(mean=m, se=float(N.std(y)/N.sqrt(len(y))), v=v, t1=(v*us*1e-6/1e-4 if v is not None else None), v_unc=v_unc)

def running(y, us, checkpoints=40):
	"""Convergence as monitored during a run: at each checkpoint, CPU time (s), running mean and its
	estimated relative standard error."""
	n = len(y)
	ks = N.unique(N.geomspace(100, n, checkpoints).astype(int))
	c1, c2 = N.cumsum(y), N.cumsum(y**2)
	m = c1[ks-1]/ks
	sd = N.sqrt(N.maximum(c2[ks-1]/ks - m**2, 0.))
	rel = N.where(m > 0., sd/N.sqrt(ks)/N.where(m > 0., m, 1.), N.nan)
	return dict(t=(ks*us*1e-6).tolist(), mean=m.tolist(), rel_se=rel.tolist())

# One reflection ---------------------------------------------------------------------------------

def bounce_case(tab, theta_i, spectrum, seed):
	opt = oc.TabulatedBRDF(table=tab)
	best, out = N.inf, None
	for k in range(REPEATS):
		N.random.seed(seed + k)
		bund = incoming(N.full(N_RAYS, theta_i))[0]
		make_polychromatic(bund, GRID, spectrum)
		gm, sel = hit(bund)
		t0 = time.perf_counter()
		o = opt(gm, bund, sel)
		best = min(best, time.perf_counter() - t0)
		if out is None:
			out = (bund, o)
	bund, o = out
	us = 1e6*best/N_RAYS
	e_in = bund.get_energy()
	ratio = o.get_energy()/e_in
	d = o.get_directions()
	spec = N.array([N.sin(theta_i), 0., N.cos(theta_i)])
	metrics = {'total': ratio, 'specular cone 5°': ratio*(N.dot(spec, d) >= N.cos(r(5.))), 'θr < 30°': ratio*(d[2] > N.cos(r(30.)))}
	for b, y in band_energy(o.get_spectra(), o.spectral_grid).items():
		metrics[b] = y/e_in
	s_in = spectral.resample(bund.get_spectra(), bund.spectral_grid, GRID)
	s_out = spectral.resample(o.get_spectra(), o.spectral_grid, GRID)
	keep = s_in[:,0] > 1e-6*s_in[:,0].max()
	per_wl = s_out[keep]/s_in[keep]
	res = dict(us=us, metrics={q: stats(y, us) for q, y in metrics.items()},
		energy=dict(frac_above_1=float(N.mean(ratio > 1. + 1e-9)), max=float(ratio.max()), p999=float(N.quantile(ratio, .999)),
			frac_any_wl_above_1=float(N.mean((per_wl > 1. + 1e-9).any(axis=0))), max_wl=float(per_wl.max())))
	# running estimates (40 batches) for convergence curves
	res['running'] = {q: (N.cumsum(y.reshape(40, -1).sum(axis=1))/(N.arange(1, 41)*(N_RAYS//40))).tolist() for q, y in metrics.items()}
	return res

def run_bounce():
	rows, seed = [], 1
	for sname, build in surfaces().items():
		for spname, sp in spectra().items():
			tabs = {p: build(p, sp) for p in PROXIES}
			m = tabs['mean']
			dhr_max = float(N.max(m.tables['C'].reshape(len(m.thetas_i), m.tables['L'], -1)[...,-1]))
			for t in THETAS:
				row = dict(surface=sname, spectrum=spname, theta_i=t, table_DHR_max=dhr_max, proxies={})
				for p, tab in tabs.items():
					seed += 10
					row['proxies'][p] = bounce_case(tab, r(t), sp, seed)
				rows.append(row)
				print('%-28s %-20s θi %2d | µs %s | t1 total %s | cone %s | rays > 1: %s' % (sname, spname, t,
					' '.join('%.2f' % row['proxies'][p]['us'] for p in PROXIES),
					' '.join('%.2g' % (row['proxies'][p]['metrics']['total']['t1'] or 0.) for p in PROXIES),
					' '.join('%.2g' % (row['proxies'][p]['metrics']['specular cone 5°']['t1'] or 0.) for p in PROXIES),
					' '.join('%.3f' % row['proxies'][p]['energy']['frac_above_1'] for p in PROXIES)), flush=True)
	return rows

# Cavity ---------------------------------------------------------------------------------------

class Cavity(object):
	"""1 m cube (z from 0 to 1) with painted walls and a top with a square aperture of side a."""
	def __init__(self, tab, a=.3):
		self.a = a
		self.optics = oc.TabulatedBRDF(table=tab)
		h = (1. - a)/2.
		plates = [
			(1., 1., N.r_[0., 0., 0.], N.eye(3)), # bottom
			(1., 1., N.r_[-.5, 0., .5], roty(N.pi/2.)[:3,:3]), (1., 1., N.r_[.5, 0., .5], roty(N.pi/2.)[:3,:3]),
			(1., 1., N.r_[0., -.5, .5], rotx(N.pi/2.)[:3,:3]), (1., 1., N.r_[0., .5, .5], rotx(N.pi/2.)[:3,:3]),
			# top frame around the aperture
			(h, 1., N.r_[-(a/2. + h/2.), 0., 1.], N.eye(3)), (h, 1., N.r_[a/2. + h/2., 0., 1.], N.eye(3)),
			(a, h, N.r_[0., -(a/2. + h/2.), 1.], N.eye(3)), (a, h, N.r_[0., a/2. + h/2., 1.], N.eye(3))]
		self.surfaces = [Surface(RectPlateGM(w, l), self.optics, location=loc, rotation=rot) for w, l, loc, rot in plates]
		self.assembly = Assembly(objects=[AssembledObject(surfs=self.surfaces)])

	def source(self, n, spectrum, theta=r(20.)):
		v = N.zeros((3, n))
		v[0], v[1] = N.random.uniform(-self.a/2., self.a/2., (2, n))
		v[0] -= .05*N.tan(theta) # aim through the aperture
		v[2] = 1.05
		d = N.tile(N.c_[[N.sin(theta), 0., -N.cos(theta)]], (1, n))
		bund = RayBundle(vertices=v, directions=d, energy=N.ones(n))
		return make_polychromatic(bund, GRID, spectrum)

	def trace(self, n, spectrum, reps=200, min_energy=1e-4):
		bund = self.source(n, spectrum)
		engine = TracerEngine(self.assembly)
		t0 = time.perf_counter()
		engine.ray_tracer(bund, reps=reps, min_energy=min_energy, tree=True)
		dt = time.perf_counter() - t0
		tree = engine.tree
		levels = [tree[k] for k in range(tree.num_bunds())]
		root = N.arange(n)
		escaped = N.zeros(n)
		bands = {b: N.zeros(n) for b in BANDS}
		esc_spec = N.zeros(len(GRID))
		bounce_ratio = []
		dropped = 0.
		for k in range(1, len(levels)):
			b = levels[k]
			root = root[b.get_parents()]
			e = b.get_energy()
			bounce_ratio.append(e) # initial energy 1 per ray
			nb = b.get_num_rays()
			has_child = N.zeros(nb, bool)
			if k + 1 < len(levels):
				has_child[levels[k+1].get_parents()] = True
			out = ~has_child & (e >= min_energy) & (b.get_directions()[2] > 0.)
			dropped += float(e[~has_child & ~out].sum())
			if out.any():
				N.add.at(escaped, root[out], e[out])
				sp = b.get_spectra()[:,out]
				for q, y in band_energy(sp, b.spectral_grid).items():
					N.add.at(bands[q], root[out], y)
				esc_spec += spectral.resample(sp, b.spectral_grid, GRID).sum(axis=1)
		return dict(dt=dt, escaped=escaped, bands=bands, spectrum=esc_spec/n, bounce_ratio=bounce_ratio, bounces=len(levels) - 1, dropped=dropped/n)

CAVITIES = (('Red paint (diffuse + coat)', 'solar-like (5800 K)'), ('Roughness falls with λ', 'blue LED 450 nm'))

def run_cavity(surface='Red paint (diffuse + coat)', spectrum='solar-like (5800 K)', n=20000):
	build = surfaces()[surface]
	sp = spectra()[spectrum]
	out = {}
	for p in PROXIES:
		N.random.seed(7)
		cav = Cavity(build(p, sp))
		res = cav.trace(n, sp)
		us = 1e6*res['dt']/n
		metrics = {'escaped total': res['escaped'], **{'escaped ' + b: y for b, y in res['bands'].items()}}
		ks = range(min(10, len(res['bounce_ratio'])))
		out[p] = dict(us_per_source_ray=us, bounces=res['bounces'], dropped=res['dropped'], metrics={q: stats(y, us) for q, y in metrics.items()},
			escaped_spectrum=res['spectrum'].tolist(),
			after_k=[dict(k=k+1, frac_above_1=float(N.mean(res['bounce_ratio'][k] > 1. + 1e-9)), max=float(res['bounce_ratio'][k].max()),
				n=int(len(res['bounce_ratio'][k]))) for k in ks],
			running={q: (N.cumsum(y.reshape(20, -1).sum(axis=1))/(N.arange(1, 21)*(n//20))).tolist() for q, y in metrics.items()})
		m = out[p]['metrics']['escaped total']
		print('cavity %s, %s: %-24s %.1f µs/ray, %i bounces | escaped %.5f ± %.5f, t1 %.3g s | rays > 1 after k=1..5: %s' % (surface, spectrum, p, us, res['bounces'],
			m['mean'], m['se'], m['t1'], ' '.join('%.3f' % a['frac_above_1'] for a in out[p]['after_k'][:5])), flush=True)
	return out

if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('out')
	ap.add_argument('--parts', nargs='+', default=['bounce', 'cavity'], choices=['bounce', 'cavity'])
	args = ap.parse_args()
	os.makedirs(args.out, exist_ok=True)
	if 'cavity' in args.parts:
		json.dump({'%s · %s' % c: run_cavity(*c) for c in CAVITIES}, open(os.path.join(args.out, 'cavity.json'), 'w'))
	if 'bounce' in args.parts:
		json.dump(run_bounce(), open(os.path.join(args.out, 'proxies.json'), 'w'))
