# -*- coding: utf-8 -*-
"""
Cost and benefit of the polychromatic proxies of BRDFTable ('mean' and 'incident'): the table directions
of polychromatic rays are drawn from, for spectral tables whose lobe shape depends on wavelength to
different degrees, under incident spectra of different widths.

Surfaces (spectral tables, 13 wavelengths from 400 to 1000 nm unless stated):
	coloured Lambertian (shape independent of wavelength), gold-like conductor (Cook-Torrance alpha 0.15,
	the Fresnel factor's angular shape changes with wavelength), red paint (coloured diffuse base under a
	grey specular coat: mostly specular in the blue, mostly diffuse in the red), roughness decreasing
	with wavelength (alpha 0.3 at 400 nm to 0.05 at 1000 nm), and the paint with 31 wavelengths (cost).
Incident spectra: flat, solar-like (blackbody 5800 K), blue LED (450 nm, sigma 10 nm).
Proxies: 'mean', 'incident' and 'source': a fixed array of weights, the source spectrum at the table's
wavelengths times their quadrature weights, with a floor of 1e-3 of its maximum so that the proxy stays
positive wherever the BRDF is (the same as 'incident' for rays that all carry the source spectrum, at
the cost of 'mean').
Benefit: relative variance per ray of the reflected energy (integrated over wavelength), in total, in a
5-degree cone around the specular direction and in the band theta_r < 30 degrees. Cost: time of the
optics call. Efficiency gain of a proxy = (v t)_mean / (v t)_proxy.

Not collected by pytest. Run from the repository root:
	python -m tests.proxy_benchmark <output dir>
"""
import os, json, time, argparse
import numpy as N

from tracer import optics_callables as oc
from tracer.brdf import BRDFTable, CookTorranceBRDF
from tracer.sources import make_polychromatic
from tests.test_optics_callables import incoming, hit

r = N.radians
N_RAYS = 200000
REPEATS = 3
THETAS = (30., 70.)
GRID = N.linspace(400e-9, 1000e-9, 61) # spectral grid of the rays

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

def source_proxy(spectrum, wl):
	"""Weights of the table wavelengths wl for a source spectrum given on GRID."""
	s = N.interp(wl, GRID, spectrum)
	q = N.r_[N.diff(wl)[0], N.diff(wl)[:-1] + N.diff(wl)[1:], N.diff(wl)[-1]]/2.
	w = s*q
	return w + 1e-3*w.max()

def surfaces():
	g = table_grid()
	TI, TR, PH = N.meshgrid(*g, indexing='ij')
	out = {}
	def table(f, wl, proxy='mean', spectrum=None):
		return BRDFTable(*g, f, wl, proxy=source_proxy(spectrum, wl) if proxy == 'source' else proxy)
	wl13 = N.linspace(400e-9, 1000e-9, 13)
	fl = N.broadcast_to(red(wl13)/N.pi, TI.shape + (13,)).copy()
	out['Coloured Lambertian'] = lambda **kw: table(fl, wl13, **kw)
	gold = CookTorranceBRDF(material=GoldLike(), alpha=.15)
	fg = gold.evaluate(TI[...,None], TR[...,None], PH[...,None], wl13[None,None,None,:])
	out['Gold-like, α = 0.15'] = lambda **kw: table(fg, wl13, **kw)
	coat = CookTorranceBRDF(m=1.5, alpha=.1).evaluate(TI, TR, PH)
	def paint(wl):
		return red(wl)[None,None,None,:]/N.pi*.96 + coat[...,None]
	fp13 = paint(wl13)
	out['Red paint (diffuse + coat)'] = lambda **kw: table(fp13, wl13, **kw)
	alphas = N.interp(wl13, [400e-9, 1000e-9], [.3, .05])
	fa = N.stack([CookTorranceBRDF(m=.4 + 2.5j, alpha=a).evaluate(TI, TR, PH) for a in alphas], axis=-1)
	out['Roughness falls with λ'] = lambda **kw: table(fa, wl13, **kw)
	wl31 = N.linspace(400e-9, 1000e-9, 31)
	fp31 = paint(wl31)
	out['Red paint, 31 wavelengths'] = lambda **kw: table(fp31, wl31, **kw)
	return out

def spectra():
	h, c, kB = 6.626e-34, 2.998e8, 1.381e-23
	bb = 1./GRID**5/(N.exp(h*c/(GRID*kB*5800.)) - 1.)
	return {'flat': N.ones(len(GRID)), 'solar-like (5800 K)': bb, 'blue LED 450 nm': N.exp(-.5*((GRID - 450e-9)/10e-9)**2) + 1e-12}

def detectors(dirs, theta_i):
	spec = N.array([N.sin(theta_i), 0., N.cos(theta_i)])
	th = N.arccos(N.clip(dirs[2], -1., 1.))
	return {'total': N.ones(dirs.shape[1], bool), 'specular cone 5°': N.dot(spec, dirs) >= N.cos(r(5.)), 'θr < 30°': th < r(30.)}

def sample(tab, theta_i, spectrum, seed):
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
			out = (o.get_energy()/bund.get_energy(), o.get_directions())
	return out[0], out[1], 1e6*best/N_RAYS

def relvar(y):
	m = y.mean()
	return (float(N.var(y)/m**2) if m > 0. else None), float(m)

def run():
	rows, seed = [], 1
	for sname, build in surfaces().items():
		base = {p: build(proxy=p) for p in ('mean', 'incident')}
		for spname, sp in spectra().items():
			tabs = dict(base, source=build(proxy='source', spectrum=sp))
			for t in THETAS:
				res = {}
				for p, tab in tabs.items():
					seed += 10
					res[p] = sample(tab, r(t), sp, seed)
				for det in detectors(res['mean'][1], r(t)):
					row = dict(surface=sname, spectrum=spname, theta_i=t, detector=det)
					for p in tabs:
						w, d, us = res[p]
						v, m = relvar(w*detectors(d, r(t))[det])
						row[p] = dict(v=v, mean=m, us=us)
					a = row['mean']
					for p in ('incident', 'source'):
						b = row[p]
						if a['v'] is not None and b['v'] is not None:
							row['gain_' + p] = float(a['v']*a['us']/(b['v']*b['us'])) if b['v'] > 0. else float('inf')
							sd = N.sqrt((a['v']*a['mean']**2 + b['v']*b['mean']**2)/N_RAYS)
							row['z_' + p] = float((a['mean'] - b['mean'])/sd) if sd > 0. else 0.
					rows.append(row)
					print('%-28s %-20s θi %2d %-17s v mean %.2e incident %.2e source %.2e | µs %.2f %.2f %.2f | gain incident %s source %s' % (sname, spname, t, det,
						a['v'] or 0., row['incident']['v'] or 0., row['source']['v'] or 0., a['us'], row['incident']['us'], row['source']['us'],
						'%.3g' % row.get('gain_incident', N.nan), '%.3g' % row.get('gain_source', N.nan)), flush=True)
	return rows

if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('out')
	args = ap.parse_args()
	os.makedirs(args.out, exist_ok=True)
	json.dump(run(), open(os.path.join(args.out, 'proxies.json'), 'w'))
