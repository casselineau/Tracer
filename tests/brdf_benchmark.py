# -*- coding: utf-8 -*-
"""
Benchmark of the BRDF sampling options: accuracy and speed of the analytic Cook-Torrance BRDF and of
tabulated BRDFs (tracer.brdf.BRDFTable with its sampling options, and the per-ray
ray_trace_utils.sampling.BDRF_distribution), for grey, one-wavelength-per-ray and polychromatic rays.

Not a unit test (not collected by pytest). Run from the repository root:
	python -m tests.brdf_benchmark [output directory]
Prints markdown tables and saves results.json and figures in the output directory.
"""
import sys, os, json, time
import numpy as N
from scipy.interpolate import RegularGridInterpolator

from tracer import optics_callables as oc, spectral
from tracer.brdf import CookTorranceBRDF, BRDFTable
from ray_trace_utils.sampling import BDRF_distribution
from tests.test_optics_callables import incoming, hit
from tests.test_polychromatic import make_polychromatic

N_RAYS = 200000
N_LEGACY = 300
REPEATS = 3

class Gold(object):
	"""Gold-like conductor: dispersive complex index (smooth fit, 400-1000 nm)."""
	def m(self, wavelengths):
		x = (N.asarray(wavelengths, dtype=float) - 400e-9)/600e-9
		return (1.5 - 1.3*x) + 1j*(1.9 + 4.6*x)

def gauss(a, b, n):
	x, w = N.polynomial.legendre.leggauss(n)
	return (b - a)/2.*x + (a + b)/2., (b - a)/2.*w

def bin_masses(f, th_edges, ph_edges, n=12):
	"""Integral of f(theta_r, phi)*cos sin over (theta_r, |phi|) bins, phi in [0, pi], times 2 (symmetry)."""
	out = N.zeros((len(th_edges)-1, len(ph_edges)-1))
	for i, (a, b) in enumerate(zip(th_edges[:-1], th_edges[1:])):
		th, wth = gauss(a, b, n)
		for j, (c, d) in enumerate(zip(ph_edges[:-1], ph_edges[1:])):
			ph, wph = gauss(c, d, n)
			out[i,j] = 2.*N.sum(f(th[:,None], ph[None,:])*(N.cos(th)*N.sin(th)*wth)[:,None]*wph[None,:])
	return out

def sampled_masses(directions, energy, th_edges, ph_edges):
	"""Energy reflected in (theta_r, |phi|) bins (incidence plane xz, source on the -x side: phi=pi specular)."""
	th = N.arccos(N.clip(directions[2], -1., 1.))
	ph = N.abs(N.arctan2(directions[1], -directions[0]))
	h = N.histogram2d(th, ph, bins=[th_edges, ph_edges], weights=energy)[0]
	return h/len(energy)

def timed(opt, bund):
	"""Best wall time of REPEATS calls and the last output bundle."""
	best = N.inf
	for _ in range(REPEATS):
		gm, sel = hit(bund)
		t0 = time.perf_counter()
		out = opt(gm, bund, sel)
		best = min(best, time.perf_counter() - t0)
	return best, out

def tables(model, wavelengths=None, **kw):
	"""Coarse (5 deg) and fine (2 deg) tables of a model (half plane in phi)."""
	r = N.radians
	grids = {
		'coarse 5°': (N.arange(0., 85.1, 10.), N.arange(0., 90.1, 5.), N.arange(0., 180.1, 10.)),
		'fine 2°': (N.arange(0., 85.1, 5.), N.arange(0., 90.1, 2.), N.arange(0., 180.1, 4.)),
	}
	out = {}
	for name, (ti, tr, ph) in grids.items():
		t0 = time.perf_counter()
		tab = BRDFTable.from_model(model, r(ti), r(tr), r(ph), wavelengths, **kw)
		out[name] = (tab, time.perf_counter() - t0, (len(ti), len(tr), len(ph)))
	return out

OPTIONS = [('exact', 'newton'), ('exact', 'linear'), ('nodes', 'newton'), ('nodes', 'linear')]

def grey_benchmark(results):
	"""Grey rays: analytic Cook-Torrance vs tables (4 sampling options, 2 resolutions) vs legacy."""
	th_edges, ph_edges = N.radians(N.arange(0., 90.1, 6.)), N.radians(N.arange(0., 180.1, 15.))
	rows = []
	for alpha in (.15, .4):
		ct = CookTorranceBRDF(m=.4+2.5j, alpha=alpha, R_lam=.02)
		tabs = tables(ct)
		for th_i in (N.radians(33.), N.radians(67.)): # between the nodes of both tables
			bund = incoming(N.full(N_RAYS, th_i))[0]
			ref_dhr = ct.DHR(th_i, n_theta=600, n_phi=600)
			ref_bins = bin_masses(lambda t, p: ct.evaluate(th_i, t, p), th_edges, ph_edges)
			# Bin masses of each table (interpolated), to separate sampling error from table error.
			tab_bins = dict((name, bin_masses(lambda t, p: tab.evaluate(th_i, t, p), th_edges, ph_edges, n=24)) for name, (tab, b, s) in tabs.items())
			def row(method, table, dt, out, n, table_dhr=None):
				e = out.get_energy()
				sampled = sampled_masses(out.get_directions(), e, th_edges, ph_edges)
				dist = N.sum(N.abs(sampled - ref_bins))/ref_dhr
				ref_sampling = ref_bins if table == '-' else tab_bins[table]
				rows.append(dict(alpha=alpha, theta_i=round(N.degrees(th_i)), method=method, table=table,
					DHR=float(e.mean()), DHR_ref=float(ref_dhr), DHR_table=None if table_dhr is None else float(table_dhr),
					err_DHR=float(e.mean()/ref_dhr - 1.), se_DHR=float(e.std()/N.sqrt(n)/ref_dhr),
					err_DHR_sampling=float(e.mean()/(ref_dhr if table_dhr is None else table_dhr) - 1.),
					table_L1=None if table == '-' else float(N.sum(N.abs(tab_bins[table] - ref_bins))/ref_dhr),
					weight_rel_std=float(e.std()/e.mean()), L1_angular=float(dist),
					L1_sampling=float(N.sum(N.abs(sampled - ref_sampling))/ref_sampling.sum()), us_per_ray=1e6*dt/n))
			N.random.seed(1)
			dt, out = timed(oc.Reflector(distribution=ct), bund)
			row('analytic VNDF', '-', dt, out, N_RAYS)
			for tname, (tab, build, shape) in tabs.items():
				for interp, ts in OPTIONS:
					tab.interpolation, tab.theta_sampling = interp, ts
					N.random.seed(1)
					dt, out = timed(oc.Reflector(distribution=tab), bund)
					row('table %s/%s' % (interp, ts), tname, dt, out, N_RAYS, tab.DHR(th_i))
				tab.interpolation, tab.theta_sampling = 'exact', 'newton'
			# Legacy per-ray sampler (fixed) on the coarse table, as the former optics used it.
			tab = tabs['coarse 5°'][0]
			interp = RegularGridInterpolator((tab.thetas_i, N.r_[0., 1.], tab.thetas_r, tab.phis),
				N.repeat(tab.f[:,0][:,None], 2, axis=1))
			legacy = BDRF_distribution(interp)
			N.random.seed(1)
			t0 = time.perf_counter()
			e, dirs = N.zeros(N_LEGACY), N.zeros((3, N_LEGACY))
			for i in range(N_LEGACY):
				dhr = legacy.DHR(th_i, 0.)
				t, p, w = legacy.sample(th_i, 0., 1)
				p = p*N.where(N.random.uniform() < .5, 1., -1.) # half-plane table: mirrored azimuth
				e[i] = tab.mirror*dhr*w[0] # the legacy sampler integrates over the tabulated azimuths only
				# local frame: x towards the source (-x here), so the direction is (-sin cos, -sin sin, cos)
				dirs[:,i] = [-N.sin(t[0])*N.cos(p[0]), -N.sin(t[0])*N.sin(p[0]), N.cos(t[0])]
			dt = time.perf_counter() - t0
			class Out(object):
				def get_energy(self): return e
				def get_directions(self): return dirs
			row('legacy BDRF_distribution (fixed, per ray)', 'coarse 5°', dt, Out(), N_LEGACY, tab.DHR(th_i))
	results['grey'] = rows
	results['tables'] = {name: dict(shape=shape, build_s=build) for name, (tab, build, shape) in tabs.items()}

def mixed_lobe_model(wavelengths):
	"""BRDF whose lobe shape changes with wavelength: smooth (alpha .1) at 400 nm to rough (alpha .5) at 1000 nm."""
	smooth = CookTorranceBRDF(material=Gold(), alpha=.1)
	rough = CookTorranceBRDF(material=Gold(), alpha=.5, R_lam=.05)
	class Mixed(object):
		def evaluate(self, theta_i, theta_r, phi, wavelength):
			x = N.clip((N.asarray(wavelength) - 400e-9)/600e-9, 0., 1.)
			return (1. - x)*smooth.evaluate(theta_i, theta_r, phi, wavelength) + x*rough.evaluate(theta_i, theta_r, phi, wavelength)
	return Mixed()

def spectral_benchmark(results):
	"""Polychromatic and one-wavelength-per-ray rays: proxies, interpolation, analytic Cook-Torrance."""
	wl_table = N.linspace(400e-9, 1000e-9, 7)
	grid = N.linspace(400e-9, 1000e-9, 25)
	shape = N.interp(grid, [400e-9, 550e-9, 1000e-9], [.3, 1., .4]) # incident spectrum shape
	th_i = N.radians(37.)
	rows = []
	r = N.radians
	ti, tr, ph = r(N.arange(0., 85.1, 5.)), r(N.arange(0., 90.1, 2.)), r(N.arange(0., 180.1, 4.))
	one_hot = (wl_table == wl_table[3]).astype(float)
	cases = {
		'Cook-Torrance, gold (shape ~ independent of λ)': CookTorranceBRDF(material=Gold(), alpha=.3, R_lam=.02),
		'mixed lobes (shape depends on λ)': mixed_lobe_model(wl_table),
	}
	for cname, model in cases.items():
		base = BRDFTable.from_model(model, ti, tr, ph, wl_table)
		# Reference: reflectance of the interpolated table at each grid wavelength, and reflected energy.
		ref = N.array([base.DHR(th_i, wl) for wl in grid])
		bund = incoming(N.full(N_RAYS, th_i))[0]
		make_polychromatic(bund, grid, shape)
		incident = bund.get_spectra()[:,0]
		ref_energy = spectral.integrate((ref*incident)[:,None], grid)[0]
		methods = [('table proxy=mean', dict(proxy='mean')), ('table proxy=incident', dict(proxy='incident')),
			('table proxy=one λ (700 nm)', dict(proxy=one_hot)), ('table proxy=mean, nodes/linear', dict(proxy='mean', interpolation='nodes', theta_sampling='linear'))]
		for mname, kw in methods:
			tab = BRDFTable(ti, tr, ph, N.moveaxis(base.f, 1, 3), wl_table, **kw)
			N.random.seed(2)
			dt, out = timed(oc.Reflector(distribution=tab), bund)
			inc = spectral.resample(bund.get_spectra(), bund.spectral_grid, out.spectral_grid)
			R = out.get_spectra()/inc # reflectance weight per wavelength and ray
			R_ref = N.interp(out.spectral_grid, grid, ref)
			e = out.get_energy()
			rows.append(dict(case=cname, method=mname, spectral='polychromatic',
				max_err_R=float(N.max(N.abs(R.mean(axis=1)/R_ref - 1.))),
				max_se_R=float(N.max(R.std(axis=1)/N.sqrt(N_RAYS)/R_ref)),
				mean_rel_std_R=float(N.mean(R.std(axis=1)/R.mean(axis=1))),
				energy_err=float(e.mean()/ref_energy - 1.), energy_rel_std=float(e.std()/e.mean()),
				us_per_ray=1e6*dt/N_RAYS))
		if isinstance(model, CookTorranceBRDF):
			N.random.seed(2)
			dt, out = timed(oc.Reflector(distribution=model), bund)
			inc = spectral.resample(bund.get_spectra(), bund.spectral_grid, out.spectral_grid)
			R = out.get_spectra()/inc
			R_ref = N.array([model.DHR(th_i, wl) for wl in out.spectral_grid])
			e = out.get_energy()
			ref_e = spectral.integrate((R_ref*inc[:,0])[:,None], out.spectral_grid)[0]
			rows.append(dict(case=cname, method='analytic VNDF', spectral='polychromatic',
				max_err_R=float(N.max(N.abs(R.mean(axis=1)/R_ref - 1.))),
				max_se_R=float(N.max(R.std(axis=1)/N.sqrt(N_RAYS)/R_ref)),
				mean_rel_std_R=float(N.mean(R.std(axis=1)/R.mean(axis=1))),
				energy_err=float(e.mean()/ref_e - 1.), energy_rel_std=float(e.std()/e.mean()),
				us_per_ray=1e6*dt/N_RAYS, note='reference: analytic quadrature'))
		# One wavelength per ray, random wavelengths on the grid's range.
		wls = N.random.RandomState(4).uniform(400e-9, 1000e-9, N_RAYS)
		bund = incoming(N.full(N_RAYS, th_i), wavelengths=wls)[0]
		R_ref = N.array([base.DHR(th_i, wl) for wl in wls[:2000]])
		for interp in ('exact', 'nodes'):
			tab = BRDFTable(ti, tr, ph, N.moveaxis(base.f, 1, 3), wl_table, interpolation=interp)
			N.random.seed(2)
			dt, out = timed(oc.Reflector(distribution=tab), bund)
			e = out.get_energy()
			rows.append(dict(case=cname, method='table %s (θi and λ)' % interp, spectral='one λ per ray',
				max_err_R=float(abs(e.mean()/N.mean([base.DHR(th_i, wl) for wl in wls[:20000]]) - 1.)),
				per_ray_exact=bool(N.allclose(e[:2000], R_ref)),
				energy_rel_std=float(e.std()/e.mean()), us_per_ray=1e6*dt/N_RAYS))
	results['spectral'] = rows

def figure(results, outdir):
	try:
		import matplotlib
		matplotlib.use('Agg')
		import matplotlib.pyplot as plt
	except ImportError:
		return
	rows = [r for r in results['grey'] if r['alpha'] == .15 and r['theta_i'] == 33]
	labels = ['%s\n%s' % (r['method'].replace('table ', ''), r['table']) if r['table'] != '-' else r['method'] for r in rows]
	fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
	y = N.arange(len(rows))
	axes[0].barh(y, [r['us_per_ray'] for r in rows], color='#4C78A8')
	axes[0].set_xscale('log'); axes[0].set_xlabel('time per ray (µs, log)')
	axes[1].barh(y, [100*abs(r['err_DHR']) for r in rows], xerr=[200*r['se_DHR'] for r in rows], color='#F58518')
	axes[1].set_xlabel('|DHR error| vs analytic (%)')
	axes[2].barh(y, [100*r['L1_sampling'] for r in rows], color='#54A24B')
	axes[2].set_xlabel('angular L1 vs own reference (%)')
	axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=7)
	axes[0].invert_yaxis()
	fig.suptitle('Cook-Torrance α=0.15, θi=33°: grey rays')
	fig.tight_layout()
	fig.savefig(os.path.join(outdir, 'brdf_benchmark_grey.png'), dpi=130)

def markdown(results):
	lines = ['## Grey rays', '', '| α | θi | method | table | DHR error vs analytic | ±1σ | DHR error vs own reference | weight rel. std | angular L1 vs analytic | angular L1 vs own reference | table L1 vs analytic | µs/ray |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
	for r in results['grey']:
		lines.append('| %.2f | %d° | %s | %s | %+.3f%% | %.3f%% | %+.3f%% | %.3f | %.2f%% | %.2f%% | %s | %.2f |' % (r['alpha'], r['theta_i'], r['method'], r['table'],
			100*r['err_DHR'], 100*r['se_DHR'], 100*r['err_DHR_sampling'], r['weight_rel_std'], 100*r['L1_angular'], 100*r['L1_sampling'],
			'-' if r['table_L1'] is None else '%.2f%%' % (100*r['table_L1']), r['us_per_ray']))
	lines += ['', '## Spectral rays', '', '| case | rays | method | max R(λ) error | max ±1σ | mean rel. std R(λ) | energy error | energy rel. std | per-ray weight exact | µs/ray |', '|---|---|---|---|---|---|---|---|---|---|']
	for r in results['spectral']:
		lines.append('| %s | %s | %s | %.3f%% | %s | %s | %s | %.3f | %s | %.2f |' % (r['case'], r['spectral'], r['method'], 100*r['max_err_R'],
			'%.3f%%' % (100*r['max_se_R']) if 'max_se_R' in r else '-', '%.3f' % r['mean_rel_std_R'] if 'mean_rel_std_R' in r else '-',
			'%+.3f%%' % (100*r['energy_err']) if 'energy_err' in r else '-', r['energy_rel_std'],
			{True: 'yes', False: 'no'}.get(r.get('per_ray_exact'), '-'), r['us_per_ray']))
	return '\n'.join(lines)

if __name__ == '__main__':
	outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
	os.makedirs(outdir, exist_ok=True)
	results = dict(n_rays=N_RAYS, n_legacy=N_LEGACY)
	grey_benchmark(results)
	spectral_benchmark(results)
	with open(os.path.join(outdir, 'results.json'), 'w') as f:
		json.dump(results, f, indent=1)
	figure(results, outdir)
	print(markdown(results))
