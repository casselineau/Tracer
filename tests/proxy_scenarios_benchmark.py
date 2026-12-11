# -*- coding: utf-8 -*-
"""
Polychromatic proxies of BRDFTable in two use cases, and a check of the variance formula.

Every option samples a polychromatic ray's direction from a blend of the table's wavelengths,
f_a = sum_l a_l f_l, and gives each wavelength the weight rho_a f_l/f_a (rho_a: DHR of the blend).
The options differ only in the blend weights a_l: 'mean' (the table's wavelengths equally, trapezoidal
weights), 'incident' (the ray's own spectrum), 'source' (proxy=(wavelengths, spectrum): a fixed
spectrum); 'source-mean <eps>' (each ray: its source's blend mixed with the mean, eps fixed or
set by a rule of EPS_RULES; rays carry the id of their source, and here their bounce count and
emitted energy). Part 'eps' compares the rules; a scan of fixed eps runs one (case, eps) per process
(see the study write-up): eps = 0.1 converged best overall. The study also tried 'incident' mixed with
20% of the mean (incident_defensive, removed after commit 966605b: no gain). 'one wavelength per ray' is the alternative without a proxy: each ray carries a single
wavelength drawn from its emission spectrum (weight: the DHR at that wavelength).

Part 'solar': a solar cavity receiver. 1 m cube lined with a spectrally selective absorber (absorbs the
visible, reflects the infrared, smoother at long wavelengths), concentrated sunlight (5800 K blackbody)
entering a 0.3 m aperture within 30 degrees of the axis. Metrics per source ray: energy absorbed on the
bottom, on the side walls, escaped (reflection loss), and escaped in three bands.

Part 'enclosure': a closed radiant enclosure. 1 m cube, bottom at 1000 K and one side wall at 600 K,
the other walls at 300 K; bottom and top an oxidised metal, the side walls a ceramic. Every wall emits
with its directional spectral emissivity 1 - DHR(lambda, theta) (Kirchhoff), so every emitted ray has
its own spectrum. Metrics per emitted ray: energy absorbed by the bottom, the hot side and the cold
walls, in total and below and above 5 um.

For both: time to 1% (relative variance per source ray x CPU time per source ray / 1e-4), the
largest energy of a ray relative to its emitted energy after k bounces, and the mean spectrum of the
rays after k bounces.

Part 'spectral': the same enclosure, every wall a source, the spectrum absorbed by each wall in 20
log-spaced bins (1-40 um).

Part 'theory': for the single reflections of tests/proxy_benchmark.py, the relative variance of the
total reflected energy predicted by the chi-square formula, rho_a int f_b^2 cos/f_a dw / rho_b^2 - 1
(b: the ray's spectrum on the table's wavelengths), against its value measured with 10^5 rays.

Not collected by pytest. Run from the repository root:
	OMP_NUM_THREADS=1 python -m tests.proxy_scenarios_benchmark <output dir> [--parts solar enclosure theory]
"""
import os, json, time, argparse
from types import SimpleNamespace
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
from tests import proxy_benchmark as PB

r = N.radians
N_RAYS = 40000
STRATEGIES = ('mean', 'incident', 'source', 'source-mean 0.1', 'one wavelength per ray')
H, C, KB = 6.626e-34, 2.998e8, 1.381e-23

def planck(wl, T):
	return 2.*H*C**2/wl**5/(N.exp(H*C/(wl*KB*T)) - 1.)

def logistic(x):
	return 1./(1. + N.exp(-x))

def loginterp(wl, wl0, wl1, v0, v1):
	"""v0 at wl0 to v1 at wl1, linear in log(wavelength) and log(value), clipped outside."""
	t = N.clip(N.log(wl/wl0)/N.log(wl1/wl0), 0., 1.)
	return v0*(v1/v0)**t

# Materials (spectral tables) ---------------------------------------------------------------------

def rough_metal_table(wl, R, d, alpha, m=.2 + 5j):
	"""R(lambda) x (diffuse fraction d/pi + (1 - d) GGX lobe of roughness alpha(lambda)) on the benchmark grid."""
	g = PB.table_grid()
	TI, TR, PH = N.meshgrid(*g, indexing='ij')
	f = N.stack([R[l]*(d[l]/N.pi + (1. - d[l])*CookTorranceBRDF(m=m, alpha=alpha[l]).evaluate(TI, TR, PH)) for l in range(len(wl))], axis=-1)
	return g, f

def selective_absorber():
	"""Solar selective absorber: reflectance 0.04 below ~1.5 um rising to 0.92 above ~3 um; rough (alpha 0.4,
	half diffuse) at 0.3 um, smooth (alpha 0.04, 2% diffuse) at 4 um, as a surface of fixed roughness
	looks smoother at longer wavelengths."""
	wl = N.geomspace(.3e-6, 4e-6, 13)
	R = .04 + .88*logistic(N.log(wl/2e-6)/.1)
	return wl, rough_metal_table(wl, R, loginterp(wl, .3e-6, 4e-6, .5, .02), loginterp(wl, .3e-6, 4e-6, .4, .04))

def oxidised_metal():
	"""Oxidised metal: absorbing below ~6 um (reflectance 0.15), reflecting above (0.9); rough and diffuse
	at 1 um, near-specular at 40 um."""
	wl = N.geomspace(1e-6, 40e-6, 13)
	R = .15 + .75*logistic(N.log(wl/6e-6)/.4)
	return wl, rough_metal_table(wl, R, loginterp(wl, 1e-6, 40e-6, .4, .05), loginterp(wl, 1e-6, 40e-6, .35, .03))

def ceramic():
	"""Ceramic: diffuse reflectance 0.8 below ~7 um, 0.1 above (absorption band), under a grey glossy coat
	(the base lit by what the coat transmits)."""
	wl = N.geomspace(1e-6, 40e-6, 13)
	g = PB.table_grid()
	TI, TR, PH = N.meshgrid(*g, indexing='ij')
	ct = CookTorranceBRDF(m=1.5, alpha=.1)
	coat = ct.evaluate(TI, TR, PH)
	# the base gets what the coat does not reflect, so that the DHR stays below 1 at every angle
	through = 1. - N.array([ct.DHR(t, n_theta=200, n_phi=200) for t in g[0]])
	Rd = .1 + .7*logistic(-(wl - 7e-6)/.5e-6)
	return wl, (g, Rd[None,None,None,:]/N.pi*through[:,None,None,None] + coat[...,None])

# Rules for eps (source-mean mixture) along the trace ------------------------------------------------

EPS_GRID = N.linspace(0., 1., 21)

def _argmin_eps(cost):
	"""eps of EPS_GRID minimising cost(a) for the blends a = (1 - eps) a_s + eps a_m, (n, 21, L) -> (n, 21)."""
	def rule(i):
		a = (1. - EPS_GRID)[None,:,None]*i.a_s[:,None,:] + EPS_GRID[None,:,None]*i.a_m[None,None,:]
		return EPS_GRID[N.argmin(cost(i, a), axis=1)]
	return rule

EPS_RULES = {
	# eps closest to the ray's current spectrum: b ~ (1 - eps) a_s + eps a_m (least squares)
	'fit': lambda i: N.sum((i.b - i.a_s)*(i.a_m[None,:] - i.a_s), axis=1)/N.maximum(N.sum((i.a_m[None,:] - i.a_s)**2, axis=1), 1e-300),
	# more mean as the ray is reflected again: 0.1 on the first reflection, +0.15 per reflection
	'bounces': lambda i: N.clip(.1 + .15*i.bounces, 0., 1.),
	# total variation distance between the ray's spectrum and its source's
	'distance': lambda i: .5*N.sum(N.abs(i.b - i.a_s), axis=1),
	# minimises max_l b_l/a_l, the bound on the ray's energy gain (rho_a f_b/f_a <= rho_a max b/a)
	'max ratio': _argmin_eps(lambda i, a: N.max(i.b[:,None,:]/a, axis=2)),
	# the fraction of its emitted energy the ray has lost
	'energy': lambda i: 1. - i.energy_ratio,
	# minimises rho_a sum_l b_l^2 rho_l/a_l, an upper bound on the second moment of the reflected energy
	# (Cauchy-Schwarz: f_b^2/f_a <= sum_l b_l^2 f_l/a_l)
	'variance': _argmin_eps(lambda i, a: N.sum(a*i.rho[:,None,:], axis=2)*N.sum(i.b[:,None,:]**2*i.rho[:,None,:]/a, axis=2)),
}

def build_table(material, strategy, source_spectrum, grid, sources=None):
	"""sources: {source id: spectrum on grid}, for the source-mean mixtures."""
	wl, (g, f) = material
	if strategy == 'source':
		kw = dict(proxy=(grid, source_spectrum))
	elif strategy.startswith('source-mean'):
		rule = strategy[len('source-mean '):]
		eps = EPS_RULES[rule] if rule in EPS_RULES else float(rule)
		if callable(eps):
			eps = (lambda f: lambda i: N.maximum(f(i), .05))(eps) # adaptive rules: at least 0.05
		kw = dict(proxy={'sources': {k: (grid, v) for k, v in sources.items()}, 'eps': eps})
	elif strategy == 'incident':
		kw = dict(proxy='incident')
	else:
		kw = dict(proxy='mean') # also used by rays with one wavelength each (proxy unused)
	return BRDFTable(*g, f, wl, **kw)

# Geometry -----------------------------------------------------------------------------------------

WALLS = { # name: (width, length, centre, rotation, inward normal)
	'bottom': (1., 1., N.r_[0., 0., 0.], N.eye(3), N.r_[0., 0., 1.]),
	'x-': (1., 1., N.r_[-.5, 0., .5], roty(N.pi/2.)[:3,:3], N.r_[1., 0., 0.]),
	'x+': (1., 1., N.r_[.5, 0., .5], roty(N.pi/2.)[:3,:3], N.r_[-1., 0., 0.]),
	'y-': (1., 1., N.r_[0., -.5, .5], rotx(N.pi/2.)[:3,:3], N.r_[0., 1., 0.]),
	'y+': (1., 1., N.r_[0., .5, .5], rotx(N.pi/2.)[:3,:3], N.r_[0., -1., 0.]),
	'top': (1., 1., N.r_[0., 0., 1.], N.eye(3), N.r_[0., 0., -1.])}

def wall_of(v):
	"""Name of the wall each vertex (3, n) lies on."""
	x, y, z = v
	out = N.full(v.shape[1], 'top', dtype=object)
	out[N.abs(y + .5) < 1e-5] = 'y-'
	out[N.abs(y - .5) < 1e-5] = 'y+'
	out[N.abs(x - .5) < 1e-5] = 'x+'
	out[N.abs(x + .5) < 1e-5] = 'x-'
	out[N.abs(z) < 1e-5] = 'bottom'
	return out

def box(optics, aperture=None):
	"""Cube with the given optics per wall ({wall: optics}); aperture: side of a square opening in the top."""
	surfs = []
	for name, (w, l, loc, rot, nrm) in WALLS.items():
		if name == 'top' and aperture is not None:
			a, h = aperture, (1. - aperture)/2.
			for pw, pl, pc in ((h, 1., N.r_[-(a/2. + h/2.), 0., 1.]), (h, 1., N.r_[a/2. + h/2., 0., 1.]),
					(a, h, N.r_[0., -(a/2. + h/2.), 1.]), (a, h, N.r_[0., a/2. + h/2., 1.])):
				surfs.append(Surface(RectPlateGM(pw, pl), optics[name], location=pc, rotation=rot))
		else:
			surfs.append(Surface(RectPlateGM(w, l), optics[name], location=loc, rotation=rot))
	return Assembly(objects=[AssembledObject(surfs=surfs)])

# Sources ------------------------------------------------------------------------------------------

def one_wavelength(spectra, grid):
	"""
	One wavelength per ray drawn from its spectrum (len(grid), n): piecewise constant density
	proportional to the trapezoidal mass of each grid cell, uniform within the cell. Returns the
	wavelengths and the energy factor S(lambda)/(p(lambda) int S) (1 on average) that keeps it exact.
	"""
	n = spectra.shape[1]
	dl = N.diff(grid)
	mass = .5*(spectra[:-1] + spectra[1:])*dl[:,None]
	tot = mass.sum(axis=0)
	cdf = N.cumsum(mass, axis=0)/tot
	c = (N.random.uniform(size=n)[None,:] > cdf).sum(axis=0)
	c = N.minimum(c, len(dl) - 1)
	t = N.random.uniform(size=n)
	wl = grid[c] + t*dl[c]
	S = (1. - t)*spectra[c, N.arange(n)] + t*spectra[c+1, N.arange(n)]
	p = mass[c, N.arange(n)]/tot/dl[c]
	return wl, S/(p*tot)

def make_rays(v, d, spectra, grid, strategy, source_id=None):
	"""Bundle with vertices v, directions d and spectral power spectra (len(grid), n); source_id: of each ray."""
	if strategy == 'one wavelength per ray':
		energy = spectral.integrate(spectra, grid)
		wl, factor = one_wavelength(spectra, grid)
		return RayBundle(vertices=v, directions=d, energy=energy*factor, wavelengths=wl)
	bund = make_polychromatic(RayBundle(vertices=v, directions=d, energy=N.ones(v.shape[1])), grid, spectra, source_id=source_id)
	if source_id is not None: # properties used by the adaptive eps rules (see CountingBRDF)
		bund._create_property('bounces', N.zeros(bund.get_num_rays(), dtype=int))
		bund._create_property('source_energy', bund.get_energy().copy())
	return bund

class CountingBRDF(oc.TabulatedBRDF):
	"""TabulatedBRDF counting the reflections of rays that carry the property bounces."""
	def __call__(self, geometry, rays, selector):
		out = oc.TabulatedBRDF.__call__(self, geometry, rays, selector)
		if rays.has_property('bounces'):
			out.set_bounces(rays.get_bounces(selector) + 1)
		return out

def cosine_directions(n, normal):
	u1, u2 = N.random.uniform(size=(2, n))
	s, ph = N.sqrt(u1), 2.*N.pi*u2
	local = N.array([s*N.cos(ph), s*N.sin(ph), N.sqrt(1. - u1)])
	t = N.cross(normal, [0., 1., 0.] if abs(normal[1]) < .9 else [1., 0., 0.])
	t /= N.linalg.norm(t)
	b = N.cross(normal, t)
	return t[:,None]*local[0] + b[:,None]*local[1] + normal[:,None]*local[2]

def wall_points(name, n, offset=1e-6):
	w, l, loc, rot, nrm = WALLS[name]
	p = N.vstack((N.random.uniform(-w/2., w/2., n), N.random.uniform(-l/2., l/2., n), N.zeros(n)))
	return loc[:,None] + rot.dot(p) + offset*nrm[:,None]

# Tree analysis ------------------------------------------------------------------------------------

def analyse(levels, n, grid, bands, groups, mono, min_energy, open_top, walls_fn=None, escape_fn=None):
	"""
	Per source ray: energy absorbed per wall group (total and per band), escaped (open box), dropped;
	after k bounces: largest energy / emitted energy, and the mean normalised spectrum of the rays.
	"""
	e0 = levels[0].get_energy()
	root = N.arange(n)
	out = {g: N.zeros(n) for g in groups}
	for g in groups:
		for b in bands:
			out['%s %s' % (g, b)] = N.zeros(n)
	out['escaped'] = N.zeros(n)
	for b in bands:
		out['escaped %s' % b] = N.zeros(n)
	dropped = 0.
	after_k, spectra_k = [], []
	def band_amounts(bund, sel=None):
		if mono:
			wl = bund.get_wavelengths() if sel is None else bund.get_wavelengths()[sel]
			e = bund.get_energy() if sel is None else bund.get_energy()[sel]
			return {b: e*((wl >= lo) & (wl < hi)) for b, (lo, hi) in bands.items()}
		sp = spectral.resample(bund.get_spectra() if sel is None else bund.get_spectra()[:,sel], bund.spectral_grid, grid)
		res = {}
		for b, (lo, hi) in bands.items():
			k = (grid >= lo - 1e-15) & (grid <= hi + 1e-15)
			res[b] = N.trapz(sp[k], grid[k], axis=0)
		return res
	for k in range(1, len(levels)):
		parent, child = levels[k-1], levels[k]
		par = child.get_parents()
		rk = root[par]
		ep, ec = parent.get_energy()[par], child.get_energy()
		walls = (walls_fn or wall_of)(child.get_vertices())
		bp, bc = band_amounts(parent, par), band_amounts(child)
		for g, members in groups.items():
			m = N.isin(walls, members)
			N.add.at(out[g], rk[m], (ep - ec)[m])
			for b in bands:
				N.add.at(out['%s %s' % (g, b)], rk[m], (bp[b] - bc[b])[m])
		ratio = ec/e0[rk]
		after_k.append(dict(k=k, max=float(ratio.max()), frac_above_1=float(N.mean(ratio > 1. + 1e-9)), n=int(len(ec))))
		if not mono:
			sp = spectral.resample(child.get_spectra(), child.spectral_grid, grid)
			spectra_k.append((sp/N.maximum(spectral.integrate(sp, grid), 1e-300)).mean(axis=1).tolist())
		# leaves: escaped through the aperture or dropped
		has_child = N.zeros(len(ec), bool)
		if k + 1 < len(levels):
			has_child[levels[k+1].get_parents()] = True
		leaf = ~has_child
		esc = leaf & (ec >= min_energy) & (escape_fn(child) if escape_fn else open_top & (child.get_directions()[2] > 0.))
		N.add.at(out['escaped'], rk[esc], ec[esc])
		bcl = band_amounts(child)
		for b in bands:
			N.add.at(out['escaped %s' % b], rk[esc], bcl[b][esc])
		dropped += float(ec[leaf & ~esc].sum())
		root = rk
	if not open_top:
		del out['escaped']
		for b in bands:
			del out['escaped %s' % b]
	return out, after_k, spectra_k, dropped/float(e0.sum())

def run_case(assembly, bund, n, grid, bands, groups, mono, open_top, min_energy=1e-4, reps=300, walls_fn=None, escape_fn=None, raw=False):
	"""raw: return the per-source-ray tallies (out) and the CPU time per source ray instead of statistics."""
	engine = TracerEngine(assembly)
	t0 = time.perf_counter()
	engine.ray_tracer(bund, reps=reps, min_energy=min_energy, tree=True)
	dt = time.perf_counter() - t0
	levels = [engine.tree[k] for k in range(engine.tree.num_bunds())]
	out, after_k, spectra_k, dropped = analyse(levels, n, grid, bands, groups, mono, min_energy, open_top, walls_fn, escape_fn)
	us = 1e6*dt/n
	e_in = float(levels[0].get_energy().sum())
	if raw:
		return dict(out=out, us=us, e_in=e_in, max_ratio=max(a['max'] for a in after_k), dropped=dropped)
	metrics = {q: PB.stats(y, us) for q, y in out.items()}
	for q, y in out.items():
		metrics[q]['fraction'] = float(y.sum()/e_in)
		metrics[q]['running'] = PB.running(y, us)
	return dict(us_per_source_ray=us, bounces=len(levels) - 1, dropped=dropped, metrics=metrics,
		after_k=after_k[:30], spectra_k=spectra_k[:30])

# Solar cavity receiver ----------------------------------------------------------------------------

SOLAR_GRID = N.geomspace(.3e-6, 4e-6, 60)
SOLAR_BANDS = {'0.3-0.7 um': (.3e-6, .7e-6), '0.7-1.5 um': (.7e-6, 1.5e-6), '1.5-4 um': (1.5e-6, 4e-6)}

def run_solar(n=N_RAYS, half_angle=r(30.), aperture=.3):
	sun = planck(SOLAR_GRID, 5800.)
	mat = selective_absorber()
	groups = {'bottom': ['bottom'], 'side walls': ['x-', 'x+', 'y-', 'y+'], 'top (around the aperture)': ['top']}
	res = {}
	for s in STRATEGIES:
		N.random.seed(11)
		tab = build_table(mat, s, sun, SOLAR_GRID, sources={0: sun})
		assembly = box({w: CountingBRDF(table=tab) for w in WALLS}, aperture=aperture)
		v = N.vstack((N.random.uniform(-aperture/2., aperture/2., (2, n)), N.full(n, 1. + 1e-4)))
		ct = N.random.uniform(N.cos(half_angle), 1., n)
		ph = N.random.uniform(0., 2.*N.pi, n)
		st = N.sqrt(1. - ct**2)
		d = N.array([st*N.cos(ph), st*N.sin(ph), -ct])
		bund = make_rays(v, d, N.tile(sun[:,None]/spectral.integrate(sun, SOLAR_GRID), (1, n)), SOLAR_GRID, s, source_id=0)
		res[s] = run_case(assembly, bund, n, SOLAR_GRID, SOLAR_BANDS, groups, s == 'one wavelength per ray', True)
		m = res[s]['metrics']
		print('solar %-24s %6.1f µs/ray, %3i bounces | bottom %.4f t1 %.3g s | escaped %.4f t1 %.3g s | max ray after k=1..4: %s' % (s,
			res[s]['us_per_source_ray'], res[s]['bounces'], m['bottom']['fraction'], m['bottom']['t1'], m['escaped']['fraction'], m['escaped']['t1'],
			' '.join('%.2f' % a['max'] for a in res[s]['after_k'][:4])), flush=True)
	res['_info'] = dict(grid=SOLAR_GRID.tolist(), sun=sun.tolist())
	return res

# Radiant enclosure --------------------------------------------------------------------------------

IR_GRID = N.geomspace(1e-6, 40e-6, 60)
IR_BANDS = {'< 5 um': (1e-6, 5e-6), '> 5 um': (5e-6, 40e-6)}
TEMPERATURES = {'bottom': 1000., 'x-': 600., 'x+': 300., 'y-': 300., 'y+': 300., 'top': 300.}
MATERIAL = {'bottom': 'oxidised metal', 'top': 'oxidised metal', 'x-': 'ceramic', 'x+': 'ceramic', 'y-': 'ceramic', 'y+': 'ceramic'}

def emission(tab, T, theta):
	"""Spectral radiant power (IR_GRID, n) of cosine-distributed rays at angles theta: (1 - DHR(lambda, theta)) B(lambda, T)."""
	dhr = N.array([tab.DHR(theta, wl) for wl in IR_GRID]) # (L, n)
	return N.clip(1. - dhr, 0., 1.)*planck(IR_GRID, T)[:,None]

def run_enclosure(n=N_RAYS, groups=None, bands=IR_BANDS, strategies=STRATEGIES):
	mats = {'oxidised metal': oxidised_metal(), 'ceramic': ceramic()}
	groups = groups or {'bottom (1000 K)': ['bottom'], 'hot side (600 K)': ['x-'], 'cold walls (300 K)': ['x+', 'y-', 'y+', 'top']}
	# emitted power per wall (hemispherical, 2000 angles) and the total emitted spectrum ('source')
	ref = {k: build_table(m, 'mean', None, IR_GRID) for k, m in mats.items()}
	N.random.seed(5)
	power, total_spec, wall_spec = {}, N.zeros(len(IR_GRID)), {}
	for w, T in TEMPERATURES.items():
		th = N.arcsin(N.sqrt(N.random.uniform(size=2000)))
		sp = emission(ref[MATERIAL[w]], T, th).mean(axis=1)*N.pi # 1 m2 walls
		power[w] = float(spectral.integrate(sp, IR_GRID))
		total_spec += sp
		wall_spec[w] = sp
	share = N.array([power[w] for w in TEMPERATURES])/sum(power.values())
	counts = dict(zip(TEMPERATURES, N.random.multinomial(n, share)))
	res = {}
	for s in strategies:
		N.random.seed(13)
		ids = {w: i for i, w in enumerate(TEMPERATURES)}
		tabs = {k: build_table(m, s, total_spec, IR_GRID, sources={ids[w]: wall_spec[w] for w in TEMPERATURES}) for k, m in mats.items()}
		optics = {w: CountingBRDF(table=tabs[MATERIAL[w]]) for w in WALLS}
		vs, ds, sps = [], [], []
		for w, T in TEMPERATURES.items():
			m = counts[w]
			nrm = WALLS[w][4]
			d = cosine_directions(m, nrm)
			theta = N.arccos(N.clip(d.T.dot(nrm), -1., 1.))
			sp = emission(tabs[MATERIAL[w]], T, theta)
			# each ray: its wall's power / its number of rays, shaped by its directional emissivity
			sp *= power[w]/m/N.mean(spectral.integrate(sp, IR_GRID))
			vs.append(wall_points(w, m)); ds.append(d); sps.append(sp)
		bund = make_rays(N.hstack(vs), N.hstack(ds), N.hstack(sps), IR_GRID, s,
			source_id=N.hstack([N.full(counts[w], ids[w]) for w in TEMPERATURES]))
		res[s] = run_case(box(optics), bund, n, IR_GRID, bands, groups, s == 'one wavelength per ray', False)
		m = res[s]['metrics']
		print('enclosure %-24s %6.1f µs/ray, %3i bounces, dropped %.1e | %s | max ray after k=1..4: %s' % (s, res[s]['us_per_source_ray'],
			res[s]['bounces'], res[s]['dropped'], ' | '.join('%s %.4f t1 %.3g s' % (g[:6], m[g]['fraction'], m[g]['t1']) for g in groups),
			' '.join('%.2f' % a['max'] for a in res[s]['after_k'][:4])), flush=True)
	res['_info'] = dict(grid=IR_GRID.tolist(), total_emission=total_spec.tolist(), power=power, counts={k: int(v) for k, v in counts.items()})
	return res

# Spectrally resolved absorption, every wall a source -------------------------------------------------

SPECTRAL_EDGES = N.geomspace(1e-6, 40e-6, 21)
SPECTRAL_STRATEGIES = STRATEGIES

EPS_STRATEGIES = tuple('source-mean ' + k for k in ('0.1',) + tuple(EPS_RULES))

def run_eps(n=N_RAYS):
	"""The rules for eps, in the three cases."""
	bands = {'%.2f-%.2f um' % (a*1e6, b*1e6): (a, b) for a, b in zip(SPECTRAL_EDGES[:-1], SPECTRAL_EDGES[1:])}
	global STRATEGIES
	keep, STRATEGIES = STRATEGIES, EPS_STRATEGIES
	try:
		return dict(solar=run_solar(n), enclosure=run_enclosure(n, strategies=EPS_STRATEGIES),
			spectral=run_enclosure(n, groups={w: [w] for w in WALLS}, bands=bands, strategies=EPS_STRATEGIES))
	finally:
		STRATEGIES = keep

def run_spectral(n=N_RAYS):
	"""Enclosure of part 'enclosure': the spectrum absorbed by each wall in 20 log-spaced bins."""
	bands = {'%.2f-%.2f um' % (a*1e6, b*1e6): (a, b) for a, b in zip(SPECTRAL_EDGES[:-1], SPECTRAL_EDGES[1:])}
	return run_enclosure(n, groups={w: [w] for w in WALLS}, bands=bands, strategies=SPECTRAL_STRATEGIES)

# Theory: the variance of the total reflected energy -------------------------------------------------

def blend_weights(tab, strategy, spectrum, grid):
	"""Weights a_l of the table's wavelengths in the proxy."""
	if strategy == 'mean':
		w = tab._trapz_weights(tab.wavelengths)
		return w/w.sum()
	if strategy == 'source':
		w = N.interp(tab.wavelengths, grid, spectrum, left=0., right=0.)*tab._trapz_weights(tab.wavelengths)
		w = w + 1e-3*w.max()
		return w/w.sum()
	return tab._incident_weights(SimpleNamespace(grid=grid, spectra=spectrum[:,None]))[0]

def energy_weights(tab, spectrum, grid):
	"""b_l: reflected energy = sum_l b_l w_l for the weights w_l of the table's wavelengths (linear
	interpolation of the weights onto the ray's grid, trapezoidal energy), divided by the incident energy."""
	wl = tab.wavelengths
	q = N.zeros(len(grid))
	q[:-1] += N.diff(grid)/2.; q[1:] += N.diff(grid)/2.
	g = N.clip(N.searchsorted(wl, grid, side='right') - 1, 0, len(wl) - 2)
	s = N.clip((grid - wl[g])/(wl[g+1] - wl[g]), 0., 1.)
	b = N.zeros(len(wl))
	N.add.at(b, g, q*spectrum*(1. - s)); N.add.at(b, g + 1, q*spectrum*s)
	return b/N.sum(q*spectrum)

def fine_lobes(tab, theta_i, refine=4):
	"""Table lobes (L, nt, np) at theta_i (a node), bilinearly refined, with the solid-angle weights cos sin dth dph."""
	j = int(N.argmin(N.abs(tab.thetas_i - theta_i)))
	tr, ph = tab.thetas_r, tab.phis
	ftr = N.interp(N.linspace(0, len(tr) - 1, (len(tr) - 1)*refine + 1), N.arange(len(tr)), tr)
	fph = N.interp(N.linspace(0, len(ph) - 1, (len(ph) - 1)*refine + 1), N.arange(len(ph)), ph)
	out =N.empty((tab.f.shape[1], len(ftr), len(fph)))
	for l in range(tab.f.shape[1]):
		a = N.array([N.interp(ftr, tr, tab.f[j, l, :, k]) for k in range(len(ph))]).T # (nt, np)
		out[l] = N.array([N.interp(fph, ph, row) for row in a])
	wt = N.zeros(len(ftr)); dt = N.diff(ftr); wt[:-1] += dt/2.; wt[1:] += dt/2.
	wp = N.zeros(len(fph)); dp = N.diff(fph); wp[:-1] += dp/2.; wp[1:] += dp/2.
	dw = (wt*N.cos(ftr)*N.sin(ftr))[:,None]*wp[None,:]*tab.mirror
	return out, dw, ftr, fph

def predicted(tab, strategy, spectrum, grid, theta_i):
	"""Mean and relative variance of a ray's reflected energy / incident energy, from the formula."""
	f, dw, _, _ = fine_lobes(tab, theta_i)
	a = blend_weights(tab, strategy, spectrum, grid)
	b = energy_weights(tab, spectrum, grid)
	fa, fb = N.einsum('l,ltp->tp', a, f), N.einsum('l,ltp->tp', b, f)
	rho_a = N.sum(fa*dw)
	mean = N.sum(fb*dw)
	ok = fa > 0.
	second = rho_a*N.sum(N.where(ok, fb**2/N.where(ok, fa, 1.), 0.)*dw)
	return float(mean), float(second/mean**2 - 1.)

def run_theory(n=100000):
	rows = []
	for sname, build in PB.surfaces().items():
		for spname, sp in PB.spectra().items():
			for t in PB.THETAS:
				row = dict(surface=sname, spectrum=spname, theta_i=t, proxies={})
				for p in ('mean', 'incident', 'source'):
					tab = build(p, sp)
					mean, v = predicted(tab, p, sp, PB.GRID, r(t))
					N.random.seed(3)
					bund = PB.incoming(N.full(n, r(t)))[0]
					make_polychromatic(bund, PB.GRID, sp)
					gm, sel = PB.hit(bund)
					o = CountingBRDF(table=tab)(gm, bund, sel)
					ratio = o.get_energy()/bund.get_energy()
					row['proxies'][p] = dict(mean_pred=mean, v_pred=v, mean_meas=float(ratio.mean()),
						se_meas=float(ratio.std()/N.sqrt(n)), v_meas=float(ratio.var()/ratio.mean()**2))
				rows.append(row)
				print('%-28s %-20s θi %2d | ' % (sname, spname, t) + ' | '.join('%s v %.3g pred %.3g' % (p[:4], q['v_meas'], q['v_pred'])
					for p, q in row['proxies'].items()), flush=True)
	return rows

if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('out')
	ap.add_argument('--parts', nargs='+', default=['theory', 'solar', 'enclosure'], choices=['theory', 'solar', 'enclosure', 'spectral', 'eps'])
	args = ap.parse_args()
	os.makedirs(args.out, exist_ok=True)
	for part, run in (('theory', run_theory), ('solar', run_solar), ('enclosure', run_enclosure), ('spectral', run_spectral), ('eps', run_eps)):
		if part in args.parts:
			json.dump(run(), open(os.path.join(args.out, part + '.json'), 'w'))
