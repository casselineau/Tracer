# -*- coding: utf-8 -*-
"""
Polychromatic proxies over many bounces: the reflection count as an exponent.

After k reflections a ray from a source with spectrum S carries roughly S(lambda) times the product of
the reflectances it met, so its proxy can blend the table with
	a = (1 - eps) norm(b_S rho^k) + eps a_mean          ('exponent, current surface')
	a = (1 - eps) norm(b_S prod_m rho_m^(n_m)) + eps a_mean   ('exponent, path')
'..., pure': the same with eps = 0 (no share of the mean).
'..., angle': rho at the ray's incidence angle (nearest table theta_i node) instead of averaged over angles:
	current surface: rho(theta_i now)^k; path: the running product of rho_m(theta_i) over the ray's hits
	(ray property path_rho, updated by CountingBRDF), blends keyed by its log rounded to 0.1.
b_S: the source spectrum projected on the table's wavelengths; rho: DHR per table wavelength averaged over
the incidence angles, of the surface being hit (current) or of each material m the ray met n_m times
(path, counted per ray). k = 0: the source-mean mixture. eps = 0.1. Both take few distinct values (blends
built once, BRDFTable proxy {'blend': f}).

Compared with 'mean', 'incident', the source-mean mixture (eps = 0.1) and one wavelength per ray, on:
	'cavity': a coloured integrating cavity, 1 m cube with a 0.1 m port in the top, a white LED beam
		entering within 10 degrees; floor and ceiling a red diffuse base under a glossy coat (up to
		~0.9 in the red), the side walls a blue-green rough metal whose roughness falls with wavelength.
		Metrics: absorbed by each material, escaped through the port, escaped per band.
	'pipe': a 0.1 x 0.1 x 2 m light pipe, sunlight (5800 K) entering one end within 20 degrees of the
		axis (grazing hits); two walls gold-like (roughness falling with wavelength), two
		aluminium-like. Metrics: absorbed by each material, transmitted through the far end, per band.
Results: time to 1% per metric, per band, the slowest band.

Not collected by pytest. One (scene, strategy) per process, from the repository root:
	OMP_NUM_THREADS=1 python -m tests.proxy_bounce_benchmark <scene> <strategy> <output dir>
"""
import os, sys, json
import numpy as N

from tracer import optics_callables as oc
from tracer.brdf import BRDFTable, CookTorranceBRDF
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.spatial_geometry import rotx, roty
from tests import proxy_benchmark as PB
from tests import proxy_scenarios_benchmark as S

r = N.radians
GRID = PB.GRID
WL = N.linspace(400e-9, 1000e-9, 13)
BANDS = {'400-500 nm': (400e-9, 500e-9), '500-600 nm': (500e-9, 600e-9), '600-700 nm': (600e-9, 700e-9),
	'700-850 nm': (700e-9, 850e-9), '850-1000 nm': (850e-9, 1000e-9)}
STRATEGIES = ('mean', 'incident', 'source', 'source-mean 0.1', 'exponent, current surface', 'exponent, path',
	'exponent, current surface, pure', 'exponent, path, pure', 'exponent, current surface, angle', 'exponent, path, angle',
	'one wavelength per ray')
EPS, KMAX = .1, 6

# Materials ----------------------------------------------------------------------------------------

def red_glossy():
	g = PB.table_grid()
	TI, TR, PH = N.meshgrid(*g, indexing='ij')
	ct = CookTorranceBRDF(m=1.5, alpha=.1)
	through = 1. - N.array([ct.DHR(t, n_theta=200, n_phi=200) for t in g[0]])
	Rd = .15 + .75*S.logistic((WL - 600e-9)/25e-9)
	return g, Rd[None,None,None,:]/N.pi*through[:,None,None,None] + ct.evaluate(TI, TR, PH)[...,None]

def bluegreen_metal():
	R = .35 + .55*S.logistic(-(WL - 560e-9)/40e-9)
	return S.rough_metal_table(WL, R, N.full(len(WL), .1), N.interp(WL, [400e-9, 1000e-9], [.3, .05]))

def gold_like():
	g = PB.table_grid()
	TI, TR, PH = N.meshgrid(*g, indexing='ij')
	alpha = N.interp(WL, [400e-9, 1000e-9], [.15, .04])
	f = N.stack([CookTorranceBRDF(material=PB.GoldLike(), alpha=a).evaluate(TI, TR, PH, w) for a, w in zip(alpha, WL)], axis=-1)
	return g, f

def aluminium_like():
	R = .92 - .08*N.exp(-.5*((WL - 820e-9)/60e-9)**2)
	return S.rough_metal_table(WL, R, N.full(len(WL), .02), N.full(len(WL), .06))

# Proxies ------------------------------------------------------------------------------------------

def norm(a):
	return a/a.sum(axis=-1, keepdims=True)

def source_weights(table, spectrum, grid):
	return norm(table._energy_projection(grid).T.dot(spectrum))

def exponent_current(spectrum, grid, eps=EPS):
	def f(info):
		rays, sel = info.hit.rays, info.hit.selector
		k = N.minimum(rays.get_mat_counts(sel).sum(axis=0), KMAX)
		u, inv = N.unique(k, return_inverse=True)
		a_s = source_weights(info.table, spectrum, grid)
		W = [(1. - eps)*norm(a_s*info.rho_bar**kk) + eps*info.a_m for kk in u]
		return N.ravel(inv), N.array(W)
	return f

def exponent_path(spectrum, grid, rho_bars, eps=EPS):
	def f(info):
		rays, sel = info.hit.rays, info.hit.selector
		c = N.minimum(rays.get_mat_counts(sel), KMAX).T # (n, materials)
		u, inv = N.unique(c, axis=0, return_inverse=True)
		a_s = source_weights(info.table, spectrum, grid)
		W = [(1. - eps)*norm(a_s*N.prod([rho_bars[m]**row[m] for m in range(len(row))], axis=0)) + eps*info.a_m for row in u]
		return N.ravel(inv), N.array(W)
	return f

def nearest_node(table, theta_i):
	return N.abs(N.asarray(theta_i)[:,None] - table.thetas_i[None,:]).argmin(axis=1)

def exponent_current_angle(spectrum, grid, eps=EPS):
	def f(info):
		rays, sel = info.hit.rays, info.hit.selector
		k = N.minimum(rays.get_mat_counts(sel).sum(axis=0), KMAX)
		j = nearest_node(info.table, info.theta_i)
		u, inv = N.unique(N.array([k, j]).T, axis=0, return_inverse=True)
		a_s = source_weights(info.table, spectrum, grid)
		W = [(1. - eps)*norm(a_s*info.rho_nodes[jj]**kk) + eps*info.a_m for kk, jj in u]
		return N.ravel(inv), N.array(W)
	return f

def exponent_path_angle(spectrum, grid, eps=EPS, step=.1):
	def f(info):
		rays, sel = info.hit.rays, info.hit.selector
		logp = N.log(N.maximum(rays.get_path_rho(sel).T, 1e-30)) # (n, L)
		q = N.round((logp - logp.max(axis=1, keepdims=True))/step).astype(int)
		u, inv = N.unique(q, axis=0, return_inverse=True)
		a_s = source_weights(info.table, spectrum, grid)
		W = (1. - eps)*norm(a_s[None,:]*N.exp(u*step)) + eps*info.a_m[None,:]
		return N.ravel(inv), W
	return f

_TABLES = {}

def build_tables(materials, strategy, spectrum, grid=GRID):
	"""One table per material ({name: (table wavelengths, (angle grid, f))}), for the strategy; kept for later
	calls with the same materials and strategy (their cached blends too, as in one long run)."""
	key = (tuple(materials), strategy)
	if key not in _TABLES:
		_TABLES[key] = _build_tables(materials, strategy, spectrum, grid)
	return _TABLES[key]

def _build_tables(materials, strategy, spectrum, grid):
	def make(wl, gf, **kw):
		return BRDFTable(*gf[0], gf[1], wl, **kw)
	if strategy == 'incident':
		return {k: make(*m, proxy='incident') for k, m in materials.items()}
	if strategy == 'source':
		return {k: make(*m, proxy=(grid, spectrum)) for k, m in materials.items()}
	if strategy == 'source-mean 0.1':
		return {k: make(*m, proxy={'sources': {0: (grid, spectrum)}, 'eps': EPS}) for k, m in materials.items()}
	if strategy.startswith('exponent'):
		rho_bars = [make(*m, proxy={'sources': {}}).rho_bar for m in materials.values()]
		eps = 0. if strategy.endswith('pure') else EPS
		if strategy.endswith('angle'):
			fn = exponent_current_angle(spectrum, grid) if 'current surface' in strategy else exponent_path_angle(spectrum, grid)
			return {k: make(*m, proxy={'blend': fn}, incident_cache=256) for k, m in materials.items()}
		fn = exponent_current(spectrum, grid, eps) if 'current surface' in strategy else exponent_path(spectrum, grid, rho_bars, eps)
		return {k: make(*m, proxy={'blend': fn}, incident_cache=64) for k, m in materials.items()}
	return {k: make(*m, proxy='mean') for k, m in materials.items()} # 'mean', one wavelength per ray

class CountingBRDF(oc.TabulatedBRDF):
	"""Counts, per ray, the reflections on each material (ray property mat_counts, (materials, n))."""
	def __init__(self, table, material):
		oc.TabulatedBRDF.__init__(self, table=table)
		self.table = table
		self.material = material
	def __call__(self, geometry, rays, selector):
		out = oc.TabulatedBRDF.__call__(self, geometry, rays, selector)
		if rays.has_property('mat_counts'):
			c = rays.get_mat_counts(selector).copy()
			c[self.material] += 1
			out.set_mat_counts(c)
		if rays.has_property('path_rho') and hasattr(self.table, 'rho_nodes'):
			d, nrm = rays.get_directions(selector), geometry.get_normals()
			theta_i = N.arccos(N.clip(N.abs(N.sum(d*nrm, axis=0)), 0., 1.))
			j = nearest_node(self.table, theta_i)
			out.set_path_rho(rays.get_path_rho(selector)*self.table.rho_nodes[j].T)
		return out

def rays(v, d, spectrum, strategy, n_materials, grid=GRID, n_wl=len(WL)):
	n = v.shape[1]
	bund = S.make_rays(v, d, N.tile(spectrum[:,None]/N.trapz(spectrum, grid), (1, n)), grid, strategy, source_id=0)
	bund._create_property('mat_counts', N.zeros((n_materials, n), dtype=int))
	bund._create_property('path_rho', N.ones((n_wl, n)))
	return bund

def cone(n, half_angle, axis_sign):
	ct = N.random.uniform(N.cos(half_angle), 1., n)
	ph = N.random.uniform(0., 2.*N.pi, n)
	st = N.sqrt(1. - ct**2)
	return N.array([st*N.cos(ph), st*N.sin(ph), axis_sign*ct])

# Scenes -------------------------------------------------------------------------------------------

def white_led():
	return N.exp(-.5*((GRID - 450e-9)/12e-9)**2) + 1.3*N.exp(-.5*((GRID - 570e-9)/55e-9)**2) + 1e-6

def run_cavity(strategy, n=10000, port=.1, seed=21, raw=False):
	spec = white_led()
	tabs = build_tables({'red': (WL, red_glossy()), 'bluegreen': (WL, bluegreen_metal())}, strategy, spec)
	red, bg = CountingBRDF(tabs['red'], 0), CountingBRDF(tabs['bluegreen'], 1)
	optics = {w: (red if w in ('bottom', 'top') else bg) for w in S.WALLS}
	N.random.seed(seed)
	v = N.vstack((N.random.uniform(-port/2., port/2., (2, n)), N.full(n, 1. + 1e-4)))
	bund = rays(v, cone(n, r(10.), -1.), spec, strategy, 2)
	groups = {'red floor and ceiling': ['bottom', 'top'], 'blue-green walls': ['x-', 'x+', 'y-', 'y+']}
	return S.run_case(S.box(optics, aperture=port), bund, n, GRID, BANDS, groups, strategy == 'one wavelength per ray', True,
		min_energy=1e-3, reps=400, raw=raw)

def pipe_walls(v):
	x, y, z = v
	return N.where(N.abs(N.abs(x) - .05) < 1e-5, 'gold', 'aluminium').astype(object)

def run_pipe(strategy, n=20000, side=.1, length=2., seed=22, raw=False):
	spec = planck = 1./GRID**5/(N.exp(6.626e-34*2.998e8/(GRID*1.381e-23*5800.)) - 1.)
	tabs = build_tables({'gold': (WL, gold_like()), 'aluminium': (WL, aluminium_like())}, strategy, spec)
	gold, alu = CountingBRDF(tabs['gold'], 0), CountingBRDF(tabs['aluminium'], 1)
	h = side/2.
	surfs = [Surface(RectPlateGM(length, side), gold, location=N.r_[s*h, 0., length/2.], rotation=roty(N.pi/2.)[:3,:3]) for s in (-1., 1.)]
	surfs += [Surface(RectPlateGM(side, length), alu, location=N.r_[0., s*h, length/2.], rotation=rotx(N.pi/2.)[:3,:3]) for s in (-1., 1.)]
	assembly = Assembly(objects=[AssembledObject(surfs=surfs)])
	N.random.seed(seed)
	v = N.vstack((N.random.uniform(-.98*h, .98*h, (2, n)), N.full(n, -1e-4)))
	bund = rays(v, cone(n, r(20.), 1.), spec, strategy, 2)
	groups = {'gold walls': ['gold'], 'aluminium walls': ['aluminium']}
	return S.run_case(assembly, bund, n, GRID, BANDS, groups, strategy == 'one wavelength per ray', True,
		min_energy=1e-4, reps=400, walls_fn=pipe_walls, escape_fn=lambda b: b.get_directions()[2] > 0., raw=raw)

def run_solar(strategy, n=20000, half_angle=r(30.), aperture=.3, seed=11, raw=False):
	"""The solar cavity receiver of proxy_scenarios_benchmark (selective absorber on every wall, 5800 K
	sunlight through the top aperture), with the strategies of this benchmark."""
	grid = S.SOLAR_GRID
	sun = S.planck(grid, 5800.)
	mat = S.selective_absorber()
	tab = build_tables({'absorber': mat}, strategy, sun, grid)['absorber']
	opt = CountingBRDF(tab, 0)
	N.random.seed(seed)
	v = N.vstack((N.random.uniform(-aperture/2., aperture/2., (2, n)), N.full(n, 1. + 1e-4)))
	bund = rays(v, cone(n, half_angle, -1.), sun, strategy, 1, grid, len(mat[0]))
	groups = {'bottom': ['bottom'], 'side walls': ['x-', 'x+', 'y-', 'y+'], 'top (around the aperture)': ['top']}
	return S.run_case(S.box({w: opt for w in S.WALLS}, aperture=aperture), bund, n, grid, S.SOLAR_BANDS, groups,
		strategy == 'one wavelength per ray', True, raw=raw)

if __name__ == '__main__':
	scene, strategy, out = sys.argv[1:4]
	os.makedirs(out, exist_ok=True)
	res = {'cavity': run_cavity, 'pipe': run_pipe, 'solar': run_solar}[scene](strategy)
	m = res['metrics']
	print('%-6s %-26s %6.1f µs/ray %3i bounces dropped %.3f | %s' % (scene, strategy, res['us_per_source_ray'], res['bounces'], res['dropped'],
		' | '.join('%s %.4f t1 %.3g' % (q[:14], v['fraction'], v['t1']) for q, v in m.items() if ' nm' not in q)), flush=True)
	json.dump(res, open(os.path.join(out, '%s__%s.json' % (scene, strategy.replace(' ', '_').replace(',', ''))), 'w'))
