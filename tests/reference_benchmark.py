"""
Benchmarks of Tracer's BRDF/BSDF models and samplers against published reference cases:

1. Microfacet normalisation identities (Heitz 2014, JCGT 3(2)): GGX D and Smith G1 as implemented.
2. Smooth-interface limit: rough dielectric with alpha -> 0 against the Fresnel equations, both ways.
3. Independent implementation: Mitsuba 3 roughconductor / roughdielectric (values and albedos); needs the
   output of tests/reference_mitsuba.py (run with Mitsuba installed).
4. Measured data: MERL BRDF database (Matusik et al. 2003), tables at several resolutions against the
   measured BRDF integrated in half-vector space; needs MERL .binary files.
5. Solar mirror beam spread: specular reflector with Gaussian slope errors against the circular/elliptical
   normal beam model (Pettit 1977), fraction of the reflected energy within an acceptance half-angle.
6. Tabulated BSDF of a rough dielectric against the analytic model.

Run (from the repository root):
	python -m tests.reference_benchmark <output dir> [--mitsuba <dir with mitsuba.json>] [--merl <dir of .binary>]
Writes results.json and figures into the output dir. Not collected by pytest.
"""
import sys, os, json, time, argparse
import numpy as N
from scipy.special import erf

from tracer import optics_callables as oc
from tracer.brdf import CookTorranceBRDF, RoughDielectricBSDF, BSDFTable, BRDFTable, fresnel_dielectric, read_merl, merl_lookup
from tracer.reflectance import SlopeError, Specular
from tests.test_optics_callables import incoming, hit

r = N.radians

def gauss(a, b, n):
	x, w = N.polynomial.legendre.leggauss(n)
	return (b - a)/2.*x + (a + b)/2., (b - a)/2.*w

def hemisphere_h(n_u=400, n_phi=400, full=False):
	"""Quadrature over half vectors, theta_h = pi/2 u^2 (dense near the normal), phi_h over [0, pi] (x2 by symmetry) or [0, 2pi]."""
	u, wu = gauss(0., 1., n_u)
	th = N.pi/2.*u**2
	wth = wu*N.pi*u
	ph, wph = gauss(0., 2.*N.pi if full else N.pi, n_phi)
	T, P = N.meshgrid(th, ph, indexing='ij')
	W = (wth*N.sin(th))[:,None]*wph[None,:]*(1. if full else 2.)
	return N.array([N.sin(T)*N.cos(P), N.sin(T)*N.sin(P), N.cos(T)]), W

def mc_optics(optics, theta_i, n, seed, ref_index=None):
	N.random.seed(seed)
	props = {} if ref_index is None else dict(ref_index=N.full(n, ref_index))
	bund = incoming(N.full(n, theta_i), **props)[0]
	gm, sel = hit(bund)
	t0 = time.perf_counter()
	out = optics(gm, bund, sel)
	return out, time.perf_counter() - t0

# 1. Heitz 2014 identities ---------------------------------------------------------------------------
def identities():
	"""
	(a) int D(m) cos(theta_m) dm = 1 (projected microfacet area = macro area);
	(b) G1(o) int max(0, o.m) D(m) dm = cos(theta_o) (masking: projected visible area, Heitz 2014 eq. 13);
	(c) the visible-normal sampler: E[h_z], E[h_x] against quadrature of D_o.
	"""
	ct = CookTorranceBRDF(m=1., alpha=.1)
	res = []
	h, W = hemisphere_h(800, 400, full=True)
	for alpha in (.02, .05, .15, .4, 1.):
		Dm = ct.D(h[2], alpha)
		a = float(N.sum(Dm*h[2]*W))
		errs_b, errs_c = [], []
		for to in r(N.arange(0., 86., 5.)):
			o = N.array([N.sin(to), 0., N.cos(to)])
			proj = N.clip(N.tensordot(o, h, axes=1), 0., None)
			g1 = ct.G1(N.cos(to), alpha)
			errs_b.append(g1*N.sum(proj*Dm*W)/N.cos(to) - 1.)
			# VNDF sampler moments
			Dv = g1*proj*Dm/N.cos(to)
			n = 200000
			N.random.seed(11)
			hs = ct.sample_visible_normals(N.tile(o[:,None], (1, n)), N.full(n, alpha), N.random.uniform(size=n), N.random.uniform(size=n))
			for k in (0, 2):
				ref = N.sum(h[k]*Dv*W)
				errs_c.append((hs[k].mean() - ref)/(hs[k].std()/N.sqrt(n)))
		res.append(dict(alpha=alpha, int_D_cos_minus_1=a - 1., max_masking_rel_err=float(N.max(N.abs(errs_b))),
			max_vndf_z=float(N.max(N.abs(errs_c)))))
		print('identities alpha %.2f: int D cos - 1 = %.1e, masking max rel err %.1e, VNDF moments max |z| %.2f' % (alpha, a - 1., N.max(N.abs(errs_b)), N.max(N.abs(errs_c))), flush=True)
	return res

# 2. Smooth limit and roughness ----------------------------------------------------------------------
def smooth_limit():
	out = {}
	th = N.arange(0., 89.1, 1.)
	for n1, n2 in ((1., 1.5), (1.5, 1.)):
		key = '%.1f->%.1f' % (n1, n2)
		F = fresnel_dielectric(N.cos(r(th)), n1, n2)
		curves = {'theta_i': th.tolist(), 'fresnel_R': F.tolist()}
		for alpha in (.1, .3):
			m = RoughDielectricBSDF(n1, n2, alpha)
			RT = N.array([m.DHR_DHT(r(t), eta_i=n1, n_theta=500, n_phi=500) for t in th])
			curves['R_%.1f' % alpha] = RT[:,0].tolist(); curves['T_%.1f' % alpha] = RT[:,1].tolist()
		# alpha -> 0 by Monte Carlo through the optics (the quadrature cannot resolve the lobe)
		mc = []
		for t in N.arange(0., 89.1, 4.):
			o, dt = mc_optics(oc.RoughRefractiveHomogenous(n1, n2, alpha=1e-4), r(t), 100000, 3, ref_index=n1)
			e, d = o.get_energy(), o.get_directions()
			up = d[2] > 0.
			mc.append((t, e[up].sum()/len(e), e[~up].sum()/len(e)))
		mc = N.array(mc)
		Fm = fresnel_dielectric(N.cos(r(mc[:,0])), n1, n2)
		sig = N.sqrt(N.clip(Fm*(1. - Fm), 1./100000, None)/100000) # floor: one ray in n under total reflection
		curves['mc_alpha_1e-4'] = mc.tolist()
		curves['max_z_R'] = float(N.max(N.abs(mc[:,1] - Fm)/sig))
		curves['max_abs_R'] = float(N.max(N.abs(mc[:,1] - Fm)))
		curves['max_abs_R_T_sum_err'] = float(N.max(N.abs(mc[:,1] + mc[:,2] - 1.)))
		out[key] = curves
		print('smooth limit %s: max |R_mc - F| = %.1e (%.2f sigma), max |R+T-1| = %.1e' % (key, curves['max_abs_R'], curves['max_z_R'], curves['max_abs_R_T_sum_err']), flush=True)
	return out

# 3. Mitsuba 3 ---------------------------------------------------------------------------------------------
def mitsuba(path):
	M = json.load(open(os.path.join(path, 'mitsuba.json')))
	out = {'version': M['version'], 'cases': {}}
	for name, res in M['results'].items():
		cfg = res['config']
		pts = N.array(res['points'])
		ti, to, ph, fm = pts.T
		conductor = cfg['type'] == 'roughconductor'
		n1 = 1.5 if name.endswith('_out') else 1.
		if conductor:
			model = CookTorranceBRDF(m=cfg['eta'] + 1j*cfg['k'], alpha=cfg['alpha'])
			f = N.where(to < 90., model.evaluate(r(ti), r(to), r(ph))*N.abs(N.cos(r(to))), 0.)
		else:
			model = RoughDielectricBSDF(1., 1.5, alpha=cfg['alpha'])
			f = model.evaluate(r(ti), r(to), r(ph), eta_i=n1)*N.abs(N.cos(r(to)))
		sig = fm > 1e-3*fm.max()
		rel = N.abs(f[sig]/fm[sig] - 1.)
		zero_both = float(N.max(N.abs(f[~sig]))) if (~sig).any() else 0.
		alb = []
		for (t, Rm, Tm, sRm, sTm) in res['albedo']:
			if conductor:
				Rq, Tq = float(model.DHR(r(t), n_theta=600, n_phi=600)), 0.
				o, dt = mc_optics(oc.CookTorrance(m=cfg['eta'] + 1j*cfg['k'], alpha=cfg['alpha']), r(t), 400000, 7)
			else:
				Rq, Tq = [float(x) for x in model.DHR_DHT(r(t), eta_i=n1, n_theta=600, n_phi=600)]
				o, dt = mc_optics(oc.RoughRefractiveHomogenous(1., 1.5, alpha=cfg['alpha']), r(t), 400000, 7, ref_index=n1)
			e, d = o.get_energy(), o.get_directions()
			n = len(e)
			up = d[2] > 0.
			alb.append(dict(theta_i=t, R_mitsuba=Rm, T_mitsuba=Tm, sR_mitsuba=sRm, sT_mitsuba=sTm,
				R_tracer=float(e[up].sum()/n), T_tracer=float(e[~up].sum()/n),
				sR_tracer=float(N.std(N.where(up, e, 0.))/N.sqrt(n)), sT_tracer=float(N.std(N.where(~up, e, 0.))/N.sqrt(n)),
				R_quad=Rq, T_quad=Tq, us_per_ray=1e6*dt/n))
		zs = [max(abs(a['R_tracer'] - a['R_mitsuba'])/N.hypot(a['sR_tracer'], a['sR_mitsuba']),
			abs(a['T_tracer'] - a['T_mitsuba'])/max(N.hypot(a['sT_tracer'], a['sT_mitsuba']), 1e-12)) for a in alb]
		out['cases'][name] = dict(config=cfg, n_values=int(sig.sum()), max_rel=float(rel.max()), median_rel=float(N.median(rel)),
			max_tracer_where_mitsuba_zero=zero_both, albedo=alb, max_albedo_z=float(max(zs)))
		print('mitsuba %s: %d values, max rel %.1e, median %.1e; albedos max |z| %.2f' % (name, sig.sum(), rel.max(), N.median(rel), max(zs)), flush=True)
	return out

# 4. MERL ----------------------------------------------------------------------------------------------------
def merl_dhr(data, theta_i, n_u=600, n_phi=600):
	"""DHR of a MERL BRDF by quadrature in half-vector space: d omega_o = 4 (i.h) d omega_h."""
	h, W = hemisphere_h(n_u, n_phi, full=True)
	i = N.array([N.sin(theta_i), 0., N.cos(theta_i)])
	c = N.tensordot(i, h, axes=1)
	o = 2.*c*h - i[:,None,None]
	ok = (c > 0.) & (o[2] > 0.)
	f = merl_lookup(data, theta_i, N.arccos(N.clip(o[2], -1., 1.)), N.arctan2(o[1], o[0]))
	return float(N.sum(N.where(ok, f*o[2]*4.*c, 0.)*W))

MERL_GRIDS = {
	'coarse (θi 10°, θr 5°, φ 10°)': (N.arange(0., 80.1, 10.), N.arange(0., 90.1, 5.), N.arange(0., 180.1, 10.)),
	'fine (θi 5°, θr 2°, φ 4°)': (N.arange(0., 80.1, 5.), N.arange(0., 90.1, 2.), N.arange(0., 180.1, 4.)),
	'fine, φ dense near mirror (46 nodes)': (N.arange(0., 80.1, 5.), N.arange(0., 90.1, 2.), 180.*(1. - (1. - N.linspace(0., 1., 46))**2)),
	'very fine (θi 2.5°, θr 1°, φ 1°)': (N.arange(0., 80.1, 2.5), N.arange(0., 90.1, 1.), N.arange(0., 180.1, 1.)),
}

def merl(path, materials=('white-diffuse-bball', 'gold-metallic-paint', 'aluminium')):
	out = {}
	th = N.arange(0., 80.1, 2.5)
	for mname in materials:
		fn = os.path.join(path, mname + '.binary')
		if not os.path.exists(fn):
			continue
		data = read_merl(fn)
		ref = N.array([merl_dhr(data, r(t)) for t in th])
		rows = {'theta_i': th.tolist(), 'reference_DHR': ref.tolist(), 'tables': {}}
		for gname, (ti, tr, ph) in MERL_GRIDS.items():
			t0 = time.perf_counter()
			tab = BRDFTable.from_merl(fn, r(ti), r(tr), r(ph))
			build = time.perf_counter() - t0
			e = N.array([tab.DHR(r(t)) for t in th])/ref - 1.
			o, dt = mc_optics(oc.TabulatedBRDF(table=tab), r(45.), 200000, 5)
			w = o.get_energy()
			rows['tables'][gname] = dict(err=e.tolist(), size=int(tab.f.size), build_s=build, us_per_ray=1e6*dt/200000,
				weight_rel_std_45=float(w.std()/w.mean()), mc_vs_table_45=float(w.mean()/tab.DHR(r(45.)) - 1.))
			print('merl %s / %s: max |DHR err| %.1f%% (θi<=60: %.1f%%), %.2f µs/ray' % (mname, gname, 100*N.max(N.abs(e)),
				100*N.max(N.abs(e[th <= 60])), 1e6*dt/200000), flush=True)
		out[mname] = rows
	return out

# 5. Solar mirror slope errors ---------------------------------------------------------------------------
def beam_fraction(phi_a, sigma, theta_i, bi_var):
	"""
	Fraction of a specular reflection within the acceptance half-angle phi_a around the ideal direction,
	for Gaussian slope errors sigma (small angles): the normal tilt (dx in the incidence plane, dy out of it)
	deviates the reflected ray by 2 dx in the plane and 2 dy cos(theta_i) out of it.
	bi_var: dx, dy independent N(0, sigma) (circular normal beam of std 2 sigma at normal incidence, Pettit 1977);
	otherwise a tilt N(0, sigma) in a uniformly distributed direction (Tracer's SlopeError default).
	"""
	c = N.cos(theta_i)
	if bi_var:
		y, wy = gauss(-8.*sigma, 8.*sigma, 400)
		pdf = N.exp(-y**2/(2.*sigma**2))/(N.sqrt(2.*N.pi)*sigma)
		half = N.sqrt(N.clip(phi_a**2/4. - (y*c)**2, 0., None))
		return float(N.sum(wy*pdf*erf(half/(N.sqrt(2.)*sigma))))
	psi, wpsi = gauss(0., 2.*N.pi, 400)
	scale = N.sqrt(N.cos(psi)**2 + (N.sin(psi)*c)**2)
	return float(N.sum(wpsi*erf(phi_a/(2.*scale*sigma*N.sqrt(2.))))/(2.*N.pi))

def slope_errors():
	out = []
	phis = N.linspace(0., 10e-3, 41)
	for bi_var in (True, False):
		for t in (0., 45., 70.):
			sigma = 1e-3
			o, dt = mc_optics(oc.Reflector(distribution=Specular(), normals=SlopeError(sigma, bi_var)), r(t), 1000000, 9)
			d = o.get_directions()
			ideal = N.array([N.sin(r(t)), 0., N.cos(r(t))])
			dev = N.arccos(N.clip(N.tensordot(ideal, d, axes=1), -1., 1.))
			mc = N.array([N.mean(dev < p) for p in phis])
			ref = N.array([beam_fraction(p, sigma, r(t), bi_var) for p in phis])
			se = N.sqrt(N.clip(ref*(1. - ref), 1e-12, None)/len(dev))
			out.append(dict(bi_var=bi_var, theta_i=t, sigma=sigma, phi=phis.tolist(), mc=mc.tolist(), ref=ref.tolist(),
				max_abs=float(N.max(N.abs(mc - ref))), max_z=float(N.max(N.abs(mc - ref)/se))))
			print('slope bi_var=%s θi=%d: max |MC - model| %.4f (max %.1f σ)' % (bi_var, t, out[-1]['max_abs'], out[-1]['max_z']), flush=True)
	return out

# 6. Tabulated BSDF of a rough dielectric ---------------------------------------------------------------
def tabulated_bsdf():
	out = {}
	th = N.arange(0., 80.1, 2.5)
	for alpha in (.1, .3):
		m = RoughDielectricBSDF(1., 1.5, alpha)
		ref = N.array([m.DHR_DHT(r(t), n_theta=600, n_phi=600) for t in th])
		rows = {'theta_i': th.tolist(), 'ref_R': ref[:,0].tolist(), 'ref_T': ref[:,1].tolist(), 'tables': {}}
		for gname, (ti, tr, ph) in list(MERL_GRIDS.items())[:3]:
			tab = BSDFTable.from_model(m, r(ti), r(tr), r(ph))
			R = N.array([tab.DHR(r(t)) for t in th]); T = N.array([tab.DHT(r(t)) for t in th])
			o, dt = mc_optics(oc.TabulatedBSDF(table=tab), r(45.), 200000, 4)
			w = o.get_energy()
			o2, dt2 = mc_optics(oc.RoughRefractiveHomogenous(1., 1.5, alpha), r(45.), 200000, 4, ref_index=1.)
			w2 = o2.get_energy()
			rows['tables'][gname] = dict(err_R=(R/ref[:,0] - 1.).tolist(), err_T=(T/ref[:,1] - 1.).tolist(),
				us_per_ray=1e6*dt/200000, weight_rel_std=float(w.std()/w.mean()),
				analytic_us_per_ray=1e6*dt2/200000, analytic_weight_rel_std=float(w2.std()/w2.mean()))
			print('BSDF table α=%.1f %s: max |R err| %.2f%%, max |T err| %.2f%%; %.2f µs/ray (analytic %.2f, weight std %.3f)' % (alpha, gname,
				100*N.max(N.abs(R/ref[:,0] - 1.)), 100*N.max(N.abs(T/ref[:,1] - 1.)), 1e6*dt/200000, 1e6*dt2/200000, w2.std()/w2.mean()), flush=True)
		out['%.1f' % alpha] = rows
	return out

if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('out')
	ap.add_argument('--mitsuba')
	ap.add_argument('--merl')
	ap.add_argument('--only', help='comma-separated parts to (re)run, merged into an existing results.json')
	args = ap.parse_args()
	os.makedirs(args.out, exist_ok=True)
	fn = os.path.join(args.out, 'results.json')
	res = json.load(open(fn)) if args.only and os.path.exists(fn) else {}
	parts = {'identities': identities, 'smooth_limit': smooth_limit, 'slope_errors': slope_errors, 'tabulated_bsdf': tabulated_bsdf}
	if args.mitsuba:
		parts['mitsuba'] = lambda: mitsuba(args.mitsuba)
	if args.merl:
		parts['merl'] = lambda: merl(args.merl)
	for name, run_part in parts.items():
		if not args.only or name in args.only.split(','):
			res[name] = run_part()
	json.dump(res, open(os.path.join(args.out, 'results.json'), 'w'))
	print('written', os.path.join(args.out, 'results.json'))
