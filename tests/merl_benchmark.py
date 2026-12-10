# -*- coding: utf-8 -*-
"""
Measured MERL materials (Matusik et al. 2003) traced with Tracer, against published results of other
codes.

albedo - directional albedo of every MERL material, traced with BRDFTable.from_merl (the table is the
	sampling density; 1e5 rays per incidence angle), for comparison with Burley (2012), Physically-based
	shading at Disney, section 4.4 and Fig. 11 (computed with Disney's BRDF Explorer).
ngan - Ngan, Durand, Matusik (2005), Experimental analysis of BRDF models: their Cook-Torrance form
	(supplement: Beckmann D, V-cavity G, Fresnel from F0, Lambertian rho_d/pi) is refitted to the MERL
	binaries with their metric (eq. 1: cosine-weighted L2 over theta_i, theta_o <= 80 degrees, solid-angle
	weights) and compared with their published parameters and errors (NGAN_CT below) for the 51 materials
	named identically in both sets. They used the raw values / 1500 in every channel (no MERL colour
	factors), as the refit does. Each refit is then traced with the MERL table as sampling density and the
	fit as exact_brdf, for its albedo against the measurement's (green channel).

The MERL files are free for research use and not shipped with Tracer: download them from
https://people.csail.mit.edu/wojciech/BRDFDatabase/brdfs/ into one directory.
Not collected by pytest. Run from the repository root:
	OMP_NUM_THREADS=1 python -m tests.merl_benchmark <merl dir> <output dir> [--parts albedo ngan] [--workers 8]
(albedo: a few minutes for 100 materials; ngan: about 20 minutes with 8 workers).
"""
import os, glob, json, argparse
from multiprocessing import Pool
import numpy as N
from scipy.optimize import minimize

from tracer.brdf import BRDFTable, read_merl, merl_lookup, MERL_CHANNELS
from tracer import optics_callables as oc
from tests.test_optics_callables import incoming, hit

r = N.radians
GRID = (r(N.r_[N.arange(0., 88., 2.), 89.]), r(N.arange(0., 90.1, 1.)), N.pi*(1. - (1. - N.linspace(0., 1., 61))**2))
RAYS = 100000

NGAN_CT = { # name: (rho_d r, g, b, rho_s r, g, b, F0, m, error), Ngan et al. 2005 supplement
	'alum-bronze': (0.0886, 0.0602, 0.0299, 0.118, 0.0698, 0.0371, 0.203, 0.0367, 0.0434),
	'alumina-oxide': (0.308, 0.247, 0.15, 0.015, 0.00927, 0.00864, 0.538, 0.00756, 0.0788),
	'aluminium': (0.0418, 0.0356, 0.0273, 0.0799, 0.06, 0.0294, 0.59, 0.00776, 0.36),
	'aventurnine': (0.0558, 0.0558, 0.035, 0.107, 0.0811, 0.0432, 0.15, 0.0145, 0.0984),
	'black-obsidian': (0.000204, 0.00161, 0.00224, 0.0398, 0.025, 0.0133, 0.0842, 0.0239, 0.0879),
	'black-oxidized-steel': (0.0186, 0.0152, 0.0102, 0.229, 0.182, 0.117, 0.035, 0.19, 0.00307),
	'black-phenolic': (0.00313, 0.00469, 0.00397, 0.157, 0.0811, 0.0598, 0.0388, 0.023, 0.115),
	'blue-rubber': (0.0382, 0.0669, 0.094, 0.247, 0.204, 0.136, 0.0366, 0.276, 0.00139),
	'brass': (0.0475, 0.0313, 0.0149, 0.124, 0.0498, 0.0167, 0.596, 0.00668, 0.41),
	'cherry-235': (0.0464, 0.0193, 0.00853, 0.2, 0.174, 0.122, 0.0441, 0.139, 0.00569),
	'chrome': (0.0116, 0.00995, 0.00796, 0.0428, 0.0298, 0.0143, 0.991, 0.00935, 0.557),
	'chrome-steel': (0.0344, 0.0298, 0.0243, 0.0833, 0.0613, 0.0302, 0.608, 0.00718, 0.4),
	'colonial-maple-223': (0.101, 0.0339, 0.0141, 0.981, 0.851, 0.566, 0.00173, 0.166, 0.0086),
	'dark-blue-paint': (0.00833, 0.0111, 0.0245, 0.151, 0.111, 0.0778, 0.0964, 0.292, 0.00176),
	'dark-red-paint': (0.253, 0.0308, 0.00838, 0.185, 0.138, 0.09, 0.0405, 0.329, 0.00154),
	'delrin': (0.3, 0.251, 0.151, 0.162, 0.135, 0.0891, 0.052, 0.143, 0.00545),
	'fruitwood-241': (0.0568, 0.0369, 0.0168, 0.305, 0.251, 0.166, 0.0233, 0.0924, 0.0115),
	'gold-paint': (0.176, 0.0848, 0.0187, 0.159, 0.115, 0.0572, 0.409, 0.214, 0.00771),
	'gray-plastic': (0.104, 0.0905, 0.0586, 0.0757, 0.0652, 0.0402, 0.0654, 0.026, 0.0178),
	'green-metallic-paint': (0.00303, 0.0415, 0.0341, 0.164, 0.165, 0.117, 0.137, 0.143, 0.00705),
	'green-plastic': (0.0136, 0.0694, 0.0526, 0.00539, 0.00359, 0.00245, 0.999, 0.00954, 0.0483),
	'hematite': (0.0364, 0.0316, 0.022, 0.102, 0.0889, 0.0617, 0.599, 0.00512, 0.251),
	'ipswich-pine-221': (0.065, 0.0256, 0.00981, 0.312, 0.265, 0.188, 0.0192, 0.12, 0.00847),
	'maroon-plastic': (0.191, 0.0299, 0.0185, 0.00654, 0.00402, 0.00272, 0.999, 0.0094, 0.0595),
	'natural-209': (0.114, 0.0455, 0.0165, 0.595, 0.532, 0.356, 0.00414, 0.0874, 0.0191),
	'neoprene-rubber': (0.249, 0.184, 0.104, 0.15, 0.12, 0.0813, 0.09, 0.191, 0.00403),
	'nickel': (0.0342, 0.0256, 0.014, 0.16, 0.124, 0.0798, 0.733, 0.0424, 0.114),
	'nylon': (0.239, 0.206, 0.129, 0.101, 0.0859, 0.0521, 0.0423, 0.0662, 0.0125),
	'orange-paint': (0.408, 0.118, 0.00367, 0.182, 0.133, 0.0868, 0.0874, 0.355, 0.00221),
	'pearl-paint': (0.205, 0.155, 0.088, 0.129, 0.0956, 0.0489, 0.621, 0.24, 0.00698),
	'pickled-oak-260': (0.141, 0.0926, 0.053, 0.0253, 0.0221, 0.0151, 0.999, 0.158, 0.00716),
	'pink-jasper': (0.203, 0.109, 0.0604, 0.0509, 0.0571, 0.0403, 0.0683, 0.0274, 0.0234),
	'pink-plastic': (0.382, 0.0811, 0.0414, 0.202, 0.136, 0.0959, 0.0282, 0.352, 0.00424),
	'polyethylene': (0.236, 0.214, 0.147, 0.442, 0.354, 0.215, 0.0855, 0.643, 0.00641),
	'polyurethane-foam': (0.0663, 0.0205, 0.00926, 0.144, 0.0792, 0.0491, 0.206, 0.943, 0.00126),
	'pure-rubber': (0.287, 0.219, 0.129, 0.141, 0.113, 0.0727, 0.056, 0.267, 0.00221),
	'purple-paint': (0.277, 0.0296, 0.0202, 0.164, 0.137, 0.0916, 0.0503, 0.0782, 0.00613),
	'pvc': (0.0362, 0.0348, 0.0262, 0.16, 0.11, 0.0752, 0.0277, 0.0387, 0.0163),
	'red-phenolic': (0.165, 0.0226, 0.0068, 0.053, 0.0487, 0.0297, 0.12, 0.0212, 0.0402),
	'red-plastic': (0.271, 0.0419, 0.00855, 0.193, 0.153, 0.105, 0.085, 0.262, 0.00376),
	'silicon-nitrade': (0.0119, 0.00894, 0.00572, 0.0234, 0.0175, 0.0145, 0.526, 0.00712, 0.106),
	'special-walnut-224': (0.0187, 0.0145, 0.00961, 0.252, 0.214, 0.143, 0.0688, 0.258, 0.00349),
	'ss440': (0.0386, 0.0245, 0.0182, 0.0756, 0.0532, 0.0296, 0.627, 0.00724, 0.438),
	'steel': (0.0188, 0.0176, 0.0121, 0.0712, 0.0392, 0.0213, 0.584, 0.00714, 0.314),
	'teflon': (0.308, 0.266, 0.182, 0.319, 0.273, 0.183, 0.0203, 0.139, 0.00639),
	'tungsten-carbide': (0.0385, 0.026, 0.0135, 0.0902, 0.0517, 0.0386, 0.625, 0.00559, 0.569),
	'violet-rubber': (0.243, 0.0506, 0.0736, 0.0865, 0.0714, 0.0504, 0.138, 0.233, 0.00294),
	'white-diffuse-bball': (0.316, 0.233, 0.106, 0.187, 0.154, 0.103, 0.0546, 0.19, 0.00491),
	'white-paint': (0.317, 0.269, 0.181, 0.183, 0.137, 0.101, 0.0145, 0.0386, 0.0218),
	'yellow-matte-plastic': (0.291, 0.102, 0.0146, 0.116, 0.0923, 0.0653, 0.056, 0.0489, 0.0158),
	'yellow-plastic': (0.247, 0.184, 0.0238, 0.201, 0.166, 0.101, 0.0431, 0.282, 0.00409),
}

def trace(tab, theta_i, seed):
	"""Mean weight and its standard error of RAYS rays reflected by the table at theta_i."""
	N.random.seed(seed)
	bund = incoming(N.full(RAYS, theta_i))[0]
	gm, sel = hit(bund)
	w = oc.TabulatedBRDF(table=tab)(gm, bund, sel).get_energy()/bund.get_energy()
	return float(w.mean()), float(w.std()/N.sqrt(RAYS))

# Directional albedo (Burley 2012) -------------------------------------------------------------------

ALBEDO_THETAS = r(N.r_[N.arange(0., 86., 5.), 87., 89.])

def albedo(filename):
	tab = BRDFTable.from_merl(filename, *GRID, channel='mean')
	res = [trace(tab, t, j) for j, t in enumerate(ALBEDO_THETAS)]
	data = read_merl(filename)
	peak = merl_lookup(data, r(10.), r(10.), N.pi, 'mean')/max(merl_lookup(data, r(40.), r(20.), N.pi, 'mean'), 1e-12)
	return dict(albedo=[x[0] for x in res], stderr=[x[1] for x in res], table_dhr=tab.DHR(ALBEDO_THETAS).tolist(), sharpness=float(peak))

def albedo_summary(A):
	names = sorted(A)
	th = N.round(N.degrees(ALBEDO_THETAS), 6).tolist()
	a = N.array([A[n]['albedo'] for n in names])
	se = N.array([A[n]['stderr'] for n in names])
	dhr = N.array([A[n]['table_dhr'] for n in names])
	smooth = N.array([A[n]['sharpness'] for n in names]) > N.median([A[n]['sharpness'] for n in names])
	i60, i70, i80, i89 = [th.index(x) for x in (60., 70., 80., 89.)]
	print('traced albedo against the table DHR: largest deviation %.2f standard errors, %.2g relative'
		% (N.max(N.abs(a - dhr)/se), N.max(N.abs(a/dhr - 1.))))
	dev = N.abs(a[:,i70]/a[:,:i70+1].mean(axis=1) - 1.)
	print('flat to 70 deg: a(70) within 20%% of the 0-70 mean for %i of %i (median deviation %.2f)' % ((dev < .2).sum(), len(names), N.median(dev)))
	for label, s in (('smooth', smooth), ('rough', ~smooth)):
		peak = N.array(th)[N.argmax(a[s][:,i70:], axis=1) + i70]
		print('%s: median peak angle %.0f; drop > 20%% at 89 deg: %i/%i; rising at 89 deg: %i/%i; a(80)/mean a(0-60) %.2f'
			% (label, N.median(peak), (a[s][:,i89] < .8*a[s][:,i70:i89].max(axis=1)).sum(), s.sum(),
			(a[s][:,i89] >= a[s][:,i80]).sum(), s.sum(), N.median(a[s][:,i80]/a[s][:,:i60+1].mean(axis=1))))
	m = a[:,:i70+1].mean(axis=1)
	print('albedo above 0.3 (mean 0-70 deg): %i %s; at any angle: %i' % ((m > .3).sum(), [n for n, x in zip(names, m) if x > .3], (a.max(axis=1) > .3).sum()))

# Ngan et al. 2005 Cook-Torrance -------------------------------------------------------------------

NGAN_THETAS = r(N.arange(0., 81., 10.))

def fresnel_f0(F0, c):
	"""Unpolarised dielectric Fresnel factor with the index that gives F0 at normal incidence."""
	s = N.sqrt(N.clip(F0, 0., .999999))
	n = (1. + s)/(1. - s)
	g = N.sqrt(N.clip(n**2 - 1. + c**2, 0., None))
	return .5*((g - c)/(g + c))**2*(1. + ((c*(g + c) - 1.)/(c*(g - c) + 1.))**2)

def ngan_specular(F0, m, wi, wo):
	"""Specular term of Ngan's Cook-Torrance, divided by rho_s; directions (3, ...)."""
	h = wi + wo
	h = h/N.linalg.norm(h, axis=0)
	nl, nv, nh, vh = wi[2], wo[2], h[2], N.sum(wo*h, axis=0)
	cd = N.clip(nh, 1e-12, 1.)
	D = N.exp(-(1. - cd**2)/cd**2/m**2)/(m**2*cd**4)
	G = N.minimum(1., N.minimum(2.*nh*nv/vh, 2.*nh*nl/vh))
	return D*G/(N.pi*nl*nv)*fresnel_f0(F0, vh)

def merl_cells(data, max_angle=r(80.)):
	"""
	Directions at the MERL cell centres (both phi_d and -phi_d, which the file folds together), their
	solid-angle weights cos(theta_d) sin(theta_h) sin(theta_d) d(theta_h) d(theta_d) d(phi_d), and values
	(3, n) as raw / 1500, for the measured cells with theta_i and theta_o <= max_angle.
	"""
	ih, idd, ip = [a.ravel() for a in N.meshgrid(N.arange(90), N.arange(90), N.arange(180), indexing='ij')]
	u0, u1 = ih/90., (ih + 1)/90.
	th_h, dth_h = ((u0 + u1)/2.)**2*N.pi/2., (u1**2 - u0**2)*N.pi/2.
	th_d, ph_d = (idd + .5)/90.*N.pi/2., (ip + .5)/180.*N.pi
	c, s = N.cos(th_h), N.sin(th_h)
	h = N.array([s, 0.*s, c])
	w = N.cos(th_d)*s*N.sin(th_d)*dth_h*(N.pi/180.)*(N.pi/180.)
	raw = data.reshape(3, -1)
	valid = (raw >= 0.).all(axis=0)
	out = []
	for sign in (1., -1.):
		d = N.array([N.sin(th_d)*N.cos(ph_d), sign*N.sin(th_d)*N.sin(ph_d), N.cos(th_d)])
		wi = N.array([c*d[0] + s*d[2], d[1], -s*d[0] + c*d[2]])
		wo = 2.*N.sum(wi*h, axis=0)*h - wi
		keep = valid & (wi[2] > N.cos(max_angle)) & (wo[2] > N.cos(max_angle))
		out.append((wi[:,keep], wo[:,keep], w[keep], raw[:,keep]/1500.))
	return [N.concatenate(x, axis=-1) for x in zip(*out)]

def linear_fit(F0, m, wi, wo, w, vals):
	"""Best rho_d, rho_s >= 0 per channel by weighted least squares, and the pooled error of eq. 1."""
	ci = wi[2]
	A = N.array([ci/N.pi, ngan_specular(F0, m, wi, wo)*ci]).T*N.sqrt(w)[:,None]
	coefs, err = [], 0.
	for k in range(3):
		b = vals[k]*ci*N.sqrt(w)
		x = N.clip(N.linalg.lstsq(A, b, rcond=None)[0], 0., None)
		coefs.append(x)
		err += N.sum((A.dot(x) - b)**2)/N.sum(w)
	return N.array(coefs), N.sqrt(err/3.)

def refit(wi, wo, w, vals):
	"""Coarse grid over (F0, m), then Nelder-Mead from its best node."""
	grid = [(F0, m) for F0 in (.02, .05, .1, .2, .4, .7, .95) for m in N.exp(N.linspace(N.log(.004), N.log(.6), 10))]
	F0, m = min(grid, key=lambda p: linear_fit(p[0], p[1], wi, wo, w, vals)[1])
	res = minimize(lambda p: linear_fit(1./(1. + N.exp(-p[0])), N.exp(p[1]), wi, wo, w, vals)[1],
		[N.log(F0/(1. - F0)), N.log(m)], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-10, maxiter=120))
	F0, m = 1./(1. + N.exp(-res.x[0])), N.exp(res.x[1])
	coefs, err = linear_fit(F0, m, wi, wo, w, vals)
	return dict(rho_d=coefs[:,0].tolist(), rho_s=coefs[:,1].tolist(), F0=float(F0), m=float(m), error=float(err))

def fit_function(p, channel=1):
	"""A fit as a BRDF function (1/sr) in Tracer's angular convention."""
	F0, m, rd, rs = p['F0'], p['m'], p['rho_d'][channel], p['rho_s'][channel]
	def f(theta_i, theta_r, phi):
		theta_i, theta_r, phi = N.broadcast_arrays(theta_i, theta_r, phi)
		wi = N.array([N.sin(theta_i), 0.*theta_i, N.cos(theta_i)])
		wo = N.array([N.sin(theta_r)*N.cos(phi), N.sin(theta_r)*N.sin(phi), N.cos(theta_r)])
		with N.errstate(all='ignore'):
			return rd/N.pi + rs*N.nan_to_num(ngan_specular(F0, m, wi, wo))
	return f

def ngan(filename):
	name = os.path.basename(filename)[:-7]
	fit = refit(*merl_cells(read_merl(filename)))
	pub = NGAN_CT[name]
	tab = BRDFTable.from_merl(filename, *GRID, channel='green')
	prop = BRDFTable.from_merl(filename, *GRID, channel='green', exact_brdf=fit_function(fit))
	green = 1./1.15 # from_merl applies the MERL factor 1.15/1500 to green; the fit uses 1/1500
	return dict(published=dict(rho_d=pub[:3], rho_s=pub[3:6], F0=pub[6], m=pub[7], error=pub[8]), refit=fit,
		albedo_measured=[green*trace(tab, t, j)[0] for j, t in enumerate(NGAN_THETAS)],
		albedo_fit=[trace(prop, t, 100 + j)[0] for j, t in enumerate(NGAN_THETAS)])

def ngan_summary(R):
	names = sorted(R)
	ratio = N.array([R[n]['refit']['error']/R[n]['published']['error'] for n in names])
	print('fit error, refit / published: median %.2f, within a factor 2 for %i of %i, lower for %i'
		% (N.median(ratio), ((ratio > .5) & (ratio < 2.)).sum(), len(names), (ratio < 1.).sum()))
	dp = N.array([R[n]['published']['rho_d'] for n in names]).ravel()
	dr = N.array([R[n]['refit']['rho_d'] for n in names]).ravel()
	big = dp > .1
	print('rho_d: median offset %+.3f; above 0.1: median |offset| %.3f, max %.3f' % (N.median(dr/dp - 1.), N.median(N.abs(dr[big]/dp[big] - 1.)), N.max(N.abs(dr[big]/dp[big] - 1.))))
	for q in ('F0', 'm'):
		x = N.array([R[n]['refit'][q]/R[n]['published'][q] for n in names])
		print('%s refit / published: median %.2f, 10th-90th percentiles %.2f-%.2f' % (q, N.median(x), *N.percentile(x, [10, 90])))
	rel = N.array([R[n]['albedo_fit'] for n in names])/N.array([R[n]['albedo_measured'] for n in names]) - 1.
	for j, t in enumerate(N.degrees(NGAN_THETAS)):
		print('theta_i %2.0f: albedo of the fit / measured - 1: median %+.1f%%, 10th-90th percentiles %+.1f%% to %+.1f%%' % (t, 100*N.median(rel[:,j]), *(100*N.percentile(rel[:,j], [10, 90]))))

if __name__ == '__main__':
	parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
	parser.add_argument('merl'); parser.add_argument('out')
	parser.add_argument('--parts', nargs='+', default=['albedo', 'ngan'], choices=['albedo', 'ngan'])
	parser.add_argument('--workers', type=int, default=4)
	args = parser.parse_args()
	os.makedirs(args.out, exist_ok=True)
	files = sorted(glob.glob(os.path.join(args.merl, '*.binary')))
	for part, func, summary, sel in (('albedo', albedo, albedo_summary, files),
			('ngan', ngan, ngan_summary, [f for f in files if os.path.basename(f)[:-7] in NGAN_CT])):
		if part not in args.parts:
			continue
		with Pool(args.workers) as pool:
			res = dict(zip([os.path.basename(f)[:-7] for f in sel], pool.map(func, sel)))
		json.dump(res, open(os.path.join(args.out, part + '.json'), 'w'))
		print('== %s, %i materials' % (part, len(res)))
		summary(res)
