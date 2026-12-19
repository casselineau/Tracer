"""
Reference values from Mitsuba 3 (Jakob et al., https://mitsuba-renderer.org), an independent implementation
of the GGX rough conductor and rough dielectric BSDFs (Walter et al. 2007), for tests/reference_benchmark.py.

Run in an environment with Mitsuba 3 (pip install mitsuba), not Tracer's:
	python tests/reference_mitsuba.py <output dir>
Writes <output dir>/mitsuba.json: BSDF values times |cos theta_o| (TransportMode.Importance, i.e. for ray
power) on a grid of directions, and albedos estimated with Mitsuba's own sampling (200,000 samples).
"""
import numpy as np, json, sys, os
import mitsuba as mi
mi.set_variant('scalar_rgb')

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
os.makedirs(OUT, exist_ok=True)
r = np.radians

def local(t, p):
	return mi.Vector3f(np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t))

def make_si(theta_i):
	si = mi.SurfaceInteraction3f()
	si.sh_frame = mi.Frame3f(mi.Vector3f(0, 0, 1))
	si.n = mi.Normal3f(0, 0, 1)
	si.wi = mi.Vector3f(np.sin(theta_i), 0., np.cos(theta_i))
	return si

configs = {
	'conductor_a0.15': dict(type='roughconductor', distribution='ggx', alpha=.15, eta=.4, k=2.5, sample_visible=True),
	'conductor_a0.4': dict(type='roughconductor', distribution='ggx', alpha=.4, eta=.4, k=2.5, sample_visible=True),
	'dielectric_a0.1_in': dict(type='roughdielectric', distribution='ggx', alpha=.1, int_ior=1.5, ext_ior=1., sample_visible=True),
	'dielectric_a0.3_in': dict(type='roughdielectric', distribution='ggx', alpha=.3, int_ior=1.5, ext_ior=1., sample_visible=True),
	# rays from inside the glass: Mitsuba sees the interface from its back (wi.z < 0); we flip the frame
	'dielectric_a0.3_out': dict(type='roughdielectric', distribution='ggx', alpha=.3, int_ior=1.5, ext_ior=1., sample_visible=True),
}
ctx = mi.BSDFContext(mi.TransportMode.Importance)
thetas_i = [10., 30., 50., 70., 80.]
res = {}
rng = np.random.default_rng(1)
for name, cfg in configs.items():
	bsdf = mi.load_dict(cfg)
	inside = name.endswith('_out')
	sign = -1. if inside else 1.
	# pointwise values in the incidence plane and off-plane
	pts = []
	for ti in thetas_i:
		si = make_si(r(ti))
		if inside:
			si.wi = mi.Vector3f(np.sin(r(ti)), 0., -np.cos(r(ti)))
		for to in np.arange(1., 180., 2.):
			for p in (90., 135., 170., 180.):
				t, ph = r(to), r(p)
				wo = mi.Vector3f(np.sin(t)*np.cos(ph), np.sin(t)*np.sin(ph), sign*np.cos(t))
				v = bsdf.eval(ctx, si, wo)
				pts.append((ti, to, p, float(v[0])))
	# albedo by Mitsuba's own sampler
	alb = []
	for ti in thetas_i:
		si = make_si(r(ti))
		if inside:
			si.wi = mi.Vector3f(np.sin(r(ti)), 0., -np.cos(r(ti)))
		n = 200000
		u = rng.random((n, 3))
		R = T = 0.
		RR = TT = 0.
		for k in range(n):
			bs, w = bsdf.sample(ctx, si, float(u[k, 0]), mi.Point2f(float(u[k, 1]), float(u[k, 2])))
			w0 = float(w[0])
			if sign*bs.wo[2] > 0:
				R += w0; RR += w0*w0
			else:
				T += w0; TT += w0*w0
		alb.append((ti, R/n, T/n, np.sqrt(max(RR/n - (R/n)**2, 0)/n), np.sqrt(max(TT/n - (T/n)**2, 0)/n)))
		print(name, ti, alb[-1], flush=True)
	res[name] = dict(config={k: v for k, v in cfg.items()}, points=pts, albedo=alb)
json.dump(dict(version=mi.__version__, results=res), open(os.path.join(OUT, 'mitsuba.json'), 'w'))
print('done')
