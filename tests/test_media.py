"""Media (tracer.media): identity, ray tags, side resolution, and the volume steps against the classes they replace."""
import unittest
import numpy as N

from tracer.media import Medium, HenyeyGreenstein, resolve, scatter, attenuate, UNTAGGED
from tracer import optics_callables as oc
from tracer.ray_bundle import RayBundle, concatenate_rays

class Glass(object):
	"""A dispersive material: n(lambda) = 1.5 + 4000/lambda**2 + 1e-6j*lambda."""
	def m(self, wl):
		wl = N.asarray(wl, dtype=float)
		return 1.5 + 4000./wl**2 + 1e-6j*wl

def rays(n=500, seed=0, **kw):
	rng = N.random.default_rng(seed)
	v = rng.uniform(-1., 1., (3, n))
	d = rng.normal(size=(3, n))
	d /= N.linalg.norm(d, axis=0)
	return RayBundle(v, d, energy=rng.uniform(.5, 1., n), **kw)

def hyper(n=300, seed=1, **kw):
	grid = N.linspace(400., 800., 9)
	b = rays(n, seed, spectral_grid=grid, **kw)
	S = N.random.default_rng(seed).uniform(0., 1., (len(grid), n))
	b._create_property('spectra', S)
	from tracer import spectral
	b.set_energy(spectral.integrate(S, grid))
	return b

class TestMedium(unittest.TestCase):
	def test_interned(self):
		a = Medium(1.5, attenuation=200.)
		self.assertIs(Medium(1.5, attenuation=200.), a)
		self.assertIsNot(Medium(1.5, attenuation=100.), a)
		self.assertIs(Medium(1.5, attenuation=0.), Medium(1.5)) # real index: no attenuation either way
		self.assertIsNot(Medium(1.5+.01j, attenuation=0.), Medium(1.5+.01j)) # 0 overrides k
		hg = HenyeyGreenstein(5., .7)
		self.assertIs(Medium(1., scattering=hg), Medium(1., scattering=HenyeyGreenstein(5., .7)))
		g = Glass()
		self.assertIs(Medium(g), Medium(g))
		self.assertIs(Medium(g), Medium(Glass())) # materials: by class and state
		class Tabulated(object):
			def __init__(self, n):
				self.wl, self.n = N.r_[400., 800.], N.r_[n, n]
			def m(self, wl):
				return N.interp(wl, self.wl, self.n)
		self.assertIs(Medium(Tabulated(1.5)), Medium(Tabulated(1.5)))
		self.assertIsNot(Medium(Tabulated(1.5)), Medium(Tabulated(1.6)))
		import pickle
		self.assertIs(pickle.loads(pickle.dumps(a)), a)

	def test_set_medium(self):
		b = rays(10)
		glass = Medium(1.5)
		b.set_medium(glass)
		self.assertEqual(b.get_media(), [glass]*10)
		N.testing.assert_array_equal(b.get_ref_index(), 1.5)
		fog = Medium(1., scattering=HenyeyGreenstein(2.))
		b.set_medium(fog, N.arange(5))
		self.assertEqual(b.get_media(), [fog]*5 + [glass]*5)
		N.testing.assert_array_equal(b.get_scat_coeff(), [2.]*5 + [0.]*5)
		# Dispersive: the index at the rays' wavelengths
		w = rays(4, wavelengths=N.r_[400., 500., 600., 700.])
		w.set_medium(Medium(Glass()))
		N.testing.assert_array_equal(w.get_ref_index(), Glass().m(N.r_[400., 500., 600., 700.]))

	def test_tags_kept_when_joined(self):
		a, b = rays(3), rays(4, seed=2)
		a.set_medium(Medium(1.5))
		for joined in (concatenate_rays([b, a]), b + a, a + b):
			tags = joined.get_medium_tag()
			self.assertEqual(sorted(tags.tolist()), [UNTAGGED]*4 + [Medium(1.5).tag]*3)

class TestResolve(unittest.TestCase):
	def test_tags(self):
		air, glass, fog = Medium(1.), Medium(1.5), Medium(1., scattering=HenyeyGreenstein(3.))
		b = rays(6)
		b.set_medium(glass, N.arange(3))
		b.set_medium(air, N.arange(3, 6))
		N.testing.assert_array_equal(resolve((air, glass), b, N.arange(6)), [1, 1, 1, 0, 0, 0])
		b.set_medium(fog, N.r_[0])
		with self.assertRaises(ValueError): # in fog, at a surface between air and glass
			resolve((air, glass), b, N.arange(6))
		with self.assertRaises(ValueError): # surface in glass only
			resolve((glass,), b, N.arange(6))

	def test_untagged(self):
		air, glass = Medium(1.), Medium(1.5)
		b = rays(4, ref_index=N.r_[1., 1.5, 1.5, 1.])
		N.testing.assert_array_equal(resolve((air, glass), b, N.arange(4)), [0, 1, 1, 0])
		N.testing.assert_array_equal(resolve((glass,), b, N.arange(4)), 0) # a single medium: that one
		# Same index: the scattering coefficient tells
		clear, fog = Medium(1.), Medium(1., scattering=HenyeyGreenstein(3.))
		b._create_property('scat_coeff', N.r_[0., 3., 3., 0.])
		N.testing.assert_array_equal(resolve((clear, fog), b, N.arange(4)), [0, 1, 1, 0])
		# Nothing tells: an error asking for a medium
		with self.assertRaises(ValueError):
			resolve((Medium(1.), Medium(1., attenuation=5.)), b, N.arange(4))

class TestVolume(unittest.TestCase):
	def test_scatter(self):
		"""Scattered fraction 1 - exp(-sigma L), scattering points on the path, mean cosine g (Henyey-Greenstein)."""
		media = (Medium(1., scattering=HenyeyGreenstein(2., .7)), Medium(1.5, scattering=HenyeyGreenstein(.5, -.3)))
		n = 200000
		b = rays(n, ref_index=N.where(N.arange(n) % 2, 1., 1.5))
		sel = N.arange(n)
		L = .8
		inters = b.get_vertices() + L*b.get_directions()
		N.random.seed(3)
		side = resolve(media, b, sel)
		scat, points, dirs, _ = scatter(media, side, b, sel, inters)
		for k, (sigma, g) in enumerate(((2., .7), (.5, -.3))):
			these = side == k
			p = 1. - N.exp(-sigma*L)
			self.assertLess(abs(scat[these].mean() - p), 5.*N.sqrt(p*(1. - p)/these.sum()))
			s_k = these[scat]
			cos = N.sum(dirs[:,s_k]*b.get_directions(sel[scat][s_k]), axis=0)
			self.assertLess(abs(cos.mean() - g), 5.*cos.std()/N.sqrt(len(cos)))
		t = N.sum((points - b.get_vertices(sel[scat]))*b.get_directions(sel[scat]), axis=0)
		self.assertTrue(((t >= 0.) & (t <= L*(1. + 1e-12))).all())
		N.testing.assert_allclose(N.linalg.norm(dirs, axis=0), 1., rtol=1e-12)

	def attenuated(self, media, prev, sel):
		new = prev.inherit(sel, vertices=prev.get_vertices(sel) + .3*prev.get_directions(sel), parents=sel)
		before = new.inherit()
		lost, spectral_lost = attenuate(media, resolve(media, prev, sel), prev, new)
		# energy kept: what arrives and what was lost make the energy that left
		N.testing.assert_allclose(lost + new.get_energy(), before.get_energy(), rtol=1e-13)
		self.lost = lost
		return before, new, spectral_lost, .3

	def test_attenuation(self):
		sel = N.arange(0, 400, 3)
		first = N.arange(400)[sel] % 2 == 1 # rays in the first medium
		ref = N.where(N.arange(400) % 2, 1., 1.5)
		# Grey coefficients (scaled lengths)
		for scaling in (1., 10.):
			before, new, _, L = self.attenuated((Medium(1., attenuation=.5, scaling=scaling),
				Medium(1.5, attenuation=2., scaling=scaling)), rays(400, ref_index=ref), sel)
			mu = N.where(first, .5, 2.)*scaling
			N.testing.assert_allclose(new.get_energy(), before.get_energy()*N.exp(-mu*L), rtol=1e-14)
		# Absorption index, one wavelength per ray
		refk = N.where(N.arange(400) % 2, 1., 1.5+1e-4j)
		before, new, _, L = self.attenuated((Medium(1.), Medium(1.5+1e-4j)),
			rays(400, ref_index=refk, wavelengths=N.full(400, 550.)), sel)
		k = N.where(first, 0., 1e-4)
		N.testing.assert_allclose(new.get_energy(), before.get_energy()*N.exp(-4.*N.pi*k*L/550.), rtol=1e-14)
		# Hyperspectral: per node (absorption index of a dispersive material), grey (coefficients)
		g = Glass()
		h = hyper(400)
		grid = h.spectral_grid
		h.set_ref_index(N.where(N.arange(400) % 2, oc_air().m(grid[:1])[0], g.m(grid[:1])[0]))
		before, new, spectral_lost, L = self.attenuated((Medium(oc_air()), Medium(g)), h, sel)
		T = N.where(first[None,:], 1., N.exp(-4.*N.pi*N.imag(g.m(grid))[:,None]*L/grid[:,None]))
		N.testing.assert_allclose(new.get_spectra(), before.get_spectra()*T, rtol=1e-14)
		N.testing.assert_allclose(spectral_lost, before.get_spectra()*N.where(first[None,:], 0.,
			-N.expm1(-4.*N.pi*N.imag(g.m(grid))[:,None]*L/grid[:,None])), rtol=1e-13, atol=1e-300)
		from tracer import spectral
		N.testing.assert_allclose(new.get_energy(), spectral.integrate(new.get_spectra(), grid), rtol=1e-13)
		before, new, _, L = self.attenuated((Medium(1.), Medium(1.5, attenuation=2.)), hyper(400, ref_index=ref), sel)
		Tg = N.exp(-N.where(first, 0., 2.)*L)
		N.testing.assert_allclose(new.get_spectra(), before.get_spectra()*Tg, rtol=1e-14)
		N.testing.assert_allclose(new.get_energy(), before.get_energy()*Tg, rtol=1e-14)

	def test_thin_paths(self):
		"""
		Energy lost over optically thin paths (tau down to 1e-13): E (1 - exp(-tau)) to rounding, as its
		series E tau (1 - tau/2 + tau**2/6 - ...), not E - E exp(-tau) (which keeps only log10(1/tau) fewer digits).
		"""
		sel = N.arange(400)
		ref = N.full(400, 1.5 + 1e-4j)
		for mu in (1e-3, 1e-8, 1e-12):
			with self.subTest(mu=mu):
				before, new, _, L = self.attenuated((Medium(1.5, attenuation=mu),), rays(400, ref_index=ref), sel)
				tau = mu*L
				N.testing.assert_allclose(self.lost, before.get_energy()*tau*(1. - tau/2. + tau**2/6. - tau**3/24. + tau**4/120.), rtol=1e-14)
		# absorption index per node of hyperspectral rays
		for k in (1e-6, 1e-12):
			with self.subTest(k=k):
				h = hyper(400, ref_index=N.full(400, 1.5 + 1j*k))
				before, new, spectral_lost, L = self.attenuated((Medium(1.5 + 1j*k),), h, sel)
				tau = 4.*N.pi*k*L/h.spectral_grid[:,None]
				N.testing.assert_allclose(spectral_lost, before.get_spectra()*tau*(1. - tau/2. + tau**2/6. - tau**3/24. + tau**4/120.), rtol=1e-14)

_AIR = None
def oc_air():
	global _AIR
	if _AIR is None:
		class Air(object):
			def m(self, wl):
				return N.ones(N.shape(wl), dtype=complex)
		_AIR = Air()
	return _AIR

if __name__ == '__main__':
	unittest.main()

class TestSurfaces(unittest.TestCase):
	"""Opaque and periodic surfaces with a medium; sensors in a medium; a trace through media."""
	def setUp(self):
		from tests.test_refraction import Geom
		self.Geom = Geom

	def run_both(self, a, b, bund, sel):
		g = self.Geom(bund, sel)
		N.random.seed(4)
		out_a = a(g, bund, sel)
		N.random.seed(4)
		out_b = b(g, bund, sel)
		for p in ('parents', 'vertices', 'directions', 'energy'):
			N.testing.assert_array_equal(getattr(out_b, 'get_' + p)(), getattr(out_a, 'get_' + p)(), err_msg=p)
		N.testing.assert_array_equal(b.attenuations, a.attenuations)
		return out_b

	def test_reflector_in_medium(self):
		"""Reflector(medium=) as the LambertianAbsorbant preset; the reflected rays are in the medium."""
		from tracer import reflectance as rf
		bund = rays(2000, ref_index=N.ones(2000))
		sel = N.arange(0, 2000, 3)
		fog = Medium(1., attenuation=.5, scattering=HenyeyGreenstein(.4, .3))
		out = self.run_both(oc.LambertianAbsorbant(0., .5), oc.Reflector(0., rf.Diffuse(), medium=Medium(1., attenuation=.5)), bund, sel)
		self.assertEqual(set(out.get_media()), {Medium(1., attenuation=.5)})
		out = oc.Reflector(0., rf.Diffuse(), medium=fog)(self.Geom(bund, sel), bund, sel) # some rays scatter on the way
		N.testing.assert_array_equal(N.sort(out.get_parents()), sel)
		self.assertEqual(set(out.get_media()), {fog})

	def test_reflector_split(self):
		"""Attenuation on the way, then the surface absorbs a of what arrives: E (1 - T) and a E T."""
		from tracer import reflectance as rf
		bund = rays(500, ref_index=N.ones(500))
		sel = N.arange(0, 500, 2)
		g = self.Geom(bund, sel)
		opt = oc.accounted(oc.Reflector(.3, rf.Diffuse(), medium=Medium(1., attenuation=.5)), 'Absorber', 'Attenuator')
		opt(g, bund, sel)
		absorbed, attenuated = opt.get_all_hits()
		E = bund.get_energy(sel)
		T = N.exp(-.5*N.linalg.norm(g.p - bund.get_vertices(sel), axis=0))
		N.testing.assert_allclose(attenuated, E*(1. - T), rtol=1e-12)
		N.testing.assert_allclose(absorbed, .3*E*T, rtol=1e-12)

	def test_periodic_in_medium(self):
		"""Periodic(period, medium) as the ScatteringAbsorbantPeriodicBoundary preset, with tags."""
		from tracer.periodic import Periodic
		bund = rays(2000, ref_index=N.ones(2000))
		bund._create_property('scat_coeff', N.full(2000, .7))
		sel = N.arange(0, 2000, 3)
		fog = Medium(1., attenuation=.3, scattering=HenyeyGreenstein(.7, .4))
		out = self.run_both(oc.ScatteringAbsorbantPeriodicBoundary(2., .7, .4, .3), Periodic(2., fog), bund, sel)
		self.assertEqual(set(out.get_media()), {fog})
		out.set_medium(Medium(1.33))
		with self.assertRaises(ValueError): # rays from another medium
			Periodic(2., fog)(self.Geom(out, N.arange(5)), out, N.arange(5))

	def test_sensor_medium(self):
		from tracer.surface import Surface
		from tracer.flat_surface import RectPlateGM
		from tracer.backward.sensors import SurfaceSensor
		glass = Medium(1.5, scattering=HenyeyGreenstein(2.))
		s = SurfaceSensor(Surface(RectPlateGM(1., 1.), oc.LambertianReceiver(1.)), 50, medium=glass)
		self.assertEqual((s.ref_index, s.scat_coeff), (1.5, 2.))
		b = s.generate().bundle
		self.assertEqual(set(b.get_media()), {glass})
		N.testing.assert_array_equal(b.get_ref_index(), 1.5)

	def test_trace_through_slab(self):
		"""Rays put in air cross a glass slab of Refractor surfaces: energy kept, media consistent."""
		from tracer.surface import Surface
		from tracer.flat_surface import RectPlateGM
		from tracer.object import AssembledObject
		from tracer.assembly import Assembly
		from tracer.tracer_engine import TracerEngine
		from tracer.refraction import Refractor
		air, glass = Medium(1.), Medium(1.5)
		top = Surface(RectPlateGM(10., 10.), Refractor((air, glass)))
		bottom = Surface(RectPlateGM(10., 10.), Refractor((glass, air)), location=N.r_[0., 0., -.5])
		engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[top, bottom])]))
		n = 2000
		v = N.tile(N.c_[[0., 0., 1.]], n)
		d = N.tile(N.c_[[.3, 0., -1.]]/N.hypot(.3, 1.), n)
		b = RayBundle(v, d, energy=N.ones(n))
		b.set_medium(air)
		N.random.seed(2)
		engine.ray_tracer(b, reps=50, min_energy=1e-10, tree=True)
		for bund in engine.tree._bunds[1:]:
			media = set(bund.get_media())
			self.assertTrue(media <= {air, glass})
			N.testing.assert_array_equal(bund.get_ref_index(), [m.index for m in bund.get_media()])
		# A slab whose bottom does not border the glass: the rays in the glass are refused
		bottom._opt = Refractor((Medium(1.33), air))
		b.set_medium(air)
		with self.assertRaises(ValueError):
			engine.ray_tracer(b, reps=50, min_energy=1e-10)

try:
	import cupy
	HAVE_CUPY = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
	HAVE_CUPY = False

@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
class TestOnDevice(unittest.TestCase):
	def test_henyey_greenstein(self):
		"""Draws on the GPU: mean cosine g, uniform azimuths."""
		for g in (0., .7, -.4):
			th, phi = HenyeyGreenstein(1., g).sample(400000, cupy)
			cos = cupy.cos(th).get()
			self.assertLess(abs(cos.mean() - g), 5.*cos.std()/N.sqrt(len(cos)))
			self.assertLess(abs(phi.get().mean() - N.pi), .01)

	def test_scatter(self):
		"""Scattered fraction 1 - exp(-sigma L) with the draws on the GPU."""
		media = (Medium(1., scattering=HenyeyGreenstein(2., .7)),)
		b = rays(200000, ref_index=N.ones(200000))
		sel = N.arange(200000)
		inters = b.get_vertices() + .8*b.get_directions()
		scat, points, dirs, _ = scatter(media, N.zeros(200000, dtype=int), b, sel, inters, xp=cupy)
		p = 1. - N.exp(-2.*.8)
		self.assertLess(abs(scat.mean() - p), 5.*N.sqrt(p*(1. - p)/len(scat)))
		N.testing.assert_allclose(N.linalg.norm(dirs, axis=0), 1., rtol=1e-12)
