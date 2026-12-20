"""
Coverage of the fast paths of TracerEngine.ray_tracer: every geometry manager, optical model, Reflector
part and accountant of Tracer gives the same results through them as through the reference path
(NumPy, one optics call per surface):
- group_optics=True (shared optical functions processed together; others per surface),
- backend='warp' on the CPU and the GPU (closest hit and normals compiled for the geometries the
  kernel supports, NumPy for the others),
- optics_device='cuda' (Reflector parts on the GPU with CuPy where supported, CPU otherwise).
The reference and grouped paths, NumPy and Warp, must give identical ray trees and records. Optics on
the GPU give the same values within rounding for deterministic optics, and the same first-bounce
energies for stochastic ones (other random numbers).

The lists below must name every class: a new geometry or optics class fails test_all_listed until
it is added here.
"""
import unittest
import logging
import inspect
import pkgutil
import importlib
import numpy as N

import tracer
from tracer.surface import Surface
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.ray_bundle import RayBundle
from tracer.tracer_engine import TracerEngine
from tracer.boundary_shape import BoundaryBox
from tracer.spatial_geometry import generate_transform, roty
from tracer.geometry_manager import GeometryManager
from tracer.sources import make_hyperspectral
from tracer import reflectance as rf, brdf
import tracer.optics_callables as oc
from tracer.flat_surface import FlatGeometryManager, FiniteFlatGM, RectPlateGM, RoundPlateGM, \
	StraightCutRoundPlateGM, PerforatedRectPlateGM, ExtrudedRectPlateGM
from tracer.triangular_face import TriangularFace
from tracer.polygon import FlatSimplePolygonGM, PerforatedPolygonGM
from tracer.sphere_surface import SphericalGM, HemisphereGM, SphericalRectFacet, CutSphereGM
from tracer.cylinder import InfiniteCylinder, FiniteCylinder, RectCutCylinder
from tracer.cone import InfiniteCone, FiniteCone, RectCutCone, ConicalFrustum, RectCutConicalFrustum
from tracer.paraboloid import Paraboloid, ParabolicDishGM, RectangularParabolicDishGM, HexagonalParabolicDishGM, \
	ParabolicCylinder, ParabolicTroughGM
from tracer.ellipsoid import Ellipsoid, EllipsoidGM
from tracer.quadratic_surface import FlatQuadricSurfaceGM, RectFlatQuadricSurfaceGM
from tracer.backward.guiding import Guide
from tracer.refraction import Refractor, Rough
from tracer.media import Medium, HenyeyGreenstein
from tracer.periodic import Periodic

try:
	import warp as wp
	DEVICES = ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])
except ImportError:
	DEVICES = []
try:
	import cupy
	HAVE_CUPY = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
	HAVE_CUPY = False

# Geometries: s scales the size, so that surfaces of a class differ (per-ray parameters).
GEOMETRIES = {
	FlatGeometryManager: None, # infinite: see geometry_scene
	FiniteFlatGM: None,
	RectPlateGM: lambda s: RectPlateGM(s, .8*s),
	RoundPlateGM: lambda s: RoundPlateGM(.6*s),
	StraightCutRoundPlateGM: lambda s: StraightCutRoundPlateGM(.6*s, .3*s),
	PerforatedRectPlateGM: lambda s: PerforatedRectPlateGM(s, s, N.array([[0., 0.], [.3*s, .3*s]]), N.r_[.2, .1]*s),
	ExtrudedRectPlateGM: lambda s: ExtrudedRectPlateGM(s, s, N.c_[[.1*s, -.1*s]], .4*s, .3*s),
	TriangularFace: lambda s: TriangularFace(s*N.array([[.6, -.3], [.1, .5], [0., 0.]])),
	FlatSimplePolygonGM: lambda s: FlatSimplePolygonGM(s*N.array([[-.5, -.5, .5, .4], [-.5, .5, .5, -.5]])),
	PerforatedPolygonGM: lambda s: PerforatedPolygonGM(s*N.array([[-.5, -.5, .5, .5], [-.5, .5, .5, -.5]]),
		s*N.array([[.1, .1], [-.25, -.2]]), s*N.r_[.15, .1]),
	SphericalGM: lambda s: SphericalGM(.4*s),
	HemisphereGM: lambda s: HemisphereGM(.5*s),
	SphericalRectFacet: lambda s: SphericalRectFacet(.8*s, .6*s, .5*s),
	CutSphereGM: lambda s: CutSphereGM(.5*s, BoundaryBox([[-.5*s, -.5*s, -.5*s], [.5*s, .5*s, .2*s]])),
	InfiniteCylinder: None,
	FiniteCylinder: lambda s: FiniteCylinder(.6*s, .8*s),
	RectCutCylinder: lambda s: RectCutCylinder(s, .8*s, .8*s, .8*s),
	InfiniteCone: None,
	FiniteCone: lambda s: FiniteCone(.4*s, .6*s),
	RectCutCone: lambda s: RectCutCone(.5*s, .6*s, .6*s, .6*s),
	ConicalFrustum: lambda s: ConicalFrustum(-.3*s, .2*s, .3*s, .5*s),
	RectCutConicalFrustum: lambda s: RectCutConicalFrustum(-.3*s, .3*s, .3*s, .5*s, .6*s, .6*s),
	Paraboloid: None,
	ParabolicDishGM: lambda s: ParabolicDishGM(s, .5*s),
	RectangularParabolicDishGM: lambda s: RectangularParabolicDishGM(.8*s, .6*s, .5*s),
	HexagonalParabolicDishGM: lambda s: HexagonalParabolicDishGM(s, .5*s),
	ParabolicCylinder: None,
	ParabolicTroughGM: lambda s: ParabolicTroughGM(.8*s, .4*s, s),
	Ellipsoid: lambda s: Ellipsoid(.4*s, .3*s, .2*s),
	EllipsoidGM: lambda s: EllipsoidGM(.5*s, .3*s, .4*s, zlim=[-.2*s, .3*s]),
	FlatQuadricSurfaceGM: None,
	RectFlatQuadricSurfaceGM: lambda s: RectFlatQuadricSurfaceGM(.8*s, .8*s, .3, .2, .1, .1, -.1, 0.),
}
# Infinite ones, placed once each as walls of the scene (also with angular ranges and other variants)
INFINITE = [FlatGeometryManager, FiniteFlatGM, InfiniteCylinder, InfiniteCone, Paraboloid, ParabolicCylinder,
	FlatQuadricSurfaceGM]
VARIANTS = [lambda s: FiniteCylinder(.6*s, .8*s, ang_range=[0., N.pi]), # angular range
	lambda s: RectangularParabolicDishGM(.8*s, .6*s, .5*s, off_axis_normal=N.r_[.1, 0., 1.]) # off axis
	] if 'off_axis_normal' in inspect.signature(RectangularParabolicDishGM.__init__).parameters else \
	[lambda s: FiniteCylinder(.6*s, .8*s, ang_range=[0., N.pi])]

class Mat(object):
	"""Constant complex refractive index."""
	def __init__(self, m):
		self._m = m
	def m(self, wavelengths):
		return N.full(N.shape(wavelengths), self._m, dtype=complex)

GLASS, AIR, METAL = Mat(1.5 + 0j), Mat(1. + 0j), Mat(.4 + 2.5j)
TH = N.linspace(0., N.pi/2., 6)
WL = N.linspace(400e-9, 700e-9, 4)
def lambertian_table(rho):
	ti, tr, ph = N.linspace(0., 1.4, 6), N.linspace(0., N.pi/2., 10), N.linspace(0., N.pi, 7)
	return brdf.BRDFTable(ti, tr, ph, N.full((6, 10, 7), rho/N.pi), theta_sampling='newton')

# Optical models: (factory, target geometry, ray needs). Needs: 'wl' wavelengths, 'spec' spectra,
# 'ref' complex refractive index of the medium, 'scat' scattering coefficient of the medium. Every model is traced with each of these rays it accepts.
OPTICS = {
	'Reflective': (lambda: oc.Reflective(.2), 'sphere', ()),
	'Reflective_IAM': (lambda: oc.Reflective_IAM(.2, .16), 'sphere', ()),
	'Reflective_spectral': (lambda: oc.Reflective_spectral(N.r_[.1, .3, .2, .5], WL), 'sphere', ('wl', 'spec')),
	'OneSidedReflective': (lambda: oc.OneSidedReflective(.2), 'plate', ()),
	'RealReflective': (lambda: oc.RealReflective(.2, 1e-2), 'sphere', ()),
	'RealReflective_IAM': (lambda: oc.RealReflective_IAM(.2, .16, 1e-2, bi_var=True), 'sphere', ()),
	'OneSidedRealReflective': (lambda: oc.OneSidedRealReflective(.2, 1e-2), 'plate', ()),
	'Lambertian': (lambda: oc.Lambertian(.3), 'sphere', ()),
	'Lambertian_IAM': (lambda: oc.Lambertian_IAM(.3, .16), 'sphere', ()),
	'Lambertian_directional_axisymmetric_piecewise': (lambda: oc.Lambertian_directional_axisymmetric_piecewise(
		TH, N.linspace(.1, .6, 6)), 'sphere', ()),
	'Lambertian_directional_axisymmetric_piecewise_spectral': (lambda: oc.Lambertian_directional_axisymmetric_piecewise_spectral(
		TH, N.linspace(.1, .6, 24).reshape(6, 4), WL), 'sphere', ('wl', 'spec')),
	'LambertianSpecular': (lambda: oc.LambertianSpecular(.2, .4), 'sphere', ()),
	'LambertianSpecular_IAM': (lambda: oc.LambertianSpecular_IAM(.2, .4), 'sphere', ()),
	'LambertianSpecular_directional_axisymmetric_piecewise': (lambda: oc.LambertianSpecular_directional_axisymmetric_piecewise(
		TH, N.linspace(.1, .6, 6), .4), 'sphere', ()),
	'Lambertian_piecewise_Specular_directional_axisymmetric_piecewise': (lambda:
		oc.Lambertian_piecewise_Specular_directional_axisymmetric_piecewise(TH, N.linspace(.1, .6, 6), N.linspace(.9, .2, 6)), 'sphere', ()),
	'SemiLambertian': (lambda: oc.SemiLambertian(.2, N.pi/4.), 'sphere', ()),
	'FresnelConductorHomogenous': (lambda: oc.FresnelConductorHomogenous(1., METAL), 'sphere', ('wl', 'spec')),
	'CookTorrance': (lambda: oc.CookTorrance(material=METAL, alpha=.2), 'sphere', ('wl', 'spec')),
	'TabulatedBRDF': (lambda: oc.TabulatedBRDF(table=lambertian_table(.7)), 'sphere', ()),
	'TabulatedBRDF (MERL)': (lambda: oc.TabulatedBRDF(table=brdf.MERLSampler(data=N.full((3, 90, 90, 180), 1500./N.pi),
		channel='red', theta_i_step=N.radians(5.))), 'sphere', ()),
	'TabulatedBSDF': (lambda: oc.TabulatedBSDF(lambertian_table(.3), lambertian_table(.5)), 'sphere', ()),
	'Reflector (parts)': (lambda: oc.Reflector(rf.Angular(.1, IAM=(.2, 1.5)), rf.SpecularDiffuse(N.linspace(.9, .1, 6), TH),
		rf.SlopeError(1e-2, bi_var=True)), 'sphere', ()),
	'Reflector (semi-diffuse, spectral)': (lambda: oc.Reflector(rf.Spectral(WL, N.r_[.1, .3, .2, .5]), rf.SemiDiffuse(N.pi/3.)),
		'sphere', ('wl', 'spec')),
	'Reflector (conductor, guided)': (lambda: oc.Reflector(rf.FresnelConductor(METAL), rf.Diffuse(guide=Guide([]))),
		'sphere', ('wl',)),
	'Transparent': (lambda: oc.Transparent(), 'sphere', ()),
	'Refractive': (lambda: oc.Refractive(AIR, GLASS), 'sphere', ('ref', 'wl', 'spec')),
	'RefractiveHomogenous': (lambda: oc.RefractiveHomogenous(1., 1.5), 'sphere', ('ref',)),
	'RefractiveAbsorbant': (lambda: oc.RefractiveAbsorbant(AIR, Mat(1.5 + 1e-7j)), 'sphere', ('ref', 'wl', 'spec')),
	'RefractiveAbsorbantHomogenous': (lambda: oc.RefractiveAbsorbantHomogenous(1., 1.5, attenuation_coefficient_2=.3),
		'sphere', ('ref',)),
	'RefractiveTransmissiveHomogenous': (lambda: oc.RefractiveTransmissiveHomogenous(1., 1.5, [0., .3]), 'sphere', ('ref',)),
	'RefractiveScattering': (lambda: oc.RefractiveScattering(AIR, GLASS, 0., .5, 0., .5), 'sphere', ('ref', 'scat', 'wl')),
	'RefractiveScatteringHomogenous': (lambda: oc.RefractiveScatteringHomogenous(1., 1.5, 0., .5, 0., .5), 'sphere', ('ref', 'scat')),
	'RefractiveScatteringAbsorbant': (lambda: oc.RefractiveScatteringAbsorbant(AIR, GLASS, 0., .5, 0., .5,
		attenuation_coefficient_2=.3), 'sphere', ('ref', 'scat', 'wl')),
	'RoughRefractive': (lambda: oc.RoughRefractive(AIR, GLASS, alpha=.2), 'sphere', ('ref', 'wl', 'spec')),
	'RoughRefractiveHomogenous': (lambda: oc.RoughRefractiveHomogenous(1., 1.5, alpha=.2), 'sphere', ('ref',)),
	'Refractor': (lambda: Refractor((Medium(1.), Medium(1.5, attenuation=.3)), Rough(.2)), 'sphere', ('ref', 'spec')),
	'Refractor (smooth, scattering)': (lambda: Refractor((1., Medium(1.5, scattering=HenyeyGreenstein(.5, .5)))),
		'sphere', ('ref', 'scat')),
	'LambertianAbsorbant': (lambda: oc.LambertianAbsorbant(.2, .3), 'sphere', ()),
	'PeriodicBoundary': (lambda: oc.PeriodicBoundary(2.), 'wall', ()),
	'Periodic': (lambda: Periodic(2., Medium(1., attenuation=.3, scattering=HenyeyGreenstein(.3, .5))), 'wall', ('scat',)),
	'Reflector (medium)': (lambda: oc.Reflector(.2, rf.Diffuse(), medium=Medium(1., attenuation=.3)), 'sphere', ()),
	'AbsorbantPeriodicBoundary': (lambda: oc.AbsorbantPeriodicBoundary(2., .3), 'wall', ()),
	'ScatteringPeriodicBoundary': (lambda: oc.ScatteringPeriodicBoundary(2., .3, .5), 'wall', ('scat',)),
	'ScatteringAbsorbantPeriodicBoundary': (lambda: oc.ScatteringAbsorbantPeriodicBoundary(2., .3, .5, .2), 'wall', ('scat',)),
	'BiFacial': (lambda: oc.BiFacial(oc.LambertianReceiver(.3), oc.ReflectiveReceiver(.1)), 'plate', ()),
}
# Optics classes not traced on their own: building blocks (no optical function of their own) and
# the backward tracing wrappers (tests/test_backward.py), which wrap each surface's optics apart.
NOT_MODELS = {'OpticsCallable', 'Absorbant', 'Scattering', '_GeometrySubset', 'AdjointOptics', 'AdjointGroup', '_LightOptics'}
PARTS = {rf.Constant, rf.Angular, rf.AngularSpectral, rf.Spectral, rf.FresnelConductor, rf.Specular, rf.Diffuse,
	rf.SpecularDiffuse, rf.SemiDiffuse, rf.SlopeError, brdf.BRDFTable, brdf.BSDFTable, brdf.CookTorranceBRDF,
	brdf.MERLSampler}
NOT_PARTS = {'AdjointSemiDiffuse', 'AdjointSpecularDiffuse'} # backward tracing (tests/test_backward.py)
ACCOUNTANTS = ['Absorber', 'Attenuator', 'Receptor', 'Scatterer', 'HyperspectralAbsorber', 'HyperspectralAttenuator',
	'Spectral', 'Location', 'Directional', 'Normal']

def tracer_classes():
	classes = {}
	for m in pkgutil.walk_packages(tracer.__path__, 'tracer.'):
		try:
			mod = importlib.import_module(m.name)
		except Exception: # modules that do not import (Python 2, missing Qt): nothing to trace
			continue
		for name, cls in inspect.getmembers(mod, inspect.isclass):
			if cls.__module__ == mod.__name__:
				classes[cls] = name
	return classes

def accountants_for(model, rays):
	"""The accountants that can record this model's hits with these rays (see accounted())."""
	names = ['Receptor', 'Scatterer', 'Location', 'Directional', 'Normal']
	if not isinstance(model, oc.no_absorption_accountant):
		names.append('Absorber')
	if isinstance(model, oc.Absorbant):
		names += ['Attenuator', 'HyperspectralAttenuator']
	if 'wl' in rays:
		names.append('Spectral')
	if 'spec' in rays and not isinstance(model, oc.no_absorption_accountant):
		names.append('HyperspectralAbsorber')
	return names

def make_rays(kind, n=3000, seed=4, target=N.zeros(3), scat=False):
	"""
	Rays from above, towards a disc of radius 0.8 around target; kind: '' (plain), 'wl', 'spec'; with
	a complex refractive index of the medium, and a scattering coefficient (0) if scat.
	"""
	rng = N.random.default_rng(seed)
	v = N.vstack((rng.uniform(-.8, .8, (2, n)), N.full(n, 3.))) + target[:,None]
	d = N.vstack((rng.normal(0., .2, (2, n)), -N.ones(n)))
	d /= N.linalg.norm(d, axis=0)
	b = RayBundle(v, d, energy=N.ones(n), ref_index=N.ones(n, dtype=complex))
	if scat:
		b._create_property('scat_coeff', N.zeros(n))
	if kind == 'wl':
		b._create_property('wavelengths', rng.uniform(410e-9, 690e-9, n))
	elif kind == 'spec':
		make_hyperspectral(b, WL, N.r_[1., 1.5, 2., 1.2])
	return b

def reset(asm):
	for s in asm.get_surfaces():
		opt = s.get_optics_manager()
		for o in (opt, getattr(opt, 'front', None), getattr(opt, 'back', None)):
			if hasattr(o, 'reset'):
				o.reset()

def records(asm):
	out = []
	for s in asm.get_surfaces():
		opt = s.get_optics_manager()
		if hasattr(opt, 'get_all_hits'):
			out.append(opt.get_all_hits())
		else:
			out.append([getattr(opt, side).get_all_hits() for side in ('front', 'back') if hasattr(getattr(opt, side, None), 'get_all_hits')])
	return out

def trace(asm, bundle, reps=6, seed=5, **kw):
	reset(asm)
	N.random.seed(seed)
	if HAVE_CUPY:
		cupy.random.seed(seed)
	e = TracerEngine(asm, loglevel=logging.NOTSET)
	e.ray_tracer(bundle, reps=reps, min_energy=1e-9, tree=True, accel=True, **kw)
	return e.tree, records(asm)

def flatten(rec):
	"""The arrays of a records() list, in order."""
	if isinstance(rec, (list, tuple)):
		return [a for r in rec for a in flatten(r)]
	if isinstance(rec, dict):
		return [a for k in sorted(rec) for a in flatten(rec[k])]
	return [N.asarray(rec)]

def tree_arrays(tree):
	out = []
	for level in range(tree.num_bunds()):
		b = tree[level]
		out += [b.get_vertices(), b.get_directions(), b.get_energy()] + ([b.get_parents()] if level else [])
		if b.has_property('spectra') and b.get_spectra() is not None:
			out.append(b.get_spectra())
	return out

class CoverageCase(unittest.TestCase):
	def assert_identical(self, ref, got, msg):
		self.assertEqual(ref[0].num_bunds(), got[0].num_bunds(), msg)
		for k, (a, b) in enumerate(zip(tree_arrays(ref[0]) + flatten(ref[1]), tree_arrays(got[0]) + flatten(got[1]))):
			N.testing.assert_array_equal(b, a, err_msg='%s, array %i' % (msg, k))

class TestAllListed(unittest.TestCase):
	def test_all_listed(self):
		"""Every geometry manager, optical model and Reflector part of Tracer is covered below."""
		classes = tracer_classes()
		gms = {c for c in classes if issubclass(c, GeometryManager) and c not in (GeometryManager,)
			and not inspect.isabstract(c) and c.__name__ != 'QuadricGM'}
		self.assertEqual(gms - set(GEOMETRIES), set(), 'geometries not covered')
		models = {n for c, n in classes.items() if c.__module__.startswith('tracer') and not issubclass(c, (oc.AccountedOptics,
			oc.Accountant, GeometryManager)) and '__call__' in dir(c) and c.__call__ is not object.__call__
			and list(inspect.signature(c.__call__).parameters)[:4] == ['self', 'geometry', 'rays', 'selector']}
		covered = {k.split(' ')[0] for k in OPTICS} | NOT_MODELS
		self.assertEqual(models - covered, set(), 'optical models not covered')
		parts = {n for c, n in classes.items() if c.__module__ in ('tracer.reflectance', 'tracer.brdf')
			and any(hasattr(c, m) for m in ('reflected_fraction', 'sample', 'perturb'))}
		self.assertEqual(parts - {c.__name__ for c in PARTS} - NOT_PARTS, set(), 'Reflector parts not covered')
		used = set()
		for factory, _, _ in OPTICS.values():
			m = factory()
			if isinstance(m, oc.Reflector):
				used |= {type(p) for p in (m.absorptance, m.distribution, m.normals)}
				used |= {type(getattr(m.distribution, a, None)) for a in ('table', 'reflection', 'transmission')}
		self.assertEqual(PARTS - used, set(), 'Reflector parts not traced')
		accs = {a().shorthand for a in oc.accountants}
		self.assertEqual(accs, set(ACCOUNTANTS))
		traced = set()
		for factory, _, rays in OPTICS.values():
			for kind in ('',) + tuple(r for r in rays if r in ('wl', 'spec')):
				traced |= set(accountants_for(factory(), kind))
		self.assertEqual(set(ACCOUNTANTS) - traced, set(), 'accountants not traced')

def geometry_scene(seed=0):
	"""
	Three surfaces of each finite geometry (sizes 0.7 to 1.3) sharing one specular receiver, one more
	with optics of its own, the angular-range and off-axis variants, inside a box of the infinite
	geometries (and specular walls).
	"""
	rng = N.random.default_rng(seed)
	shared = oc.accounted(oc.Reflective(.15), 'Location', 'Absorber', 'Directional', 'Normal', 'Receptor', 'Scatterer')
	objs = []
	# Ceiling: an infinite FiniteFlatGM (no aperture), facing down
	objs.append(AssembledObject(Surface(FiniteFlatGM(), oc.ReflectiveReceiver(.05)),
		transform=generate_transform(N.r_[1., 0., 0.], N.pi, N.c_[[0., 0., 6.]])))
	walls = [(N.r_[0., 1., 0.], N.pi/2., N.r_[-6., 0., 0.]),
		(N.r_[0., 1., 0.], -N.pi/2., N.r_[6., 0., 0.]), (N.r_[1., 0., 0.], -N.pi/2., N.r_[0., -6., 0.]),
		(N.r_[1., 0., 0.], N.pi/2., N.r_[0., 6., 0.])]
	for axis, ang, loc in walls:
		objs.append(AssembledObject(Surface(RectPlateGM(12., 12.), oc.Reflective(.05)),
			bounds=BoundaryBox([[-6., -6., -1e-3], [6., 6., 1e-3]]), transform=generate_transform(axis, ang, loc[:,None])))
	infinite = [FlatGeometryManager(), InfiniteCylinder(.6), InfiniteCone(.3), Paraboloid(.2, .3),
		ParabolicCylinder(.2), FlatQuadricSurfaceGM(.02, .03, .01, .05, -.05, 0.)]
	for k, gm in enumerate(infinite): # floor-like (below z = -5.5), each its own optics
		frame = generate_transform(N.r_[1., 0., 0.], 0., N.c_[[0., 0., -5.6 - .1*k]])
		if isinstance(gm, (InfiniteCylinder, InfiniteCone)):
			frame = generate_transform(N.r_[1., 0., 0.], N.pi/2., N.c_[[-4. + k, 0., -5.]])
		objs.append(AssembledObject(Surface(gm, oc.ReflectiveReceiver(.3)), transform=frame))
	finite = [f for c, f in GEOMETRIES.items() if f is not None] + VARIANTS
	for f in finite:
		for k in range(4):
			s = rng.uniform(.7, 1.3)
			axis = rng.normal(size=3)
			frame = generate_transform(axis/N.linalg.norm(axis), rng.uniform(0., N.pi), rng.uniform(-4., 4., (3, 1)))
			opt = oc.copy_optical_manager(shared) if k < 3 else oc.ReflectiveReceiver(.25)
			objs.append(AssembledObject(Surface(f(s), opt), bounds=BoundaryBox([[-1.1*s]*3, [1.1*s]*3]), transform=frame))
	return Assembly(objects=objs)

def geometry_rays(n=6000, seed=1):
	rng = N.random.default_rng(seed)
	v = rng.uniform(-4.5, 4.5, (3, n))
	d = rng.normal(size=(3, n))
	d /= N.linalg.norm(d, axis=0)
	return RayBundle(v, d, energy=N.ones(n))

class TestGeometries(CoverageCase):
	def test_geometries(self):
		"""Each geometry, shared optics and its own, NumPy and Warp: identical trees and records."""
		asm = geometry_scene()
		ref = trace(asm, geometry_rays(), reps=10, group_optics=False)
		self.assertGreater(ref[0].num_bunds(), 6)
		hit = set()
		for s, r in zip(asm.get_surfaces(), ref[1]):
			if len(r) and len(r[0]):
				hit.add(type(s.get_geometry_manager()))
		self.assertEqual(set(GEOMETRIES) - hit, set(), 'geometries never hit')
		if DEVICES: # every geometry of the library, variants included, is compiled by the Warp kernel
			from tracer.warp_backend import _encode
			left = [type(s.get_geometry_manager()).__name__ for s in asm.get_surfaces()
				if _encode(s.get_geometry_manager(), s._temp_frame) is None]
			self.assertEqual(left, [], 'not compiled')
		self.assert_identical(ref, trace(asm, geometry_rays(), reps=10), 'numpy grouped')
		for dev in DEVICES:
			self.assert_identical(ref, trace(asm, geometry_rays(), reps=10, backend='warp', device=dev), 'warp ' + dev)

def optics_scene(factory, target, accs):
	"""
	The target (sphere, horizontal plate or periodic wall) with the model and the accountants, and
	a second surface sharing the model, out of reach of the rays: the grouped path processes the
	target's hits alone, in the same order as the reference, so that even stochastic optics draw the
	same numbers.
	"""
	model = factory()
	def opt():
		if isinstance(model, oc.BiFacial):
			return factory() # accountants inside
		return oc.accounted(model, *accs) if accs else model
	if target == 'sphere':
		gm, bounds = lambda: SphericalGM(1.), lambda: BoundaryBox([[-1.]*3, [1.]*3])
		frame = N.eye(4)
	elif target == 'plate':
		gm, bounds = lambda: RectPlateGM(2., 2.), lambda: BoundaryBox([[-1., -1., -1e-3], [1., 1., 1e-3]])
		frame = N.eye(4)
	else: # periodic wall: plane x = 1 (period 2), facing -x, crossed by rays going +x
		gm, bounds = lambda: RectPlateGM(4., 4.), lambda: BoundaryBox([[-2., -2., -1e-3], [2., 2., 1e-3]])
		frame = generate_transform(N.r_[0., 1., 0.], -N.pi/2., N.c_[[1., 0., 0.]])
	far = frame.copy()
	far[:3,3] += N.r_[1e4, 0., 0.]
	objs = [AssembledObject(Surface(gm(), opt()), bounds=bounds(), transform=frame),
		AssembledObject(Surface(gm(), opt()), bounds=bounds(), transform=far)] # bounds: one each (moved in place)
	return Assembly(objects=objs), model

def wall_rays(kind, n=3000, seed=4, scat=False):
	b = make_rays(kind, n, seed, scat=scat)
	d = b.get_directions()
	d[:] = N.vstack((N.ones(n), d[0], d[1]))/N.linalg.norm(d, axis=0) # towards +x
	v = b.get_vertices()
	v[:] = N.vstack((N.full(n, -1.), v[0], v[1] - 3.))
	return b

class TestOptics(CoverageCase):
	def runs(self):
		for name, (factory, target, needs) in OPTICS.items():
			scat = 'scat' in needs
			for kind in ('',) + tuple(r for r in needs if r in ('wl', 'spec')):
				accs = accountants_for(factory(), kind)
				rays = (lambda kind=kind: wall_rays(kind, scat=scat)) if target == 'wall' else \
					(lambda kind=kind: make_rays(kind, scat=scat))
				yield name, kind, target, factory, accs, rays

	def test_optics_and_accountants(self):
		"""Each model with each compatible ray kind and all its accountants: identical on every path."""
		for name, kind, target, factory, accs, rays in self.runs():
			with self.subTest(optics=name, rays=kind or 'plain'):
				asm, model = optics_scene(factory, target, accs)
				try:
					ref = trace(asm, rays(), group_optics=False)
				except Exception as err:
					if kind == '' and needs_wavelengths(err):
						continue # model needs wavelengths: traced with them below
					raise
				self.assertGreater(ref[0].num_bunds(), 1)
				self.assert_identical(ref, trace(asm, rays()), 'numpy grouped')
				for dev in DEVICES:
					self.assert_identical(ref, trace(asm, rays(), backend='warp', device=dev), 'warp ' + dev)

	@unittest.skipUnless(HAVE_CUPY and 'cuda:0' in DEVICES, 'needs CuPy and a CUDA GPU')
	def test_optics_on_gpu(self):
		"""
		optics_device='cuda': models whose parts all run on the GPU give the CPU values within rounding
		(deterministic) or the same first-bounce energies and hit points (stochastic); others run on
		the CPU, identically.
		"""
		for name, kind, target, factory, accs, rays in self.runs():
			with self.subTest(optics=name, rays=kind or 'plain'):
				asm, model = optics_scene(factory, target, accs)
				try:
					ref = trace(asm, rays(), backend='warp', device='cuda:0')
				except Exception as err:
					if kind == '' and needs_wavelengths(err):
						continue
					raise
				saved, TracerEngine.optics_gpu_min = TracerEngine.optics_gpu_min, 0 # few rays: GPU anyway
				try:
					got = trace(asm, rays(), backend='warp', device='cuda:0', optics_device='cuda')
				finally:
					TracerEngine.optics_gpu_min = saved
				if not gpu_model(model, kind):
					self.assert_identical(ref, got, 'CPU fallback')
					continue
				again = trace(asm, rays(), seed=6, backend='warp', device='cuda:0')
				deterministic = all(N.array_equal(a, b) for a, b in zip(tree_arrays(ref[0]), tree_arrays(again[0])))
				if deterministic:
					self.assertEqual(ref[0].num_bunds(), got[0].num_bunds())
					for a, b in zip(tree_arrays(ref[0]) + flatten(ref[1]), tree_arrays(got[0]) + flatten(got[1])):
						N.testing.assert_allclose(b, a, rtol=1e-11, atol=1e-13)
				elif random_weights(model):
					# microfacet sampling: weights depend on the draws, zero-weight rays are dropped.
					# The first-bounce energy agrees statistically.
					a, b = ref[0][1].get_energy(), got[0][1].get_energy()
					na, nb = len(ref[0][0].get_energy()), len(got[0][0].get_energy())
					ea, eb = N.zeros(na), N.zeros(nb)
					ea[:len(a)], eb[:len(b)] = a, b
					sigma = N.hypot(ea.std()*N.sqrt(na), eb.std()*N.sqrt(nb))
					self.assertLess(abs(a.sum() - b.sum()), 5.*sigma + 1e-12)
				else:
					a, b = ref[0][1], got[0][1]
					N.testing.assert_array_equal(b.get_vertices(), a.get_vertices())
					N.testing.assert_allclose(b.get_energy(), a.get_energy(), rtol=1e-11, atol=1e-13)

@unittest.skipUnless(HAVE_CUPY, 'needs CuPy and a CUDA GPU')
class TestGeometryOnGPUArrays(unittest.TestCase):
	"""
	The geometries' own methods (used outside the Warp kernel: emitters, sensors, NEE) on CuPy
	arrays: the CPU values for local intersections, normals and apertures; samples on the surface.
	"""
	def test_geometries(self):
		rng = N.random.default_rng(0)
		n = 20000
		for cls, factory in GEOMETRIES.items():
			if factory is None:
				continue
			with self.subTest(geometry=cls.__name__):
				gm = factory(1.)
				gm._working_frame = N.eye(4)
				v = rng.uniform(-1., 1., (3, n))
				d = rng.normal(size=(3, n))
				d /= N.sqrt((d**2).sum(axis=0))
				t = gm._intersect_local(v, d)
				t_gpu = cupy.asnumpy(gm._intersect_local(cupy.asarray(v), cupy.asarray(d)))
				hit = N.isfinite(t)
				N.testing.assert_array_equal(N.isfinite(t_gpu), hit)
				N.testing.assert_allclose(t_gpu[hit], t[hit], rtol=1e-12, atol=1e-14)
				p = v[:,hit] + t[hit]*d[:,hit]
				N.testing.assert_allclose(cupy.asnumpy(gm._outward_normals(cupy.asarray(p))), gm._outward_normals(p),
					rtol=1e-12, atol=1e-14)
				N.testing.assert_array_equal(cupy.asnumpy(gm._on_surface(cupy.asarray(p))), gm._on_surface(p))
				points, normals, area = gm.sample(5000, xp=cupy) # every bounded geometry
				self.assertIsInstance(points, cupy.ndarray)
				points = cupy.asnumpy(points)
				self.assertTrue(gm._on_surface(points).all())
				N.testing.assert_allclose((cupy.asnumpy(normals)**2).sum(axis=0), 1.)
				self.assertEqual(area, gm.area())
				points, normals, weights = gm.sample_weighted(5000, xp=cupy) # importance on a covering
				self.assertIsInstance(weights, cupy.ndarray)
				points, weights = cupy.asnumpy(points), cupy.asnumpy(weights)
				N.testing.assert_array_equal(weights > 0., gm._in_surface(points))
				on = weights > 0.
				N.testing.assert_allclose(cupy.asnumpy(gm.density(cupy.asarray(points[:,on])))*weights[on], 1., rtol=1e-9)

def gpu_model(model, kind):
	"""True if optics_device='cuda' evaluates this model on the GPU for these rays."""
	if isinstance(model, Refractor):
		return oc.shared_optics(model) is not None and model.single_ray
	return isinstance(model, oc.Reflector) and oc.shared_optics(model) is not None and \
		(kind != 'spec' or not getattr(model.distribution, 'spectral', False)) and \
		all(type(p) in oc.Reflector.device_parts for p in (model.absorptance, model.distribution, model.normals))

def random_weights(model):
	"""True if the outgoing weights depend on the random draws (GGX microfacet sampling)."""
	return isinstance(model, Refractor) and isinstance(model.interface, Rough) or \
		isinstance(getattr(model, 'distribution', None), (oc.CookTorranceBRDF, oc.BRDFTable, oc.BSDFTable, brdf.MERLSampler))

def needs_wavelengths(err):
	return 'wavelength' in str(err).lower()

if __name__ == '__main__':
	unittest.main()
