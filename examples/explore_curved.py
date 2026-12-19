"""
Interactive test case for Renderer.explore() with curved and triangulated surfaces.

	cd /home/ael/Tracer/.claude/worktrees/viewer-picking
	/home/ael/Tracer/.venv/bin/python examples/explore_curved.py

Two set-ups traced together:
- A parabolic dish (2 m diameter, 1.2 m focal length) under a sun beam (1000 W/m2, 4.65 mrad
  pillbox) concentrates into a cavity receiver at its focus: a cylinder wall, a spherical dome
  (a cut sphere) closing its top, and an annular round plate as a lip around the aperture.
- The Stanford bunny (948 triangles, each with its own receiver) on a floor plate, under a
  slanted beam: it casts a shadow on the floor. The bunny is downloaded once into
  ~/.cache/tracer/meshes (Stanford 3D Scanning Repository, Stanford University Computer
  Graphics Laboratory).

In the viewer (Tab: select mode), pick a surface and show its flux map; the panel's
Resolution rows change the bins along each direction of the geometry (dish: radius x angle,
cylinder: height x angle, dome: theta x phi, lip: radius x angle, floor: x x y; triangles: one
number, 2 = one value per triangle), also from the right-click menu (finer / coarser in a
direction), and the spacing of the nodes along each direction (uniform, cosine, finer at
the start or the end, or custom positions). Groups 1-5: cavity, dish, bunny, floor,
bunny + floor.

	--screenshot FILE   save a picture instead of opening the viewer
	--save FILE         save the traced simulation; --load FILE opens it without tracing
	                    (also: python -m tracer.CoIn_rendering.explore FILE)
	--export FILE       write the scene with its results to a 3D file (.vtm for ParaView,
	                    .glb, .ply, .obj, .stl) instead of opening the viewer; the viewer
	                    exports what it shows from the Scene section (Export 3D...)
	--rays N            number of rays per beam (default 60000, about 20 s)
	--no-accel          trace without the Kd-tree acceleration (used by default, so that its
	                    cells can be shown from the panel's Scene section)
	--spectral          polychromatic sun (5778 K blackbody, 300-2500 nm, one wavelength per
	                    ray) on spectral optics: a dish mirror absorbing the UV, a green specular
	                    coating on the bunny; the Analysis tab (Spectrum) plots the spectra of the
	                    selected surfaces or cells (Ctrl+click, Ctrl+drag in select mode)
	All optics record the incident directions of their hits (Directional optics): the
	Analysis tab (Directions) shows where the absorbed light came from and can keep only some
	directions in the spectra and fluxmaps.
	--polychromatic     every ray carries the sun's spectrum (5778 K blackbody, 45 nodes
	                    from 300 to 2500 nm, piecewise linear) on polychromatic optics: a grey
	                    dish mirror, a selective absorber in the cavity, green paint on the
	                    bunny, white paint on the floor; the Analysis tab shows the exact
	                    spectra of cells, piecewise linear between the nodes
"""
import argparse
import logging
import time

import numpy as N

from tracer.assembly import Assembly
from tracer.boundary_shape import BoundaryBox, BoundaryPlane
from tracer.cylinder import FiniteCylinder
from tracer.flat_surface import RectPlateGM, RoundPlateGM
from tracer.models.triangulated_surface import TriangulatedSurface, stanford_bunny
from tracer.object import AssembledObject
from tracer.paraboloid import ParabolicDishGM
from tracer.ray_bundle import RayBundle
from tracer.sources import disk_bundle
from tracer.spatial_geometry import rotx, translate
from tracer.sphere_surface import CutSphereGM
from tracer.surface import Surface
from tracer.tracer_engine import TracerEngine
import tracer.optics_callables as oc
from tracer.sources import make_hyperspectral
from tracer.CoIn_rendering.rendering import Renderer

# Spectral optics (--spectral): wavelengths in metres, as in Tracer.
NM = 1e-9
MIRROR = (N.r_[300., 350., 400., 450., 600., 1000., 2500.]*NM, N.r_[.65, .35, .12, .06, .04, .03, .02])
GREEN = (N.r_[300., 450., 500., 550., 600., 650., 2500.]*NM, N.r_[.9, .85, .35, .1, .4, .85, .9])

# Polychromatic absorptances (--polychromatic): wavelengths (m), absorptance at them.
SELECTIVE = (N.r_[300., 1000., 1500., 2000., 2500.]*NM, N.r_[.95, .93, .5, .15, .08])
GREEN_PAINT = (N.r_[300., 450., 500., 550., 600., 650., 2500.]*NM, N.r_[.9, .85, .4, .15, .45, .85, .9])
WHITE_PAINT = (N.r_[300., 400., 450., 1500., 2000., 2500.]*NM, N.r_[.9, .3, .12, .12, .5, .8])
GREY = (N.r_[300., 2500.]*NM, N.r_[.5, .5])

def paint(table):
	"""Lambertian polychromatic receiver absorbing table = (wavelengths, absorptances), at any incidence."""
	wl, a = table
	return oc.Lambertian_directional_axisymmetric_piecewise_spectralDirectionalHyperspectralAbsorberReceiver(
		N.repeat([0., N.pi/2.], len(wl)), N.tile(a, 2), N.tile(wl, 2))

def lambertian(absorptance, spectral, table=None):
	if spectral == 'polychromatic':
		return paint(table if table is not None else (GREY[0], N.r_[absorptance, absorptance]))
	return oc.LambertianDirectionalSpectralReceiver(absorptance) if spectral else oc.LambertianDirectionalReceiver(absorptance)

def dish_and_cavity(focal_length=1.2, diameter=2., cavity_d=.3, cavity_h=.3, spectral=False):
	"""Parabolic dish at the origin (axis +z) and a cavity receiver with its aperture at the focus."""
	R = diameter/2.
	depth = R**2/(4.*focal_length)
	if spectral == 'polychromatic':
		mirror = oc.ReflectiveDirectionalHyperspectralAbsorberReceiver(.05)
	elif spectral:
		mirror = oc.Reflective_spectralDirectionalSpectralReceiver(MIRROR[1], MIRROR[0])
	else:
		mirror = oc.ReflectiveDirectionalReceiver(.05)
	dish = AssembledObject(surfs=[Surface(ParabolicDishGM(diameter, focal_length), mirror,
		name='dish')], bounds=[BoundaryBox([[-R, -R, -.01], [R, R, depth + .01]])], name='dish')
	f = focal_length
	wall = Surface(FiniteCylinder(cavity_d, cavity_h), lambertian(.85, spectral, SELECTIVE),
		location=N.r_[0., 0., f + cavity_h/2.], name='wall')
	top = f + cavity_h
	# The bounding volume is placed with the surface's frame: the plane z = 0 of the sphere
	# keeps its upper half.
	dome = Surface(CutSphereGM(cavity_d/2., BoundaryPlane()), lambertian(.85, spectral, SELECTIVE),
		location=N.r_[0., 0., top], name='dome')
	lip = Surface(RoundPlateGM(cavity_d, cavity_d/2.), lambertian(.5, spectral), location=N.r_[0., 0., f],
		rotation=rotx(N.pi)[:3, :3], name='lip')
	cavity = AssembledObject(surfs=[wall, dome, lip], name='cavity', bounds=[BoundaryBox(
		[[-cavity_d, -cavity_d, f - .01], [cavity_d, cavity_d, top + cavity_d/2. + .01]])])
	return dish, cavity

def bunny_on_floor(x0=3.5, scale=4., level=4, spectral=False):
	"""The Stanford bunny standing on a floor plate centred at (x0, 0, 0)."""
	v, f = stanford_bunny(level)
	v = v*scale
	v[:, 1] -= v[:, 1].min() # base on y = 0; y up, turned to z up below
	v[:, [0, 2]] -= v[:, [0, 2]].mean(axis=0)
	if spectral == 'polychromatic':
		coat = paint(GREEN_PAINT)
	elif spectral:
		coat = oc.Reflective_spectralDirectionalSpectralReceiver(GREEN[1], GREEN[0])
	else:
		coat = oc.LambertianDirectionalReceiver(.7)
	bunny = TriangulatedSurface(v, f, coat, transform=N.dot(translate(x0, 0., 0.), rotx(N.pi/2)),
		copy_optics=True, name='bunny')
	bunny.add_boundary(BoundaryBox([v.min(axis=0) - .01, v.max(axis=0) + .01])) # in the bunny's frame
	floor = AssembledObject(surfs=[Surface(RectPlateGM(1.6, 1.6), lambertian(.9, spectral, WHITE_PAINT), name='floor')],
		bounds=[BoundaryBox([[-.8, -.8, -.01], [.8, .8, .01]])], transform=translate(x0, 0., 0.), name='floor')
	return bunny, floor

def blackbody_wavelengths(n, T=5778., lo=300*NM, hi=2500*NM):
	"""n wavelengths (m) drawn from Planck's spectral radiance at T between lo and hi."""
	from ray_trace_utils.electromagnetics import Planck
	wl = N.linspace(lo, hi, 2001)
	cdf = N.r_[0., N.cumsum((Planck(wl[1:], T) + Planck(wl[:-1], T))/2.*N.diff(wl))]
	return N.interp(N.random.uniform(0., cdf[-1], n), cdf, wl)

def beams(n, focal_length=1.2, diameter=2., x0=3.5, flux=1000., spectral=False):
	"""Sun beam over the dish and a slanted beam over the bunny, as one bundle."""
	sun = disk_bundle(n, N.c_[[0., 0., focal_length + 1.]], N.r_[0., 0., -1.], diameter/2., 4.65e-3, flux=flux)
	side = 1.4
	d = N.r_[.45, .3, -1.]
	d /= N.linalg.norm(d)
	# Start 2 m up, so that the beam's footprint on z = 0 is the square.
	pos = N.vstack((N.random.uniform(-side/2., side/2., (2, n)), N.zeros(n))) - N.outer(d, 2./abs(d[2]))
	pos[0] += x0
	dirs = N.tile(d[:, None], (1, n))
	energy = N.full(n, flux*side**2*abs(d[2])/n)
	v = N.hstack((sun.get_vertices(), pos))
	energy = N.r_[sun.get_energy(), energy]
	if spectral == 'polychromatic':
		# Every ray carries the sun's spectrum, scaled to its energy (W per metre of wavelength).
		from ray_trace_utils.electromagnetics import Planck
		wl = N.linspace(300*NM, 2500*NM, 45)
		shape = Planck(wl, 5778.)
		shape /= N.trapezoid(shape, wl)
		b = RayBundle(v, N.hstack((sun.get_directions(), dirs)), energy=energy, ref_index=N.ones(v.shape[1]))
		make_hyperspectral(b, wl, N.outer(shape, energy))
		return b
	kw = dict(wavelengths=blackbody_wavelengths(v.shape[1])) if spectral else {}
	return RayBundle(v, N.hstack((sun.get_directions(), dirs)), energy=energy, ref_index=N.ones(v.shape[1]), **kw)

def main():
	p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
	p.add_argument('--screenshot')
	p.add_argument('--save', metavar='FILE', help='save the traced simulation (open it again with --load, or '
		'python -m tracer.CoIn_rendering.explore FILE)')
	p.add_argument('--load', metavar='FILE', help='open a simulation saved with --save instead of tracing')
	p.add_argument('--export', help='3D file of the scene and its results (.vtm, .glb, .ply, .obj, .stl)')
	p.add_argument('--rays', type=int, default=60000)
	p.add_argument('--level', type=int, default=4, help='bunny level: 4 (948 triangles) or 3 (3851)')
	p.add_argument('--no-accel', dest='accel', action='store_false',
		help='trace without the Kd-tree (its cells cannot be shown then)')
	g = p.add_mutually_exclusive_group()
	g.add_argument('--spectral', dest='spectra', action='store_const', const=True,
		help='one wavelength per ray, from the sun spectrum, on spectral optics (Analysis tab)')
	g.add_argument('--polychromatic', dest='spectra', action='store_const', const='polychromatic',
		help='a spectrum per ray on polychromatic optics (Analysis tab, exact spectra)')
	args = p.parse_args()
	logging.disable(logging.WARNING)
	N.random.seed(1)

	if args.load:
		from ray_trace_utils.simulation_data_io import load_simulation
		t = time.time()
		sim = load_simulation(args.load)
		engine, groups = sim.engine, sim.groups
		print('loaded %s in %.1f s (saved with %s)' % (args.load, time.time() - t, sim.info))
	else:
		dish, cavity = dish_and_cavity(spectral=args.spectra)
		bunny, floor = bunny_on_floor(level=args.level, spectral=args.spectra)
		scene = Assembly(objects=[dish, cavity, bunny, floor])
		engine = TracerEngine(scene)
		print('tracing %i rays per beam ...' % args.rays)
		t = time.time()
		# The Kd-tree over the objects' boundary boxes (cells shown from the Exploration tab's Scene
		# section); --no-accel to trace without it.
		engine.ray_tracer(beams(args.rays, spectral=args.spectra), reps=20, min_energy=1e-9, tree=True, accel=args.accel)
		print('traced %i rays per beam in %.1f s' % (args.rays, time.time() - t))
		groups = {'cavity': [cavity], 'dish': [dish], 'bunny': [bunny], 'floor': [floor],
			'bunny + floor': [bunny, floor]}
	if args.save:
		from ray_trace_utils.simulation_data_io import save_simulation
		save_simulation(args.save, engine, groups=groups, info=dict(example='explore_curved', rays=args.rays,
			level=args.level, spectra=str(args.spectra)))
		print('saved to %s' % args.save)
	if args.export:
		from ray_trace_utils.scene_export import export_scene
		bands = None
		if args.spectra:
			from tracer.CoIn_rendering.spectral import Bands
			bands = Bands.even(300*NM, 2500*NM, 22, 'nm')
		ms = export_scene(args.export, engine, resolution=24, bands=bands)
		print('%i surface meshes written to %s' % (len(ms), args.export))
		return
	r = Renderer(engine, axes=True)
	kw = dict(groups=groups, resolution=24, rays=True, max_rays=300, label='Absorbed flux (W/m2)')
	if args.screenshot:
		ex = r.explorer(**kw)
		ex.select_group(4)
		r.set_camera(position=(1.5, -6.5, 3.5), target=(1.8, 0., .7))
		r.screenshot(args.screenshot, size=(1200, 700))
	else:
		r.explore(title='Tracer: curved and triangulated surfaces', size=(1300, 850), **kw)

if __name__ == '__main__':
	main()
