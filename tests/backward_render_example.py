"""
Colour rendering with backward tracing: a closed room with red and green side walls lit by a
ceiling lamp, traced with hyperspectral rays and converted to sRGB at the end.

Each batch gives a linear RGB image (Batch.rgb); the batches are averaged by an Estimator,
which also gives the uncertainty of each pixel and channel. Only the final mean is encoded for
display.

Run: python tests/backward_render_example.py [n_batches] [output.png]
"""
import sys
import time
import numpy as N
import tracer.optics_callables as oc
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.spatial_geometry import rotx, roty
from tracer.backward import SurfaceEmitter, PinholeCamera, backward_trace, encode, save_image
from ray_trace_utils.estimator import Estimator

wavelengths = N.linspace(380e-9, 780e-9, 41) # 10 nm steps resolve the colour matching functions

def diffuse(reflectance):
	"""Lambertian surface with a spectral reflectance (no angular dependence)."""
	absorptance = 1. - reflectance
	return oc.Lambertian_directional_axisymmetric_piecewise_spectral(N.r_[0., N.pi/2.],
		N.vstack([absorptance, absorptance]), wavelengths)

def room():
	white = .75*N.ones(len(wavelengths))
	red = .05 + .65/(1. + N.exp(-(wavelengths - 600e-9)/12e-9))
	green = .05 + .5*N.exp(-.5*((wavelengths - 535e-9)/30e-9)**2)
	def wall(location, rotation, reflectance):
		return Surface(RectPlateGM(2., 2.), diffuse(reflectance), location=N.array(location), rotation=rotation)
	walls = [
		wall((0., 0., 0.), N.eye(3), white), # floor
		wall((0., 0., 2.), rotx(N.pi)[:3,:3], white), # ceiling
		wall((0., 1., 1.), rotx(N.pi/2.)[:3,:3], white), # back
		wall((-1., 0., 1.), roty(N.pi/2.)[:3,:3], red), # left
		wall((1., 0., 1.), roty(-N.pi/2.)[:3,:3], green), # right
		]
	lamp = Surface(RectPlateGM(.6, .6), oc.LambertianReceiver(1.), location=N.r_[0., 0., 1.999])
	warm = 1./(1. + ((wavelengths - 560e-9)/250e-9)**2)
	emitter = SurfaceEmitter(lamp, radiance=20., side='back', spectrum=(wavelengths, warm))
	engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=walls + [lamp])]))
	return engine, [emitter]

def render(n_batches=16, resolution=(128, 128), spp=8):
	engine, emitters = room()
	camera = PinholeCamera(N.r_[0., -3.4, 1.], N.r_[0., 0., 1.], up=(0., 0., 1.), height_angle=.75,
		resolution=resolution, spp=spp, spectral_grid=wavelengths)
	est = Estimator(relative_CI=False)
	for _ in range(n_batches):
		batch = backward_trace(engine, camera, emitters, nee=True, roulette=.05)
		est.update(batch.rgb.ravel(), batch.n)
	W, H = resolution
	return est.mean.reshape(H, W, 3), est.get_CI().reshape(H, W, 3)

if __name__ == '__main__':
	n_batches = int(sys.argv[1]) if len(sys.argv) > 1 else 16
	filename = sys.argv[2] if len(sys.argv) > 2 else 'backward_render.png'
	t = time.time()
	rgb, ci = render(n_batches)
	print('%d batches in %.1f s; median relative CI of the green channel: %.3f'
		% (n_batches, time.time() - t, N.median(ci[..., 1]/N.maximum(rgb[..., 1], 1e-12))))
	# Exposure for the walls rather than the lamp.
	save_image(encode(rgb, exposure=N.percentile(rgb[..., 1], 97.)), filename)
	print('Saved', filename)
