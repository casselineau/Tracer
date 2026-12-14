"""
Backward (adjoint) ray tracing.

Rays start at a sensor (e.g. a receiver surface, or any area of interest) and follow light
paths in reverse through the unchanged scene; each time a path reaches an emitter, its
throughput times the emitter radiance is scored. Typical use:

	from tracer.backward import SurfaceSensor, SurfaceEmitter, DirectionalEmitter, backward_trace
	from ray_trace_utils.estimator import Estimator

	sensor = SurfaceSensor(receiver_surface, n_rays=100000, bins=(20, 20))
	emitters = [DirectionalEmitter(direction, irradiance=1000., half_angle=4.65e-3)]
	est = Estimator(relative_CI=False)
	for i in range(10):
		batch = backward_trace(engine, sensor, emitters, guide=0.5)
		est.update(batch.flux.ravel(), batch.n)

Emitters are declared once for both directions: each also gives forward source rays
(forward_bundle()).

Variance reduction: guide=alpha (one-sample MIS towards the emitters at diffuse reflections, no
extra rays) or nee=True (next-event estimation with MIS at every non-delta interaction, one shadow
ray per hit and light; needed for point emitters and collimated beams), and roulette= (Russian
roulette of weak paths).

Cameras (PinholeCamera, OrthographicCamera) render radiance images; with a spectral_grid they
render colour: Batch.rgb (linear sRGB, averaged over batches with uncertainties like any value),
then save_image(encode(mean_rgb), filename). See tracer.backward.color. For renders,
color_only=True keeps only the XYZ per pixel instead of the spectra (len(grid)/3 times less
memory for the result); keep the spectra for radiative transfer studies.

Spectral sensors (spectral_grid=) carry polychromatic throughputs (see tracer.spectral) and weight
emitters with a spectrum by it: Batch.spectral holds the spectral densities per bin. Monochromatic
sensors (wavelength=) give the spectral densities at one wavelength, with wavelength-dependent
optics evaluated there. Dispersive refraction also works with spectral sensors, in one pass:
smooth interfaces collapse each ray to one wavelength, rough ones (optics_callables.RoughRefractive)
keep the spectrum (see tracer.dispersion). Emitters and sensors should be in non-dispersive media
(the radiance factor (n_sensor/n)**2 uses the rays' ref_index).

Optics are seen by backward tracing through adapters (tracer.backward.bsdf): optics without one
are treated as delta (correct, no next-event estimation on them). New optics join with
register_adapter(optics_class, adapter_class).

Large images: render(engine, camera, emitters, n_batches, band_rows=...) traces the image in bands of
pixel rows (memory bounded by one band) and gives the mean and per-pixel standard error;
processes=k traces batches in k worker processes (also trace_batches() for any sensor).

Refraction: give sensors the ref_index of the medium they are in; emitter radiances are those in
the medium the rays reach them in, and scores are scaled by (n_sensor/n_emitter)**2.

Limitations: NEE shadow rays do not use the Kd-tree, and treat any
surface as opaque (light through transparent or refractive surfaces is still found by the paths).
"""
from tracer.backward.emitters import Emitter, SurfaceEmitter, DirectionalEmitter, PointEmitter, \
	EnvironmentEmitter, Target
from tracer.backward.sensors import SurfaceSensor, PinholeCamera, OrthographicCamera, save_image
from tracer.backward.tally import Tally, Batch
from tracer.backward.wrappers import AdjointOptics
from tracer.backward.guiding import Guide
from tracer.backward.trace import backward_trace
from tracer.backward.render import render, Render, trace_batches
from tracer.backward.bsdf import register as register_adapter
from tracer.backward.color import xyz_image, xyz_to_rgb, encode, srgb
