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
"""
from tracer.backward.emitters import Emitter, SurfaceEmitter, DirectionalEmitter, EnvironmentEmitter
from tracer.backward.sensors import SurfaceSensor
from tracer.backward.tally import Tally, Batch
from tracer.backward.wrappers import AdjointOptics
from tracer.backward.guiding import Guide
from tracer.backward.trace import backward_trace
