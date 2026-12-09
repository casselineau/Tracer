"""Backward trace driver."""
import numpy as N
from tracer.backward.wrappers import AdjointOptics, bare_optics
from tracer.backward.emitters import SurfaceEmitter
from tracer.backward.guiding import Guide

def backward_trace(engine, sensor, emitters, reps=100, min_energy=1e-10, accel=False, Kd_Tree=None,
		tree=False, guide=None, adjoint=True):
	"""
	Trace one batch of backward rays from a sensor and score the emitters they reach.

	The scene (engine's assembly) is traced as declared: during the trace, the optics of every
	surface are wrapped in AdjointOptics (emission scoring, adjoint correction, accountants
	bypassed) and restored afterwards.

	Arguments:
	engine - a TracerEngine of the scene.
	sensor - a sensor (e.g. SurfaceSensor) generating the backward rays.
	emitters - list of emitters (SurfaceEmitter of surfaces of the scene, DirectionalEmitter,
		EnvironmentEmitter).
	reps, min_energy, accel, Kd_Tree, tree - passed to TracerEngine.ray_tracer.
	guide - None, or alpha: probability of guiding the diffuse reflections of the Lambertian
		optics of the scene towards the guidable emitters (one-sample MIS, see
		tracer.backward.guiding), for optics that do not have a guide of their own.
	adjoint - apply the adjoint correction of angle-dependent optics (see AdjointOptics);
		False only to show its effect.

	Returns a tracer.backward.tally.Batch: flux (W) and irradiance per sensor bin, and the
	within-batch statistics. Several batches give the uncertainty, e.g. with
	ray_trace_utils.estimator.Estimator.
	"""
	bundle, tally, areas, shape = sensor.generate()
	surfaces = engine._asm.get_surfaces()
	by_surface = {}
	for e in emitters:
		if isinstance(e, SurfaceEmitter):
			if not any(e.surface is s for s in surfaces):
				raise ValueError('SurfaceEmitter surface is not part of the traced assembly')
			by_surface[id(e.surface)] = e
	at_infinity = [e for e in emitters if e.at_infinity]

	def escape(rays):
		if not at_infinity:
			return
		L = sum(e.radiance(rays.get_vertices(), rays.get_directions()) for e in at_infinity)
		tally.score(rays.get_sample_id(), rays.get_energy()*L)

	guided = []
	if guide is not None:
		g = Guide(emitters, guide)
		for s in surfaces:
			opts = [s.get_optics_manager()]
			if hasattr(opts[0], 'OpticsCallable_front'):
				opts = [opts[0].OpticsCallable_front, opts[0].OpticsCallable_back]
			for o in map(bare_optics, opts):
				if hasattr(o, '_diffuse_directions') and o.guide is None:
					o.guide = g
					guided.append(o)

	originals = [s._opt for s in surfaces]
	try:
		for s in surfaces:
			s._opt = AdjointOptics(s._opt, by_surface.get(id(s)), tally, adjoint)
		engine.ray_tracer(bundle, reps=reps, min_energy=min_energy, tree=tree, accel=accel,
			Kd_Tree=Kd_Tree, escape=escape)
	finally:
		for s, o in zip(surfaces, originals):
			s._opt = o
		for o in guided:
			o.guide = None
	return tally.batch(areas, shape)
