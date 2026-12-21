"""Backward trace driver."""
import warnings
import numpy as N
from tracer.backward.wrappers import AdjointOptics, bare_optics
from tracer.backward.emitters import SurfaceEmitter
from tracer.backward.guiding import Guide
from tracer.backward.nee import NEE
from tracer import dispersion
from tracer import qmc
from tracer.optics_callables import Scattering, BiFacial

MODES = ('exact', 'render')

def scene_media(surfaces):
	"""
	Whether the surfaces' optics include scattering media (optics_callables.Scattering), and the
	material callables of their dispersive optics (refractive indices depending on wavelength).
	"""
	scattering, materials = False, []
	for s in surfaces:
		o = bare_optics(s.get_optics_manager())
		opts = [o]
		if isinstance(o, BiFacial):
			opts = [bare_optics(o.OpticsCallable_front), bare_optics(o.OpticsCallable_back)]
		for o in opts:
			scattering |= isinstance(o, Scattering)
			media = getattr(o, 'media', None) # tracer.refraction.Refractor (and its presets)
			if media is not None:
				scattering |= any(m.scattering is not None for m in media)
				materials += [m.index for m in media if m.dispersive]
				continue
			mats = getattr(o, '_materials', None)
			if mats is not None and not hasattr(o, '_ref_idxs'):
				materials += [m for m in mats if dispersion.is_material(m)]
	return scattering, materials

def backward_trace(engine, sensor, emitters, reps=100, min_energy=1e-10, accel=False, Kd_Tree=None,
		tree=False, guide=None, nee=False, roulette=None, adjoint=True, caustics=None, photons=None,
		mode='exact', backend='numpy', device=None, group_optics=True, optics_device=None, quasi=None):
	"""
	Trace one batch of backward rays from a sensor and score the emitters they reach.

	The scene (engine's assembly) is traced as declared: during the trace, the optics of every
	surface are wrapped in AdjointOptics (emission scoring, adjoint correction, next-event
	estimation, accountants bypassed) and restored afterwards.

	Arguments:
	engine - a TracerEngine of the scene.
	sensor - a sensor (SurfaceSensor, PinholeCamera, OrthographicCamera) generating the rays.
	emitters - list of emitters (SurfaceEmitter of surfaces of the scene, DirectionalEmitter,
		PointEmitter, EnvironmentEmitter).
	reps, min_energy, accel, Kd_Tree, tree, backend, device - passed to TracerEngine.ray_tracer
		(also for the light tracing of caustics). With backend='warp', the shadow rays of nee and
		caustics use the trace's compiled closest-hit search too: same hits as with NumPy.
	group_optics, optics_device - passed to TracerEngine.ray_tracer. With group_optics (and accel),
		the surfaces sharing an optical function are processed together (see
		wrappers.AdjointOptics, groups): one next-event estimation for all their hits. The random
		numbers are then drawn in another order than surface by surface: the same estimate, other
		samples.
	guide - None, or alpha: probability of guiding the diffuse reflections of the Lambertian
		optics of the scene towards the guidable emitters (one-sample MIS, see
		tracer.backward.guiding), for optics that do not have a guide of their own.
	nee - next-event estimation with multiple importance sampling at the non-delta interactions
		and at surface sensors (see tracer.backward.nee): needed for delta emitters (points,
		collimated beams), and lower variance than guiding when paths bounce several times.
		Not combined with guide.
	roulette - None, or a fraction of the initial ray weight under which rays play Russian
		roulette (see wrappers.roulette): unbiased termination of weak paths instead of
		following them to min_energy.
	adjoint - apply the adjoint correction of angle-dependent optics (see AdjointOptics);
		False only to show its effect.
	caustics - None, or a number of light rays per surface or point emitter: caustics (lamp ->
		specular or refractive surfaces -> diffuse surface seen by the camera) are light traced from
		the emitters and connected to the camera, and dropped from the backward paths (see
		tracer.backward.caustics). Cameras only; the light-traced part of the image is in Batch.values
		but not in its within-batch statistics (use between-batch statistics).
	photons - rendering mode only, with caustics: None, or k: photons stored by the light tracing
		give the caustics seen through specular or refractive surfaces (k nearest photons per
		estimate). Biased (consistent): sharp caustic edges are blurred over the k-nearest radius and
		some of their light spills past them, which the batch statistics do not show.
	mode - 'exact' (default): unbiased estimators only, for measurements (radiative transfer, flux,
		radiance); the biased, visual-only options (photons) are refused. 'render': images, where
		appearance matters more than an exact expected value; the biased options are allowed, and
		with backend='warp' on a GPU the closest-hit search runs in single precision (each hit then
		computed in double precision, see TracerEngine.ray_tracer(single=True)). Recorded in Batch.mode.
	quasi - quasi-Monte Carlo draws for cameras in mode='render' (see tracer.qmc: the spp samples of
		each pixel stratified in the pixel position, diffuse directions, light choice and light
		samples, and roulette; unbiased pixel means, but the samples of a pixel are not independent:
		use between-batch statistics, render()). None (default): with mode='render', a camera and a
		power of two spp; False: never; True: required (refused otherwise). Exact mode: never.

	Returns a tracer.backward.tally.Batch: values (flux in W for surface sensors, radiance image
	for cameras) per bin, spectral values for spectral sensors, and the within-batch statistics.
	Several batches give the uncertainty, e.g. with ray_trace_utils.estimator.Estimator.
	"""
	sampler = _quasi_sampler(sensor, mode, quasi)
	with engine.fixed_scene(), qmc.active(sampler): # one compiled scene for the trace and its shadow rays
		return _backward_trace(engine, sensor, emitters, reps, min_energy, accel, Kd_Tree, tree, guide, nee, roulette,
			adjoint, caustics, photons, mode, backend, device, group_optics, optics_device)

def _after_optics(estimator):
	"""What ends a bounce: next-event estimation of its hits, and the next bounce's quasi-random draws."""
	if estimator is None and qmc._sampler is None:
		return None
	def after():
		if estimator is not None:
			estimator.flush()
		qmc.next_bounce()
	return after

def _quasi_sampler(sensor, mode, quasi):
	"""The quasi-Monte Carlo sampler of a trace (tracer.qmc), or None."""
	from tracer.backward.sensors import PinholeCamera
	spp = getattr(sensor, 'spp', 0)
	counts = getattr(sensor, 'spp_map', None)
	if counts is not None: # adaptive sampling: powers of two per pixel, the net of the largest
		counts = N.asarray(counts, dtype=int)
		spp = int(counts.max()) if counts.size and (counts > 0).all() and not (counts & (counts - 1)).any() else 0
	possible = mode == 'render' and isinstance(sensor, PinholeCamera) and spp > 0 and not spp & (spp - 1)
	if quasi and not possible:
		raise ValueError("quasi=True needs mode='render' and a camera with a power of two samples per pixel")
	if quasi is False or not possible:
		return None
	return qmc.Sampler(spp, N.random.randint(0, 2**62)) # (seeded by N.random: render(seed=) reproducible)

def _backward_trace(engine, sensor, emitters, reps, min_energy, accel, Kd_Tree, tree, guide, nee, roulette,
		adjoint, caustics, photons, mode, backend, device, group_optics, optics_device):
	if mode not in MODES:
		raise ValueError('mode: one of %s' % (MODES,))
	if mode == 'exact':
		biased = [k for k, v in (('photons', photons),) if v]
		if biased:
			raise ValueError('%s: biased, allowed with mode=\'render\' only' % ', '.join(biased))
	if nee and guide is not None:
		raise ValueError('Use either nee or guide')
	if not nee and any(e.delta for e in emitters):
		warnings.warn('Delta emitters (points, collimated beams) are only reached with nee=True')
	from tracer.tracer_engine import TracerEngine
	if backend == 'warp' and optics_device and TracerEngine.keep_rays_on_device and \
			getattr(sensor, 'on_device', lambda: False)():
		import cupy # the rays drawn on the GPU, where the trace keeps them (else moved to the host)
		with cupy.cuda.Device(int(optics_device.split(':')[1]) if ':' in optics_device else 0):
			start = sensor.generate(nee=nee, xp=cupy)
	else:
		start = sensor.generate(nee=nee)
	from tracer.array_module import xp_of
	start_xp = xp_of(start.bundle.get_vertices())
	tally = start.tally
	surfaces = engine._asm.get_surfaces()
	scattering, materials = scene_media(surfaces)
	if materials:
		tally.media = dispersion.Media(materials)
	if scattering and not start.bundle.has_property('scat_coeff'):
		# scattering media tell their sides apart by the rays' scattering coefficient
		start.bundle._create_property('scat_coeff', start_xp.zeros(start.bundle.get_num_rays()))
	by_surface = {}
	for e in emitters:
		if isinstance(e, SurfaceEmitter):
			if not any(e.surface is s for s in surfaces):
				raise ValueError('SurfaceEmitter surface is not part of the traced assembly')
			by_surface[id(e.surface)] = e
	at_infinity = [e for e in emitters if e.at_infinity and not e.delta]
	if accel and Kd_Tree is None:
		Kd_Tree = engine.build_kd_tree(accel) # one tree for all the traces and shadow rays of this call
	kd_tree = (lambda: Kd_Tree) if accel else None
	engine.compiled_hit = None # set by the traces below (backend='warp'), for the shadow rays
	if backend == 'warp' and accel and nee and start.vertex0 is not None:
		# shadow rays from the sensor, before any trace (the same compiled scene as the traces, see fixed_scene)
		engine.compiled_hit = engine.warp_closest_hit(surfaces, Kd_Tree, device)
		engine.compiled_hit.single = mode == 'render'
	compiled = lambda: getattr(engine, 'compiled_hit', None)
	nee_xp = N
	if optics_device and nee: # light directions and densities drawn on the GPU
		import cupy as nee_xp
	estimator = NEE(surfaces, emitters, by_surface, tally, kd_tree, compiled, nee_xp) if nee else None

	def escape(rays):
		selector = N.arange(rays.get_num_rays())
		for e in at_infinity:
			L = e.radiance(rays.get_vertices(), rays.get_directions())
			if estimator is not None:
				L = L*estimator.mis_weight(rays, selector, e)
			tally.score_emission(rays, selector, L, e.spectrum)

	guided = []
	if guide is not None:
		g = Guide(emitters, guide)
		for s in surfaces:
			opts = [s.get_optics_manager()]
			if hasattr(opts[0], 'OpticsCallable_front'):
				opts = [opts[0].OpticsCallable_front, opts[0].OpticsCallable_back]
			for o in map(bare_optics, opts):
				if getattr(o, 'guide', False) is None: # optics with guidable diffuse reflections
					o.guide = g
					guided.append(o)

	split = None
	if caustics:
		if not hasattr(sensor, 'resolution') or sensor.wavelength is not None:
			raise ValueError('caustics: light tracing into grey or spectral cameras only')
		from tracer.backward.caustics import CausticTracer, PhotonMap, Split
		pmap = None
		if photons:
			xp = N
			if optics_device: # the photon trees on the GPU
				import cupy as xp
			pmap = PhotonMap(photons, sensor.spectral_grid, xp)
		# light tracing first: its photons are used by the backward rays
		CausticTracer(engine, sensor, emitters, tally, caustics, reps, min_energy, accel, Kd_Tree, pmap,
			scattering, backend, device).run()
		split = Split(pmap)
		start.bundle._create_property('caustic_state', start_xp.zeros(start.bundle.get_num_rays(), dtype=int))
	elif photons:
		raise ValueError('photons needs caustics')
	threshold = None
	if roulette is not None:
		threshold = roulette*float(start.bundle.get_energy().max())

	originals = [s._opt for s in surfaces]
	try:
		groups = {} if group_optics and accel else None
		for s in surfaces:
			s._opt = AdjointOptics(s._opt, by_surface.get(id(s)), tally, adjoint, estimator, threshold, split, id(s),
				groups)
		if estimator is not None and estimator.any_pass: # origin of the MIS weights through pass-through surfaces
			start.bundle._create_property('nee_origin', start.bundle.get_vertices())
		if estimator is not None and start.vertex0 is not None:
			rays, points, f_cos, pdf = start.vertex0
			estimator.connect(rays, start_xp.arange(rays.get_num_rays()), points, f_cos, pdf)
			rays = start.vertex0 = None
		if estimator is not None:
			estimator.open_bounce() # the hits of each bounce connected together (flushed after its optics)
		# Memory: the sensor's bundle is handed over with no reference kept here, so that it is
		# released once the engine has moved on to the next bundle; keep_last=False likewise
		# (the engine's last bundle is not used).
		holder = [start.bundle]
		start.bundle = None
		engine.ray_tracer(holder.pop(), reps=reps, min_energy=min_energy, tree=tree, accel=accel,
			Kd_Tree=Kd_Tree, escape=escape, keep_last=False, backend=backend, device=device,
			group_optics=group_optics, optics_device=optics_device, single=mode == 'render',
			after_optics=_after_optics(estimator))
		if estimator is not None:
			estimator.flush()
			estimator.pending = None
	finally:
		for s, o in zip(surfaces, originals):
			s._opt = o
		for o in guided:
			o.guide = None
	batch = tally.batch(start.areas, start.shape)
	batch.mode = mode
	return batch
