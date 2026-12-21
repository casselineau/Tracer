"""
Adjoint optics: what a surface does to backward rays.

Backward rays follow light paths in reverse. Optics that weight the rays with the incident
direction (e.g. absorptance or reflectance depending on the incidence angle) then use the wrong
angle: the backward ray arrives along the physical outgoing direction, and the direction the
optics draws is the physical incident one. AdjointOptics corrects the weight (see
tracer.backward.bsdf), and adds emission scoring, next-event estimation and Russian roulette.
"""
import numpy as N
from tracer.array_module import xp_of
from tracer.optics_callables import OpticsCallable, BiFacial, scale_spectra, shared_optics
from tracer.backward.bsdf import adapter_for, DeltaAdapter
from tracer.backward import caustics
from tracer import qmc

def bare_optics(optics):
	"""The optics of an optics callable with accountants (which a backward trace must not feed)."""
	if isinstance(optics, OpticsCallable):
		return optics.get_optics()
	return optics

def roulette(outg, threshold):
	"""
	Russian roulette: rays with an energy e below threshold survive with probability
	e/threshold, their energy (and spectra) then raised to threshold; the others get no energy
	(and are culled by the engine). Unbiased.
	"""
	e = outg.get_energy()
	xp = xp_of(e) # rays kept on the GPU: drawn there
	low = xp.flatnonzero((e < threshold) & (e > 0.))
	if not len(low):
		return
	factor = xp.ones(len(e))
	p = e[low]/threshold
	u = None
	if outg.has_property('sample_id') and outg.get_sample_id() is not None:
		with qmc.rays(outg.get_sample_id(), qmc.ROULETTE): # rendering: quasi-random (tracer.qmc)
			u = qmc.uniform2(len(e), xp)
	factor[low] = xp.where((xp.random.uniform(size=len(low)) if u is None else u[0][low]) < p, 1./p, 0.)
	outg.set_energy(e*factor)
	scale_spectra(outg, factor)

def _draws(rays, selector):
	"""Context of the optics' draws for the hits selector (rendering: quasi-random, see tracer.qmc)."""
	if qmc._sampler is None or not rays.has_property('sample_id') or rays.get_sample_id() is None:
		return qmc.rays([], 0) if qmc._sampler is not None else _NOTHING
	return qmc.rays(rays.get_sample_id(selector), qmc.BSDF)

class _Nothing(object):
	def __enter__(self):
		return self
	def __exit__(self, *exc):
		return False
_NOTHING = _Nothing()

def _new_origin(outg):
	"""The outgoing rays leave a scattering: the origin of their MIS weights (see nee.mis_weight) is their vertex."""
	if outg.has_property('nee_origin'):
		outg.set_nee_origin(outg.get_vertices())

class AdjointOptics(object):
	"""
	Optics of a surface during a backward trace.

	Arguments:
	optics - the surface's optics manager (accountants are bypassed).
	emitter - the SurfaceEmitter of this surface, if any: the backward rays hitting the surface
		score their throughput times its radiance.
	tally - the Tally receiving the scores.
	adjoint - apply the adjoint correction (False only to show its effect).
	nee - a tracer.backward.nee.NEE for next-event estimation, or None.
	roulette - energy threshold of the Russian roulette, or None.
	caustics - None, or a tracer.backward.caustics.Split if caustics are light traced: the backward
		rays track their path state, drop the emission of light-traced emitters reached as a caustic,
		and take the radiance of the photons (if any) at their first non-delta vertex after delta ones.
	key - the surface's key in the photon map (id of the surface).
	groups - None, or a dict shared by the AdjointOptics of one trace: surfaces whose optics share
		an optical function the engine can process for several surfaces at once (see
		optics_callables.shared_optics) then share one AdjointGroup, which the engine calls once
		for the hits of all of them (TracerEngine.ray_tracer(group_optics=True)): one next-event
		estimation, adjoint correction and roulette for all these hits, each surface scoring its own
		emission. Not with a photon map (its radiance is per surface).
	"""
	def __init__(self, optics, emitter=None, tally=None, adjoint=True, nee=None, roulette=None, caustics=None,
			key=None, groups=None):
		self.original = optics
		self.caustics = caustics
		self.key = key
		self.emitter = emitter
		self.tally = tally
		self.nee = nee
		self.roulette = roulette
		self.group = None
		if groups is not None and not isinstance(optics, BiFacial) and \
				(caustics is None or caustics.photon_map is None):
			bare = bare_optics(optics)
			if shared_optics(bare) is not None:
				self.group = groups.get(id(bare))
				if self.group is None:
					self.group = groups[id(bare)] = AdjointGroup(bare, tally, adjoint, nee, roulette, caustics)
				self.group.emitters[key] = emitter
		if isinstance(optics, BiFacial):
			self._opt = BiFacial(AdjointOptics(optics.OpticsCallable_front, tally=tally, adjoint=adjoint, nee=nee,
				caustics=caustics, key=key), AdjointOptics(optics.OpticsCallable_back, tally=tally, adjoint=adjoint,
				nee=nee, caustics=caustics, key=key))
			for side in (self._opt.OpticsCallable_front, self._opt.OpticsCallable_back):
				if getattr(side.adapter, 'passes', False): # the shadow rays do not see through a BiFacial surface
					side.adapter = DeltaAdapter(side._opt, adjoint)
			self.adapter = None # each side handles its own
		else:
			self._opt = bare_optics(optics)
			self.adapter = adapter_for(self._opt, adjoint)
			# non-reciprocal optics: backward rays sampled from the physical BSDF
			replacement = getattr(self.adapter, 'adjoint_optics', lambda: None)()
			if replacement is not None:
				self._opt = replacement

	def shared_function(self):
		"""The AdjointGroup of this surface (see groups), or None: for the engine's grouping."""
		return self.group

	def on_device_rays(self, hyperspectral=False):
		"""
		True if the rays kept on the GPU by the engine (TracerEngine.ray_tracer) are processed there:
		optics and adapter that support it (see bsdf.DeltaAdapter.on_device), no caustics.
		"""
		return self.caustics is None and self.adapter is not None and self.adapter.on_device() and \
			getattr(self._opt, 'on_device_rays', lambda h=False: False)(hyperspectral)

	def __call__(self, geometry, rays, selector):
		if self.emitter is not None and len(selector):
			self._score_emission(self.emitter, geometry.get_intersection_points_global(), rays, selector)
		with _draws(rays, selector):
			outg = self._opt(geometry, rays, selector)
		return self._finish(geometry, rays, selector, outg)

	def _score_emission(self, emitter, points, rays, selector):
		"""Score the radiance of emitter at the hits (points) of the rays selector."""
		L = emitter.radiance(points, rays.get_directions(selector))
		if self.nee is not None:
			L = L*self.nee.mis_weight(rays, selector, emitter)
		if self.caustics is not None and caustics.light_traced(emitter):
			L = L*~self.caustics.dropped(rays.get_caustic_state(selector)) # counted by light tracing
		self.tally.score_emission(rays, selector, L, emitter.spectrum)

	def _finish(self, geometry, rays, selector, outg):
		"""Adjoint correction, next-event estimation, path state and roulette of the outgoing rays."""
		n = len(selector)
		a = self.adapter
		passes = getattr(a, 'passes', False) # undeflected: the path state is that of the last scattering
		if a is not None and n:
			a.prepare(rays, selector, geometry)
			d = rays.get_directions(selector)
			normals = geometry.get_normals()
			if self.caustics is not None and self.caustics.photon_map is not None and a.nee:
				self._photons(rays, selector, geometry, d, normals, a)
			if self.nee is not None and a.nee:
				self.nee.connect(rays, selector, geometry.get_intersection_points_global(),
					lambda w: a.f_cos(d, w, normals), lambda w: a.pdf(d, w, normals))
			n_out = outg.get_num_rays()
			if n_out == n:
				w_out = outg.get_directions()
				ratio = a.adjoint_ratio(d, w_out, normals, outg)
				if N.ndim(ratio) == 2: # per wavelength: the energy follows the spectra
					scale_spectra(outg, ratio)
				elif N.ndim(ratio) or ratio != 1.:
					outg.set_energy(outg.get_energy()*ratio)
					scale_spectra(outg, ratio)
				if self.nee is not None and not passes: # (through a pass-through: the density and origin inherited)
					xp = xp_of(d)
					pb = a.pdf(d, w_out, normals) if a.nee else xp.full(n, N.inf)
					outg.set_bsdf_pdf(xp.where(a.sampled_delta(d, w_out, normals), N.inf, pb))
					_new_origin(outg)
			elif n_out:
				if getattr(a, '_angular', False) or passes:
					raise ValueError('%s: expected one outgoing ray per hit' % type(self._opt).__name__)
				if self.nee is not None:
					outg.set_bsdf_pdf(xp_of(outg.get_energy()).full(n_out, N.inf))
					_new_origin(outg)
		if self.caustics is not None and a is not None and outg.get_num_rays() and not passes:
			n_out = outg.get_num_rays()
			if n_out == n:
				delta = N.asarray(a.sampled_delta(rays.get_directions(selector), outg.get_directions(),
					geometry.get_normals()), dtype=bool)
			else:
				delta = N.ones(n_out, dtype=bool)
			outg.set_caustic_state(caustics.next_state(rays.get_caustic_state(outg.get_parents()), delta))
		if self.roulette is not None and outg.get_num_rays():
			roulette(outg, self.roulette)
		return outg

	def _photons(self, rays, selector, geometry, d, normals, a):
		"""Radiance of the photons at the first non-delta vertex of rays seen through delta ones."""
		state = rays.get_caustic_state(selector)
		m = state == caustics.PRE
		if not m.any():
			return
		grid = rays.spectral_grid if rays.has_property('spectra') and rays.get_spectra() is not None else None
		L = self.caustics.photon_map.radiance(self.key, geometry.get_intersection_points_global(), d, normals, a, grid)
		if L is None:
			return
		if N.ndim(L) == 2: # spectral densities: the rays' spectra are densities over the sensor band
			band = self.tally.grid[-1] - self.tally.grid[0]
			factor = L[:,m]*band
		else:
			factor = (L*N.ones(len(selector)))[m]
		self.tally.score_emission(rays, selector[m], factor)

class AdjointGroup(AdjointOptics):
	"""
	The AdjointOptics of the surfaces sharing an optical function, called by the engine once for
	the hits of all of them (geometry: the engine's group geometry, with the surfaces and their hit
	counts). The same steps as AdjointOptics: the emission of each surface scored with its own
	emitter, then the optical function, adjoint correction, next-event estimation and roulette
	for all the hits at once.
	"""
	def __init__(self, optics, tally, adjoint, nee, roulette, caustics):
		AdjointOptics.__init__(self, optics, tally=tally, adjoint=adjoint, nee=nee, roulette=roulette, caustics=caustics)
		self.emitters = {} # surface key (id) -> its SurfaceEmitter, or None

	def __call__(self, geometry, rays, selector):
		points = geometry.get_intersection_points_global()
		starts = N.concatenate(([0], N.cumsum(geometry._counts)))
		for k, s in enumerate(geometry.surfaces):
			e = self.emitters.get(id(s))
			if e is not None and starts[k+1] > starts[k]:
				part = slice(starts[k], starts[k+1])
				self._score_emission(e, points[:,part], rays, selector[part])
		with _draws(rays, selector):
			outg = self._opt(geometry, rays, selector)
		return self._finish(geometry, rays, selector, outg)
