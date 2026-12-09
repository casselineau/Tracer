"""
Adjoint optics: what a surface does to backward rays.

Backward rays follow light paths in reverse. Optics that weight the rays with the incident
direction (e.g. absorptance or reflectance depending on the incidence angle) then use the wrong
angle: the backward ray arrives along the physical outgoing direction, and the direction the
optics draws is the physical incident one. AdjointOptics corrects the weight (see
tracer.backward.bsdf), and adds emission scoring, next-event estimation and Russian roulette.
"""
import numpy as N
from tracer.optics_callables import OpticsCallable, BiFacial, scale_spectra
from tracer.backward.bsdf import adapter_for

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
	low = N.flatnonzero((e < threshold) & (e > 0.))
	if not len(low):
		return
	factor = N.ones(len(e))
	p = e[low]/threshold
	factor[low] = N.where(N.random.uniform(size=len(low)) < p, 1./p, 0.)
	outg.set_energy(e*factor)
	scale_spectra(outg, factor)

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
	"""
	def __init__(self, optics, emitter=None, tally=None, adjoint=True, nee=None, roulette=None):
		self.original = optics
		self.emitter = emitter
		self.tally = tally
		self.nee = nee
		self.roulette = roulette
		if isinstance(optics, BiFacial):
			self._opt = BiFacial(AdjointOptics(optics.OpticsCallable_front, tally=tally, adjoint=adjoint, nee=nee),
				AdjointOptics(optics.OpticsCallable_back, tally=tally, adjoint=adjoint, nee=nee))
			self.adapter = None # each side handles its own
		else:
			self._opt = bare_optics(optics)
			self.adapter = adapter_for(self._opt, adjoint)

	def __call__(self, geometry, rays, selector):
		n = len(selector)
		if self.emitter is not None and n:
			L = self.emitter.radiance(geometry.get_intersection_points_global(), rays.get_directions(selector))
			if self.nee is not None:
				L = L*self.nee.mis_weight(rays, selector, self.emitter)
			self.tally.score_emission(rays, selector, L, self.emitter.spectrum)
		outg = self._opt(geometry, rays, selector)
		a = self.adapter
		if a is not None and n:
			a.prepare(rays, selector)
			d = rays.get_directions(selector)
			normals = geometry.get_normals()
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
				if self.nee is not None:
					pb = a.pdf(d, w_out, normals) if a.nee else N.full(n, N.inf)
					outg.set_bsdf_pdf(N.where(a.sampled_delta(d, w_out, normals), N.inf, pb))
			elif n_out:
				if getattr(a, '_angular', False):
					raise ValueError('%s: expected one outgoing ray per hit' % type(self._opt).__name__)
				if self.nee is not None:
					outg.set_bsdf_pdf(N.full(n_out, N.inf))
		if self.roulette is not None and outg.get_num_rays():
			roulette(outg, self.roulette)
		return outg
