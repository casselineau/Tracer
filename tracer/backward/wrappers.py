"""
Adjoint optics: what a surface does to backward rays.

Backward rays follow light paths in reverse. Optics that weight the rays with the incident
direction (AngularVariation: absorptance or reflectance depending on the incidence angle)
then use the wrong angle: the backward ray arrives along the physical outgoing direction, and
the direction the optics draws is the physical incident one. AdjointOptics corrects the
weight to the reflected fraction at the outgoing (physical incident) direction. For specular
optics both angles are equal and the correction is exactly 1.
"""
import warnings
import numpy as N
from tracer.optics_callables import OpticsCallable, BiFacial, AngularVariation, scale_spectra, \
	Lambertian_directional_axisymmetric_piecewise_spectral, LambertianSpecular

# Optics whose properties depend on the incidence angle without the AngularVariation interface:
# their backward behaviour is not corrected.
_uncorrected = (Lambertian_directional_axisymmetric_piecewise_spectral,)

def bare_optics(optics):
	"""The optics of an optics callable with accountants (which a backward trace must not feed)."""
	if isinstance(optics, OpticsCallable):
		return optics.get_optics()
	return optics

class AdjointOptics(object):
	"""
	Optics of a surface during a backward trace.

	Arguments:
	optics - the surface's optics manager (accountants are bypassed).
	emitter - the SurfaceEmitter of this surface, if any: the backward rays hitting the surface
		score their throughput times its radiance.
	tally - the Tally receiving the scores.
	adjoint - apply the adjoint correction (False only to show its effect).
	"""
	def __init__(self, optics, emitter=None, tally=None, adjoint=True):
		self.original = optics
		self.emitter = emitter
		self.tally = tally
		if isinstance(optics, BiFacial):
			self._opt = BiFacial(AdjointOptics(optics.OpticsCallable_front, adjoint=adjoint),
				AdjointOptics(optics.OpticsCallable_back, adjoint=adjoint))
		else:
			self._opt = bare_optics(optics)
		self._correct = adjoint and isinstance(self._opt, AngularVariation) and self._opt._ang_var is not None
		if isinstance(self._opt, _uncorrected) or (isinstance(self._opt, LambertianSpecular)
				and N.ndim(self._opt.specularity) > 0):
			warnings.warn('%s: angle-dependent properties are not corrected for backward tracing (not reciprocal)'
				% type(self._opt).__name__)

	def __call__(self, geometry, rays, selector):
		if self.emitter is not None and len(selector):
			L = self.emitter.radiance(geometry.get_intersection_points_global(), rays.get_directions(selector))
			self.tally.score(rays.get_sample_id(selector), rays.get_energy(selector)*L)
		outg = self._opt(geometry, rays, selector)
		if self._correct and outg.get_num_rays():
			if outg.get_num_rays() != len(selector):
				raise ValueError('%s: expected one outgoing ray per hit' % type(self._opt).__name__)
			normals = geometry.get_normals()
			old = self._opt.reflected_fraction(rays.get_directions(selector), normals)
			new = self._opt.reflected_fraction(outg.get_directions(), normals)
			ratio = N.where(old > 0., new/N.where(old > 0., old, 1.), 0.)*N.ones(len(selector))
			outg.set_energy(outg.get_energy()*ratio)
			scale_spectra(outg, ratio)
		return outg
