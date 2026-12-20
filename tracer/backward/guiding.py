"""
Guiding of non-delta (diffuse) interactions towards emitters, with one-sample multiple
importance sampling.

At each interaction, the outgoing direction is drawn from the emitters (one picked at random,
probability alpha) or from the optics' own cosine distribution (probability 1 - alpha). The ray
weight is multiplied by p_cos/(alpha*p_emitters + (1 - alpha)*p_cos), where p_emitters is the
average of the emitters' solid-angle densities: the estimate is unbiased, each hit still gives
one outgoing ray, and paths reach small emitters much more often.

Optics supporting it (Lambertian, SemiLambertian, LambertianSpecular) take guide=Guide(...);
backward_trace(..., guide=alpha) sets it on all of them for the duration of a trace.
"""
import numpy as N
from tracer.array_module import xp_of
from tracer.backward._vectors import cosine_hemisphere, cosine_pdf

class Guide(object):
	"""
	Arguments:
	emitters - emitters to guide towards (those with guidable = True are used).
	alpha - probability of sampling a direction from the emitters.
	"""
	def __init__(self, emitters, alpha=0.5):
		self.emitters = [e for e in emitters if e.guidable]
		if not 0. <= alpha < 1.:
			raise ValueError('alpha must be in [0, 1)')
		self.alpha = float(alpha) if len(self.emitters) else 0.

	def emitters_pdf(self, points, directions):
		return sum(e.pdf(points, directions) for e in self.emitters)/len(self.emitters)

def guided_cosine_directions(points, normals, ang_range, guide):
	"""
	Outgoing directions about the normals (3 by n, facing the side of the outgoing rays) and the
	weights to apply to the cosine-sampled estimate.
	"""
	xp = xp_of(points, normals)
	n = normals.shape[1]
	dirs = cosine_hemisphere(normals, ang_range)
	if guide is None or guide.alpha == 0.:
		return dirs, xp.ones(n)
	to_emitters = xp.random.uniform(size=n) < guide.alpha
	failed = xp.zeros(n, dtype=bool)
	if to_emitters.any():
		idx = xp.flatnonzero(to_emitters)
		pick = xp.random.randint(len(guide.emitters), size=len(idx))
		for k, e in enumerate(guide.emitters):
			sel = idx[pick == k]
			if len(sel):
				dirs[:,sel], pdf = e.sample_from(points[:,sel])
				failed[sel] = pdf == 0. # a sample off the emitter (weighted area sampling): weight 0
	p_cos = cosine_pdf(xp.sum(dirs*normals, axis=0), ang_range)
	p_mix = guide.alpha*guide.emitters_pdf(points, dirs) + (1. - guide.alpha)*p_cos
	weights = xp.where((p_mix > 0.) & ~failed, p_cos/xp.where(p_mix > 0., p_mix, 1.), 0.)
	return dirs, weights
