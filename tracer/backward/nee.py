"""
Next-event estimation (NEE) with multiple importance sampling.

At each non-delta interaction of a backward path (and at a surface sensor's own sample point),
a direction towards the light is drawn and the light it sees is scored directly, through a shadow
ray (first hit along the direction, computed on copies of the geometry managers so that the
engine's trace is undisturbed; with the engine's Kd-tree when the trace uses accel, so that each
shadow ray tests only the surfaces of the tree leaves it crosses; with the engine's compiled
closest-hit search when the trace uses backend='warp', which finds the same hits):

- non-delta lights (surface emitters, directional emitters with an angular extent): one
  direction per hit from the mixture of these lights (one picked at random), scored with the
  balance heuristic f*cos*L/(p_light + p_bsdf). The same light reached by the path itself (a
  BSDF-sampled direction) is then scored with the weight p_bsdf/(p_bsdf + p_light), p_bsdf being
  kept by the rays in the property bsdf_pdf (inf after a delta interaction: weight 1);
- delta lights (points, collimated beams), which the paths cannot reach: one shadow ray to each,
  scored with weight 1.

Lights the paths reach without NEE (environment) keep the weight 1.
"""
import copy
import numpy as N
from tracer.array_module import xp_of, to_numpy
from tracer.ray_bundle import RayBundle

class NEE(object):
	"""
	Arguments:
	surfaces - the surfaces of the traced assembly.
	emitters - the emitters of the trace.
	by_surface - dict id(surface) -> SurfaceEmitter.
	tally - the Tally receiving the scores.
	kd_tree - None (every shadow ray tests every surface), or a function returning the engine's
		KdTree of these surfaces (or None while it is not built).
	compiled - None, or a function returning the engine's compiled closest-hit search of these
		surfaces (warp_backend.WarpClosestHit; None while the trace has not built one).
	xp - numpy, or cupy: the directions towards the lights and their densities drawn on the GPU
		for calls of at least TracerEngine.optics_gpu_min hits (its random numbers: statistical
		agreement with the CPU), the rest of the connection on the CPU.
	"""
	def __init__(self, surfaces, emitters, by_surface, tally, kd_tree=None, compiled=None, xp=N):
		self.xp = xp
		self.kd_tree = kd_tree
		self.compiled = compiled
		self.surfaces = surfaces
		self.lights = [e for e in emitters if e.guidable and not e.delta]
		self.delta_lights = [e for e in emitters if e.delta]
		self.by_surface = by_surface
		self.tally = tally
		# Surfaces with an emitter sampled by NEE (index, emitter): their shadow rays are scored.
		self.light_surfaces = [(k, by_surface[id(s)]) for k, s in enumerate(surfaces)
			if by_surface.get(id(s)) is not None and self.is_light(by_surface[id(s)])]

	def is_light(self, emitter):
		return any(emitter is l for l in self.lights)

	def light_pdf(self, points, directions):
		"""Solid-angle density of the light-sampled directions (mixture of the lights)."""
		if not self.lights:
			return xp_of(points, directions).zeros(directions.shape[1])
		return sum(l.pdf(points, directions) for l in self.lights)/len(self.lights)

	def mis_weight(self, rays, selector, emitter):
		"""Weight of the score of rays reaching emitter along their path (BSDF-sampled)."""
		if not self.is_light(emitter):
			return 1.
		pb = rays.get_bsdf_pdf(selector)
		pl = self.light_pdf(rays.get_vertices(selector), rays.get_directions(selector))
		xp = xp_of(pb)
		finite = xp.isfinite(pb)
		w = xp.ones(len(selector))
		denom = pb[finite] + pl[finite]
		w[finite] = N.where(denom > 0., pb[finite]/N.where(denom > 0., denom, 1.), 1.)
		return w

	def first_hits(self, points, directions):
		"""Index of the first surface hit along each ray (-1: none) and its distance."""
		bundle = RayBundle(vertices=points, directions=directions)
		closest = None if self.compiled is None else self.compiled()
		if closest is not None:
			return self._compiled_first_hits(closest, bundle)
		best = N.full(points.shape[1], N.inf)
		idx = N.full(points.shape[1], -1)
		tree = None if self.kd_tree is None else self.kd_tree()
		relevant = [None]*len(self.surfaces)
		if tree is not None and points.shape[1]:
			any_inter, relevant = tree.traversal(bundle)
			if not any_inter:
				return idx, best
		for k, s in enumerate(self.surfaces):
			rays = relevant[k]
			if rays is None:
				sub, rays = bundle, slice(None)
			elif not len(rays):
				continue
			else:
				sub = bundle.inherit(rays)
			prm = copy.copy(s.get_geometry_manager()).find_intersections(s._temp_frame, sub)
			prm = N.where(prm == 0., N.inf, prm)
			b = best[rays]
			closer = prm < b
			b[closer] = prm[closer]
			best[rays] = b
			i = idx[rays]
			i[closer] = k
			idx[rays] = i
		return idx, best

	def _compiled_first_hits(self, closest, bundle):
		"""first_hits() with the compiled search; the surfaces it does not support with NumPy."""
		search = closest.for_rays(bundle.get_num_rays())
		xp = xp_of(bundle.get_vertices())
		if xp is not N and search.device == 'cpu': # few rays on the GPU: searched on the host
			idx, best, any_inter = search.closest_hit(bundle.on(N))
			idx, best = xp.asarray(idx), xp.asarray(best)
		else:
			idx, best, any_inter = search.closest_hit(bundle)
		if not any_inter:
			return idx, best
		if len(closest.unsupported) and xp is not N:
			raise ValueError('Rays on the GPU with surfaces outside the compiled search')
		for k in closest.unsupported:
			s = self.surfaces[k]
			prm = copy.copy(s.get_geometry_manager()).find_intersections(s._temp_frame, bundle)
			prm = N.where(prm == 0., N.inf, prm)
			# Same outcome as the sequential loop: an equal hit goes to the lower index.
			closer = (prm < best) | ((prm == best) & (k < idx))
			best[closer] = prm[closer]
			idx[closer] = k
		return idx, best

	def connect(self, rays, selector, points, f_cos, pdf_bsdf):
		"""
		Score the light reaching the hits (points) of the rays selector.

		f_cos(w), pdf_bsdf(w) - for directions w (3 by n) towards the lights: the (adjoint) BSDF
			times |cos| of the hits, relative to the throughput of the rays (their energy), and the
			density with which the optics would have sampled w. f_cos may be spectral: shape
			(len(rays.spectral_grid), n) for hyperspectral rays.
		"""
		n = len(selector)
		if not n:
			return
		score = self.tally.score_emission
		if self.lights:
			w, pl = self._light_samples(points)
			fc = f_cos(w)
			pb = pdf_bsdf(w)
			ok = N.flatnonzero(_positive(fc) & (pl > 0.))
			if len(ok):
				base = fc[...,ok]/(pl[ok] + pb[ok])
				w, p = w[:,ok], points[:,ok]
				idx, t = self.first_hits(p, w)
				for k, e in self.light_surfaces:
					m = idx == k
					if not m.any():
						continue
					L = e.radiance(p[:,m] + t[m]*w[:,m], w[:,m])
					score(rays, selector[ok[m]], base[...,m]*L, e.spectrum)
				m = idx == -1
				if m.any():
					for e in self.lights:
						if e.at_infinity:
							score(rays, selector[ok[m]], base[...,m]*e.radiance(p[:,m], w[:,m]), e.spectrum)
		for e in self.delta_lights:
			w, dist, irradiance = e.connect(points)
			fc = f_cos(w)
			ok = N.flatnonzero(_positive(fc))
			if not len(ok):
				continue
			idx, t = self.first_hits(points[:,ok], w[:,ok])
			visible = (idx == -1) | (t >= dist[ok]*(1. - 1e-9))
			score(rays, selector[ok[visible]], (fc[...,ok]*irradiance[ok])[...,visible], e.spectrum)

	def _light_samples(self, points):
		"""Directions towards the lights (mixture) from the points and their densities (NumPy)."""
		from tracer.tracer_engine import TracerEngine
		n = points.shape[1]
		on_device = xp_of(points) is not N # rays kept on the GPU: everything there
		xp = xp_of(points) if on_device else (self.xp if n >= TracerEngine.optics_gpu_min else N)
		p = xp.asarray(points)
		w = xp.empty((3, n))
		failed = xp.zeros(n, dtype=bool)
		pick = xp.random.randint(len(self.lights), size=n)
		for k, l in enumerate(self.lights):
			sel = xp.flatnonzero(pick == k)
			if len(sel):
				w[:,sel], pdf = l.sample_from(p[:,sel])
				failed[sel] = pdf == 0. # a sample off the light (weighted area sampling): not scored
		pl = xp.where(failed, 0., self.light_pdf(p, w))
		if xp is not N and not on_device:
			w, pl = w.get(), pl.get()
		return w, pl

def _positive(f_cos):
	"""Rays with a non-zero (possibly spectral) f_cos."""
	return N.any(f_cos > 0., axis=0) if N.ndim(f_cos) == 2 else f_cos > 0.
