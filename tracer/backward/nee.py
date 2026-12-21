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

Shadow rays go through the surfaces letting rays through undeflected (optics_callables.pass_through:
Transparent, Filter), their weight times the transmittance of each; the other surfaces block them.
The paths going through such a surface are not scattered there: they keep the density bsdf_pdf and
the origin (property nee_origin, the point the light densities are evaluated from) of their last
scattering, so that both strategies weigh the same light paths. Spectral transmittances are
evaluated on the rays' grid (the paths themselves: on the grid refined with the table's
wavelengths, see reflectance.Hit.refine): the two agree to the grid's interpolation error.
"""
import copy
import numpy as N
from tracer.array_module import xp_of, to_numpy, device_copy
from tracer.ray_bundle import RayBundle
from tracer import optics_callables as oc
from tracer import reflectance as rf
from tracer import spectral
from tracer import qmc

# Shadow rays crossing more pass-through surfaces than this are taken as blocked.
MAX_PASSES = 64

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
		# Surfaces the shadow rays go through: their absorptance (reflectance.Constant or Spectral)
		parts = [oc.pass_through(s.get_optics_manager()) for s in surfaces]
		self.pass_parts = [p for p in dict((id(p), p) for p in parts if p is not None).values()]
		self.any_pass = bool(self.pass_parts)
		ids = [id(p) for p in self.pass_parts]
		# per surface: index of its part in pass_parts, -1 if it blocks; one more entry (-1) for misses
		self._part_of = N.array([ids.index(id(p)) if p is not None else -1 for p in parts] + [-1], dtype=int)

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
		origin = rays.get_nee_origin(selector) if rays.has_property('nee_origin') else rays.get_vertices(selector)
		pl = self.light_pdf(origin, rays.get_directions(selector))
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

	def visible(self, points, directions, rays, selector):
		"""
		First hits of the shadow rays from points along directions, through the pass-through surfaces:
		index of the first blocking surface (-1: none) and its distance, and the transmittance of the
		surfaces crossed (None: no such surface; else (n,), or (len(grid), n) for spectral
		transmittances of hyperspectral rays). rays, selector - the scattering rays (wavelengths).
		"""
		idx, t, crossed = self._through(points, directions)
		return idx, t, self._crossed_transmittance(crossed, 0, len(idx), rays, selector)

	def _through(self, points, directions):
		"""
		First blocking hits of the shadow rays (index, distance), and the pass-through surfaces they
		crossed: a list of (rays, indices in pass_parts), rays crossing more than MAX_PASSES surfaces
		listed with parts None (blocked).
		"""
		idx, t = self.first_hits(points, directions)
		crossed = []
		if not self.any_pass or not len(idx):
			return idx, t, crossed
		xp = xp_of(idx)
		part_of = device_copy(self, 'part_of', self._part_of, xp)
		todo = xp.flatnonzero(part_of[idx] >= 0)
		for _ in range(MAX_PASSES):
			if not len(todo):
				break
			crossed.append((todo, part_of[idx[todo]]))
			p = points[:,todo] + t[todo]*directions[:,todo]
			i2, t2 = self.first_hits(p, directions[:,todo])
			idx[todo] = i2
			t[todo] = t[todo] + t2
			todo = todo[part_of[i2] >= 0]
		if len(todo): # too many surfaces crossed: blocked
			crossed.append((todo, None))
		return idx, t, crossed

	def _crossed_transmittance(self, crossed, lo, n, rays, selector):
		"""Transmittance (None: 1) of the shadow rays lo to lo + n - 1, cast from the hits selector of rays."""
		T = None
		for todo, parts in crossed:
			xp = xp_of(todo)
			m = (todo >= lo) & (todo < lo + n)
			if not bool(m.any()):
				continue
			local = todo[m] - lo
			f = xp.zeros(len(local)) if parts is None else self._transmittance(parts[m], rays, selector[local], xp)
			if T is None:
				T = xp.ones(f.shape[:-1] + (n,))
			elif f.ndim > T.ndim:
				T = xp.ones(f.shape[:-1] + (1,))*T
			T[...,local] = T[...,local]*f
		return T

	def _grid_transmittance(self, crossed, n, grid, xp):
		"""
		_crossed_transmittance() of n shadow rays of hyperspectral rays on grid: the same for every
		ray, from a table of the parts' transmittances at the nodes (one gather per crossing level).
		"""
		key = N.asarray(grid).tobytes()
		cache = self.__dict__.setdefault('_tau', {})
		if (key, xp) not in cache:
			g = xp.asarray(grid)
			rows = []
			for part in self.pass_parts:
				if type(part) is rf.Constant:
					rows.append(xp.full(len(grid), 1. - float(part.a)))
				else: # rf.Spectral
					wl, a = device_copy(part, 'wl', part.wavelengths, xp), device_copy(part, 'a', part.absorptances, xp)
					rows.append(1. - xp.interp(g, wl, a))
			cache[(key, xp)] = xp.stack(rows) if rows else xp.zeros((0, len(grid)))
		tau = cache[(key, xp)]
		T = None
		for todo, parts in crossed:
			if not len(todo):
				continue
			if T is None:
				T = xp.ones((len(grid), n))
			f = xp.zeros((len(grid), len(todo))) if parts is None else tau[parts].T
			T[:,todo] = T[:,todo]*f
		return T

	def _transmittance(self, part_index, rays, selector, xp):
		"""Transmittance of the pass-through parts (indices in pass_parts) for the rays selector."""
		hyper = spectral.is_hyperspectral(rays)
		f = None
		for k, part in enumerate(self.pass_parts):
			m = part_index == k
			if not bool(m.any()):
				continue
			if type(part) is rf.Constant:
				fk = xp.full(int(m.sum()), 1. - float(part.a))
			else: # rf.Spectral
				wl, a = device_copy(part, 'wl', part.wavelengths, xp), device_copy(part, 'a', part.absorptances, xp)
				if hyper:
					fk = xp.broadcast_to((1. - xp.interp(xp.asarray(rays.spectral_grid), wl, a))[:,None],
						(len(rays.spectral_grid), int(m.sum())))
				else:
					if not rays.has_property('wavelengths'):
						raise ValueError('A spectral filter needs rays with wavelengths (or spectra, see tracer.spectral)')
					fk = 1. - xp.interp(xp.asarray(rays.get_wavelengths(selector[m])), wl, a)
			if f is None:
				f = xp.ones(fk.shape[:-1] + (len(part_index),))
			elif fk.ndim > f.ndim:
				f = xp.ones(fk.shape[:-1] + (1,))*f
			f[...,m] = fk
		return f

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

	pending = None # requests of connect() waiting for flush(), while a bounce is open (open_bounce)

	def open_bounce(self):
		"""Requests of connect() wait for flush(): the hits of a bounce connected to the lights together."""
		self.pending = []

	def flush(self):
		"""Connect the waiting requests (those with their points on the host, then those on the GPU)."""
		reqs, self.pending = self.pending, ([] if self.pending is not None else None)
		if not reqs:
			return
		host = [r for r in reqs if xp_of(r[2]) is N]
		for part in (host, [r for r in reqs if xp_of(r[2]) is not N]):
			if part:
				self._connect(part)

	def connect(self, rays, selector, points, f_cos, pdf_bsdf):
		"""
		Score the light reaching the hits (points) of the rays selector; while a bounce is open
		(open_bounce), at its flush(), with the other hits of the bounce.

		f_cos(w), pdf_bsdf(w) - for directions w (3 by n) towards the lights: the (adjoint) BSDF
			times |cos| of the hits, relative to the throughput of the rays (their energy), and the
			density with which the optics would have sampled w. f_cos may be spectral: shape
			(len(rays.spectral_grid), n) for hyperspectral rays.
		"""
		if not len(selector):
			return
		if self.pending is not None:
			self.pending.append((rays, selector, points, f_cos, pdf_bsdf))
			return
		self._connect([(rays, selector, points, f_cos, pdf_bsdf)])

	def _connect(self, reqs):
		"""
		connect() for the requests (rays, selector, points, f_cos, pdf_bsdf), their points on the same
		device: one draw of the light directions and one shadow-ray search for all of them, each
		request then weighting and scoring its own hits.
		"""
		xp = xp_of(reqs[0][2])
		starts = N.concatenate(([0], N.cumsum([len(r[1]) for r in reqs])))
		points = reqs[0][2] if len(reqs) == 1 else xp.concatenate([r[2] for r in reqs], axis=1)
		score = self.tally.score_emission
		def shadows(w, todo):
			"""One search for the shadow rays of all the requests: todo - per request, (k, ok, factor)."""
			cat = lambda parts: parts[0] if len(parts) == 1 else xp_of(parts[0]).concatenate(parts, axis=-1)
			sl = [slice(starts[k], starts[k+1]) for k, _, _ in todo]
			p = cat([points[:,s][:,ok] for s, (k, ok, f) in zip(sl, todo)])
			d = cat([w[:,s][:,ok] for s, (k, ok, f) in zip(sl, todo)])
			idx, t, crossed = self._through(p, d)
			# hyperspectral rays on one grid: the transmittances of all the shadow rays at once
			grids = set(N.asarray(r[0].spectral_grid).tobytes() if spectral.is_hyperspectral(r[0]) else None for r in reqs)
			T_all = None
			if crossed and None not in grids and len(grids) == 1:
				T_all = self._grid_transmittance(crossed, len(idx), reqs[0][0].spectral_grid, xp_of(idx))
			o = 0
			for k, ok, f in todo:
				n = len(ok)
				rays, selector = reqs[k][0], reqs[k][1]
				if T_all is not None:
					T = T_all[:,o:o+n]
				else:
					T = self._crossed_transmittance(crossed, o, n, rays, selector[ok])
				yield k, ok, (f if T is None else f*T), p[:,o:o+n], d[:,o:o+n], idx[o:o+n], t[o:o+n]
				o += n
		if self.lights:
			ids = None
			if qmc._sampler is not None and all(r[0].has_property('sample_id') and r[0].get_sample_id() is not None for r in reqs):
				parts = [r[0].get_sample_id(r[1]) for r in reqs]
				ids = parts[0] if len(parts) == 1 else xp_of(parts[0]).concatenate(parts)
			with (qmc.rays(ids, qmc.LIGHT) if ids is not None else qmc.rays([], 0)): # rendering: quasi-random (tracer.qmc)
				w, pl = self._light_samples(points)
			todo = []
			for k, (rays, selector, pts, f_cos, pdf_bsdf) in enumerate(reqs):
				wk, plk = w[:,starts[k]:starts[k+1]], pl[starts[k]:starts[k+1]]
				fc = f_cos(wk)
				pb = pdf_bsdf(wk)
				ok = N.flatnonzero(_positive(fc) & (plk > 0.))
				if len(ok):
					todo.append((k, ok, fc[...,ok]/(plk[ok] + pb[ok])))
			if todo:
				for k, ok, base, p, wk, idx, t in shadows(w, todo):
					rays, selector = reqs[k][0], reqs[k][1]
					for j, e in self.light_surfaces:
						m = idx == j
						if not m.any():
							continue
						L = e.radiance(p[:,m] + t[m]*wk[:,m], wk[:,m])
						score(rays, selector[ok[m]], base[...,m]*L, e.spectrum)
					m = idx == -1
					if m.any():
						for e in self.lights:
							if e.at_infinity:
								score(rays, selector[ok[m]], base[...,m]*e.radiance(p[:,m], wk[:,m]), e.spectrum)
		for e in self.delta_lights:
			w, dist, irradiance = e.connect(points)
			todo = []
			for k, (rays, selector, pts, f_cos, pdf_bsdf) in enumerate(reqs):
				sl = slice(starts[k], starts[k+1])
				fc = f_cos(w[:,sl])
				ok = N.flatnonzero(_positive(fc))
				if len(ok):
					todo.append((k, ok, fc[...,ok]*irradiance[sl][ok]))
			if todo:
				for k, ok, factor, p, wk, idx, t in shadows(w, todo):
					visible = (idx == -1) | (t >= dist[starts[k]:starts[k+1]][ok]*(1. - 1e-9))
					score(reqs[k][0], reqs[k][1][ok[visible]], factor[...,visible], e.spectrum)

	def _light_samples(self, points):
		"""Directions towards the lights (mixture) from the points and their densities (NumPy)."""
		from tracer.tracer_engine import TracerEngine
		n = points.shape[1]
		on_device = xp_of(points) is not N # rays kept on the GPU: everything there
		xp = xp_of(points) if on_device else (self.xp if n >= TracerEngine.optics_gpu_min else N)
		p = xp.asarray(points)
		w = xp.empty((3, n))
		failed = xp.zeros(n, dtype=bool)
		U = qmc.uniform2(n, xp) # rendering: one stratified 2D point per sample (tracer.qmc)
		if U is None:
			pick = xp.random.randint(len(self.lights), size=n)
		else: # the light from the first coordinate, its remainder and the second one for the light's own draw
			L = len(self.lights)
			pick = xp.minimum((U[0]*L).astype(int), L - 1)
			U = xp.vstack((xp.minimum(U[0]*L - pick, 1. - 2.**-53), U[1]))
		for k, l in enumerate(self.lights):
			sel = xp.flatnonzero(pick == k)
			if len(sel):
				if U is not None and _takes_u(l):
					w[:,sel], pdf = l.sample_from(p[:,sel], u=U[:,sel])
				else:
					w[:,sel], pdf = l.sample_from(p[:,sel])
				failed[sel] = pdf == 0. # a sample off the light (weighted area sampling): not scored
		pl = xp.where(failed, 0., self.light_pdf(p, w))
		if xp is not N and not on_device:
			w, pl = w.get(), pl.get()
		return w, pl

def _takes_u(light):
	"""Whether light.sample_from accepts given uniform draws (u=)."""
	import inspect
	try:
		return 'u' in inspect.signature(light.sample_from).parameters
	except (TypeError, ValueError):
		return False

def _positive(f_cos):
	"""Rays with a non-zero (possibly spectral) f_cos."""
	return N.any(f_cos > 0., axis=0) if N.ndim(f_cos) == 2 else f_cos > 0.
