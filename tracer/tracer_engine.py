# Implements a tracer engine class

import numpy as N
from tracer.ray_bundle import RayBundle, RayBundleView, concatenate_rays
from tracer.trace_tree import RayTree
from tracer.accel_tree import KdTree
from tracer.optics_callables import shared_optics, AccountedOptics, optics_extras
from tracer.geometry_manager import batch_normals
from tracer.array_module import xp_of, to_numpy
from tracer import spectral
import time
import logging
import contextlib

class _HitsGeometry(object):
	"""
	The selected hits of several surfaces, in surface order, as one geometry for an optical
	function shared by these surfaces (see TracerEngine.ray_tracer(group_optics=True)).
	v, d, prm, points - global vertices, directions, parametric distances and hit points of
	these rays.
	"""
	def __init__(self, geometries, counts, v, d, prm, points, normals=None, known=None):
		"""
		normals, known - normals of these rays already computed (by the compiled closest-hit
			search), valid for the surfaces k where known[k]; the others are computed here.
		"""
		self._geoms = geometries
		self._counts = counts
		self._v, self._d, self._prm, self._points = v, d, prm, points
		self._normals = None
		self._known_normals, self._known = normals, known

	def get_normals(self):
		if self._normals is None:
			if self._known is None:
				self._normals = batch_normals(self._geoms, self._counts, self._v, self._d, self._prm)
			else:
				self._normals = self._known_normals
				missing = N.flatnonzero(~N.asarray(self._known, dtype=bool) & (N.asarray(self._counts) > 0)).tolist()
				if missing:
					starts = N.concatenate(([0], N.cumsum(self._counts)))
					rays = N.concatenate([N.arange(starts[k], starts[k+1]) for k in missing])
					self._normals[:,rays] = batch_normals([self._geoms[k] for k in missing],
						[self._counts[k] for k in missing], self._v[:,rays], self._d[:,rays], self._prm[rays])
		return self._normals

	def get_intersection_points_global(self):
		return self._points

	def up(self):
		"""Up direction of the surface of each hit (3 by n)."""
		return N.repeat(N.array([g.up() for g in self._geoms]).T, self._counts, axis=1)

# Attributes that traces set on surfaces and geometry managers, not part of what they are
_TRANSIENT = frozenset(('_working_frame', '_working_bundle', '_idxs', '_prm', '_global', '_device_copies',
	'_current_bundle', '_selected'))

def _state(obj, depth=0):
	"""Hashable state of obj: its attributes (arrays by value), nested objects to a few levels."""
	if isinstance(obj, N.ndarray):
		return (obj.shape, obj.dtype.str, obj.tobytes())
	if isinstance(obj, (int, float, complex, str, bool, type(None))):
		return obj
	if isinstance(obj, (list, tuple)):
		return tuple(_state(v, depth + 1) for v in obj) if depth < 4 else id(obj)
	if hasattr(obj, '__dict__') and depth < 4:
		return (type(obj).__name__,) + tuple((k, _state(v, depth + 1)) for k, v in vars(obj).items() if k not in _TRANSIENT)
	return id(obj)

def _scene_fingerprint(surfaces):
	"""What a compiled search is built from: the surfaces' frames and their geometry managers' state."""
	return (N.array([s._temp_frame for s in surfaces]).tobytes(),
		hash(tuple(_state(s.get_geometry_manager()) for s in surfaces)))

class _GroupPieces(object):
	"""
	The pieces of _device_groups (every surface hit in a group): keys - per surface hit, in surface
	order, the key of its group; its outgoing rays are the next ones of its group's (see _surface_order).
	"""
	def __init__(self, keys):
		self.keys = keys

class _nothing(object):
	"""A context doing nothing (for an optional GPU device context)."""
	def __enter__(self):
		return self
	def __exit__(self, *exc):
		return False

class TracerEngine():
	"""
	Tracer Engine implements that actual ray tracing. It keeps track of the number
	of objects, and determines which rays intersected which object.
	"""
	# ray_tracer(optics_device=...): optics calls of fewer hits stay on the CPU, where they are
	# faster (a Reflector call breaks even at about 20000 hits on an RTX 3060 Ti).
	optics_gpu_min = 20000
	# Rays kept on the GPU: a group (surfaces sharing optics) with fewer hits is processed on a host
	# copy of the bundle, where few rays are faster (GPU calls cost their launch, whatever their size).
	device_group_min = 5000
	# Rays kept on the GPU between bounces when the closest-hit search and the optics both run
	# there (see ray_tracer); False: copied to the host at each bounce, as before.
	keep_rays_on_device = True
	def __init__(self, parent_assembly, loglevel = logging.DEBUG):
		"""
		Arguments:
		parent_assembly - the highest level assembly
		
		Attributes:
		_asm - the Assembly instance containing the model to trace through.
		"""
		self._asm = parent_assembly
		self.loglevel = loglevel

	@staticmethod
	def sparse_relevancy(surf_relevancy, nrays):
		"""
		Normalise a surface relevancy description to the sparse form used by the engine:
		a list with one element per surface, either None (all rays are relevant) or a
		sorted 1D integer array of the indices of the relevant rays.
		A dense boolean (nsurf, nrays) array is accepted for backward compatibility.
		"""
		if isinstance(surf_relevancy, N.ndarray) and surf_relevancy.ndim == 2:
			return [None if row.all() else N.flatnonzero(row) for row in surf_relevancy]
		return surf_relevancy

	def intersect_ray(self, bundle, surfaces, surf_relevancy):
		"""
		Finds the first surface intersected by each ray.
		
		Arguments:
		bundle - the RayBundle instance holding incoming rays.
		surfaces - the list of surfaces in the main assembly
		surf_relevancy - which rays each surface must test: a list of nsurf elements, each
			None (all rays) or an integer array of ray indices (see sparse_relevancy).
			A dense boolean (nsurf, nrays) array is also accepted.
		
		Returns:
		earliest_surf - a nray length array with the index of the first surface intersected (-1: none).
		surf_relevancy - the relevancy used, in sparse form.
		"""
		earliest_surf, surf_relevancy, _ = self._intersect_ray(bundle, surfaces, surf_relevancy)
		return earliest_surf, surf_relevancy

	def _intersect_ray(self, bundle, surfaces, surf_relevancy):
		"""
		intersect_ray(), also returning rays_mins: the parametric distance along each
		ray to its first hit (inf: none), used to build the hit points of selected rays.
		"""
		nrays = bundle.get_num_rays()
		surf_relevancy = self.sparse_relevancy(surf_relevancy, nrays)
		rays_mins = N.full(nrays, N.inf)
		earliest_surf = N.full(nrays, -1, dtype=int)
		if nrays == 0:
			return earliest_surf, surf_relevancy, rays_mins

		# Bounce rays off each object
		for surf_num, surf in enumerate(surfaces):
			rel = surf_relevancy[surf_num]
			if rel is None: # all rays are relevant: the whole bundle is tested
				in_rays = bundle
			elif len(rel) == 0: # not a relevant surface for intersection, next surface
				continue
			else: # ...otherwise the relevant rays only, copied from the bundle when read
				in_rays = RayBundleView(bundle, rel)

			# Fills the stack assigning rays to surfaces hit.
			surf_stack = surf.register_incoming(in_rays) # find intersections using surface geometry manager
			surf_stack[surf_stack==0.] = N.inf # if intersection distance is 0, set this as not an intersection
			# compare intersection distance with this surface with rays_mins relevant for this surface to find if the currently detected hit is the earliest.
			earlier_hit = surf_stack < (rays_mins if rel is None else rays_mins[rel])
			if earlier_hit.any():
				hit_idx = N.flatnonzero(earlier_hit) if rel is None else rel[earlier_hit]
				rays_mins[hit_idx] = surf_stack[earlier_hit]
				earliest_surf[hit_idx] = surf_num
		return earliest_surf, surf_relevancy, rays_mins

	def _compiled_intersect_ray(self, bundle, surfaces, closest):
		"""
		_intersect_ray() with a compiled closest-hit search (closest: a
		warp_backend.WarpClosestHit). Surfaces it does not support are intersected here, with
		every ray, and merged in surface order. Each surface hit is registered with exactly
		the rays that hit it, in ray order.

		Returns: earliest_surf, surf_relevancy (per surface: the rays registered, None for
		the whole bundle or a surface not hit), rays_mins, as _intersect_ray(); and any_inter,
		False if no ray can hit anything (nothing was registered then). Only the surfaces hit
		are visited: scenes of many surfaces (meshes) cost the hits, not the surface count.
		"""
		search = closest.for_rays(bundle.get_num_rays()) # small bundles: on the CPU, same hits
		if self._want_normals:
			earliest_surf, rays_mins, any_inter, self._kernel_normals = search.closest_hit(bundle, normals=True)
		else:
			earliest_surf, rays_mins, any_inter = search.closest_hit(bundle)
		nsurfs = len(surfaces)
		relevancy = [None]*nsurfs
		if not any_inter:
			return earliest_surf, relevancy, rays_mins, False
		for s in closest.unsupported:
			surf_stack = surfaces[s].register_incoming(bundle)
			surf_stack[surf_stack==0.] = N.inf
			# Same outcome as the sequential loop: an equal hit goes to the lower index.
			earlier = (surf_stack < rays_mins) | ((surf_stack == rays_mins) & (s < earliest_surf))
			rays_mins[earlier] = surf_stack[earlier]
			earliest_surf[earlier] = s
		order = N.argsort(earliest_surf, kind='stable') # rays of each surface in increasing order
		counts = N.bincount(earliest_surf + 1, minlength=nsurfs + 1)
		starts = N.concatenate(([0], N.cumsum(counts)))
		unsupported = set(closest.unsupported.tolist())
		for s in N.flatnonzero(counts[1:]).tolist():
			if s in unsupported:
				continue # registered with the whole bundle
			rel = order[starts[s+1]:starts[s+2]]
			relevancy[s] = rel
			surfaces[s].register_hits(RayBundleView(bundle, rel))
		return earliest_surf, relevancy, rays_mins, True

	def _group_outgoing(self, bundle, rays_mins, surfaces, groups, record, weak_ray_pos, min_energy):
		"""
		One call of each shared optical function for the hits of all its surfaces (groups: see
		ray_tracer), appended to record and weak_ray_pos (the record index of group g is stored
		as g['record']); the surfaces are selected together (hit points, normals), and each
		surface's accountants count their part.
		"""
		for g in groups.values():
			members = g['surfaces']
			if 'counts' in g: # rays kept on the GPU (_device_groups): hits are indices in bundle
				counts, rays = g['counts'], g['rays']
			else:
				counts, rays = [len(h) for h in g['hits']], N.concatenate(g['rays'])
			starts = N.concatenate(([0], N.cumsum(counts)))
			info = self._surface_info(surfaces)
			opts = [info['opts'][s] for s in members]
			uniform = info['uniform'].get(id(g['model'])) # the accountant classes of all the function's surfaces, if the same
			kinds = [uniform]*len(members) if uniform is not None else [info['kinds'][s] for s in members]
			b, mins, kernel_normals = bundle, rays_mins, getattr(self, '_kernel_normals', None)
			back = False # outgoing rays to bring back to the GPU
			parent_of = None # for a group copied to the host: its rays' indices in bundle
			unsupported = small = False
			if xp_of(rays) is not N:
				unsupported = not self._group_on_device(g['model'], kinds, spectral.is_hyperspectral(bundle))
				small = len(rays) < self.device_group_min
			if unsupported or small:
				# a host copy of the group's rays only (not of the whole bundle), indexed in hit order
				b = bundle.inherit(rays).on(N)
				mins = to_numpy(rays_mins[rays])
				kernel_normals = None if kernel_normals is None else to_numpy(kernel_normals[:,rays])
				parent_of = to_numpy(rays)
				rays, back = N.arange(len(parent_of)), True
				if unsupported:
					self.host_groups += 1
				else:
					self.small_groups += 1
				for s in members:
					surfaces[s].register_hits(b)
			v, d, prm = b.get_vertices()[:,rays], b.get_directions()[:,rays], mins[rays]
			points = v + prm*d # as GeometryManager.select_rays
			geoms = [info['geoms'][s] for s in members]
			if xp_of(rays) is N:
				# Surface.select_rays, with the group's values. Not needed for groups processed with
				# their rays on the GPU: their optics and accountants only see the group's geometry.
				for k, s in enumerate(members):
					sl = slice(starts[k], starts[k+1])
					surfaces[s]._selected = geoms[k]._idxs = g['hits'][k] if 'hits' in g else rays[sl]
					geoms[k]._prm, geoms[k]._global = prm[sl], points[:,sl]
			if self._want_normals:
				hits_geom = _HitsGeometry(geoms, counts, v, d, prm, points, kernel_normals[:,rays],
					self._kernel_supported[members])
			else:
				hits_geom = _HitsGeometry(geoms, counts, v, d, prm, points)
			hits_geom.surfaces = [info['surfaces'][s] for s in members]
			if self._optics_xp is not None and (xp_of(rays) is not N or len(rays) >= self.optics_gpu_min):
				hits_geom.xp = self._optics_xp # optics parts evaluated on the GPU (see Reflector)
				with self._optics_gpu:
					outg = g['model'](hits_geom, b, rays)
			else:
				outg = g['model'](hits_geom, b, rays) # parents: indices in bundle
			out_starts = self._outgoing_starts(outg, rays, starts)
			g['out_counts'] = N.diff(out_starts)
			accs = [a for o in opts if isinstance(o, AccountedOptics) for a in o.accountants]
			extras = optics_extras(g['model'], accs) # per outgoing ray (attenuations)
			if len(set(kinds)) == 1 and all(a.splittable for a in kinds[0]):
				# The same accountants everywhere, recording per-ray arrays: counted once for the
				# group, and each surface's part (of its hits or outgoing rays) appended to its own
				# accountants.
				for j, cls in enumerate(kinds[0]):
					acc = cls()
					acc.count(geometry=hits_geom, rays=b, selector=rays, new_bundle=outg,
						**dict((v, extras[v]) for v in cls.extra if v in extras))
					acc.split([o.accountants[j] for o in opts], out_starts if cls.per == 'outgoing' else starts)
			else:
				for k, s in enumerate(members):
					if kinds[k]:
						sl = slice(out_starts[k], out_starts[k+1])
						part = RayBundleView(outg, N.arange(sl.start, sl.stop))
						opts[k].count(geoms[k], surfaces[s]._current_bundle, surfaces[s]._selected, part,
							extras=dict((v, a[..., sl]) for v, a in extras.items()))
			if xp_of(rays) is N: # (groups with their rays on the GPU keep nothing on the surfaces)
				for s in members:
					surfaces[s].done()
				self._unframe(members)
			if parent_of is not None: # parents: from the group's copy to bundle
				outg.set_parents(parent_of[to_numpy(outg.get_parents())])
			if back:
				with self._optics_gpu:
					outg = outg.on(self._optics_xp)
			g['record'] = len(record)
			record.append(outg)
			weak_ray_pos.append(outg.get_energy() <= min_energy)

	@staticmethod
	def _outgoing_starts(outg, rays, starts):
		"""
		Boundaries of the surfaces' outgoing rays in a group's outgoing bundle (in hit order: the rays
		of the k-th surface, whose hits are rays[starts[k]:starts[k+1]], are contiguous).
		"""
		parents = outg.get_parents()
		xp = xp_of(parents, rays)
		if len(parents) == len(rays) and bool(xp.array_equal(parents, rays)): # one ray per hit
			return starts
		where = xp.empty(int(rays.max()) + 1 if len(rays) else 0, dtype=int)
		where[rays] = xp.arange(len(rays))
		member = xp.searchsorted(xp.asarray(starts), where[parents], side='right') - 1
		if bool(xp.any(xp.diff(member) < 0)):
			raise ValueError('Grouped optics must give their outgoing rays in hit order')
		return N.concatenate(([0], N.cumsum(to_numpy(xp.bincount(member, minlength=len(starts) - 1)))))

	@staticmethod
	def _group_on_device(model, kinds, hyperspectral=False):
		"""
		True if a group's hits can be processed with its rays on the GPU: optics that support it
		(on_device_rays(hyperspectral)), and accountants counted once for the group (the same splittable
		ones).
		"""
		return getattr(model, 'on_device_rays', lambda h=False: False)(hyperspectral) and len(set(kinds)) == 1 and \
			all(a.splittable for a in kinds[0])

	def _device_groups(self, bundle, front_surf, surfaces, group_of):
		"""
		The groups and pieces of ray_tracer's surface loop for rays kept on the GPU (every surface
		in a group): the rays sorted once by (group, surface) - a stable sort, so in ray order for each
		surface -, and every surface hit registered with the whole bundle (its hits: indices in it).
		"""
		xp = xp_of(front_surf)
		nsurfs = len(surfaces)
		if getattr(self, '_group_index', None) is None:
			models, index = {}, N.empty(nsurfs + 1, dtype=int)
			for s, m in enumerate(group_of):
				index[s] = models.setdefault(id(m), (len(models), m))[0]
			index[nsurfs] = len(models) # rays hitting nothing: last
			self._group_index = (index, [m for _, m in sorted(models.values(), key=lambda x: x[0])], xp.asarray(index))
		index, models, index_dev = self._group_index
		key = index_dev[front_surf]*(nsurfs + 1) + front_surf # front_surf -1: index[-1], the last group
		order = xp.argsort(key)
		counts = to_numpy(xp.bincount(front_surf + 1, minlength=nsurfs + 1))[1:]
		hit = N.flatnonzero(counts)
		# no bundle kept on the surfaces (groups processed on the host register their copy): their
		# geometries' working frames only, once per trace (see _unframe)
		need = hit[~self._framed[hit]]
		for s in need.tolist():
			surfaces[s].register_frame()
		self._framed[need] = True
		gi_of_hit = index[hit]
		made, pos = [], 0
		for gi in N.unique(gi_of_hit):
			members = hit[gi_of_hit == gi]
			c = counts[members]
			model = models[gi]
			made.append((members[0], id(model), {'model': model, 'surfaces': members.tolist(), 'counts': c,
				'rays': order[pos:pos + c.sum()]}))
			pos += c.sum()
		# Processed in the order of their first surface hit, as ray_tracer's surface loop does (the
		# order in which they draw random numbers).
		groups = dict((key, g) for _, key, g in sorted(made, key=lambda x: x[0]))
		keys = N.array([id(m) for m in models], dtype=object)
		return groups, _GroupPieces(keys[gi_of_hit])

	@staticmethod
	def _surface_order(full, weak, record, groups, pieces):
		"""
		The concatenated outgoing rays (and weak flags) back in surface order: each group's rays
		were appended, in surface order within the group, after the other surfaces' rays.
		pieces - per surface hit, in surface order: (record index, ray count) or (('group', key, k), None)
			for the k-th surface of a group.
		"""
		starts = N.concatenate(([0], N.cumsum([r.get_num_rays() for r in record])))
		if isinstance(pieces, _GroupPieces): # every surface in a group (_device_groups)
			first = N.empty(len(pieces.keys), dtype=int)
			count = N.empty(len(pieces.keys), dtype=int)
			for key, g in groups.items():
				sel = N.flatnonzero(pieces.keys == key) # the group's surfaces, in order
				c = g['out_counts']
				count[sel] = c
				first[sel] = starts[g['record']] + N.cumsum(c) - c
		else:
			next_ray = dict((key, starts[g['record']]) for key, g in groups.items())
			first, count = [], []
			for where, n in pieces:
				if isinstance(where, tuple):
					n = groups[where[1]]['out_counts'][where[2]]
					f = next_ray[where[1]]
					next_ray[where[1]] = f + n
				else:
					f = starts[where]
				first.append(f)
				count.append(n)
			first, count = N.asarray(first, dtype=int), N.asarray(count, dtype=int)
		order = N.repeat(first - (N.cumsum(count) - count), count) + N.arange(int(count.sum()))
		return full.inherit(order), weak[order]

	def _surface_info(self, surfaces):
		"""
		Per-surface lookups of this trace (fixed during it): optics managers, accountant classes,
		geometry managers, the surfaces; and per shared optical function (id), the accountant classes
		of all its surfaces when they are the same.
		"""
		info = self._surf_info
		if info is None:
			opts = [s.get_optics_manager() for s in surfaces]
			kinds = [tuple(type(a) for a in o.accountants) if isinstance(o, AccountedOptics) else () for o in opts]
			uniform, mixed = {}, set()
			for m, k in zip(self._group_of, kinds):
				f = id(m)
				if uniform.setdefault(f, k) != k:
					mixed.add(f)
			for f in mixed:
				del uniform[f]
			info = self._surf_info = {'opts': opts, 'kinds': kinds, 'uniform': uniform, 'surfaces': list(surfaces),
				'geoms': [s.get_geometry_manager() for s in surfaces]}
		return info

	def _unframe(self, idx):
		"""Surfaces idx were done(): their working frames to register again (see _device_groups)."""
		if getattr(self, '_framed', None) is not None:
			self._framed[idx] = False

	def _kd_key(self, accel, kwargs):
		"""
		Fingerprint of what the Kd tree is built from: the options, and for each object its number of
		surfaces and the state of its boundaries (all their arrays and numbers, e.g. global boxes).
		"""
		def state(b):
			out = [type(b).__name__]
			for k in sorted(vars(b)):
				v = vars(b)[k]
				if isinstance(v, N.ndarray):
					out.append((k, v.shape, v.dtype.str, v.tobytes()))
				elif isinstance(v, (int, float, complex, str, bool, type(None))):
					out.append((k, v))
			return tuple(out)
		objects = self._asm.get_objects()
		return (accel, tuple(sorted((k, repr(v)) for k, v in kwargs.items())),
			tuple((id(o), len(o.get_surfaces()), tuple(state(b) for b in o.get_boundaries())) for o in objects))

	@contextlib.contextmanager
	def fixed_scene(self):
		"""
		Context in which the scene does not change (no moved surface, no changed geometry): the
		traces in it compile the scene for the Warp closest-hit search (backend='warp') once, and
		reuse it. Used by backward tracing over its batches, bands and shadow rays; nested
		contexts share the outermost one.
		"""
		outer = getattr(self, '_compiled_scope', None)
		if outer is None:
			self._compiled_scope = {}
		try:
			yield self
		finally:
			if outer is None:
				self._compiled_scope = None

	def warp_closest_hit(self, surfaces, kd_tree, device):
		"""
		The compiled closest-hit search of surfaces (warp_backend.WarpClosestHit): reused in a
		fixed_scene() as is, and across traces while the surfaces are unchanged (_scene_fingerprint:
		their frames and geometries).
		"""
		from tracer.warp_backend import WarpClosestHit
		scope = getattr(self, '_compiled_scope', None)
		key = (id(kd_tree), len(surfaces), device)
		def same(h):
			return h is not None and h._kd_tree is kd_tree and (h._surfaces is surfaces or list(h._surfaces) == list(surfaces))
		if scope is not None and same(scope.get(key)):
			return scope[key]
		fp = _scene_fingerprint(surfaces)
		cached = getattr(self, '_compiled_kept', None) # (key, fingerprint, search)
		if cached is not None and cached[0] == key and cached[1] == fp and same(cached[2]):
			hit = cached[2]
		else:
			hit = WarpClosestHit(surfaces, kd_tree, device)
			self._compiled_kept = (key, fp, hit)
		if scope is not None:
			scope[key] = hit
		return hit

	def build_kd_tree(self, accel=True, force=False, **kwargs):
		"""
		Build the Kd tree of the assembly as ray_tracer(accel=accel, Kd_Tree=None, **kwargs) does
		(accel: True or 'fast'), store it as self.Kd_Tree and return it: to reuse it in several traces.
		The tree is kept and returned again while the objects, their boundaries (positions included)
		and the options are unchanged; force - build it anyway.
		"""
		key = self._kd_key(accel, kwargs)
		if not force and getattr(self, 'Kd_Tree', None) is not None and getattr(self, '_kd_tree_key', None) == key:
			return self.Kd_Tree
		self._kd_tree_key = None
		num_surfs = len(self._asm.get_surfaces())
		max_depth = 8+1.3*N.log(num_surfs)
		logging.log(self.loglevel, 'Maximum Kd tree depth %i'%max_depth)
		kwargs.setdefault('min_leaf', 1)
		self.Kd_Tree = KdTree(self._asm, max_depth, loglevel=self.loglevel, fast=accel == 'fast', **kwargs)
		self._kd_tree_key = key
		return self.Kd_Tree

	def ray_tracer(self, bundle, reps=100, min_energy=1e-10, tree=True, accel=False, Kd_Tree=None, escape=None,
			keep_last=True, backend='numpy', device=None, group_optics=True, optics_device=None, single=False,
			after_optics=None, **kwargs):
		"""
		Creates a ray bundle or uses a reflected ray bundle, and intersects it
		with all objects, uses intersect_ray(). Based on the intersections,
		generates an outgoing ray in accordance with way the incoming ray
		reflects or refracts off any surfaces.
		
		Arguments:
		bundle - the initial incoming bundle
		reps - stop iteration after this many ray bundles were generated (i.e. 
			after the original rays intersected some surface this many times).
		min_energy - the minimum energy the rays have to have continue tracking
			them; rays with a lower energy are discarded. A float.
		tree - a list  used for track parent rays and child rays. Each element
			of the list is a ray bundle created after one iteration of the 
			tracer. Each bundle contains an array listing the parent ray in the
			previous bundle (see ray_bundle.py). When a ray branches, the child
			rays point back to the same index representing that same parent ray.
			Otherwise, the index of each ray points to the ray in the previous
			branch.tree. If True, register each bundle in self.tree, otherwise only
			register the last bundle.
		accel - False (default), True to enable Kd_Tree acceleration, or 'fast' for a
			Kd_Tree built with a reduced number of candidate split planes.
		Kd_Tree - pre-determined acceleration structure given to avoid the tree buidling.
		escape - optional callable, called with a RayBundle of the rays that hit nothing at
			each iteration (rays leaving the scene), before they are discarded. Used e.g. by
			backward tracing to score emitters at infinity (see tracer.backward).
		keep_last - with tree=False, register the last bundle in self.tree (default). False
			registers an empty bundle instead, and saves memory: the last bundle is otherwise
			kept alive, beside the next one, during each iteration.
		backend - 'numpy' (default), or 'warp' for the closest-hit search compiled with NVIDIA
			Warp (tracer.warp_backend; needs accel). Flat and quadric surfaces are intersected
			in the kernel, with the same hits as with 'numpy'; the few types it does not
			support (see tracer.warp_backend), with NumPy.
		device - for backend='warp': 'cpu', 'cuda', 'cuda:0'... Default: a GPU if any.
		group_optics - with accel: surfaces sharing an optical function (see
			optics_callables.copy_optical_manager and Receiver) are processed in one call per
			iteration, each with its own accountants; the outgoing rays stay in surface order.
			Results are the same as with False (one call per surface), except that stochastic
			optics draw their random numbers in another order.
		after_optics - None, or a function called after the optics of each iteration (before the
			next bundle is made): e.g. backward tracing's next-event estimation of the whole bounce.
		single - backend='warp' on a GPU: the closest-hit search in single precision, each hit then
			computed in double precision on the surface it chose (see warp_backend.WarpClosestHit:
			hits within single-precision rounding of each other may be told apart differently).
			With every surface in the compiled search, the rays are kept in single precision
			between iterations, but their vertices (RayBundle.to_single).
			For rendering; False (default): the double-precision search, exact to the NumPy hits.
		optics_device - None (default): optics on the CPU. 'cuda' or 'cuda:<n>': the optics of
			grouped surfaces (group_optics) run on that GPU with CuPy, where their parts support it
			(Reflector with Constant or Angular absorptance, Specular, Diffuse or SpecularDiffuse
			distributions, SlopeError normals; rays with one wavelength each). Their random numbers
			then come from CuPy's generator (cupy.random.seed): the same results in distribution,
			not ray by ray. Surfaces with optics of their own are processed as groups of one, and
			calls of fewer than TracerEngine.optics_gpu_min hits stay on the CPU (faster there).
			With backend='warp' on the same GPU, every surface in the kernel and in a group, and rays
			without spectra, the rays stay on the GPU between bounces (bundles of at least
			WarpClosestHit.SMALL rays; TracerEngine.keep_rays_on_device = False to disable), hyperspectral
			rays with their spectra. Optics with on_device_rays() (Reflector with GPU parts, BRDFs
			included, with or without a medium; Refractor with one ray per hit; Periodic; Transparent;
			backward tracing's adjoint optics with next-event estimation through them) process them there;
			other groups, groups with different or unsplittable accountants, and groups of fewer than
			TracerEngine.device_group_min hits (faster on the CPU) get a host copy. The tree, records
			and escaping rays are on the host.
		
		Returns: 
		A tuple containing an array of vertices and an array of the the direcitons
		of the last outgoing raybundle (note that the vertices of the new bundle are the 
		intersection points of the previous incoming bundle)
		
		NB: the order of the rays within the arrays may change, but they are tracked
		by the ray tree
		"""

		if accel not in (False, True, 'fast'):
			raise ValueError(f"accel must be False, True or 'fast', got {accel!r}")
		if backend not in ('numpy', 'warp'):
			raise ValueError(f"backend must be 'numpy' or 'warp', got {backend!r}")
		if backend == 'warp' and not accel:
			raise ValueError("backend='warp' needs accel=True or 'fast': the kernel walks the Kd tree")
		self.reps = reps
		self.minener = min_energy
		self.tree = RayTree()
		# The compiled closest-hit search of this trace (backend='warp'), also used by callers that
		# cast rays of their own during the trace (backward tracing's shadow rays). None otherwise.
		self.compiled_hit = None
		bund = bundle
		initial_energy = N.sum(bundle.get_energy())
		del bundle # bund is replaced at each iteration: the caller's bundle need not stay alive here
		if tree is True:
			self.tree.append(bund)

		# A list of surfaces and their matching objects:
		surfaces = self._asm.get_surfaces()
		objects = self._asm.get_objects()

		num_surfs = len(surfaces)
		num_rays = bund.get_num_rays()

		compiled = None # the compiled closest-hit search (backend='warp')
		single_rays = False
		if accel:
			if Kd_Tree is None:
				self.build_kd_tree(accel, **kwargs)
			else:
				if Kd_Tree is not getattr(self, 'Kd_Tree', None):
					self._kd_tree_key = None # a tree of the user's: not the cached one
				self.Kd_Tree = Kd_Tree
			compiled = None
			if backend == 'warp':
				compiled = self.compiled_hit = self.warp_closest_hit(surfaces, self.Kd_Tree, device)
				compiled.single = bool(single)
				# Rays kept in single precision with the single-precision search on a GPU only, every
				# surface searched there (the NumPy intersections take exact vertices)
				single_rays = compiled.single and compiled.device != 'cpu' and not len(compiled.unsupported)
				if single_rays:
					bund.to_single()
				logging.log(self.loglevel, f'Warp closest hit on {compiled.device}; '
					f'{len(compiled.unsupported)} of {num_surfs} surfaces intersected with NumPy')
		else: # these are legacy arrays from the original code from Y. Meller. The objective is that the objects, through their own_rays and surface_for_next_iteration methods, drive the next bundle restrictions. It requires object-specific interaction managementm which is less relevant if we use a generic binary tree type acceleration.
			surfs_per_obj = [len(obj.get_surfaces()) for obj in objects]
			surfs_until_obj = N.hstack((N.r_[0], N.add.accumulate(surfs_per_obj)))
			surf_ownership = N.repeat(N.arange(len(objects)), surfs_per_obj)
			ray_ownership = -1*N.ones(num_rays)
			surfs_relevancy = [None]*num_surfs # every surface tests every ray

		self._optics_xp = None
		if optics_device is not None:
			import cupy
			if not (optics_device == 'cuda' or str(optics_device).startswith('cuda:')):
				raise ValueError(f"optics_device must be None, 'cuda' or 'cuda:<n>', got {optics_device!r}")
			self._optics_xp = cupy
			self._optics_gpu = cupy.cuda.Device(int(optics_device.split(':')[1]) if ':' in optics_device else 0)
		self._want_normals = False
		if accel and group_optics:
			# Optical functions shared by several surfaces: their hits are processed in one call.
			models = [shared_optics(s.get_optics_manager()) for s in surfaces]
			users = {}
			for m in models:
				if m is not None:
					users[id(m)] = users.get(id(m), 0) + 1
			# With optics on the GPU, a function of one surface is a group too (the GPU path is the
			# group's): the same steps as surface by surface.
			alone = 1 if self._optics_xp is not None else 2
			group_of = [m if m is not None and users[id(m)] >= alone else None for m in models]
			if compiled is not None and any(m is not None for m in group_of):
				# The compiled search also gives the normals at the hits of the surfaces it supports.
				self._want_normals = True
				self._kernel_supported = compiled.kinds >= 0 # not UNSUPPORTED
		# Rays kept on the GPU between bounces: when the closest-hit search and the optics run on the
		# same GPU, every surface is intersected in the kernel and processed in a group, and the rays
		# carry no spectra. Bundles of fewer than the kernel's SMALL rays go back to the host.
		device_rays = False
		if self.keep_rays_on_device and compiled is not None and self._optics_xp is not None and group_optics \
				and not len(compiled.unsupported) and all(m is not None for m in group_of) \
				and (spectral.is_hyperspectral(bund) or getattr(bund, '_spectra', None) is None):
			import warp as wp
			dev = wp.get_device(compiled.device)
			device_rays = dev.is_cuda and dev.ordinal == self._optics_gpu.id
		self._group_index = None
		self._surf_info = None
		self._group_of = group_of if accel and group_optics else [None]*num_surfs
		self._framed = N.zeros(num_surfs, dtype=bool) # surfaces with their working frame registered (_device_groups)
		self.host_groups = 0 # group calls of this trace processed on the host with the rays on the GPU (optics)
		self.small_groups = 0 # ... and those with too few hits (device_group_min)
		last_full = concatenate_rays([])
		for i in range(reps):
			t0 = time.time()
			on_device = device_rays and bund.get_num_rays() >= compiled.SMALL
			if on_device != (xp_of(bund.get_vertices()) is not N):
				with (self._optics_gpu if device_rays else _nothing()):
					bund = bund.on(self._optics_xp if on_device else N)
			if accel:
				if on_device:
					with self._optics_gpu:
						front_surf, rays_mins, any_inter, self._kernel_normals = compiled.closest_hit(bund, normals=True)
				elif compiled is not None:
					front_surf, owned_rays, rays_mins, any_inter = self._compiled_intersect_ray(bund, surfaces, compiled)
				else:
					any_inter, surfs_relevancy = self.Kd_Tree.traversal(bund)
				t0 = time.time()
				if not any_inter:
					# No ray can hit anything: all rays escape, same outcome as an empty outgoing bundle.
					if escape is not None and bund.get_num_rays():
						escape(bund.on(N) if on_device else bund)
					bund = concatenate_rays([])
					logging.log(self.loglevel, 'Ray bundle depleted')
					break
			if not accel or compiled is None:
				front_surf, owned_rays, rays_mins = self._intersect_ray(bund, surfaces, surfs_relevancy)
			if single_rays and on_device and self._kernel_normals is not None: # (distances stay double: the next vertices)
				self._kernel_normals = self._kernel_normals.astype(N.float32)
			if escape is not None:
				escaping = N.flatnonzero(front_surf == -1)
				if len(escaping):
					escape(bund.inherit(escaping).on(N) if on_device else bund.inherit(escaping))

			record = [] # outgoing bundles of each surface, before culling weak rays
			weak_ray_pos = []
			if not accel:
				out_ray_own = []
				# Rays (indices in the next bundle) that objects exclude from their own surfaces.
				# Only exclusions are stored: by default every surface tests every ray.
				excluded = [[] for _ in range(num_surfs)]
				offset = 0 # index of the first ray of the current surface's outgoing rays in the next bundle

			grouping = accel and group_optics and any(m is not None for m in group_of)
			groups = {} # id(shared optical function) -> [function, surfaces, global ray indices]
			pieces = [] # with grouping: per surface hit, (record index or group key, ray count)
			if on_device:
				with self._optics_gpu:
					groups, pieces = self._device_groups(bund, front_surf, surfaces, group_of)
			if on_device: # on the GPU: all in groups
				visit = ()
			elif accel and compiled is not None: # only the surfaces hit, and those registered with every ray
				visit = sorted(set(N.unique(front_surf[front_surf >= 0]).tolist()) | set(compiled.unsupported.tolist()))
			else:
				visit = range(num_surfs)
			for surf_idx in visit:

				rel = owned_rays[surf_idx]
				intersections = (front_surf if rel is None else front_surf[rel]) == surf_idx # -1 are excluded automagically here
				if not intersections.any():
					surfaces[surf_idx].done()
					self._framed[surf_idx] = False
					continue
					
				hits = N.flatnonzero(intersections)
				if grouping and group_of[surf_idx] is not None:
					model = group_of[surf_idx]
					g = groups.setdefault(id(model), {'model': model, 'surfaces': [], 'hits': [], 'rays': []})
					g['surfaces'].append(surf_idx)
					g['hits'].append(hits)
					g['rays'].append(hits if rel is None else rel[hits])
					pieces.append((('group', id(model), len(g['surfaces']) - 1), None))
					continue # selected and processed with the other surfaces of the group, below
				surfaces[surf_idx].select_rays(hits, rays_mins[hits if rel is None else rel[hits]])
				new_outg = surfaces[surf_idx].get_outgoing()
				
				# Fix parent indexing to refer to the full original bundle:
				parents = new_outg.get_parents() if rel is None else rel[new_outg.get_parents()]
				new_outg.set_parents(parents)

				# Add to record before culling low_energy rays
				if grouping:
					pieces.append((len(record), new_outg.get_num_rays()))
				record.append(new_outg)

				# Flag rays with negligible energies, culled after concatenation
				delete = new_outg.get_energy() <= min_energy
				weak_ray_pos.append(delete)
				surfaces[surf_idx].done()
				self._framed[surf_idx] = False

				if not accel:
					# Legacy object-driven relevancy works on the culled bundle of this surface:
					if delete.any():
						new_outg = new_outg.delete_rays(N.nonzero(delete)[0])
					# Add new ray-ownership information to the total list:
					obj_idx = surf_ownership[surf_idx]
					surf_rel_idx = surf_idx - surfs_until_obj[obj_idx]
					object_owns_outg = objects[obj_idx].own_rays(new_outg, surf_rel_idx)
					out_ray_own.append(N.where(object_owns_outg, obj_idx, -1))

					# Surface-relevancy information: surfaces of other objects test all of
					# these rays; the object decides for its own surfaces.
					own_relev = objects[obj_idx].surfaces_for_next_iteration(new_outg, surf_rel_idx)
					if not own_relev.all():
						for k, s in enumerate(range(surfs_until_obj[obj_idx], surfs_until_obj[obj_idx+1])):
							skipped = N.flatnonzero(~own_relev[k])
							if len(skipped):
								excluded[s].append(skipped + offset)
					offset += new_outg.get_num_rays()					

			with (self._optics_gpu if on_device else _nothing()):
				if groups:
					self._group_outgoing(bund, rays_mins, surfaces, groups, record, weak_ray_pos, min_energy)
				if after_optics is not None:
					after_optics()
				# Single concatenation of all outgoing rays, then split into the next bundle
				# (rays above min_energy, in surface order) and the weak rays.
				# Peak memory: per-surface bundles + one concatenated copy + the culled bundle.
				full, bund = self._next_bundle(record, weak_ray_pos, groups, pieces, tree)
				if single_rays:
					bund.to_single() # optics computing in double precision: their results stored in single
			record = None # release the per-surface bundles
			weak_ray_pos = None

			if tree:
				# stores parent branch for purposes of ray tracking (on the host)
				if full.get_num_rays() != 0:
					self.tree.append(full.on(N) if on_device else full)
			elif keep_last:
				last_full = full
			full = None
			if bund.get_num_rays() == 0:
				# All rays escaping
				logging.log(self.loglevel, 'Ray bundle depleted')
				break

			t1 = time.time()-t0
			if not accel:
				n_next = bund.get_num_rays()
				surfs_relevancy = [None if len(ex) == 0 else N.delete(N.arange(n_next), N.concatenate(ex)) for ex in excluded]
			else:
				logging.log(self.loglevel, f'trace time {t1} s')

		if not tree:
			# Save only the last bundle. Don't bother moving weak rays to end.
			self.tree.append(last_full.on(N) if xp_of(last_full.get_vertices()) is not N else last_full)
		if bund.get_num_rays() != 0:
			logging.warning(f'{bund.get_num_rays()} rays left at the end of the simulation')
			logging.warning(f'Remaining energy in last bundle: {float(N.sum(bund.get_energy()))/initial_energy*100.}%')
		return to_numpy(bund.get_vertices()), to_numpy(bund.get_directions())

	def _next_bundle(self, record, weak_ray_pos, groups, pieces, tree):
		"""
		The tree level (all outgoing rays, in surface order; with tree, the strong rays first) and
		the next bundle (the rays above min_energy) from the outgoing bundles of one iteration.
		"""
		full = concatenate_rays(record)
		weak = N.hstack(weak_ray_pos) if len(weak_ray_pos) else N.zeros(0, dtype=bool)
		if groups:
			full, weak = self._surface_order(full, weak, record, groups, pieces)
		if weak.any():
			bund = full.inherit(N.nonzero(~weak)[0])
			if tree:
				# Tree level: strong rays first (their indices match bund, so the next
				# level's parents stay valid), then the weak rays.
				full = bund + full.inherit(N.nonzero(weak)[0])
		else:
			bund = full # nothing culled: the next bundle and the tree level share the same data
		return full, bund


# vim: ts=4
