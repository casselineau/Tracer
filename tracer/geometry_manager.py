# -*- coding: utf-8 -*-
# Define a base class for managing geometry of an optical surface.
# This is an abstract class defining the interface.
# TODO: explore abstract meta-classes in Python.

import copy
import numbers
import numpy as N
from tracer.array_module import xp_of

class Nodes(object):
	"""
	Distribution of the mesh nodes along one direction of a geometry's mesh and fluxmap: n
	bins, spaced by law:
	- 'uniform': equal bins;
	- 'cosine': finer towards both ends ((1 - cos(pi u))/2);
	- 'start' / 'end': finer towards the start / end of the direction, the bins growing
	  geometrically, the largest ratio times the smallest;
	- 'custom': fractions, the n + 1 node positions from 0 to 1 (increasing).
	Wherever a resolution takes a number of bins along a direction, a Nodes can be given
	instead (int(nodes) is its number of bins).
	"""
	LAWS = ('uniform', 'cosine', 'start', 'end', 'custom')

	def __init__(self, n=None, law='uniform', ratio=4., fractions=None):
		if law not in self.LAWS:
			raise ValueError('node law: one of %s, not %r' % (', '.join(self.LAWS), law))
		if law == 'custom':
			if fractions is None:
				raise ValueError('custom nodes need their fractions')
			f = N.asarray(fractions, dtype=float).ravel()
			if len(f) < 2 or abs(f[0]) > 1e-12 or abs(f[-1] - 1.) > 1e-12 or (N.diff(f) <= 0.).any():
				raise ValueError('custom node fractions increase from 0 to 1')
			self.fractions_ = f
			n = len(f) - 1
		else:
			self.fractions_ = None
		if law in ('start', 'end') and not ratio > 0.:
			raise ValueError('the ratio of the largest to the smallest bin is positive')
		self.n = None if n is None else int(n)
		self.law, self.ratio = law, float(ratio)

	def __int__(self):
		return 40 if self.n is None else self.n
	__index__ = __int__

	def with_count(self, n):
		"""The same law with n bins (custom nodes: their fractions resampled)."""
		if self.law == 'custom':
			f = N.interp(N.linspace(0., 1., int(n) + 1), N.linspace(0., 1., len(self.fractions_)), self.fractions_)
			return Nodes(law='custom', fractions=f)
		return Nodes(n, self.law, self.ratio)

	def fractions(self):
		"""The n + 1 node positions from 0 to 1."""
		n = int(self)
		u = N.linspace(0., 1., n + 1)
		if self.law == 'uniform':
			return u
		if self.law == 'cosine':
			return (1. - N.cos(N.pi*u))/2.
		if self.law in ('start', 'end'):
			if n < 2 or self.ratio == 1.:
				return u
			sizes = self.ratio**(N.arange(n)/(n - 1.))
			f = N.r_[0., N.cumsum(sizes)]/sizes.sum()
			return f if self.law == 'start' else (1. - f)[::-1]
		return self.fractions_.copy()

	def edges(self, lo, hi):
		"""The node positions from lo to hi."""
		if self.law == 'uniform':
			return N.linspace(lo, hi, int(self) + 1) # as before Nodes, to the last bit
		return lo + (hi - lo)*self.fractions()

	def text(self):
		if self.law == 'start':
			return 'finer at start x%g' % self.ratio
		if self.law == 'end':
			return 'finer at end x%g' % self.ratio
		return self.law

	def __eq__(self, other):
		if not isinstance(other, Nodes):
			return False
		return (self.n, self.law, self.ratio if self.law in ('start', 'end') else None) == \
			(other.n, other.law, other.ratio if other.law in ('start', 'end') else None) and \
			(self.law != 'custom' or N.array_equal(self.fractions_, other.fractions_))

	def __ne__(self, other):
		return not self == other

	def __hash__(self):
		return hash((self.n, self.law, self.ratio if self.law in ('start', 'end') else None,
			None if self.fractions_ is None else tuple(self.fractions_)))

	def __repr__(self):
		if self.law == 'custom':
			return 'Nodes(law=%r, fractions=%r)' % (self.law, self.fractions_.tolist())
		if self.law in ('start', 'end'):
			return 'Nodes(%r, %r, ratio=%g)' % (self.n, self.law, self.ratio)
		return 'Nodes(%r, %r)' % (self.n, self.law)

def resolution_nodes(resolution, default=40, factors=(1, 1), minimum=1, laws=('uniform', 'uniform')):
	"""
	Nodes along the two directions of a mesh: the counts of resolution_pair(), spaced by the
	Nodes given in resolution (a Nodes, or a pair holding numbers or Nodes), else by laws.
	"""
	n = resolution_pair(resolution, default, factors, minimum)
	if resolution is None or isinstance(resolution, Nodes) or N.ndim(resolution) == 0:
		specs = (resolution, resolution)
	else:
		specs = tuple(resolution)
	out = []
	for spec, k, law in zip(specs, n, laws):
		out.append(spec.with_count(k) if isinstance(spec, Nodes) else Nodes(k, law))
	return tuple(out)

def resolution_pair(resolution, default=40, factors=(1, 1), minimum=1):
	"""
	Bin counts (n1, n2) along the two directions of a mesh. A number r gives
	(r*factors[0], r*factors[1]); a pair is taken as it is; None means the default number.
	Each count is at least minimum.
	"""
	if resolution is None:
		resolution = default
	if isinstance(resolution, Nodes) or N.ndim(resolution) == 0:
		r = int(resolution)
		n = (r*factors[0], r*factors[1])
	else:
		n = tuple(int(v) for v in resolution)
		if len(n) != 2:
			raise ValueError('a resolution is a number or a pair of numbers, not %r' % (resolution,))
	return max(n[0], minimum), max(n[1], minimum)

def _mul_transposed(R, x):
	"""
	R.T x for a 3 by 3 R and 3 by n x, each component summed left to right, element by element.
	Not N.dot(): BLAS sums in an order (and with fused multiply-adds) that depends on n and on
	the build, so a ray's local coordinates would depend on the other rays of its bundle. Compiled
	kernels (tracer.warp_backend) use the same order.
	"""
	return N.stack([R[0,j]*x[0] + R[1,j]*x[1] + R[2,j]*x[2] for j in range(3)])

def _mul(R, x):
	"""R x for a 3 by 3 R and 3 by n x, summed in a fixed order (see _mul_transposed)."""
	return N.stack([R[i,0]*x[0] + R[i,1]*x[1] + R[i,2]*x[2] for i in range(3)])

class _EstimatedArea(Exception):
	"""Raised by GeometryManager.area() when probed for exactness (_area_is_exact)."""

_TRACE_STATE = ('_working_frame', '_working_bundle', '_idxs', '_prm', '_global')

def _same(a, b):
	if a is b:
		return True
	if isinstance(a, N.ndarray) or isinstance(b, N.ndarray):
		return isinstance(a, N.ndarray) and isinstance(b, N.ndarray) and a.shape == b.shape and N.array_equal(a, b)
	try:
		return bool(a == b)
	except Exception:
		return False

def _per_ray_proxy(geoms, counts):
	"""
	A copy of geoms[0] whose numeric attributes that differ between geoms (all of the same class)
	are arrays with one value per ray (counts rays of each), so that the class's own methods
	(e.g. _normals_local) evaluate the rays of all of them at once, with the same operations.
	None if another attribute differs.
	"""
	proxy = copy.copy(geoms[0])
	for attr, val in vars(geoms[0]).items():
		if attr in _TRACE_STATE:
			continue
		vals = [vars(g).get(attr, None) for g in geoms]
		if all(_same(val, v) for v in vals[1:]):
			continue
		if all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in vals):
			setattr(proxy, attr, N.repeat(N.array(vals, dtype=float), counts))
		else:
			return None
	return proxy

def batch_normals(geoms, counts, v, d, prm):
	"""
	The unit normals, facing the incoming rays, at the hits of several geometry managers (each
	with its working frame), as their get_normals() would return them, concatenated.
	Flat surfaces, and surfaces of a class using GeometryManager.get_normals (quadrics), are
	evaluated together, with the same operations; others call their get_normals().

	Arguments:
	geoms - the geometry managers, with their selected rays (select_rays()).
	counts - number of selected rays of each.
	v, d, prm - global vertices and directions (3 by n) and parametric distances (n) of all
		these rays, in the same order.
	"""
	from tracer.flat_surface import FlatGeometryManager
	n = sum(counts)
	out = N.empty((3, n))
	starts = N.concatenate(([0], N.cumsum(counts)))
	kinds = {}
	for k, g in enumerate(geoms):
		if not counts[k]:
			continue
		method = type(g).get_normals
		if method is FlatGeometryManager.get_normals:
			key = 'flat'
		elif method is GeometryManager.get_normals:
			key = type(g)
		else:
			key = ('own', k)
		kinds.setdefault(key, []).append(k)
	for key, members in kinds.items():
		rays = N.concatenate([N.arange(starts[k], starts[k+1]) for k in members])
		c = [counts[k] for k in members]
		F = N.repeat(N.array([geoms[k]._working_frame for k in members]), c, axis=0) # per ray
		dd = d[:,rays]
		if key == 'flat':
			z = F[:,:3,2].T
			norms = z.copy()
			norms[:, z[0]*dd[0] + z[1]*dd[1] + z[2]*dd[2] > 0.] *= -1 # FlatGeometryManager.get_normals
			out[:,rays] = norms
			continue
		proxy = None if isinstance(key, tuple) else _per_ray_proxy([geoms[k] for k in members], c)
		if proxy is None:
			for k in members:
				out[:,starts[k]:starts[k+1]] = geoms[k].get_normals()
			continue
		# GeometryManager.get_normals, with the frame of each ray
		R = F[:,:3,:3]
		mul_t = lambda x: N.stack([R[:,0,j]*x[0] + R[:,1,j]*x[1] + R[:,2,j]*x[2] for j in range(3)])
		vl = mul_t(v[:,rays] - F[:,:3,3].T)
		dl = mul_t(dd)
		normals = type(proxy)._normals_local(proxy, vl + prm[rays]*dl, dl)
		normals = normals/N.sqrt(N.sum(normals**2, axis=0))
		normals[:, N.sum(normals*dl, axis=0) > proxy._normal_flip_tol] *= -1.
		out[:,rays] = N.stack([R[:,i,0]*normals[0] + R[:,i,1]*normals[1] + R[:,i,2]*normals[2] for i in range(3)])
	return out

class GeometryManager(object):
	"""
	Base class of all geometry managers. It owns the coordinate handling of the
	trace protocol so that subclasses only deal with their local frame:

	find_intersections(frame, bundle) -> params
		Moves the rays to the local frame (frames are orthonormal, so the
		inverse transform is a transpose) and calls _intersect_local().
		No per-ray data is stored: only the frame and a reference to the bundle.
	select_rays(idxs, prm=None)
		Builds the hit points of the selected rays only.
	get_intersection_points_global(), get_normals()
		Data of the selected rays only.

	Subclasses implement:
	_intersect_local(v, d) -> params
		v, d - 3 by n local vertices and directions of the rays. Returns the
		parametric distance of the hit along each ray (+inf: no hit).
	_normals_local(hits, d) -> normals
		3 by k (not necessarily unit) normals at the local hit points. The
		base class normalises them and orients them against the incoming ray.

	Clipping (tracer.clipping): get_clips() lists the regions that keep the hits: those the class
	builds from its parameters (_clips()) and those added by clipping.clipped() (added_clips).
	"""
	# A normal is flipped to face the incoming ray when its dot product with the
	# ray direction exceeds this value.
	_normal_flip_tol = 0.
	added_clips = ()

	def _clips(self):
		"""The clips of this geometry, from its parameters (tracer.clipping). None by default."""
		return ()

	def get_clips(self):
		"""Every clip of this geometry: its own (_clips()) and those added (clipping.clipped())."""
		return tuple(self._clips()) + tuple(self.added_clips)

	def _clipping_is(self, cls):
		"""
		True if this geometry is clipped exactly as the class cls defines it: no subclass redefines
		its clips or clip test, and no clip was added (for the exact areas and sampling of cls).
		"""
		t = type(self)
		return t._clips is cls._clips and not self.added_clips and \
			getattr(t, '_in_aperture', None) is getattr(cls, '_in_aperture', None) and \
			getattr(t, '_inside_local', None) is getattr(cls, '_inside_local', None)

	def find_intersections(self, frame, ray_bundle):
		"""
		First part of the trace protocol: tell the surface about the ray bundle
		to check. Returns an array of parametric locations along the rays,
		where each ray intersects the surface (+inf if it does not).

		Arguments:
		frame - a 4x4 homogenous transform (array) representing the surface's
			frame in global coordinates.
		ray_bundle - a RayBundle instance with the information on the incoming
			bundle.
		"""
		if type(self) is GeometryManager:
			raise TypeError("Find intersections must be extended by a base class")
		self.set_working_bundle(frame, ray_bundle)
		v, d = self._to_local(ray_bundle.get_vertices(), ray_bundle.get_directions())
		return self._intersect_local(v, d)

	def set_working_bundle(self, frame, ray_bundle):
		"""
		find_intersections() without computing the intersections, for hits found elsewhere
		(e.g. by a compiled closest-hit kernel): select_rays() must then be given prm.
		"""
		self._working_frame = frame
		self._working_bundle = ray_bundle

	def _to_local(self, v, d):
		"""
		Transform global vertices and directions (3 by n) to the working frame.
		"""
		R = self._working_frame[:3,:3]
		return _mul_transposed(R, v - self._working_frame[:3,3][:,None]), _mul_transposed(R, d)

	def to_global(self, points):
		"""
		Transform local points (3 by n) to global coordinates, summed in a fixed order (see _mul).
		"""
		return _mul(self._working_frame[:3,:3], points) + self._working_frame[:3,3][:,None]

	_to_global = to_global # former name

	def _intersect_local(self, v, d):
		raise NotImplementedError("Geometry managers must implement _intersect_local()")

	def _normals_local(self, hits, d):
		raise NotImplementedError("Geometry managers must implement _normals_local()")

	def up(self):
		"""
		Returns a single direction that is considered "up" in the woking frame
		(the Z axis) in global coordinates.
		"""
		return self._working_frame[:3,2]

	def select_rays(self, idxs, prm=None):
		"""
		Inform the surface that only the rays at indices `idxs` will be used.
		Hit points are only computed for these rays.

		Arguments:
		idxs - indices into the bundle given to find_intersections().
		prm - the parametric hit distances of these rays, as returned by
			find_intersections(). Computed again for the selected rays if not given.
		"""
		v = self._working_bundle.get_vertices()[:,idxs]
		d = self._working_bundle.get_directions()[:,idxs]
		if prm is None:
			prm = self._intersect_local(*self._to_local(v, d))
		self._idxs = idxs
		self._prm = prm
		self._global = v + prm*d

	def get_intersection_points_global(self):
		"""
		Return the intersection points of the previously selected rays, in
		global coordinates (3 by k).
		"""
		return self._global

	def get_normals(self):
		"""
		Return a 3 by k array with the unit normals to the surface at each of the
		previously selected hit points, facing the incoming rays.
		"""
		v, d = self._to_local(self._working_bundle.get_vertices()[:,self._idxs],
			self._working_bundle.get_directions()[:,self._idxs])
		normals = self._normals_local(v + self._prm*d, d)
		normals = normals/N.sqrt(N.sum(normals**2, axis=0))
		normals[:, N.sum(normals*d, axis=0) > self._normal_flip_tol] *= -1.
		return _mul(self._working_frame[:3,:3], normals)

	def done(self):
		"""
		Discard internal data structures. After calling done(), the information
		on the latest trace iteration is lost.
		"""
		for attr in ('_working_frame', '_working_bundle', '_idxs', '_prm', '_global'):
			if hasattr(self, attr):
				delattr(self, attr)

	# Area sampling (optional): uniform points on the surface, used by backward-tracing
	# sensors and surface emitters (see tracer.backward). Subclasses implement
	# _sample_parent(n), uniform samples on a surface that contains this one (e.g. the
	# whole cylinder of a clipped cylinder), and _on_surface(points) when they clip it; the
	# samples outside are rejected. area() is exact where subclasses override it, otherwise
	# estimated once from the rejection rate of 10**6 samples and cached (delete _area_cache
	# if the dimensions change).
	_area_estimate_samples = 1000000

	def _sample_parent(self, n, xp=N):
		"""
		n uniform samples on a surface containing this one (xp: numpy, or cupy for samples drawn on
		the GPU).

		Returns points, normals (3 by n, local coordinates, unit normals pointing to the
		local +z for flat surfaces and away from the axis or centre for quadrics) and the
		area of that parent surface.
		"""
		raise NotImplementedError("%s does not implement area sampling" % type(self).__name__)

	def _outward_normals(self, points):
		"""
		Unit normals (3 by n, local) at local points on the surface, with a fixed orientation
		(see _sample_parent), unlike get_normals() which faces the incoming rays. Must not use
		the state of the trace (used while the engine traces).
		"""
		raise NotImplementedError("%s does not implement _outward_normals" % type(self).__name__)

	def _on_surface(self, points):
		"""Which of the local points (3 by n) of the parent surface are on this surface."""
		xp = xp_of(points)
		return xp.ones(points.shape[1], dtype=bool)

	def area(self):
		"""
		Area of the surface: exact where subclasses override this; otherwise estimated from
		_area_estimate_samples weighted samples (see sample_weighted), cached per sampling state.
		"""
		if getattr(self, '_probe_area', False):
			raise _EstimatedArea
		key = self._sampling_key()
		if getattr(self, '_area_cache', None) is None or getattr(self, '_area_key', None) != key:
			n = self._area_estimate_samples
			if self._covering() is not None:
				gm, proposal = self._proposal()
				u, v, density = proposal.sample(N, n, random=N.random.default_rng(1))
				inside = gm._in_surface(proposal.param.point(u, v, N))
				self._area_cache = float(N.sum(N.where(inside, 1./density, 0.))/n)
			else:
				points, _, parent_area = self._sample_parent(n)
				self._area_cache = parent_area*N.count_nonzero(self._on_surface(points))/float(n)
			self._area_key = key
		return self._area_cache

	# Weighted area sampling: points with known densities on a covering surface, weighted by the
	# inverse density on this surface and 0 off it. Unbiased without the area: used by the
	# backward sensors and emitters. Geometries with an exact area are sampled uniformly (weights
	# the area); the others through _covering(), a parametrisation of a covering surface sampled
	# by importance (area_sampling.GridProposal).

	def _area_is_exact(self):
		"""True if area() is exact (not estimated)."""
		self._probe_area = True
		try:
			self.area()
			return True
		except _EstimatedArea:
			return False
		finally:
			del self._probe_area

	def _covering(self):
		"""
		An area_sampling.Parametrisation of a surface covering this one, or None (then the parent
		sampler, uniform, is used with its area).
		"""
		return None

	def _in_surface(self, points):
		"""Which local points of the covering surface are on this surface (all its clips)."""
		return self._on_surface(points)

	def _framed(self):
		"""This geometry, or a copy with the identity frame if no frame was set (clips by volume)."""
		if getattr(self, '_working_frame', None) is not None:
			return self
		import copy
		gm = copy.copy(self)
		gm._working_frame = N.eye(4)
		return gm

	def _sampling_key(self):
		"""The state the samples depend on: the frame for clips by bounding volume, added clips."""
		from tracer.clipping import Bounds
		frame = b''
		if any(isinstance(c, Bounds) for c in self.get_clips()):
			frame = self._framed()._working_frame.tobytes()
		cover = self._covering()
		return frame, tuple(id(c) for c in self.added_clips), None if cover is None else cover.key

	def _proposal(self):
		"""(framed geometry, GridProposal), cached per sampling state."""
		from tracer.area_sampling import GridProposal
		key = self._sampling_key()
		cache = getattr(self, '_proposal_cache', None)
		gm = self._framed()
		if cache is None or cache[0] != key:
			cache = (key, GridProposal(self._covering(), gm._in_surface))
			self._proposal_cache = cache
		return gm, cache[1]

	def sample_weighted(self, n, xp=N):
		"""
		n points on a surface covering this one, with known densities.

		Returns points, normals (3 by n, local, see _sample_parent) and weights: the inverse area
		density of each point, 0 for those off this surface. For a function f on the surface,
		mean(f*weights) is an unbiased estimate of its integral; for geometries of exact area the
		points are uniform on the surface and the weights its area.
		"""
		n = int(n)
		if self._area_is_exact():
			points, normals, area = self.sample(n, xp=xp)
			return points, normals, xp.full(n, area)
		if self._covering() is None:
			points, normals, parent_area = self._sample_parent(n, xp=xp)
			return points, normals, xp.where(self._framed()._on_surface(points), parent_area, 0.)
		gm, proposal = self._proposal()
		u, v, density = proposal.sample(xp, n)
		points = proposal.param.point(u, v, xp)
		inside = gm._in_surface(points)
		return points, self._outward_normals(points), xp.where(inside, 1./density, 0.)

	def density(self, points):
		"""
		Area density of sample_weighted() at local points of this surface (1/area for geometries
		of exact area).
		"""
		xp = xp_of(points)
		if self._area_is_exact():
			return xp.full(points.shape[1], 1./self.area())
		if self._covering() is None:
			return xp.full(points.shape[1], 1./self._sample_parent(1)[2])
		return self._proposal()[1].density(xp, points)

	def sample(self, n, xp=N):
		"""
		n points uniformly distributed on the surface.

		Returns:
		points, normals - 3 by n local coordinates and unit normals (see _sample_parent).
		area - the area of the surface.
		"""
		n = int(n)
		points, normals = [], []
		got, tries = 0, 0
		while got < n:
			p, q, _ = self._sample_parent(max(2*(n - got), 64), xp=xp)
			keep = self._on_surface(p)
			points.append(p[:,keep])
			normals.append(q[:,keep])
			got += int(xp.count_nonzero(keep))
			tries += 1
			if got == 0 and tries > 20:
				raise ValueError("%s: no sample falls on the surface" % type(self).__name__)
		return xp.hstack(points)[:,:n], xp.hstack(normals)[:,:n], self.area()

	def get_scene_graph(self, resolution=None, frame=None):
		"""
		Any object that provides a nice QuadMesh from the previous code should be able to render in Coin3D with with the following...

		Prefer to allow objects to calculate a 'suitable' resolution based on size.

		Arguments:
		resolution - passed to mesh().
		frame - the 4x4 global frame of the surface. Unused here; geometry managers whose
			shape depends on global data (e.g. a bounding volume) use it to trim their mesh.
			Mesh points set to NaN mark holes: the faces touching them are not drawn.

		Returns a flat list x1, y1, z1, x2, y2, z2... of 2D mesh arrays, in local coordinates;
		an empty list for geometries that have no mesh (e.g. infinite surfaces).
		"""
		if not hasattr(self, 'mesh'):
			return []
		return self.mesh(self.normal_resolution(resolution))

	# Names of the two mesh directions when the resolution can be a pair (n1, n2) of bin
	# counts along them, e.g. ('height', 'angle'); None when it is one number only.
	resolution_axes = None

	def normal_resolution(self, resolution):
		"""
		The resolution as this geometry takes it: None, an int, or for geometries with
		resolution_axes a pair of ints. A pair given to a geometry without them becomes its
		larger value.
		"""
		if resolution is None:
			return None
		if isinstance(resolution, Nodes) or N.ndim(resolution) == 0:
			return resolution if isinstance(resolution, Nodes) and self.resolution_axes else int(resolution)
		pair = tuple(v if isinstance(v, Nodes) else int(v) for v in resolution)
		if len(pair) != 2:
			raise ValueError('a resolution is a number or a pair of numbers, not %r' % (resolution,))
		return pair if self.resolution_axes else max(int(v) for v in pair)

	# resolution_nodes() arguments of the geometry's two directions (see axis_nodes()).
	node_defaults = {}

	def axis_nodes(self, resolution):
		"""The Nodes along the geometry's two resolution directions for resolution."""
		return resolution_nodes(resolution, **self.node_defaults)



