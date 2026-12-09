# -*- coding: utf-8 -*-
# Define a base class for managing geometry of an optical surface.
# This is an abstract class defining the interface.
# TODO: explore abstract meta-classes in Python.

import numpy as N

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
	"""
	# A normal is flipped to face the incoming ray when its dot product with the
	# ray direction exceeds this value.
	_normal_flip_tol = 0.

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
		self._working_frame = frame
		self._working_bundle = ray_bundle
		v, d = self._to_local(ray_bundle.get_vertices(), ray_bundle.get_directions())
		return self._intersect_local(v, d)

	def _to_local(self, v, d):
		"""
		Transform global vertices and directions (3 by n) to the working frame.
		"""
		R = self._working_frame[:3,:3]
		v_l = N.dot(R.T, v - self._working_frame[:3,3][:,None])
		d_l = N.dot(R.T, d)
		return v_l, d_l

	def _to_global(self, points):
		"""
		Transform local points (3 by n, or m by 3 by n) to global coordinates.
		"""
		return N.matmul(self._working_frame[:3,:3], points) + self._working_frame[:3,3][:,None]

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
		return N.dot(self._working_frame[:3,:3], normals)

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

	def _sample_parent(self, n):
		"""
		n uniform samples on a surface containing this one.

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
		return N.ones(points.shape[1], dtype=bool)

	def area(self):
		"""Area of the surface (estimated by rejection sampling if not known exactly)."""
		if getattr(self, '_area_cache', None) is None:
			n = self._area_estimate_samples
			points, _, parent_area = self._sample_parent(n)
			self._area_cache = parent_area*N.count_nonzero(self._on_surface(points))/float(n)
		return self._area_cache

	def sample(self, n):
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
			p, q, _ = self._sample_parent(max(2*(n - got), 64))
			keep = self._on_surface(p)
			points.append(p[:,keep])
			normals.append(q[:,keep])
			got += N.count_nonzero(keep)
			tries += 1
			if got == 0 and tries > 20:
				raise ValueError("%s: no sample falls on the surface" % type(self).__name__)
		return N.hstack(points)[:,:n], N.hstack(normals)[:,:n], self.area()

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
		if resolution is not None:
			resolution = int(resolution)
		return self.mesh(resolution)


