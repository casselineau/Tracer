# -*- coding: utf-8 -*-
# Define a base class for managing geometry of an optical surface.
# This is an abstract class defining the interface.
# TODO: explore abstract meta-classes in Python.

import numpy as N

def resolution_pair(resolution, default=40, factors=(1, 1), minimum=1):
	"""
	Bin counts (n1, n2) along the two directions of a mesh. A number r gives
	(r*factors[0], r*factors[1]); a pair is taken as it is; None means the default number.
	Each count is at least minimum.
	"""
	if resolution is None:
		resolution = default
	if N.ndim(resolution) == 0:
		r = int(resolution)
		n = (r*factors[0], r*factors[1])
	else:
		n = tuple(int(v) for v in resolution)
		if len(n) != 2:
			raise ValueError('a resolution is a number or a pair of numbers, not %r' % (resolution,))
	return max(n[0], minimum), max(n[1], minimum)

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
		if N.ndim(resolution) == 0:
			return int(resolution)
		pair = tuple(int(v) for v in resolution)
		if len(pair) != 2:
			raise ValueError('a resolution is a number or a pair of numbers, not %r' % (resolution,))
		return pair if self.resolution_axes else max(pair)



