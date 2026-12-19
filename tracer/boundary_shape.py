# Implements a sphere as a bounding shape to a surface to define the exact shape of the surface

import numpy as N
from .has_frame import HasFrame
from ray_trace_utils.vector_manipulations import AABB

class BoundaryShape(HasFrame):
	"""
	Represent a surface that encloses a volume, so that it is possible to check
	whether certain points are within that volume.
	
	Boundary shapes also contain helper functions for automatically generating
	meshes for objects: boundary_recr_for_plane() helps the surfaces know the 
	extent of the required mesh.

	surfaces - for the Kd-tree acceleration: indices, in the object's get_surfaces()
		list, of the surfaces this boundary encloses. None (default): all of them.
	"""
	surfaces = None
	def __init__(self, location=None, rotation=None):
		"""
		Arguments:
		location - a 1D array of 3 components, representing the 3D location of 
			the surface's frame's origin, in the containing object's frame.
		rotation - a 3x3 array representing the rotation matrix of the surface's 
		"""
		HasFrame.__init__(self, location, rotation)
		
	def in_bounds(self, points):
		"""
		Every subclass must implement a function that says which points are in 
		the enclosed volume.
		
		Arguments: 
		points - an n by 3 array for n 3D points
		
		Returns: 
		an n-length 1D boolean array stating for each point whether it is in 
		the bounds or not.
		"""
		raise TypeError("Virtual function in_bounds() called. Implement " + \
			"this in a derived class")

	def bounding_rect_for_plane(self, transform):
		"""
		Find a rectangle on the xy plane of a given frame, which contains the
		intersection of the boundary shape and the plane.
		
		Arguments: 
		transform - a 4x4 array, the homog. transf. matrix from the global
			coordinates to the frame whose xy plane intersects the boundary 
			shape.
		
		Returns:
		xmin, xmax, ynin, ymax - of the rect, in the xy plane of the frame,
		"""
		raise TypeError("Virtual bounding_rect_for_plane() called. " + \
			"Implement this in a derived class")


class BoundaryBox(BoundaryShape):
	def __init__(self, aabb, location=None, rotation=None, surfaces=None):
		"""
		Arguments:
		AABB - axis aligned bounding box: array or list of [minpoint, maxpoint] with minpoint the lowest dimensions corner of the axis-aligned bounding box and maxpoint the the highest dimensions corner of the axis-aligned bounding box, in the local surface referential. The implementation automatically transforms these points to global coordinates each time there is a transform applied to the object/assembly.
		surfaces - indices, in the object's get_surfaces() list, of the surfaces enclosed by
			the box, used by the Kd-tree: one box per surface (or group) of a large object
			lets the tree resolve them. None (default): the box encloses all the surfaces.
		"""
		BoundaryShape.__init__(self, location, rotation)
		if surfaces is not None:
			self.surfaces = N.atleast_1d(N.asarray(surfaces, dtype=int))
		self._aabb = N.array(aabb) # local box
		self._AABB = N.array(aabb) # global box
		self.update_AABB() # usable before any transform is applied
		
	def update_AABB(self):
		minx, miny, minz = self._aabb[0]
		maxx, maxy, maxz = self._aabb[1]
		fullbox = N.ones((8, 4))
		fullbox[::2,0] = minx
		fullbox[1::2,0] = maxx
		fullbox[:,1] = miny
		fullbox[[2,3,6,7],1] = maxy
		fullbox[:4,2] = minz
		fullbox[4:,2] = maxz
		fullbox = N.dot(self._temp_frame, fullbox.T)[:3]
		self._minpoint, self._maxpoint = N.array(AABB(fullbox))
		self._AABB = N.array([self._minpoint, self._maxpoint])

	def in_bounds(self, bund_vertices):
		'''
		Test (n,3) points, in global coordinates, against the global axis-aligned box.
		Points on the box faces are inside, as for the other boundary shapes.
		'''
		return N.logical_and(bund_vertices>=self._minpoint, bund_vertices<=self._maxpoint).all(axis=1)

	def transform_frame(self, transform):
		BoundaryShape.transform_frame(self, transform)
		self.update_AABB()

class BoundarySphere(BoundaryShape):
	def __init__(self, location=None,  radius=1.):
		"""
		Arguments:
		radius - a float
		location - a 3-component column vector representing the location of the
			sphere's center, passed to the base class.
		
		Attributes:
		_radius - radius of the bounding sphere
		"""
		BoundaryShape.__init__(self, location, None)
		self._temp_loc = self._loc
		self._radius = radius

	def transform_frame(self, transform):
		"""
		Moves the centre of the sphere into global coordinates when the object or
		assembly containing the surface is transformed.
		"""
		BoundaryShape.transform_frame(self, transform)
		self._temp_loc = self._temp_frame[:3,3]
			
	def in_bounds(self, bund_vertices):
		"""
		Returns a boolean array for whether or not a ray intersection was within the 
		bounding sphere
		Arguments: bund_vertices - an array of the vertices (see base class)
		"""
		dx, dy, dz = (bund_vertices - self._temp_loc[:3]).T # summed in a fixed order (compiled clips)
		return self._radius**2 >= dx**2 + dy**2 + dz**2

	def bounding_rect_for_plane(self, transform):
		"""
		Find a rectangle on the xy plane of a given frame, which contains the
		intersection of the boundary shape and the plane.

		Arguments:
		transform - a 4x4 array, the homog. transf. matrix from the global
			coordinates to the frame whose xy plane intersects the boundary
			shape.

		Returns:
		xmin, xmax, ynin, ymax - of the rect, in the xy plane of the frame,
		"""
		cent_proj = N.dot(N.linalg.inv(transform), N.append(self._temp_loc[:3], 1))
		# cent_proj[2] is the distance from the sphere centre to the plane
		Reff = N.sqrt(self._radius**2 - cent_proj[2]**2)
		return cent_proj[0] - Reff, cent_proj[0] + Reff, \
			cent_proj[1] - Reff, cent_proj[1] + Reff

class BoundaryCylinder(BoundaryShape):
	def __init__(self, diameter=1., location=None, rotation=None):
		"""
		Defines an infinite cylinder along the Z axis as a volume in which
		intersection points are valid.
		"""
		self._R = diameter/2.
		BoundaryShape.__init__(self, location, rotation)
	
	def in_bounds(self, vertices):
		"""
		Returns a boolean array for whether or not a ray intersection was within the 
		bounding cylinder.
		
		Arguments: 
		vertices - an array of the points to check for inclusion, (n,3)
		"""
		M = N.linalg.inv(self._temp_frame)
		x, y, z = vertices.T # summed in a fixed order (compiled clips), not by BLAS
		lx = M[0,0]*x + M[0,1]*y + M[0,2]*z + M[0,3]
		ly = M[1,0]*x + M[1,1]*y + M[1,2]*z + M[1,3]
		return lx**2 + ly**2 <= self._R**2

class BoundaryPlane(BoundaryShape):
	def in_bounds(self, vertices):
		"""
		Returns a boolean array for whether or not a ray intersection is on the
		positive local Z side of the plane defined by this object's XY plane.

		Arguments:
		vertices - an array of the points to check for inclusion, (n,3)
		"""
		M = N.linalg.inv(self._temp_frame)
		x, y, z = vertices.T # summed in a fixed order (compiled clips), not by BLAS
		return M[2,0]*x + M[2,1]*y + M[2,2]*z + M[2,3] >= 0


# vim: ts=4
