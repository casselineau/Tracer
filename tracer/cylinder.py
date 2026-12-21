"""
Geometry managers based on a cylinder along the Z axis.

References:
.. [1] http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter4.htm
"""

from .quadric import QuadricGM
from .geometry_manager import resolution_pair
import numpy as N
from tracer.array_module import xp_of
from tracer.clipping import Slab, Rectangle, Sector
import logging

class InfiniteCylinder(QuadricGM):
	"""
	A cylindrical surface infinitely long on the Z axis.
	"""
	def __init__(self, diameter):
		self._R = diameter/2.
		QuadricGM.__init__(self)

	def _normals_local(self, hits, d):
		"""The normal is radial: made from the local X,Y components of the hit."""
		normals = hits.copy()
		normals[2] = 0.
		return normals
	
	def get_ABC(self, v, d):
		"""
		Finds the coefficients of the quadratic equation for the intersection
		of the local rays and the cylinder (axis along local Z). See [1]_.

		Arguments:
		v, d - 3 by n local vertices and directions of the rays.

		Returns:
		A, B, C - satisfying A*t**2 + B*t + C = 0 such that the intersection
			points are at distance t from each ray's vertex.
		"""
		A = d[0]**2 + d[1]**2
		B = 2.*(d[0]*v[0] + d[1]*v[1])
		C = v[0]**2 + v[1]**2 - self._R**2
		return A, B, C

class FiniteCylinder(InfiniteCylinder):
	"""
	This geometry manager represents a cylinder with a given height, centered
	on its origin, (so that the top Z is at height/2).

	resolution: a number of bins along the height and around, or a pair (height bins,
	angular bins).
	"""
	resolution_axes = ('height', 'angle')

	def __init__(self, diameter, height, ang_range=[0., 2.*N.pi]):
		self._half_h = height/2.
		assert len(ang_range) == 2
		self._ang_range = ang_range
		InfiniteCylinder.__init__(self, diameter)
	
	def _clips(self):
		"""Within half the height of the local XY plane, and within the angular range (if any)."""
		sector = self._ang_range[0] > 0. or self._ang_range[1] < 2.*N.pi
		return (Slab(2, -self._half_h, self._half_h),) + ((Sector(*self._ang_range),) if sector else ())

	def _sample_parent(self, n, xp=N):
		phis = xp.random.uniform(self._ang_range[0], self._ang_range[1], n)
		points = xp.vstack((self._R*xp.cos(phis), self._R*xp.sin(phis), xp.random.uniform(-self._half_h, self._half_h, n)))
		area = self._R*(self._ang_range[1] - self._ang_range[0])*2.*self._half_h
		return points, self._unit_normals(points), area

	def _covering(self):
		from tracer.area_sampling import axial_map
		R = self._R
		return axial_map(-self._half_h, self._half_h, lambda z, xp: xp.full(z.shape, R), lambda z, xp: xp.zeros(z.shape),
			self._ang_range[0], self._ang_range[1], key=(R,))

	def _on_surface(self, points):
		xp = xp_of(points)
		if self._clipping_is(FiniteCylinder):
			return xp.ones(points.shape[1], dtype=bool) # the parent is the surface
		return InfiniteCylinder._on_surface(self, points)

	def area(self):
		if self._clipping_is(FiniteCylinder):
			return self._R*(self._ang_range[1] - self._ang_range[0])*2.*self._half_h
		return InfiniteCylinder.area(self)
	
	def mesh(self, resolution = None):
		"""
		Represent the surface as a mesh in local coordinates. Uses cylindrical
		bins, i.e. the points are equally distributed by angle and axial 
		location, not by x,y.

		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(height*pi*diameter*resolution**2))

		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		h, angs = self._bins(resolution)

		x = N.tile(self._R*N.cos(angs), (len(h), 1))
		y = N.tile(self._R*N.sin(angs), (len(h), 1))
		z = N.tile(h[:,None], (1, len(angs)))

		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):
		'''
		Cylindrical mesh based fluxmap for the dish.
		'''
		heights = local_coords[2]
		angs = N.arctan2(local_coords[1], local_coords[0])

		angs[angs<0.] = angs[angs<0.]+2.*N.pi

		h_bins, ang_bins = self._bins(resolution)
		eners = N.histogram2d(heights, angs, bins=[h_bins, ang_bins], weights=eners)[0]
		return N.hstack(eners)/self.cell_areas(resolution)

	def cell_areas(self, resolution):
		"""Areas of the cells of get_fluxmap(resolution), in the same order."""
		h_bins, ang_bins = self._bins(resolution)
		return N.hstack(self._R*N.outer(N.diff(h_bins), N.diff(ang_bins)))

	def _bins(self, resolution):
		"""Height and angle bin edges of mesh() and get_fluxmap() (default 40 x 40)."""
		n_h, n_a = self.axis_nodes(resolution)
		return n_h.edges(-self._half_h, self._half_h), n_a.edges(self._ang_range[0], self._ang_range[1])
		
class RectCutCylinder(FiniteCylinder):

	resolution_axes = None # its mesh() takes one number

	def __init__(self, diameter, height, w, h):
		FiniteCylinder.__init__(self, diameter, height)
		self.half_dims = N.array([w/2., h/2.])
		if (N.sqrt(N.sum(self.half_dims**2))<=self._R).all():
			logging.error('Bad rectangular cut cylindershape, width and height too small')
			stop

	def _clips(self):
		"""Within the cylinder height and the w by h rectangle."""
		return (Slab(2, -self._half_h, self._half_h), Rectangle(self.half_dims[0], self.half_dims[1]))

	def _arcs(self):
		"""
		Angular intervals (start, end), end > start, end possibly beyond 2*pi, where
		the cylinder wall lies inside the w by h rectangle.
		"""
		R = self._R
		hx, hy = self.half_dims
		cuts = [0., 2.*N.pi]
		if R > hx:
			ax = N.arccos(hx/R)
			cuts += [ax, N.pi-ax, N.pi+ax, 2.*N.pi-ax]
		if R > hy:
			ay = N.arcsin(hy/R)
			cuts += [ay, N.pi-ay, N.pi+ay, 2.*N.pi-ay]
		cuts = N.unique(N.clip(cuts, 0., 2.*N.pi))
		arcs = []
		for a0, a1 in zip(cuts[:-1], cuts[1:]):
			if a1 - a0 < 1e-12:
				continue
			m = (a0 + a1)/2.
			if abs(R*N.cos(m)) <= hx and abs(R*N.sin(m)) <= hy:
				if arcs and abs(arcs[-1][1] - a0) < 1e-12:
					arcs[-1][1] = a1
				else:
					arcs.append([a0, a1])
		# Join the arc ending at 2*pi with the one starting at 0.
		if len(arcs) > 1 and arcs[0][0] == 0. and arcs[-1][1] == 2.*N.pi:
			arcs[0] = [arcs[-1][0], arcs[0][1] + 2.*N.pi]
			arcs.pop()
		return arcs

	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates: one cylindrical patch
		per arc of the wall that lies inside the rectangle.

		Arguments:
		resolution - number of angular divisions for the full circle, and of axial
			divisions.

		Returns:
		x1, y1, z1, x2, y2, z2, ... - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) of each patch.
		"""
		if resolution is None:
			resolution = 40
		resolution = int(resolution)
		h = N.linspace(-self._half_h, self._half_h, resolution+1)
		meshes = []
		for a0, a1 in self._arcs():
			n = max(int(N.ceil((a1 - a0)/(2.*N.pi)*resolution)), 1)
			angs = N.linspace(a0, a1, n+1)
			meshes.append(N.tile(self._R*N.cos(angs), (len(h), 1)))
			meshes.append(N.tile(self._R*N.sin(angs), (len(h), 1)))
			meshes.append(N.tile(h[:,None], (1, len(angs))))
		return meshes


