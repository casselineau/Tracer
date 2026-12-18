import numpy as N
from tracer.geometry_manager import GeometryManager
from tracer.flat_surface import FiniteFlatGM
import shapely as S


class FlatSimplePolygonGM(FiniteFlatGM):
	"""
	Finds if the intersections lie in a polygon. The polygon is defined using the sequential x and y coordinates of its vertices.
	Points on the boundary are inside, as for the other flat apertures (no leak between polygons
	sharing an edge). Shapely is used for the area, bounds and meshing, not per ray.
	"""
	def __init__(self, profile):
		'''
		Argument:
		profile: an [[xs],[ys]] array with the sequential coordinates of the simple polygon vertices IN CLOCKWISE DIRECTION.
		'''	
		self.profile = profile
		FiniteFlatGM.__init__(self)

	def _in_aperture(self, x, y):
		"""Hits inside the polygon or on its boundary (see in_polygon())."""
		return in_polygon(N.asarray(self.profile, dtype=float)[:2], x, y)

	def _sample_parent(self, n):
		xmin, ymin, xmax, ymax = self._polygon().bounds
		points = N.vstack((N.random.uniform(xmin, xmax, n), N.random.uniform(ymin, ymax, n), N.zeros(n)))
		return points, self._flat_normals(n), (xmax - xmin)*(ymax - ymin)

	def area(self):
		if type(self)._in_aperture is FlatSimplePolygonGM._in_aperture:
			return self._polygon().area
		return FiniteFlatGM.area(self)

	def _polygon(self):
		"""Shapely polygon of the profile, rebuilt only if the profile changes."""
		profile = N.asarray(self.profile, dtype=float)
		cache = getattr(self, '_poly_cache', None)
		if cache is None or not N.array_equal(cache[0], profile):
			poly = S.Polygon(profile[:2].T)
			S.prepare(poly)
			cache = self._poly_cache = (profile.copy(), poly)
		return cache[1]

	def mesh(self, resolution):
		tri_resolution = 2
		if resolution is None:
			resolution = 41

		mesh = []

		poly = S.Polygon(self.profile.T)
		triangles = S.constrained_delaunay_triangles(poly)
		for t in triangles.geoms:
			xt, yt = t.exterior.xy
			xt = N.array(xt[:-1], dtype=N.float64)
			yt = N.array(yt[:-1], dtype=N.float64)
			verts = N.array([xt[1:] - xt[0], yt[1:] - yt[0], N.zeros(2)])
			alpha, beta = N.meshgrid(
				N.linspace(0, 1, tri_resolution),  # parameter along two edges
				N.linspace(0, 1, tri_resolution))  # parameter between points on edges

			x, y, z = alpha * verts[:, 1, None, None] * (1 - beta) + \
					  alpha * verts[:, 0, None, None] * beta

			mesh.append(x+xt[0])
			mesh.append(y+yt[0])
			mesh.append(N.zeros(N.shape(x)))

		return mesh


def in_polygon(profile, x, y):
	"""
	Points (x, y arrays) inside a simple polygon or on its boundary.

	profile - (2, m) vertices in sequence (either orientation; closed or not).
	Even-odd crossing rule with half-open edges ((a_y > y) != (b_y > y)), plus the points
	exactly on an edge (zero cross product within the edge's box). The same arithmetic, edge by
	edge, can be reproduced exactly in compiled kernels.
	"""
	x, y = N.asarray(x, dtype=float), N.asarray(y, dtype=float)
	ax, ay = profile[0], profile[1]
	bx, by = N.roll(ax, -1), N.roll(ay, -1)
	inside = N.zeros(N.broadcast(x, y).shape, dtype=bool)
	on_edge = N.zeros_like(inside)
	for k in range(profile.shape[1]):
		x0, y0, x1, y1 = ax[k], ay[k], bx[k], by[k]
		if (y0 > y1) or (y0 == y1 and x0 > x1): # same arithmetic for an edge in either direction
			x0, y0, x1, y1 = x1, y1, x0, y0
		if y0 != y1:
			straddle = (y0 > y) != (y1 > y)
			x_cross = x0 + (y - y0)*(x1 - x0)/(y1 - y0)
			inside ^= straddle & (x < x_cross)
		on_edge |= ((x1 - x0)*(y - y0) - (y1 - y0)*(x - x0) == 0.) & \
			(x >= min(x0, x1)) & (x <= max(x0, x1)) & (y >= y0) & (y <= y1)
	return inside | on_edge

class PerforatedPolygonGM(FlatSimplePolygonGM):

	def __init__(self, profile, extr_centers, extr_radii):
		'''
		extr_centers (2,n) is an array of n 2 component center of circular perforation locations in locall coordiantes
		extr_radii is (1,n) array of radii, one for each center.
		'''
		self.extr_centers = extr_centers
		self.extr_radii = extr_radii
		FlatSimplePolygonGM.__init__(self, profile)

	def _in_aperture(self, x, y):
		"""Hits inside the polygon and outside all circular perforations."""
		inside = FlatSimplePolygonGM._in_aperture(self, x, y)
		for (cx, cy), r in zip(N.asarray(self.extr_centers)[:,:2], N.ravel(self.extr_radii)):
			inside &= (x - cx)**2 + (y - cy)**2 >= r**2
		return inside

	def mesh(self, resolution=None):
		tri_resolution = 2
		if resolution is None:
			resolution = 41

		mesh = []

		thetas = N.linspace(0, 2. * N.pi, resolution)
		poly = S.Polygon(self.profile.T)
		extrusions = []
		for i in range(self.extr_centers.shape[0]):
			c = self.extr_centers[i]
			xe, ye = c[0] + self.extr_radii[i] * N.cos(thetas), c[1] + self.extr_radii[i] * N.sin(thetas)
			extr_profile = N.array([xe, ye]).T
			extrusions.append(S.Polygon(extr_profile))

		for i in range(len(extrusions)):
			if poly.geom_type == 'Polygon':
				poly = poly.difference(extrusions[i])
			elif poly.geom_type == 'MultiPolygon':
				geoms = []
				for p in poly.geoms:
					diff = p.difference(extrusions[i])
					if diff.geom_type == 'Polygon':
						geoms.append(diff)
					elif diff.type == 'MultiPolygon':
						geoms.extend(diff.geoms)
				poly = S.MultiPolygon(geoms)

		if poly.geom_type == 'Polygon':
			triangles = S.constrained_delaunay_triangles(poly)
			for t in triangles.geoms:
				xt, yt = t.exterior.xy
				xt = N.array(xt[:-1], dtype=N.float64)
				yt = N.array(yt[:-1], dtype=N.float64)
				verts = N.array([xt[1:] - xt[0], yt[1:] - yt[0], N.zeros(2)])
				alpha, beta = N.meshgrid(
					N.linspace(0, 1, tri_resolution),  # parameter along two edges
					N.linspace(0, 1, tri_resolution))  # parameter between points on edges

				x, y, z = alpha * verts[:, 1, None, None] * (1 - beta) + \
						  alpha * verts[:, 0, None, None] * beta

				mesh.append(x+xt[0])
				mesh.append(y+yt[0])
				mesh.append(N.zeros(N.shape(x)))

		elif poly.geom_type == 'MultiPolygon':
			for p in poly.geoms:
				triangles = S.constrained_delaunay_triangles(p)
				for t in triangles.geoms:
					xt, yt = t.exterior.xy
					xt = N.array(xt[:-1], dtype=N.float64)
					yt = N.array(yt[:-1], dtype=N.float64)
					verts = N.array([xt[1:] - xt[0], yt[1:] - yt[0], N.zeros(2)])
					alpha, beta = N.meshgrid(
						N.linspace(0, 1, tri_resolution),  # parameter along two edges
						N.linspace(0, 1, tri_resolution))  # parameter between points on edges

					x, y, z = alpha * verts[:, 1, None, None] * (1 - beta) + \
							  alpha * verts[:, 0, None, None] * beta

					mesh.append(x + xt[0])
					mesh.append(y + yt[0])
					mesh.append(N.zeros(N.shape(x)))

		return mesh
