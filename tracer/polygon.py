import numpy as N
from tracer.geometry_manager import GeometryManager
from tracer.flat_surface import FiniteFlatGM
from tracer.clipping import Polygon, Disc, Hole, in_polygon # in_polygon: former location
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

	def _clips(self):
		"""The polygon, boundary included (see clipping.in_polygon())."""
		return (Polygon(self.profile),)

	def _sample_parent(self, n, xp=N):
		xmin, ymin, xmax, ymax = self._polygon().bounds
		points = xp.vstack((xp.random.uniform(xmin, xmax, n), xp.random.uniform(ymin, ymax, n), xp.zeros(n)))
		return points, self._flat_normals(n, xp=xp), (xmax - xmin)*(ymax - ymin)

	def area(self):
		if self._clipping_is(FlatSimplePolygonGM):
			return self._polygon().area
		return FiniteFlatGM.area(self)

	def _covering(self):
		from tracer.area_sampling import rectangle_map
		xmin, ymin, xmax, ymax = self._polygon().bounds
		return rectangle_map(xmin, xmax, ymin, ymax)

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


class PerforatedPolygonGM(FlatSimplePolygonGM):

	def __init__(self, profile, extr_centers, extr_radii):
		'''
		extr_centers (2,n) is an array of n 2 component center of circular perforation locations in locall coordiantes
		extr_radii is (1,n) array of radii, one for each center.
		'''
		self.extr_centers = extr_centers
		self.extr_radii = extr_radii
		FlatSimplePolygonGM.__init__(self, profile)

	def _clips(self):
		"""The polygon, without the circular perforations (their boundaries stay on the surface)."""
		return FlatSimplePolygonGM._clips(self) + tuple(Hole(Disc(r, c, strict=True))
			for c, r in zip(N.asarray(self.extr_centers)[:,:2], N.ravel(self.extr_radii)))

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
