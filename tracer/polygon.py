import numpy as N
from tracer.geometry_manager import GeometryManager
from tracer.flat_surface import FiniteFlatGM
import shapely as S


class FlatSimplePolygonGM(FiniteFlatGM):
	"""
	Finds if the intersections lie in a polygon. The polygon is defined using the sequential x and y coordinates of its vertices.
	The point-in-polygon test of the intersections uses shapely (contains_xy).
	"""
	def __init__(self, profile):
		'''
		Argument:
		profile: an [[xs],[ys]] array with the sequential coordinates of the simple polygon vertices IN CLOCKWISE DIRECTION.
		'''	
		self.profile = profile
		FiniteFlatGM.__init__(self)

	def _in_aperture(self, x, y):
		"""Hits inside the polygon (vectorised point-in-polygon test of shapely)."""
		return S.contains_xy(self._polygon(), x, y)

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

	def in_poly(self, points, profile):
		# Trim obvious cases: 
		# check local_coords against profile nodes

		x_pos = (points[0] <= profile[0,:,None]).T #(profile[0]-self._local[0])>=0.
		y_pos = (points[1] <= profile[1,:,None]).T #(profile[1]-self._local[1])>=0.

		# For segments fully beyond the point, just check the y coordinates of the segment: it is an intersection if y is in between the y coords of the segment.
		beyond_x = N.logical_and(x_pos[:,:-1], x_pos[:,1:])
		across_y = N.logical_xor(y_pos[:,:-1], y_pos[:,1:])
		inters = N.logical_and(beyond_x, across_y)

		# For segments with x on both sides of the point:
		# find where the intersection parameter and the positive params are valid
		across_x = N.logical_xor(x_pos[:,:-1], x_pos[:,1:])
		doubt = N.nonzero(N.logical_and(across_x, across_y))

		# If there is a doubt for an intersection
		for i in range(len(doubt[0])):
			inters[doubt[0][i],doubt[1][i]] = self.intersect(points[:2,doubt[0][i]], profile[:,doubt[1][i]:doubt[1][i]+2])

		inside = N.array(N.sum(inters, axis=1)%2, dtype=bool)

		return inside

	def intersect(self, xy, segment):
		x0, y0 = segment[:,0]
		x1, y1 = segment[:,1]
		a = (y1-y0)/(x1-x0)
		#b = y0-a*x0
		y0 -= a*x0
		x_inter = (xy[1]-y0)/a
		inter = x_inter>=xy[0]
		return inter

	def mesh(self, resolution):
		'''if resolution==None:
			resolution=2
		alpha, beta = N.meshgrid(
			N.linspace(0, 1, resolution), # parameter along two edges
			N.linspace(0, 1, resolution)) # parameter between points on edges
		# Mesh using ear clipping
		mesh = []

		if (N.round(abs(self.profile[:,0]-self.profile[:,-1]))>0.).any():
			profile = N.concatenate((self.profile, self.profile[:,0,None]), axis=1)
		else:
			profile = self.profile

		while (profile.shape[1]-1)>3:
			for i in range(profile.shape[1]-1):
				triangle = profile[:,i:i+3]
				# profile defined clockwise rotation so we can find reflex angles:
				reflex = N.linalg.det([profile[:,i+1]-profile[:,i], profile[:,i+2]-profile[:,i+1]])>0
				if ~reflex:
					rest = N.concatenate((profile[:,:i], profile[:,i+3:]), axis=1)
					inside = self.in_poly(points=rest, profile=triangle)
					if inside.any():
						# Not an ear
						break
					xs = profile[0,i:i+3]
					ys = profile[1,i:i+3]
					verts = N.array([xs[1:]-xs[0], ys[1:]-ys[0], N.zeros(2)])

					x, y, z = alpha*verts[:,1,None,None]*(1 - beta) + \
						alpha*verts[:,0,None,None]*beta
					mesh.append(x+xs[0])
					mesh.append(y+ys[0])
					mesh.append(z)
					profile = N.delete(profile, i+1, axis=1)
					break

		xs = profile[0,:-1]
		ys = profile[1,:-1]
		verts = N.array([xs[1:]-xs[0], ys[1:]-ys[0], N.zeros(2)])

		x, y, z = alpha*verts[:,1,None,None]*(1 - beta) + \
			alpha*verts[:,0,None,None]*beta

		mesh.append(x+xs[0])
		mesh.append(y+ys[0])
		mesh.append(z)
		return mesh'''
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
