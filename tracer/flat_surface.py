# -*- coding: utf-8 -*-
# Implements the geometry of several types of flat surfaces.
# 
# Reference:
# [1]http://www.siggraph.org/education/materials/HyperGraph/raytrace/rayplane_intersection.htm

import numpy as N
from tracer.array_module import xp_of
from tracer.geometry_manager import GeometryManager, resolution_pair
from tracer.clipping import Rectangle, Disc, Slab, Hole, inside_all

class FlatGeometryManager(GeometryManager):
	"""
	Implements the geometry of a flat surface, the XY plane of its local coordinates (so the local Z
	is the surface normal): infinite, or clipped by its clips (tracer.clipping, see FiniteFlatGM).
	"""
	def _intersect_local(self, v, d):
		"""
		Parametric location of the intersections of local rays with the local XY
		plane, algorithm taken from [1]. Parallel rays and intersections behind
		the ray vertex (or at it) return +infinity, and so do hits outside the aperture
		(_in_aperture()).
		"""
		xp = xp_of(v, d)
		params = xp.full(v.shape[1], N.inf)
		unparallel = xp.abs(d[2]) > 1e-7
		params[unparallel] = -v[2,unparallel]/d[2,unparallel]
		params[params < 1e-7] = N.inf
		if self._clipped():
			# Clip only the rays that hit the infinite plane:
			idx = xp.flatnonzero(params != N.inf)
			if len(idx):
				t = params[idx]
				x = v[0,idx] + t*d[0,idx]
				y = v[1,idx] + t*d[1,idx]
				params[idx[~self._in_aperture(x, y)]] = N.inf
		return params

	def _clipped(self):
		return type(self)._in_aperture is not FlatGeometryManager._in_aperture or bool(self.get_clips())

	def _in_aperture(self, x, y):
		"""Hits (local x, y on the plane) kept by the clips (tracer.clipping). May be redefined."""
		return inside_all(self.get_clips(), x, y, 0., self)

	def get_normals(self):
		"""
		Report the normal to the surface at the hit point of selected rays in
		the working bundle, facing the incoming rays.
		"""
		z = self._working_frame[:3,2]
		d = self._working_bundle.get_directions()[:,self._idxs]
		backside = z[0]*d[0] + z[1]*d[1] + z[2]*d[2] > 0. # fixed order, see geometry_manager._mul
		norms = N.repeat(z[:,None], len(backside), axis=1)
		norms[:,backside] *= -1
		return norms

	def infinite_mesh(self, size, resolution=None):
		"""
		For rendering only: a square patch of the infinite plane, of side size, centred on
		the local origin.

		Arguments:
		size - side of the square, in scene units.
		resolution - number of mesh cells along each side (default 1: a single face).

		Returns:
		x, y, z - 2D mesh arrays in local coordinates, as returned by mesh().
		"""
		n = 1 if resolution is None else max(int(resolution), 1)
		s = N.linspace(-size/2., size/2., n+1)
		x, y = N.broadcast_arrays(s[:,None], s)
		return [x, y, N.zeros_like(x)]

class FiniteFlatGM(FlatGeometryManager):
	"""
	A flat surface clipped by an aperture in its local XY plane: subclasses give their clips
	(_clips(), see tracer.clipping), or redefine _in_aperture(x, y), which receives the local
	coordinates of the hits on the infinite plane and returns a boolean array marking the hits
	that are on the surface.
	"""
	def _on_surface(self, points):
		xp = xp_of(points)
		return self._in_aperture(points[0], points[1])

	def _in_surface(self, points):
		return self._in_aperture(points[0], points[1])

	def _outward_normals(self, points):
		xp = xp_of(points)
		return self._flat_normals(points.shape[1], xp=xp)

	@staticmethod
	def _flat_normals(n, xp=N):
		normals = xp.zeros((3, n))
		normals[2] = 1.
		return normals

class RectPlateGM(FiniteFlatGM):
	"""
	Trims the infinite flat surface by marking rays whose intersection with
	the surface are outside the given width and height.

	resolution: a number of bins along x and y, or a pair (bins along x, bins along y).
	"""
	resolution_axes = ('x', 'y')

	def __init__(self, width, height):
		"""
		Arguments:
		width - the extent along the x axis in the local frame (sets self._w)
		height - the extent along the y axis in the local frame (sets self._h)
		"""
		if width <= 0:
			raise ValueError("Width must be positive")
		if height <= 0:
			raise ValueError("Height must be positive")
		
		self.width = width
		self.height = height
		self._half_dims = N.c_[[width, height]]/2.

		FiniteFlatGM.__init__(self)

	def _clips(self):
		"""The centered rectangle."""
		return (Rectangle(self._half_dims[0,0], self._half_dims[1,0]),)

	def _sample_parent(self, n, xp=N):
		hw, hh = self._half_dims[0,0], self._half_dims[1,0]
		points = xp.vstack((xp.random.uniform(-hw, hw, n), xp.random.uniform(-hh, hh, n), xp.zeros(n)))
		return points, self._flat_normals(n, xp=xp), 4.*hw*hh

	def area(self):
		if self._clipping_is(RectPlateGM):
			return float(self.width*self.height)
		return FiniteFlatGM.area(self)

	def _covering(self):
		from tracer.area_sampling import rectangle_map
		w, h = self.width/2., self.height/2.
		return rectangle_map(-w, w, -h, h)
	
	def mesh(self, resolution):
		"""
		Represent the surface as a mesh in local coordinates.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**2) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		xs, ys = self._bins(resolution)
		x, y = N.broadcast_arrays(xs[:,None], ys)
		z = N.zeros_like(x)

		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):
		'''
		Cartesian mesh for flat rectangular surfaces
		'''
		xs, ys = self._bins(resolution)
		eners = N.histogram2d(local_coords[0], local_coords[1], bins=[xs, ys], weights=eners)[0]
		return N.hstack(eners)/self.cell_areas(resolution)

	def cell_areas(self, resolution):
		"""Areas of the cells of get_fluxmap(resolution), in the same order."""
		xs, ys = self._bins(resolution)
		return N.hstack(N.outer(N.diff(xs), N.diff(ys)))

	def _bins(self, resolution):
		"""Bin edges along x and y of mesh() and get_fluxmap() (default 40 x 40)."""
		nx, ny = self.axis_nodes(resolution)
		hx, hy = self._half_dims[0,0], self._half_dims[1,0]
		return nx.edges(-hx, hx), ny.edges(-hy, hy)

class ExtrudedRectPlateGM(RectPlateGM):

	resolution_axes = None # its mesh() takes one number

	def __init__(self, width, height, extr_center, extr_width, extr_height):
		'''
		Extension of the rectangular plate GM to support a rectangular extrusion.
		'''
		RectPlateGM.__init__(self, width, height)
		self.extr_center = extr_center
		self.extr_half_dims = N.c_[[extr_width, extr_height]]/2.

		assert(((extr_center+self.extr_half_dims)<self._half_dims).all()) 

	def _clips(self):
		"""The plate, without the rectangular extrusion (its boundary stays on the plate)."""
		return RectPlateGM._clips(self) + (Hole(Rectangle(self.extr_half_dims[0,0], self.extr_half_dims[1,0],
			N.ravel(self.extr_center)[:2], strict=True)),)

	def mesh(self, resolution):
		"""
		Represent the surface as a mesh in local coordinates.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**2) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		As the surface is picewise defined, the mesh returns a series of arrays.
		"""
		if resolution is None:
			resolution = 40
		resolution = int(resolution)
		cx, cy = N.ravel(self.extr_center)[:2]

		# Bottom:
		xs_bot = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_bot = N.linspace(-self._half_dims[1,0], cy-self.extr_half_dims[1,0], resolution+1)
		x_bot, y_bot = N.broadcast_arrays(xs_bot[:,None], ys_bot)
		z_bot = N.zeros_like(x_bot)

		# Middle left:
		xs_mid_left = N.linspace(-self._half_dims[0,0], cx-self.extr_half_dims[0,0], resolution+1)
		ys_mid_left = N.linspace(cy-self.extr_half_dims[1,0], cy+self.extr_half_dims[1,0], resolution+1)

		x_mid_left, y_mid_left = N.broadcast_arrays(xs_mid_left[:,None], ys_mid_left)
		z_mid_left = N.zeros_like(x_mid_left)

		# Middle right:
		xs_mid_right = N.linspace(cx+self.extr_half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_mid_right = N.linspace(cy-self.extr_half_dims[1,0], cy+self.extr_half_dims[1,0], resolution+1)

		x_mid_right, y_mid_right = N.broadcast_arrays(xs_mid_right[:,None], ys_mid_right)
		z_mid_right = N.zeros_like(x_mid_right)

		# Top:
		xs_top = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_top = N.linspace(cy+self.extr_half_dims[1,0], self._half_dims[1,0], resolution+1)

		x_top, y_top = N.broadcast_arrays(xs_top[:,None], ys_top)
		z_top = N.zeros_like(x_top)

		return x_bot, y_bot, z_bot, x_mid_left, y_mid_left, z_mid_left, x_mid_right, y_mid_right, z_mid_right, x_top, y_top, z_top
	  
	def get_fluxmap(self,eners, local_coords, resolution):
		if resolution is None:
			resolution = 40
		resolution = int(resolution)
		cx, cy = N.ravel(self.extr_center)[:2]
		# Bottom:
		xs_bot = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_bot = N.linspace(-self._half_dims[1,0], cy-self.extr_half_dims[1,0], resolution+1)
		eners_bot = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_bot, ys_bot], weights=eners)[0]
		dxs_bot = N.tile(N.abs(xs_bot[1:]-xs_bot[:-1]), (len(ys_bot)-1,1))
		dys_bot = N.tile(N.abs(ys_bot[1:]-ys_bot[:-1]), (len(xs_bot)-1,1)).T
		areas_bot = dxs_bot*dys_bot
		flux_bot = eners_bot/areas_bot
		# Middle left:
		xs_mid_left = N.linspace(-self._half_dims[0,0], cx-self.extr_half_dims[0,0], resolution+1)
		ys_mid_left = N.linspace(cy-self.extr_half_dims[1,0], cy+self.extr_half_dims[1,0], resolution+1)
		eners_mid_left = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_mid_left, ys_mid_left], weights=eners)[0]
		dxs_mid_left = N.tile(N.abs(xs_mid_left[1:]-xs_mid_left[:-1]), (len(ys_mid_left)-1,1))
		dys_mid_left = N.tile(N.abs(ys_mid_left[1:]-ys_mid_left[:-1]), (len(xs_mid_left)-1,1)).T
		areas_mid_left = dxs_mid_left*dys_mid_left
		flux_mid_left = eners_mid_left/areas_mid_left
		# Middle right:
		xs_mid_right = N.linspace(cx+self.extr_half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_mid_right = N.linspace(cy-self.extr_half_dims[1,0], cy+self.extr_half_dims[1,0], resolution+1)
		eners_mid_right = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_mid_right, ys_mid_right], weights=eners)[0]
		dxs_mid_right = N.tile(N.abs(xs_mid_right[1:]-xs_mid_right[:-1]), (len(ys_mid_right)-1,1))
		dys_mid_right = N.tile(N.abs(ys_mid_right[1:]-ys_mid_right[:-1]), (len(xs_mid_right)-1,1)).T
		areas_mid_right = dxs_mid_right*dys_mid_right
		flux_mid_right = eners_mid_right/areas_mid_right
		# Top:
		xs_top = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_top = N.linspace(cy+self.extr_half_dims[1,0], self._half_dims[1,0], resolution+1)
		eners_top = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_top, ys_top], weights=eners)[0]
		dxs_top = N.tile(N.abs(xs_top[1:]-xs_top[:-1]), (len(ys_top)-1,1))
		dys_top = N.tile(N.abs(ys_top[1:]-ys_top[:-1]), (len(xs_top)-1,1)).T
		areas_top = dxs_top*dys_top
		flux_top = eners_top/areas_top

		return N.hstack(flux_bot), N.hstack(flux_mid_left), N.hstack(flux_mid_right), N.hstack(flux_top)

class PerforatedRectPlateGM(RectPlateGM):

	resolution_axes = None # its mesh() takes one number

	def __init__(self, width, height, extr_centers, extr_radii):
		'''
		extr_centers (n,2) is an array of n 2 component centers of circular perforations, in local coordinates (one row per perforation).
		extr_radii is (n,) array of radii, one for each center.
		IMPORTANT: for now, perforations cannot be partly in the plate as the rendering is not ready.
		'''
		RectPlateGM.__init__(self, width, height)
		self.extr_centers = extr_centers
		self.extr_radii = extr_radii
		#if not ( ((self.extr_centers-self.extr_radii[:,None])>(-self._half_dims)).all() and ((self.extr_centers+self.extr_radii[:,None])<self._half_dims).all()):
		#	raise 'Hole is across teh side of the plate'

	def _clips(self):
		"""The plate, without the circular perforations (their boundaries stay on the plate)."""
		return RectPlateGM._clips(self) + tuple(Hole(Disc(r, c, strict=True))
			for c, r in zip(N.asarray(self.extr_centers)[:,:2], N.ravel(self.extr_radii)))

	def mesh(self, resolution):
		"""
		Represent the surface as a mesh in local coordinates.

		Arguments:
		resolution - in points per unit length (so the number of points
			returned is O(A*resolution**2) for area A)

		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		As the surface is picewise defined, the mesh returns a series of arrays.
		"""
		if resolution is None:
			resolution = 16*4+1
		resolution = max(int(resolution), 5)

		angs = N.linspace(0., 2.*N.pi, resolution)

		x_h, y_h = N.cos(angs), N.sin(angs)
		ext_bounds = N.array([[-self._half_dims[0,0], self._half_dims[0,0]], [-self._half_dims[1, 0], self._half_dims[1, 0]]])
		facets = []
		bounds = []
		for i, c in enumerate(self.extr_centers):
			ri = self.extr_radii[i]
			xis, yis = ri*x_h, ri*y_h
			xos, yos = N.sqrt(2.)*xis, N.sqrt(2.)*yis

			xos[xos > ri] = ri
			yos[yos > ri] = ri
			xos[xos < -ri] = -ri
			yos[yos < -ri] = -ri

			for j in range(len(xis[:-1])):
				X = N.array([xis[j:j+2],xos[j:j+2]])
				Y= N.array([yis[j:j+2],yos[j:j+2]])
				facets.append(X+c[0])
				facets.append(Y+c[1])
				facets.append(N.zeros((2,2)))

			bounds.append([[c[0] - ri, c[0] + ri], [c[1] - ri, c[1] + ri]])

		bounds.append(ext_bounds)
		bounds = N.array(bounds)

		ordered_x = N.sort(N.unique(N.hstack(bounds[:,0])))
		ordered_y = N.sort(N.unique(N.hstack(bounds[:,1])))
	
		for i, x in enumerate(ordered_x[:-1]):
			x0, x1 = ordered_x[i:i+2]
			for j, y in enumerate(ordered_y[:-1]):
				y0, y1 = ordered_y[j:j + 2]

				overlap_strt = (N.array([x0,y0]) == bounds[:-1,:,0]).all(axis=-1)
				overlap_end = (N.array([x1,y1]) == bounds[:-1,:,1]).all(axis=-1)
				overlap_in = N.logical_and(N.logical_and(x0>=bounds[:-1,0,0], x1<=bounds[:-1,0,1]), N.logical_and(y0>=bounds[:-1,1,0], y1<=bounds[:-1,1,1]))
				overlap = N.logical_or(N.logical_or(overlap_strt,  overlap_end), overlap_in)
				mesh = ~overlap.any()

				if mesh:
					X = N.array([[x0,x1],[x0,x1]])
					Y = N.array([[y0,y0],[y1,y1]])
					Z = N.zeros((2,2))
					facets.append(X)
					facets.append(Y)
					facets.append(Z)

		return tuple(facets)

	#def get_fluxmap(self, eners, local_coords, resolution):

class RoundPlateGM(FiniteFlatGM):
	"""
	Trims the infinite flat surface by marking as missing the rays falling
	outside the given external radius or inside the internal radius.

	resolution: a number of bins along the radius and around, or a pair (radial bins,
	angular bins).
	"""
	resolution_axes = ('radius', 'angle')

	def __init__(self, Re, Ri = None):
		"""
		Arguments:
		Re - the plate's external radius
		Ri - the plate's internal radius
		"""
		if Re <= 0.:
			raise ValueError("Radius must be positive")
		if Ri != None:
			if Ri >= Re:
				logging.error('Inner Radius must be lower than the outer one. Ri: {} Re: {}'.format(Ri, Re))
				raise ValueError("Inner Radius must be lower than the outer one")
			if Ri <= 0.:
				logging.error('Radius must be positive. Ri: {} Re: {}'.format(Ri, Re))
				raise ValueError("Radius must be positive")
		
		self._Ri = Ri	   
		self._Re = Re
		FiniteFlatGM.__init__(self)

	def _clips(self):
		"""Inside the external radius and outside the internal one (if any)."""
		return (Disc(self._Re),) + (() if self._Ri is None else (Hole(Disc(self._Ri, strict=True)),))

	def _sample_parent(self, n, xp=N):
		Ri = 0. if self._Ri is None else self._Ri
		rs = xp.sqrt(Ri**2 + xp.random.uniform(size=n)*(self._Re**2 - Ri**2))
		phis = xp.random.uniform(0., 2.*N.pi, n)
		points = xp.vstack((rs*xp.cos(phis), rs*xp.sin(phis), xp.zeros(n)))
		return points, self._flat_normals(n, xp=xp), N.pi*(self._Re**2 - Ri**2)

	def _on_surface(self, points):
		xp = xp_of(points)
		if self._clipping_is(RoundPlateGM):
			return xp.ones(points.shape[1], dtype=bool) # the annulus sampled is the surface
		return FiniteFlatGM._on_surface(self, points)

	def area(self):
		if self._clipping_is(RoundPlateGM):
			Ri = 0. if self._Ri is None else self._Ri
			return N.pi*(self._Re**2 - Ri**2)
		return FiniteFlatGM.area(self)

	def _covering(self):
		from tracer.area_sampling import polar_map
		return polar_map(0. if self._Ri is None else self._Ri, self._Re)
	
	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates. Uses polar
		bins, i.e. the points are equally distributed by angle and radius,
		not by x,y.
		
		Arguments:
		resolution - in points per unit length (so the number of points 
			returned is O(A*resolution**2) for area A)
		
		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		rs, angs = self._polar_bins(resolution)
		x = N.outer(rs, N.cos(angs))
		y = N.outer(rs, N.sin(angs))
		z = N.zeros_like(x)

		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):
		local_rads = N.sqrt(N.sum(local_coords[:2]**2, axis=0))
		# Angle from +x towards +y, as in mesh() (x = r cos, y = r sin).
		local_angs = N.arctan2(local_coords[1], local_coords[0])
		local_angs[local_angs<0.] = local_angs[local_angs<0.]+2.*N.pi

		rs, angs = self._polar_bins(resolution)
		eners = N.histogram2d(local_rads, local_angs, bins=[rs, angs], weights=eners)[0]
		return N.hstack(eners)/self.cell_areas(resolution)

	def cell_areas(self, resolution):
		"""Areas of the cells of get_fluxmap(resolution), in the same order."""
		rs, angs = self._polar_bins(resolution)
		return N.hstack(N.outer(N.diff(rs)*(rs[1:] + rs[:-1])/2., N.diff(angs)))

	def _polar_bins(self, resolution):
		"""Radius and angle bin edges of mesh() and get_fluxmap() (default 40 x 40)."""
		n_r, n_a = self.axis_nodes(resolution)
		r0 = self._Ri if self._Ri is not None else 0.
		return n_r.edges(r0, self._Re), n_a.edges(0., 2.*N.pi)


class StraightCutRoundPlateGM(RoundPlateGM):
	# resolution: a number of strips and of cells along each strip, or a pair.
	resolution_axes = ('strips', 'chord')

	def __init__(self, Re, x_cut=None):
		RoundPlateGM.__init__(self, Re)
		self.x_cut = x_cut

	def _clips(self):
		"""The round plate, on the negative side of the straight cut x = x_cut (if any)."""
		return RoundPlateGM._clips(self) + (() if self.x_cut is None else (Slab(0, high=self.x_cut),))

	def _strips(self, resolution):
		"""
		Mesh/fluxmap grid: rows are strips along x from -Re to the cut, spaced more densely
		towards the round end; columns divide each strip's chord, t in [-1, 1] times the
		half chord sqrt(Re**2 - x**2). Works for any cut position, and without a cut.
		"""
		n_x, n_t = self.axis_nodes(resolution)
		x_max = self._Re if self.x_cut is None else min(self.x_cut, self._Re)
		return n_x.edges(-self._Re, x_max), n_t.edges(-1., 1.)

	# Strips finer towards the round end by default.
	node_defaults = dict(default=30, minimum=2, laws=('cosine', 'uniform'))

	def _half_chord(self, x):
		return N.sqrt(N.clip(self._Re**2 - x**2, 0., None))

	def mesh(self, resolution=None):
		"""
		Represent the surface as a mesh in local coordinates: strips along x, each
		spanning the chord of the disk.

		Returns:
		x, y, z - each a 2D array holding in its (i,j) cell the x, y, and z
			coordinate (respectively) of point (i,j) in the mesh.
		"""
		xs, ts = self._strips(resolution)
		x = N.tile(xs[:,None], (1, len(ts)))
		y = self._half_chord(xs)[:,None]*ts[None,:]
		z = N.zeros_like(x)
		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):
		"""Flux on the cells of mesh(resolution), in the same (row-major) order."""
		xs, ts = self._strips(resolution)
		x, y = local_coords[0], local_coords[1]
		h = self._half_chord(x)
		t = N.divide(y, h, out=N.zeros_like(y), where=h > 0.)
		eners = N.histogram2d(x, t, bins=[xs, ts], weights=eners)[0]
		return N.hstack(eners)/self.cell_areas(resolution)

	def cell_areas(self, resolution):
		"""Areas of the cells of get_fluxmap(resolution), in the same order."""
		xs, ts = self._strips(resolution)
		# Exact cell areas: dt * integral of the half chord over the strip.
		R = self._Re
		F = (xs*self._half_chord(xs) + R**2*N.arcsin(N.clip(xs/R, -1., 1.)))/2.
		return N.hstack(N.outer(F[1:] - F[:-1], ts[1:] - ts[:-1]))
