# -*- coding: utf-8 -*-
# Implements the geometry of several types of flat surfaces.
# 
# Reference:
# [1]http://www.siggraph.org/education/materials/HyperGraph/raytrace/rayplane_intersection.htm

import numpy as N
from tracer.geometry_manager import GeometryManager

class FlatGeometryManager(GeometryManager):
	"""
	Implements the geometry of an infinite flat surface, an the XY plane of its
	local coordinates (so the local Z is the surface normal).
	"""
	def _intersect_local(self, v, d):
		"""
		Parametric location of the intersections of local rays with the local XY
		plane, algorithm taken from [1]. Parallel rays and intersections behind
		the ray vertex (or at it) return +infinity.
		"""
		params = N.full(v.shape[1], N.inf)
		unparallel = N.abs(d[2]) > 1e-7
		params[unparallel] = -v[2,unparallel]/d[2,unparallel]
		params[params < 1e-7] = N.inf
		return params

	def get_normals(self):
		"""
		Report the normal to the surface at the hit point of selected rays in
		the working bundle, facing the incoming rays.
		"""
		z = self._working_frame[:3,2]
		backside = N.dot(z, self._working_bundle.get_directions()[:,self._idxs]) > 0.
		norms = N.repeat(z[:,None], len(backside), axis=1)
		norms[:,backside] *= -1
		return norms

class FiniteFlatGM(FlatGeometryManager):
	"""
	A flat surface clipped by an aperture in its local XY plane. Subclasses
	implement _in_aperture(x, y), which receives the local coordinates of the
	hits on the infinite plane and returns a boolean array marking the hits
	that are on the surface.
	"""
	def _intersect_local(self, v, d):
		params = FlatGeometryManager._intersect_local(self, v, d)
		# Clip only the rays that hit the infinite plane:
		idx = N.flatnonzero(params != N.inf)
		if len(idx):
			t = params[idx]
			x = v[0,idx] + t*d[0,idx]
			y = v[1,idx] + t*d[1,idx]
			params[idx[~self._in_aperture(x, y)]] = N.inf
		return params

	def _in_aperture(self, x, y):
		return N.ones(x.shape, dtype=bool)

class RectPlateGM(FiniteFlatGM):
	"""
	Trims the infinite flat surface by marking rays whose intersection with
	the surface are outside the given width and height.
	"""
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

	def _in_aperture(self, x, y):
		"""Hits inside the centered rectangle."""
		return (N.abs(x) <= self._half_dims[0,0]) & (N.abs(y) <= self._half_dims[1,0])
	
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
		if resolution == None:
			resolution = 40
		#points = N.ceil(resolution*self._half_dims.reshape(-1)*2)
		#points[points < 2] = 2 # At least the edges of the range.
		xs = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys = N.linspace(-self._half_dims[1,0], self._half_dims[1,0], resolution+1)
		
		x, y = N.broadcast_arrays(xs[:,None], ys)
		z = N.zeros_like(x)

		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):
		'''
		Cartesian mesh for flat rectangular surfaces
		'''
		xs = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys = N.linspace(-self._half_dims[1,0], self._half_dims[1,0], resolution+1)

		eners = N.histogram2d(local_coords[0], local_coords[1], bins=[xs, ys], weights=eners)[0]
		dxs = N.tile(N.abs(xs[1:]-xs[:-1]), (len(ys)-1,1))
		dys = N.tile(N.abs(ys[1:]-ys[:-1]), (len(xs)-1,1)).T
		areas = dxs*dys
		
		flux = eners/areas
		
		return N.hstack(flux)

class ExtrudedRectPlateGM(RectPlateGM):

	def __init__(self, width, height, extr_center, extr_width, extr_height):
		'''
		Extension of the rectangular plate GM to support a rectangular extrusion.
		'''
		RectPlateGM.__init__(self, width, height)
		self.extr_center = extr_center
		self.extr_half_dims = N.c_[[extr_width, extr_height]]/2.

		assert(((extr_center+self.extr_half_dims)<self._half_dims).all()) 

	def _in_aperture(self, x, y):
		"""Hits inside the plate and outside the rectangular extrusion."""
		inside = RectPlateGM._in_aperture(self, x, y)
		cx, cy = N.ravel(self.extr_center)[:2]
		in_extr = (N.abs(x - cx) < self.extr_half_dims[0,0]) & (N.abs(y - cy) < self.extr_half_dims[1,0])
		return inside & ~in_extr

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
		if resolution == None:
			resolution = 40

		# Bottom:
		xs_bot = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_bot = N.linspace(-self._half_dims[1,0], self.extr_center[1]-self.extr_half_dims[1,0], resolution+1)
		x_bot, y_bot = N.broadcast_arrays(xs_bot[:,None], ys_bot)
		z_bot = N.zeros_like(x_bot)

		# Middle left:
		xs_mid_left = N.linspace(-self._half_dims[0,0], self.extr_center[0]-self.extr_half_dims[0,0], resolution+1)
		ys_mid_left = N.linspace(self.extr_center[1]-self.extr_half_dims[1,0], self.extr_center[1]+self.extr_half_dims[1,0], resolution+1)

		x_mid_left, y_mid_left = N.broadcast_arrays(xs_mid_left[:,None], ys_mid_left)
		z_mid_left = N.zeros_like(x_mid_left)

		# Middle right:
		xs_mid_right = N.linspace(self.extr_center[0]+self.extr_half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_mid_right = N.linspace(self.extr_center[1]-self.extr_half_dims[1,0], self.extr_center[1]+self.extr_half_dims[1,0], resolution+1)

		x_mid_right, y_mid_right = N.broadcast_arrays(xs_mid_right[:,None], ys_mid_right)
		z_mid_right = N.zeros_like(x_mid_right)

		# Top:
		xs_top = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_top = N.linspace(self.extr_center[1]+self.extr_half_dims[1,0], self._half_dims[1,0], resolution+1)

		x_top, y_top = N.broadcast_arrays(xs_top[:,None], ys_top)
		z_top = N.zeros_like(x_top)

		return x_bot, y_bot, z_bot, x_mid_left, y_mid_left, z_mid_left, x_mid_right, y_mid_right, z_mid_right, x_top, y_top, z_top
	  
	def get_fluxmap(self,eners, local_coords, resolution):
		# Bottom:
		xs_bot = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_bot = N.linspace(-self._half_dims[1,0], self.extr_center[1]-self.extr_half_dims[1,0], resolution+1)
		eners_bot = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_bot, ys_bot], weights=eners)[0]
		dxs_bot = N.tile(N.abs(xs_bot[1:]-xs_bot[:-1]), (len(ys_bot)-1,1))
		dys_bot = N.tile(N.abs(ys_bot[1:]-ys_bot[:-1]), (len(xs_bot)-1,1)).T
		areas_bot = dxs_bot*dys_bot
		flux_bot = eners_bot/areas_bot
		# Middle left:
		xs_mid_left = N.linspace(-self._half_dims[0,0], self.extr_center[0]-self.extr_half_dims[0,0], resolution+1)
		ys_mid_left = N.linspace(self.extr_center[1]-self.extr_half_dims[1,0], self.extr_center[1]+self.extr_half_dims[1,0], resolution+1)
		eners_mid_left = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_mid_left, ys_mid_left], weights=eners)[0]
		dxs_mid_left = N.tile(N.abs(xs_mid_left[1:]-xs_mid_left[:-1]), (len(ys_mid_left)-1,1))
		dys_mid_left = N.tile(N.abs(ys_mid_left[1:]-ys_mid_left[:-1]), (len(xs_mid_left)-1,1)).T
		areas_mid_left = dxs_mid_left*dys_mid_left
		flux_mid_left = eners_mid_left/areas_mid_left
		# Middle right:
		xs_mid_right = N.linspace(self.extr_center[0]+self.extr_half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_mid_right = N.linspace(self.extr_center[1]-self.extr_half_dims[1,0], self.extr_center[1]+self.extr_half_dims[1,0], resolution+1)
		eners_mid_right = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_mid_right, ys_mid_right], weights=eners)[0]
		dxs_mid_right = N.tile(N.abs(xs_mid_right[1:]-xs_mid_right[:-1]), (len(ys_mid_right)-1,1))
		dys_mid_right = N.tile(N.abs(ys_mid_right[1:]-ys_mid_right[:-1]), (len(xs_mid_right)-1,1)).T
		areas_mid_right = dxs_mid_right*dys_mid_right
		flux_mid_right = eners_mid_right/areas_mid_right
		# Top:
		xs_top = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1)
		ys_top = N.linspace(self.extr_center[1]+self.extr_half_dims[1,0], self._half_dims[1,0], resolution+1)
		eners_top = N.histogram2d(local_coords[0], local_coords[1], bins=[xs_top, ys_top], weights=eners)[0]
		dxs_top = N.tile(N.abs(xs_top[1:]-xs_top[:-1]), (len(ys_top)-1,1))
		dys_top = N.tile(N.abs(ys_top[1:]-ys_top[:-1]), (len(xs_top)-1,1)).T
		areas_top = dxs_top*dys_top
		flux_top = eners_top/areas_top

		return N.hstack(flux_bot), N.hstack(flux_mid_left), N.hstack(flux_mid_right), N.hstack(flux_top)

class PerforatedRectPlateGM(RectPlateGM):

	def __init__(self, width, height, extr_centers, extr_radii):
		'''
		extr_centers (2,n) is an array of n 2 component center of circular perforation locations in locall coordiantes
		extr_radii is (1,n) array of radii, one for each center.
		IMPORTANT: for now, perforations cannot be partly in the plate as the rendering is not ready.
		'''
		RectPlateGM.__init__(self, width, height)
		self.extr_centers = extr_centers
		self.extr_radii = extr_radii
		#if not ( ((self.extr_centers-self.extr_radii[:,None])>(-self._half_dims)).all() and ((self.extr_centers+self.extr_radii[:,None])<self._half_dims).all()):
		#	raise 'Hole is across teh side of the plate'

	def _in_aperture(self, x, y):
		"""Hits inside the plate and outside all circular perforations."""
		inside = RectPlateGM._in_aperture(self, x, y)
		for (cx, cy), r in zip(N.asarray(self.extr_centers)[:,:2], N.ravel(self.extr_radii)):
			inside &= (x - cx)**2 + (y - cy)**2 >= r**2
		return inside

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
		if resolution == None:
			resolution = 16*4+1

		xs, ys = N.linspace(-self._half_dims[0,0], self._half_dims[0,0], resolution+1), N.linspace(-self._half_dims[1,0], self._half_dims[1,0], resolution+1)
		X, Y = N.broadcast_arrays(xs[:, None], ys)

		points = N.array([N.hstack(X),N.hstack(Y)])

		dist_to_centers = N.sqrt(N.sum((points[:,:, None] - self.extr_centers[:, None, :]) ** 2,
									   axis=0))  # distance to center of perforations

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
	"""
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

	def _in_aperture(self, x, y):
		"""Hits inside the external radius and outside the internal one."""
		r2 = x**2 + y**2
		inside = r2 <= self._Re**2
		if self._Ri is not None:
			inside &= r2 >= self._Ri**2
		return inside
	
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
		# Generate a circular-edge mesh using polar coordinates.		
		# Make the circumferential points at the requested resolution.
		if resolution == None:
			resolution = 40
		angs = N.r_[0.:2.*N.pi+2.*N.pi/resolution:2.*N.pi/resolution]
		if self._Ri != None:
			rs = self._Ri+(self._Re-self._Ri)/resolution*N.arange(0, resolution+1)
		else:
			rs = self._Re/resolution*N.arange(0, resolution+1)
   
		x = N.outer(rs, N.cos(angs))
		y = N.outer(rs, N.sin(angs))
		z = N.zeros_like(x)

		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):
		if resolution == None:
			resolution = 40
		local_rads = N.sqrt(N.sum(local_coords[:2]**2, axis=0))
		local_angs = N.arctan2(local_coords[0], local_coords[1])
		local_angs[local_angs<0.] = local_angs[local_angs<0.]+2.*N.pi

		angs = N.r_[0.:2.*N.pi+2.*N.pi/resolution:2.*N.pi/resolution]
		if self._Ri != None:
			rs = self._Ri+(self._Re-self._Ri)/resolution*N.arange(0, resolution+1)
		else:
			rs = self._Re/resolution*N.arange(0, resolution+1)

		eners = N.histogram2d(local_rads, local_angs, bins=[rs, angs], weights=eners)[0]
		drs = N.tile(N.abs(rs[1:]-rs[:-1]), (len(angs)-1,1)).T
		ravgs = N.tile((rs[1:]+rs[:-1])/2., (len(angs)-1,1)).T
		dangs = N.tile(N.abs(angs[1:]-angs[:-1]), (len(rs)-1,1))
		areas = drs*ravgs*dangs
		
		flux = eners/areas

		return N.hstack(flux)


class StraightCutRoundPlateGM(RoundPlateGM):
	def __init__(self, Re, x_cut=None):
		RoundPlateGM.__init__(self, Re)
		self.x_cut = x_cut

	def _in_aperture(self, x, y):
		"""Round plate hits on the negative side of the straight cut."""
		inside = RoundPlateGM._in_aperture(self, x, y)
		if self.x_cut is not None:
			inside &= x <= self.x_cut
		return inside

	def mesh(self, resolution):
		if resolution == None:
			resolution = 30
		else:
			resolution = int(N.ceil((resolution)/3.)*3)

		dangcut = N.arccos(self.x_cut/self._Re)
		if dangcut<(N.pi/2.):

			angcut1 = N.arange(0., dangcut, dangcut/(resolution/3))
			angdisk = N.arange(dangcut, 2.*N.pi-dangcut, 2.*(N.pi-dangcut)/(resolution/3))
			angcut2 = N.linspace(2.*N.pi-dangcut, 2.*N.pi, (resolution/3)+1)

			rs = self._Re/resolution*N.arange(0, resolution+1)

			xs = N.linspace(0., self.x_cut, resolution+1)

			xcut1 = N.tile(xs, (len(angcut1),1)).T
			xcut2 = N.tile(xs, (len(angcut2),1)).T
			ycut1 = N.vstack(xs)*N.tan(angcut1)
			ycut2 = N.vstack(xs)*N.tan(angcut2)
			zcut1 = N.zeros_like(xcut1)
			zcut2 = N.zeros_like(xcut2)

			xdisk = N.outer(rs, N.cos(angdisk))
			ydisk = N.outer(rs, N.sin(angdisk))
			zdisk = N.zeros_like(xdisk)
		
			x = N.concatenate((xcut1, xdisk, xcut2), axis=1)
			y = N.concatenate((ycut1, ydisk, ycut2), axis=1)
			z = N.concatenate((zcut1, zdisk, zcut2), axis=1)

		else:
			angs = N.linspace(dangcut, 2.*N.pi-dangcut,resolution+1)
			x = N.zeros((resolution+1,resolution+1))
			y = N.zeros_like(x)
			z = N.zeros_like(x)
			for i in range(x.shape[0]):
				rs = N.linspace(self.x_cut/N.cos(angs[i]), self._Re, resolution+1)
				x[i] = rs*N.cos(angs[i])
				y[i] = rs*N.sin(angs[i])
		return x, y, z

	def get_fluxmap(self, eners, local_coords, resolution):

		if resolution == None:
			resolution = 30
		else:
			resolution = int(N.ceil(resolution/3.)*3)

		flux = N.zeros(resolution**2)

		if len(eners) == 0:
			return flux

		local_rads = N.sqrt(N.sum(local_coords[:2]**2, axis=0))
		local_angs = N.arctan2(local_coords[1], local_coords[0])
		local_angs[local_angs<0.] = local_angs[local_angs<0.]+2.*N.pi

		dangcut = N.arccos(self.x_cut/self._Re)

		if dangcut<(N.pi/2.):

			angcut1 = N.arange(0., dangcut, dangcut/(resolution/3))
			angdisk = N.arange(dangcut, 2.*N.pi-dangcut, 2.*(N.pi-dangcut)/(resolution/3))
			angcut2 = N.linspace(2.*N.pi-dangcut, 2.*N.pi, (resolution/3)+1)

			angs = N.hstack((angcut1, angdisk, angcut2))

			rs = N.linspace(0., self._Re, resolution+1)
	
			xs = N.linspace(0., self.x_cut, resolution+1)

			# Treat differently the disk region and the cut region	
			# Disk region: bin according to radii and angle
			disk = angs[resolution/3:2*resolution/3+1]
			enersdisk = N.histogram2d(local_rads, local_angs, bins=[rs, disk], weights=eners)[0]
			drs = N.tile(rs[1:]-rs[:-1], (len(disk)-1,1)).T
			ravgs = N.tile((rs[1:]+rs[:-1])/2., (len(disk)-1,1)).T
			dangs = N.tile(N.abs(disk[1:]-disk[:-1]), (len(rs)-1,1))
			areas = drs*ravgs*dangs
			fluxdisk = N.hstack(enersdisk/areas)
		
			# Cut region: bin according to x coord and angle
			cut1 = angs<=dangcut
			enerscut1 = N.histogram2d(local_coords[0], local_angs, bins=[xs, angs[cut1]], weights=eners)[0]
			dxs = N.tile(xs[1:]-xs[:-1], (len(angs[cut1])-1,1))
			dys = (xs[:-1]*N.vstack(N.tan(angs[cut1][:-1]))+xs[1:]*N.vstack(N.tan(angs[cut1][1:])/2.))
			areas = N.abs(dxs*dys)
			fluxcut1 = N.hstack(enerscut1/areas.T)
		
			cut2 = angs>=(2.*N.pi-dangcut)
			enerscut2 = N.histogram2d(local_coords[0], local_angs, bins=[xs, angs[cut2]], weights=eners)[0]
			dxs = N.tile(xs[1:]-xs[:-1], (len(angs[cut2])-1,1))
			dys = (xs[:-1]*N.vstack(N.tan(angs[cut2][:-1]))+xs[1:]*N.vstack(N.tan(angs[cut2][1:])/2.))

			areas = N.abs(dxs*dys)
			fluxcut2 = N.hstack(enerscut2/areas.T)

			for i in range(len(flux)//3):
				idx = resolution/3
				flux[resolution*i:resolution*i+idx] = fluxcut1[idx*i:idx*(i+1)]
				flux[resolution*i+idx:resolution*i+2*idx] = fluxdisk[idx*i:idx*(i+1)]
				flux[resolution*i+2*idx:resolution*i+3*idx] = fluxcut2[idx*i:idx*(i+1)]

		else:
			flux = N.zeros(resolution**2)
			angs = N.linspace(dangcut, 2.*N.pi-dangcut, resolution+1)
			x,y,z = self.mesh(resolution)

			xA = x[:-1,:-1]
			xB = x[:-1,1:]
			xC = x[1:,1:]
			xD = x[1:,:-1]
			yA = y[:-1,:-1]
			yB = y[:-1,1:]
			yC = y[1:,1:]
			yD = y[1:,:-1]
			a = N.sqrt((xB-xA)**2+(yB-yA)**2)
			b = N.sqrt((xC-xB)**2+(yC-yB)**2)
			c = N.sqrt((xD-xC)**2+(yD-yC)**2)
			d = N.sqrt((xA-xD)**2+(yA-yD)**2)

			p = N.sqrt((xC-xA)**2+(yC-yA)**2)
			q = N.sqrt((xD-xB)**2+(yD-yB)**2)

			# Quadrilateral area:
			areas = 0.25*N.sqrt(4.*p**2*q**2-(b**2+d**2-a**2-c**2)**2)

			# Add the disk cap that is unaccounted for to the last element
			areas[:,-1] += (angs[1:]-angs[:-1])/2.*self._Re**2-b[:,-1]/2.*self._Re*N.cos(N.arcsin(b[:,-1]/(2.*self._Re)))

			# Binning:
			for i in range(int(resolution)):
				# Separations lines equation coefficients:
				a_seps = N.tile((y[i+1]-y[i])/(x[i+1]-x[i]), (local_coords.shape[1],1))
				b_seps = y[i]-a_seps*x[i]
				# Equation of the line from the origin goping through the hit coordinate:
				local_a = local_coords[1]/local_coords[0]
				# Intersection with the "radial" separations:
				local_inters_x = b_seps/(N.vstack(local_a)-a_seps)
				local_inters_x[N.isnan(local_inters_x)] = self.x_cut
				local_inters_y = N.vstack(local_a)*local_inters_x
				inter_rads = N.vstack(N.sqrt(local_inters_x**2+local_inters_y**2))
								
				in_wedge = N.logical_and((local_angs>=angs[i]), (local_angs<angs[i+1]))

				if in_wedge.any():
					inter_rads[:,-1] = self._Re # to grab the hits that are beyond the last separation but before the end of the disk.
					in_bins = N.logical_and((N.vstack(local_rads)>=inter_rads[:,:-1]),(N.vstack(local_rads)<inter_rads[:,1:]))

					#flux[i*resolution:(i+1)*resolution] = N.sum(N.vstack(eners)*in_bins, axis=0)/areas[i]
					flux[i:resolution**2:resolution] = N.sum(N.vstack(eners)*in_bins, axis=0)/areas[i]
		return flux
