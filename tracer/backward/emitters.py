"""
Emitters: light sources declared once, usable in forward and backward tracing.

An emitter can be
- evaluated: radiance(points, directions), the (total) radiance carried towards a backward ray
  that reaches it (directions are those of the backward rays, i.e. opposite to the light);
- sampled from a point (non-delta emitters): sample_from(points) gives one direction per point
  towards the emitter and pdf(points, directions) the solid-angle density of these directions
  (used by next-event estimation and guiding, see tracer.backward.nee and .guiding);
- connected to a point (delta emitters: points, collimated beams), connect(points);
- sampled for forward tracing: forward_bundle(n, ...) returns a RayBundle of emitted rays,
  with energies in W.

Spectra: spectrum=(wavelengths, values) gives the relative spectral distribution of the
radiance (normalised internally to a unit integral): the spectral radiance is radiance*s(lambda).
Without spectrum the emitter is grey: it scores the energy of hyperspectral rays, and its forward
rays have no wavelength information.

Emitters at infinity (at_infinity = True: directional, environment) are scored on the rays
leaving the scene (the engine's escape hook); the others are surfaces of the scene, scored
when backward rays hit them (see tracer.backward.wrappers.AdjointOptics), or points.
"""
import numpy as N
from tracer.array_module import xp_of, to_numpy
from tracer.ray_bundle import RayBundle
from tracer import spectral
from tracer.backward._vectors import from_local, CosineTable

def _profile(f):
	"""Relative radiance profile as a function of u = cos(theta): None for a uniform one."""
	if f is None:
		return lambda u: xp_of(u).ones(N.shape(u))
	return lambda u: _on_host(f, u)

def _on_host(f, x):
	"""A user function f(x) of NumPy arrays, for x on the GPU too (evaluated on a host copy)."""
	xp = xp_of(x)
	if xp is N:
		return f(x)
	return xp.asarray(N.asarray(f(to_numpy(x)), dtype=float))

def _spectrum(spectrum):
	"""(wavelengths, values normalised to a unit integral) or None."""
	if spectrum is None:
		return None
	wl, s = (N.asarray(a, dtype=float) for a in spectrum)
	if wl.ndim != 1 or wl.shape != s.shape or N.any(N.diff(wl) <= 0.):
		raise ValueError('spectrum must be (increasing wavelengths, values) of the same length')
	return wl, s/spectral.integrate(s, wl)

class Emitter(object):
	"""
	Medium of the light-traced rays of surface and point emitters (caustics, see
	tracer.backward.caustics), attributes that can be set on an emitter: ref_index (refractive
	index, or a material callable for a dispersive medium) and scat_coeff (scattering coefficient,
	for scenes with scattering media), or medium (tracer.media.Medium: the rays are tagged with it).
	None: the camera's.
	"""
	at_infinity = False
	delta = False # cannot be hit: reached by connect() only
	guidable = True # can be sampled from points (next-event estimation, guiding)
	spectrum = None
	ref_index = None
	scat_coeff = None
	medium = None

	def radiance(self, points, directions):
		raise NotImplementedError

	def pdf(self, points, directions):
		raise NotImplementedError

	def sample_from(self, points):
		raise NotImplementedError

	def forward_bundle(self, num_rays, *args, **kwargs):
		raise NotImplementedError("%s has no forward source" % type(self).__name__)

	def _with_spectrum(self, bundle, spectral_grid):
		"""Hyperspectral forward rays: the emitter spectrum on spectral_grid (refined with it)."""
		if spectral_grid is None:
			return bundle
		if self.spectrum is None:
			raise ValueError('A grey emitter has no spectrum to give hyperspectral rays')
		from tracer.sources import make_hyperspectral
		wl, s = self.spectrum
		grid = spectral.merge_grids(spectral_grid, wl, within=(spectral_grid[0], spectral_grid[-1]))
		return make_hyperspectral(bundle, grid, N.interp(grid, wl, s, left=0., right=0.))

class SurfaceSampler(object):
	"""
	Uniform area sampling of a surface seen from points: the directions towards uniform points of
	the surface and their solid-angle density. Used by SurfaceEmitter and Target.
	"""
	guidable = True

	def __init__(self, surface):
		self.surface = surface

	def _geometry(self):
		g = self.surface.get_geometry_manager()
		frame = self.surface._temp_frame
		return g, frame[:3,:3], frame[:3,3]

	def pdf(self, points, directions, max_hits=4):
		"""
		Solid-angle density of sample_from() directions: the area samples seen along each
		direction, d**2/(A*cos) summed over all the intersections of the line with the surface.
		"""
		xp = xp_of(points, directions)
		g, R, t = self._geometry()
		# Uniform samples (exact area): d**2/(A cos); otherwise the density of the samples.
		area = g.area() if g._area_is_exact() else None
		R, t = xp.asarray(R), xp.asarray(t)
		v = xp.dot(R.T, points - t[:,None])
		d = xp.dot(R.T, directions)
		pdf = xp.zeros(points.shape[1])
		dist = xp.zeros(points.shape[1])
		active = xp.arange(points.shape[1])
		for _ in range(max_hits):
			if not len(active):
				break
			# _intersect_local is free of trace state: safe while the engine is tracing.
			prm = g._intersect_local(v[:,active], d[:,active])
			hit = xp.isfinite(prm)
			active, prm = active[hit], prm[hit]
			if not len(active):
				break
			v[:,active] = v[:,active] + prm*d[:,active]
			dist[active] += prm
			cos = xp.abs(xp.sum(g._outward_normals(v[:,active])*d[:,active], axis=0))
			if area is None:
				pdf[active] += dist[active]**2*g.density(v[:,active])/xp.maximum(cos, 1e-12)
			else:
				pdf[active] += dist[active]**2/(area*xp.maximum(cos, 1e-12))
		return pdf

	def sample_from(self, points):
		xp = xp_of(points)
		n = points.shape[1]
		targets, _, weights = self.surface.sample_weighted(n, xp=xp)
		dirs = targets - points
		dirs /= xp.sqrt(xp.sum(dirs**2, axis=0))
		# A sample off the surface (weight 0) fails: density 0, its direction must not be scored.
		return dirs, xp.where(weights > 0., self.pdf(points, dirs), 0.)

class Target(SurfaceSampler):
	"""
	A surface towards which forward rays are guided at diffuse reflections (area of focus): use
	Guide([Target(surface)], alpha) as the guide= argument of Lambertian-family optics.
	"""

class SurfaceEmitter(SurfaceSampler, Emitter):
	"""
	A surface of the scene that emits light (in addition to its optics).

	Arguments:
	surface - the Surface object, part of the traced assembly.
	radiance - radiance at normal emission (W/m2/sr), or
	exitance - total emitted flux density (W/m2) over the emitting hemisphere(s); give one of
		radiance or exitance.
	angular - optional relative profile of the radiance, a function of u = cos(theta), theta
		being the angle to the surface normal; default: uniform (Lambertian emitter).
	side - 'front' (default): emits on the side of the surface normal (local +z for flat
		surfaces, away from the axis or centre for quadrics), 'back': on the other side,
		'both': on both sides (exitance is then per side).
	spectrum - optional (wavelengths, values): relative spectral distribution.
	"""
	def __init__(self, surface, radiance=None, exitance=None, angular=None, side='front', spectrum=None):
		if (radiance is None) == (exitance is None):
			raise ValueError('Give either radiance or exitance')
		if side not in ('front', 'back', 'both'):
			raise ValueError("side must be 'front', 'back' or 'both'")
		SurfaceSampler.__init__(self, surface)
		self.side = side
		self.spectrum = _spectrum(spectrum)
		self._f = _profile(angular)
		# Forward emission: directions with a density proportional to f(u)*u.
		self._emission = CosineTable(lambda u: self._f(u)*u)
		hemispherical = 2.*N.pi*self._emission.total # exitance per unit radiance
		self.L0 = float(radiance) if radiance is not None else exitance/hemispherical
		self.exitance = self.L0*hemispherical

	def _emission_cos(self, points, directions):
		"""Cosine between the emission direction (-directions) and the emitting side's normal."""
		xp = xp_of(points, directions)
		g, R, t = self._geometry()
		R, t = xp.asarray(R), xp.asarray(t)
		local = xp.dot(R.T, points - t[:,None])
		normals = xp.dot(R, g._outward_normals(local))
		cos = -xp.sum(directions*normals, axis=0)
		if self.side == 'back':
			return -cos
		if self.side == 'both':
			return xp.abs(cos)
		return cos

	def radiance(self, points, directions):
		cos = self._emission_cos(points, directions)
		L = xp_of(cos).zeros(len(cos))
		emitting = cos > 0.
		L[emitting] = self.L0*self._f(cos[emitting])
		return L

	def forward_bundle(self, num_rays, spectral_grid=None):
		"""
		Emitted rays: uniform on the surface, directions following the radiance profile.
		spectral_grid - for an emitter with a spectrum: hyperspectral rays on this grid.
		"""
		positions, normals, area = self.surface.sample_weighted(num_rays)
		keep = area > 0. # weighted samples: the area per sample; 0 off the surface
		positions, normals, area = positions[:,keep], normals[:,keep], area[keep]
		num_drawn, num_rays = num_rays, int(keep.sum())
		if self.side == 'back':
			normals = -normals
		elif self.side == 'both':
			normals = normals*N.where(N.random.uniform(size=num_rays) < .5, 1., -1.)
		u = self._emission.sample(num_rays)
		dirs = from_local(u, N.random.uniform(0., 2.*N.pi, num_rays), normals)
		# Exact energies: true density f(u)*u over the tabulated one.
		weights = self._f(u)*u/self._emission.total/N.maximum(self._emission.pdf(u), 1e-300)
		power = self.exitance*area*(2. if self.side == 'both' else 1.)
		bundle = RayBundle(vertices=positions, directions=dirs, energy=power/num_drawn*weights)
		return self._with_spectrum(bundle, spectral_grid)

class DirectionalEmitter(Emitter):
	"""
	Light coming from infinitely far away around a direction.

	Arguments:
	direction - propagation direction of the light (unit 3-vector).
	irradiance - flux density (W/m2) on a plane normal to direction.
	half_angle - maximum angle of the incoming light to direction, in radians. 0: collimated
		beam, a delta emitter reached by next-event estimation only (backward_trace(nee=True)).
	profile - optional relative radiance profile, a function of u = cos(theta) on
		[cos(half_angle), 1]; default uniform (pillbox).
	spectrum - optional (wavelengths, values): relative spectral distribution.
	"""
	at_infinity = True

	def __init__(self, direction, irradiance, half_angle=0., profile=None, spectrum=None):
		d = N.asarray(direction, dtype=float)
		self.direction = d/N.sqrt(N.sum(d**2))
		self.irradiance = float(irradiance)
		self.half_angle = float(half_angle)
		self.spectrum = _spectrum(spectrum)
		self.delta = not half_angle > 0.
		self.guidable = not self.delta
		if self.delta:
			return
		self._f = _profile(profile)
		u_min = N.cos(half_angle)
		self._flux_table = CosineTable(lambda u: self._f(u)*u, u_min) # forward rays
		self._radiance_table = CosineTable(self._f, u_min) # sampling from points
		self.L0 = self.irradiance/(2.*N.pi*self._flux_table.total)

	def radiance(self, points, directions):
		xp = xp_of(directions)
		if self.delta:
			return xp.zeros(directions.shape[1])
		u = -xp.dot(xp.asarray(self.direction), directions)
		L = xp.zeros(len(u))
		inside = u >= self._radiance_table.u_min
		L[inside] = self.L0*self._f(u[inside])
		return L

	def pdf(self, points, directions):
		xp = xp_of(points, directions)
		if self.delta:
			return xp.zeros(directions.shape[1])
		return self._radiance_table.pdf(-xp.dot(xp.asarray(self.direction), directions))/(2.*N.pi)

	def sample_from(self, points, u=None):
		"""u - None, or given uniform draws (2, n) (rendering: quasi-random, see tracer.qmc)."""
		xp = xp_of(points)
		n = points.shape[1]
		c = self._radiance_table.sample(n, xp=xp, u=None if u is None else u[0])
		normals = xp.tile(xp.asarray(-self.direction)[:,None], (1, n)) # towards the emitter
		dirs = from_local(c, xp.random.uniform(0., 2.*N.pi, n) if u is None else 2.*N.pi*u[1], normals)
		return dirs, self.pdf(points, dirs)

	def connect(self, points):
		"""Collimated beam: directions towards it, distances (inf) and irradiance factors."""
		n = points.shape[1]
		xp = xp_of(points)
		return xp.tile(xp.asarray(-self.direction)[:,None], (1, n)), xp.full(n, N.inf), xp.full(n, self.irradiance)

	def forward_bundle(self, num_rays, aperture, spectral_grid=None):
		"""
		Rays crossing a flat aperture surface (a Surface, not necessarily in the scene, e.g. a
		disc or rectangle facing the light), with the flux it intercepts.
		"""
		positions, normals, area = aperture.sample_weighted(num_rays)
		keep = area > 0. # weighted samples (see Surface.sample_weighted)
		positions, normals, area = positions[:,keep], normals[:,keep], area[keep]
		num_drawn, num_rays = num_rays, int(keep.sum())
		cos_ap = N.abs(N.dot(self.direction, normals[:,0]))
		if self.delta:
			dirs = N.tile(self.direction[:,None], (1, num_rays))
			weights = 1.
		else:
			u = self._flux_table.sample(num_rays)
			dirs = from_local(u, N.random.uniform(0., 2.*N.pi, num_rays),
				N.tile(self.direction[:,None], (1, num_rays)))
			weights = self._f(u)*u/self._flux_table.total/N.maximum(self._flux_table.pdf(u), 1e-300)
		bundle = RayBundle(vertices=positions, directions=dirs,
			energy=self.irradiance*area*cos_ap/num_drawn*weights*N.ones(num_rays))
		return self._with_spectrum(bundle, spectral_grid)

class PointEmitter(Emitter):
	"""
	Isotropic point source, a delta emitter reached by next-event estimation only
	(backward_trace(nee=True)).

	Arguments:
	position - 3-vector.
	intensity - radiant intensity (W/sr), or
	power - total emitted power (W) = 4*pi*intensity.
	spectrum - optional (wavelengths, values): relative spectral distribution.
	"""
	delta = True
	guidable = False

	def __init__(self, position, intensity=None, power=None, spectrum=None):
		if (intensity is None) == (power is None):
			raise ValueError('Give either intensity or power')
		self.position = N.asarray(position, dtype=float)
		self.intensity = float(intensity) if intensity is not None else power/(4.*N.pi)
		self.spectrum = _spectrum(spectrum)

	def radiance(self, points, directions):
		return xp_of(directions).zeros(directions.shape[1])

	def connect(self, points):
		"""Directions towards the point, distances and irradiance factors I/r**2."""
		xp = xp_of(points)
		v = xp.asarray(self.position)[:,None] - points
		dist = xp.sqrt(xp.sum(v**2, axis=0))
		return v/dist, dist, self.intensity/dist**2

	def forward_bundle(self, num_rays, spectral_grid=None):
		u = N.random.uniform(-1., 1., num_rays)
		dirs = from_local(u, N.random.uniform(0., 2.*N.pi, num_rays), N.tile(N.c_[[0., 0., 1.]], (1, num_rays)))
		bundle = RayBundle(vertices=N.tile(self.position[:,None], (1, num_rays)), directions=dirs,
			energy=N.full(num_rays, 4.*N.pi*self.intensity/num_rays))
		return self._with_spectrum(bundle, spectral_grid)

class EnvironmentEmitter(Emitter):
	"""
	Light coming from every direction at infinity (e.g. a uniform sky).

	Arguments:
	radiance - a number (uniform) or a function of the directions towards the environment
		(3 by n unit vectors, those of the backward rays) returning their radiance.
	spectrum - optional (wavelengths, values): relative spectral distribution.
	"""
	at_infinity = True
	guidable = False # uniform sphere sampling does not help

	def __init__(self, radiance, spectrum=None):
		self._L = radiance
		self.spectrum = _spectrum(spectrum)

	def radiance(self, points, directions):
		if callable(self._L):
			return _on_host(self._L, directions)
		return xp_of(directions).full(directions.shape[1], float(self._L))

	def pdf(self, points, directions):
		xp = xp_of(points, directions)
		return xp.full(directions.shape[1], 1./(4.*N.pi))

	def sample_from(self, points, u=None):
		"""u - None, or given uniform draws (2, n) (rendering: quasi-random, see tracer.qmc)."""
		xp = xp_of(points)
		n = points.shape[1]
		c = xp.random.uniform(-1., 1., n) if u is None else 2.*u[0] - 1.
		dirs = from_local(c, xp.random.uniform(0., 2.*N.pi, n) if u is None else 2.*N.pi*u[1],
			xp.tile(xp.c_[[0., 0., 1.]], (1, n)))
		return dirs, self.pdf(points, dirs)
