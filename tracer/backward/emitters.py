"""
Emitters: light sources declared once, usable in forward and backward tracing.

An emitter can be
- evaluated: radiance(points, directions), the radiance carried towards a backward ray
  that reaches it (directions are those of the backward rays, i.e. opposite to the light);
- sampled from a point: sample_from(points) gives one direction per point towards the
  emitter and pdf(points, directions) the solid-angle density of these directions (used by
  guiding, see tracer.backward.guiding);
- sampled for forward tracing: forward_bundle(n, ...) returns a RayBundle of emitted rays,
  with energies in W.

Emitters at infinity (at_infinity = True: directional, environment) are scored on the rays
leaving the scene (the engine's escape hook); the others are surfaces of the scene, scored
when backward rays hit them (see tracer.backward.wrappers.AdjointOptics).
"""
import numpy as N
from tracer.ray_bundle import RayBundle
from tracer.backward._vectors import from_local, CosineTable

def _profile(f):
	"""Relative radiance profile as a function of u = cos(theta): None for a uniform one."""
	if f is None:
		return lambda u: N.ones(N.shape(u))
	return f

class Emitter(object):
	at_infinity = False
	guidable = True # can be sampled from points to guide non-delta interactions

	def radiance(self, points, directions):
		raise NotImplementedError

	def pdf(self, points, directions):
		raise NotImplementedError

	def sample_from(self, points):
		raise NotImplementedError

	def forward_bundle(self, num_rays, *args, **kwargs):
		raise NotImplementedError("%s has no forward source" % type(self).__name__)

class SurfaceEmitter(Emitter):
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
	"""
	def __init__(self, surface, radiance=None, exitance=None, angular=None, side='front'):
		if (radiance is None) == (exitance is None):
			raise ValueError('Give either radiance or exitance')
		if side not in ('front', 'back', 'both'):
			raise ValueError("side must be 'front', 'back' or 'both'")
		self.surface = surface
		self.side = side
		self._f = _profile(angular)
		# Forward emission: directions with a density proportional to f(u)*u.
		self._emission = CosineTable(lambda u: self._f(u)*u)
		hemispherical = 2.*N.pi*self._emission.total # exitance per unit radiance
		self.L0 = float(radiance) if radiance is not None else exitance/hemispherical
		self.exitance = self.L0*hemispherical

	def _geometry(self):
		g = self.surface.get_geometry_manager()
		frame = self.surface._temp_frame
		return g, frame[:3,:3], frame[:3,3]

	def _emission_cos(self, points, directions):
		"""Cosine between the emission direction (-directions) and the emitting side's normal."""
		g, R, t = self._geometry()
		local = N.dot(R.T, points - t[:,None])
		normals = N.dot(R, g._outward_normals(local))
		cos = -N.sum(directions*normals, axis=0)
		if self.side == 'back':
			return -cos
		if self.side == 'both':
			return N.abs(cos)
		return cos

	def radiance(self, points, directions):
		cos = self._emission_cos(points, directions)
		L = N.zeros(len(cos))
		emitting = cos > 0.
		L[emitting] = self.L0*self._f(cos[emitting])
		return L

	def pdf(self, points, directions, max_hits=4):
		"""
		Solid-angle density of sample_from() directions: the area samples seen along each
		direction, d**2/(A*cos) summed over all the intersections of the line with the surface.
		"""
		g, R, t = self._geometry()
		area = g.area()
		v = N.dot(R.T, points - t[:,None])
		d = N.dot(R.T, directions)
		pdf = N.zeros(points.shape[1])
		dist = N.zeros(points.shape[1])
		active = N.arange(points.shape[1])
		for _ in range(max_hits):
			if not len(active):
				break
			# _intersect_local is free of trace state: safe while the engine is tracing.
			prm = g._intersect_local(v[:,active], d[:,active])
			hit = N.isfinite(prm)
			active, prm = active[hit], prm[hit]
			if not len(active):
				break
			v[:,active] = v[:,active] + prm*d[:,active]
			dist[active] += prm
			cos = N.abs(N.sum(g._outward_normals(v[:,active])*d[:,active], axis=0))
			pdf[active] += dist[active]**2/(area*N.maximum(cos, 1e-12))
		return pdf

	def sample_from(self, points):
		n = points.shape[1]
		targets, _, _ = self.surface.sample(n)
		dirs = targets - points
		dirs /= N.sqrt(N.sum(dirs**2, axis=0))
		return dirs, self.pdf(points, dirs)

	def forward_bundle(self, num_rays):
		"""Emitted rays: uniform on the surface, directions following the radiance profile."""
		positions, normals, area = self.surface.sample(num_rays)
		if self.side == 'back':
			normals = -normals
		elif self.side == 'both':
			normals = normals*N.where(N.random.uniform(size=num_rays) < .5, 1., -1.)
		u = self._emission.sample(num_rays)
		dirs = from_local(u, N.random.uniform(0., 2.*N.pi, num_rays), normals)
		# Exact energies: true density f(u)*u over the tabulated one.
		weights = self._f(u)*u/self._emission.total/N.maximum(self._emission.pdf(u), 1e-300)
		power = self.exitance*area*(2. if self.side == 'both' else 1.)
		return RayBundle(vertices=positions, directions=dirs, energy=power/num_rays*weights)

class DirectionalEmitter(Emitter):
	"""
	Light coming from infinitely far away around a direction, with a finite angular extent.

	Arguments:
	direction - propagation direction of the light (unit 3-vector).
	irradiance - flux density (W/m2) on a plane normal to direction.
	half_angle - maximum angle of the incoming light to direction, in radians (> 0).
	profile - optional relative radiance profile, a function of u = cos(theta) on
		[cos(half_angle), 1]; default uniform (pillbox).
	"""
	at_infinity = True

	def __init__(self, direction, irradiance, half_angle, profile=None):
		if not half_angle > 0.:
			raise ValueError('A directional emitter needs a finite angular extent (half_angle > 0)')
		d = N.asarray(direction, dtype=float)
		self.direction = d/N.sqrt(N.sum(d**2))
		self.irradiance = float(irradiance)
		self.half_angle = float(half_angle)
		self._f = _profile(profile)
		u_min = N.cos(half_angle)
		self._flux_table = CosineTable(lambda u: self._f(u)*u, u_min) # forward rays
		self._radiance_table = CosineTable(self._f, u_min) # guiding
		self.L0 = self.irradiance/(2.*N.pi*self._flux_table.total)

	def radiance(self, points, directions):
		u = -N.dot(self.direction, directions)
		L = N.zeros(len(u))
		inside = u >= self._radiance_table.u_min
		L[inside] = self.L0*self._f(u[inside])
		return L

	def pdf(self, points, directions):
		return self._radiance_table.pdf(-N.dot(self.direction, directions))/(2.*N.pi)

	def sample_from(self, points):
		n = points.shape[1]
		u = self._radiance_table.sample(n)
		normals = N.tile(-self.direction[:,None], (1, n)) # towards the emitter
		dirs = from_local(u, N.random.uniform(0., 2.*N.pi, n), normals)
		return dirs, self.pdf(points, dirs)

	def forward_bundle(self, num_rays, aperture):
		"""
		Rays crossing an aperture surface (a Surface, not necessarily in the scene, e.g. a disc
		or rectangle facing the light), with the flux it intercepts.
		"""
		positions, normals, area = aperture.sample(num_rays)
		u = self._flux_table.sample(num_rays)
		dirs = from_local(u, N.random.uniform(0., 2.*N.pi, num_rays),
			N.tile(self.direction[:,None], (1, num_rays)))
		cos_ap = N.abs(N.dot(self.direction, normals[:,0]))
		weights = self._f(u)*u/self._flux_table.total/N.maximum(self._flux_table.pdf(u), 1e-300)
		return RayBundle(vertices=positions, directions=dirs,
			energy=self.irradiance*area*cos_ap/num_rays*weights)

class EnvironmentEmitter(Emitter):
	"""
	Light coming from every direction at infinity (e.g. a uniform sky).

	Arguments:
	radiance - a number (uniform) or a function of the directions towards the environment
		(3 by n unit vectors, those of the backward rays) returning their radiance.
	"""
	at_infinity = True
	guidable = False # uniform sphere sampling does not help guiding

	def __init__(self, radiance):
		self._L = radiance

	def radiance(self, points, directions):
		if callable(self._L):
			return N.asarray(self._L(directions), dtype=float)
		return N.full(directions.shape[1], float(self._L))

	def pdf(self, points, directions):
		return N.full(directions.shape[1], 1./(4.*N.pi))

	def sample_from(self, points):
		n = points.shape[1]
		u = N.random.uniform(-1., 1., n)
		dirs = from_local(u, N.random.uniform(0., 2.*N.pi, n), N.tile(N.c_[[0., 0., 1.]], (1, n)))
		return dirs, self.pdf(points, dirs)
