# -*- coding: utf-8 -*-
"""
Building blocks of reflective optics (see optics_callables.Reflector).

A reflection is decomposed into three independent parts:
- an absorptance model: the fraction of the incident energy absorbed at the hit (Constant, Angular,
	Spectral, AngularSpectral, FresnelConductor);
- a distribution: the outgoing directions and, for BRDFs, the reflected energy (Specular, Diffuse,
	SpecularDiffuse, SemiDiffuse, and the BRDFs of tracer.brdf);
- a normal model: the normals used for the reflection (None for the ideal normals, or SlopeError).

Spectral convention: a "factor" applied to the incident energy is a scalar, an array (n,) (one value
per ray: grey, or at the wavelength of each ray) or, for hyperspectral rays (see tracer.spectral), an
array (n_wl, n) on the wavelength grid of the hit (Hit.grid). Parts depending on wavelength declare the
wavelengths they are tabulated on (attribute wavelengths), with which the grid of hyperspectral rays is
refined (lossless) before evaluation.
"""
import copy
import numpy as N
from tracer import optics, sources, spectral
from tracer.spatial_geometry import rotation_to_z
from ray_trace_utils.vector_manipulations import rotate_z_to_normal
from tracer.array_module import xp_of, to_numpy, device_copy
from scipy.interpolate import RegularGridInterpolator

class Hit(object):
	"""
	Rays hitting a surface, as seen by the parts of a reflective optics.

	Attributes:
	rays, selector - the incoming bundle and the indices of the hitting rays.
	directions, normals - 3 by n incident directions and (ideal) surface normals.
	energy - incident energy of the hitting rays.
	hyperspectral - True if the rays carry spectra; grid and spectra are then the (possibly refined)
		wavelength grid and the incident spectra on it, (len(grid), n).
	"""
	def __init__(self, geometry, rays, selector):
		self.geometry = geometry
		self.rays = rays
		self.selector = selector
		self.n = len(selector)
		self.directions = rays.get_directions(selector)
		self.normals = geometry.get_normals()
		self.energy = rays.get_energy(selector)
		self.hyperspectral = spectral.is_hyperspectral(rays)
		self.grid = rays.spectral_grid if self.hyperspectral else None
		self.spectra = rays.get_spectra(selector) if self.hyperspectral else None
		self.refined = False

	def refine(self, wavelengths):
		"""Refine the grid of hyperspectral rays with tabulated wavelengths (within the grid's range)."""
		if not self.hyperspectral or wavelengths is None or not len(wavelengths):
			return
		grid = self.grid
		new = spectral.merge_grids(grid, wavelengths, within=(grid[0], grid[-1]))
		if len(new) != len(grid):
			self.spectra = spectral.resample(self.spectra, grid, new)
			self.grid = new
			self.refined = True

	def subset(self, mask):
		"""The hit of the rays selected by the boolean mask (same grid)."""
		sub = copy.copy(self)
		sub.selector = self.selector[to_numpy(mask)]
		if getattr(self, '_wavelengths', None) is not None:
			sub._wavelengths = self._wavelengths[mask]
		sub.n = len(sub.selector)
		sub.directions = self.directions[:,mask]
		sub.normals = self.normals[:,mask] if N.ndim(self.normals) == 2 and self.normals.shape[1] == self.n else self.normals
		sub.energy = self.energy[mask]
		if self.hyperspectral:
			sub.spectra = self.spectra[:,to_numpy(mask)]
		return sub

	def cos_incidence(self, normals=None):
		"""|cos| of the incidence angle to the (ideal by default) normals."""
		normals = self.normals if normals is None else normals
		xp = xp_of(self.directions, normals)
		return xp.abs(xp.sum(self.directions*normals, axis=0))

	def on(self, xp):
		"""
		This hit with its per-ray arrays (directions, normals, energy, wavelengths) on the array module
		xp (e.g. cupy: the parts evaluating it then run on the GPU). The spectra of hyperspectral rays
		stay on the host: spectral factors (len(grid), n) are computed on xp and applied there.
		"""
		new = copy.copy(self)
		new.directions = xp.asarray(self.directions)
		new.normals = xp.asarray(self.normals)
		new.energy = xp.asarray(self.energy)
		if self.rays.has_property('wavelengths') and self.rays.get_wavelengths() is not None:
			new._wavelengths = xp.asarray(self.rays.get_wavelengths(self.selector))
		return new

	def incidence_angles(self, normals=None):
		cos = self.cos_incidence(normals)
		xp = xp_of(cos)
		return xp.arccos(xp.clip(cos, 0., 1.))

	def wavelengths(self):
		"""Wavelength of each ray (rays with one wavelength each)."""
		if getattr(self, '_wavelengths', None) is not None: # on a device (see on())
			return self._wavelengths
		if not self.rays.has_property('wavelengths'):
			raise ValueError('This optics depends on wavelength: the rays need wavelengths (or spectra, see tracer.spectral)')
		return self.rays.get_wavelengths(self.selector)

	def evaluate(self, func, *per_ray):
		"""
		Evaluate a spectral property func(wavelengths, *per_ray) with flat array arguments:
		on the grid for hyperspectral rays, returned as (len(grid), n), or at the wavelength of each
		ray, returned as (n,). per_ray - arrays (n,) of other arguments (e.g. incidence angles).
		"""
		if self.hyperspectral:
			xp = xp_of(self.directions, *per_ray)
			n_wl = len(self.grid)
			lambdas = xp.repeat(xp.asarray(self.grid), self.n)
			args = [xp.tile(a, n_wl) for a in per_ray]
			return xp.reshape(func(lambdas, *args), (n_wl, self.n))
		return func(self.wavelengths(), *per_ray)

def local_frames(directions, normals):
	"""
	Local frames of the hits for BRDFs: z along the normal (turned towards the incoming ray), x in the
	incidence plane towards the incoming ray, so that the incoming direction (towards the source) has
	azimuth 0 and the specular direction azimuth pi.

	Returns t, b, n (each 3 by n) and cos_i (cosine of the incidence angle).
	"""
	xp = xp_of(directions, normals)
	w_i = -directions
	cos_i = xp.sum(w_i*normals, axis=0)
	n = normals*xp.where(cos_i < 0., -1., 1.)
	cos_i = xp.abs(cos_i)
	t = w_i - cos_i*n
	norm = xp.sqrt(xp.sum(t**2, axis=0))
	normal_inc = norm < 1e-12
	if bool(normal_inc.any()): # any tangent: isotropic BRDF
		t[:,normal_inc] = rotation_to_z(n[:,normal_inc].T).reshape(-1,3,3)[:,:,0].T
		norm[normal_inc] = 1.
	t = t/norm
	b = xp.cross(n.T, t.T).T
	return t, b, n, xp.clip(cos_i, 0., 1.)

def to_global(t, b, n, local):
	"""Local (3 by n) vectors to global coordinates with the frames t, b, n."""
	return t*local[0] + b*local[1] + n*local[2]

# Absorptance models ----------------------------------------------------------------------------

class Constant(object):
	"""Absorptance a at all angles and wavelengths."""
	wavelengths = None
	def __init__(self, a=0.):
		self.a = a
	def reflected_fraction(self, hit):
		return 1. - self.a

class Angular(object):
	"""
	Absorptance or reflectance varying with the incidence angle theta.

	Arguments:
	absorptivity - absorptance at normal incidence (IAM model).
	ang_var - 'absorptance' or 'reflectance': the property that varies with the incidence angle.
	IAM - (a_r, c) or a_r (c=1): Martin and Ruiz incidence angle modifier
		IAM(theta) = (1 - exp(-cos(theta)**c/a_r))/(1 - exp(-1/a_r)), applied to the property:
		- 'absorptance': absorptance = absorptivity*IAM(theta),
		- 'reflectance': reflectance = (1 - absorptivity)*IAM(theta).
	thetas, values - piecewise linear table of the property against the incidence angle (radians,
		0 to pi/2, increasing), instead of IAM; absorptivity is then not used.
	"""
	wavelengths = None
	ang_vars = ('absorptance', 'reflectance')

	def __init__(self, absorptivity=0., ang_var='absorptance', IAM=None, thetas=None, values=None):
		if ang_var not in self.ang_vars:
			raise ValueError("ang_var must be 'absorptance' or 'reflectance', got %r" % (ang_var,))
		if (IAM is None) == (values is None):
			raise ValueError("ang_var needs either IAM=(a_r, c) or a table (thetas and values), not both")
		if values is not None:
			if thetas is None or N.shape(thetas) != N.shape(values):
				raise ValueError("A table needs thetas and values of the same length")
			if absorptivity:
				raise ValueError("absorptivity is not used with a table: give the %s in values" % ang_var)
		if IAM is not None:
			IAM = tuple(N.atleast_1d(IAM))
			if len(IAM) == 1:
				IAM = (IAM[0], 1.)
		self.a = absorptivity
		self.ang_var = ang_var
		self.IAM = IAM
		self.thetas = None if thetas is None else N.asarray(thetas, dtype=float)
		self.values = None if values is None else N.asarray(values, dtype=float)

	def fraction(self, cos_theta):
		xp = xp_of(cos_theta)
		if self.IAM is not None:
			a_r, c = self.IAM
			modifier = xp.expm1(-cos_theta**c/a_r)/N.expm1(-1./a_r) # (no cancellation for large a_r)
			if self.ang_var == 'absorptance':
				return 1. - self.a*modifier
			return (1. - self.a)*modifier
		value = xp.interp(xp.arccos(xp.clip(cos_theta, 0., 1.)), xp.asarray(self.thetas), xp.asarray(self.values))
		if self.ang_var == 'absorptance':
			return 1. - value
		return value

	def reflected_fraction(self, hit):
		return self.fraction(hit.cos_incidence())

class Spectral(object):
	"""Absorptance tabulated against wavelength (linear, constant beyond the table)."""
	def __init__(self, wavelengths, absorptances):
		self.wavelengths = N.asarray(wavelengths, dtype=float)
		self.absorptances = N.asarray(absorptances, dtype=float)
	def reflected_fraction(self, hit):
		xp = xp_of(hit.directions)
		wl, a = device_copy(self, 'wl', self.wavelengths, xp), device_copy(self, 'a', self.absorptances, xp)
		return hit.evaluate(lambda l: 1. - xp.interp(l, wl, a))

class AngularSpectral(object):
	"""
	Absorptance tabulated against incidence angle and wavelength (bilinear, constant beyond the
	table's wavelengths).

	Arguments:
	thetas - incidence angles of the table (radians, 0 to pi/2).
	wavelengths - wavelengths of the table.
	absorptance - values, shape (len(thetas), len(wavelengths)) or flattened.
	"""
	def __init__(self, thetas, wavelengths, absorptance):
		thetas, wavelengths = N.unique(thetas), N.unique(wavelengths)
		absorptance = N.reshape(absorptance, (len(thetas), len(wavelengths)))
		self.wavelengths = wavelengths
		self.interpolator = RegularGridInterpolator((thetas, wavelengths), absorptance)

	def _check_thetas(self, thetas):
		th = self.interpolator.grid[0]
		xp = xp_of(thetas)
		thetas = xp.asarray(thetas, dtype=float)
		if bool(xp.any(thetas < th[0])) or bool(xp.any(thetas > th[-1])):
			raise ValueError('Incidence angles outside the range of the table')
		return thetas, device_copy(self, 'th', th, xp)

	def absorptance(self, thetas, wavelengths):
		"""Absorptance at pairs (thetas[i], wavelengths[i]): bilinear interpolation in the table."""
		xp = xp_of(thetas, wavelengths)
		table = device_copy(self, 'table', self.interpolator.values, xp)
		thetas, th = self._check_thetas(thetas)
		wl = device_copy(self, 'wl', self.wavelengths, xp)
		wavelengths = xp.clip(wavelengths, self.wavelengths[0], self.wavelengths[-1])
		i = xp.clip(xp.searchsorted(th, thetas, side='right') - 1, 0, len(th) - 2)
		j = xp.clip(xp.searchsorted(wl, wavelengths, side='right') - 1, 0, len(wl) - 2)
		a = (thetas - th[i])/(th[i+1] - th[i])
		b = (wavelengths - wl[j])/(wl[j+1] - wl[j])
		return (1. - a)*((1. - b)*table[i, j] + b*table[i, j+1]) + a*((1. - b)*table[i+1, j] + b*table[i+1, j+1])

	def absorptance_grid(self, thetas, grid):
		"""
		Absorptance at each node of a wavelength grid for each incidence angle, shape
		(len(grid), len(thetas)): the same bilinear interpolation as absorptance(), done separably
		(table to the grid's wavelengths first, then each ray's angle), with a fast path for tables
		without angular dependence.
		"""
		xp = xp_of(thetas)
		table = self.interpolator.values
		thetas, th = self._check_thetas(thetas)
		wl = N.clip(grid, self.wavelengths[0], self.wavelengths[-1])
		if N.all(table == table[:1]):
			return xp.broadcast_to(xp.asarray(N.interp(wl, self.wavelengths, table[0]))[:,None], (len(wl), len(thetas)))
		on_grid = xp.asarray(N.array([N.interp(wl, self.wavelengths, row) for row in table])) # small: on the CPU
		i = xp.clip(xp.searchsorted(th, thetas, side='right') - 1, 0, len(th) - 2)
		a = (thetas - th[i])/(th[i+1] - th[i])
		return (1. - a)*on_grid[i].T + a*on_grid[i+1].T

	def reflected_fraction(self, hit):
		thetas = hit.incidence_angles()
		if hit.hyperspectral:
			return 1. - self.absorptance_grid(thetas, hit.grid)
		return 1. - self.absorptance(thetas, hit.wavelengths())

class FresnelConductor(object):
	"""
	Unpolarised Fresnel reflectance from a perfect dielectric of index n1 onto a material of complex
	index m (see optics.fresnel_to_attenuating), the transmitted part being absorbed.

	Arguments:
	material - an optical_constants material (m(wavelengths)), or a complex index (no wavelength
		dependence).
	n1 - refractive index of the incident medium.
	"""
	wavelengths = None
	def __init__(self, material, n1=1.):
		self.material = material
		self.n1 = n1

	def reflectance(self, theta, wavelengths=None):
		xp = xp_of(theta, wavelengths)
		if hasattr(self.material, 'm'): # materials are evaluated on the CPU
			m = self.material.m(to_numpy(wavelengths))
			m = xp.asarray(m) if xp is not N else m
		else:
			m = self.material
		R_p, R_s, theta2 = optics.fresnel_to_attenuating(self.n1, m, theta)
		return (R_p + R_s)/2.

	def reflected_fraction(self, hit):
		theta = hit.incidence_angles()
		if not hasattr(self.material, 'm'):
			return self.reflectance(theta)
		return hit.evaluate(lambda l, th: self.reflectance(th, l), theta)

def as_absorptance(absorptance):
	"""A number becomes a Constant absorptance; absorptance models are returned as they are."""
	if hasattr(absorptance, 'reflected_fraction'):
		return absorptance
	return Constant(absorptance)

# Normal models ---------------------------------------------------------------------------------

class SlopeError(object):
	"""
	Random surface slope errors, standard deviation sigma (radians) of the normal tilt.

	bi_var - if True, independent normal slope errors on the local x and y axes; otherwise a normally
		distributed tilt in a uniformly distributed direction.
	"""
	def __init__(self, sigma, bi_var=False):
		self.sigma = sigma
		self.bi_var = bi_var

	def perturb(self, normals):
		"""Perturbed normals (new array)."""
		if not self.sigma > 0.:
			return normals
		xp = xp_of(normals) # NumPy or CuPy (and its random generator)
		size = normals[1].shape
		if self.bi_var:
			tanx = xp.tan(xp.random.normal(scale=self.sigma, size=size))
			tany = xp.tan(xp.random.normal(scale=self.sigma, size=size))
			z = (1./(1. + tanx**2 + tany**2))**0.5
			errors = xp.vstack((tanx*z, tany*z, z))
		else:
			th = xp.random.normal(scale=self.sigma, size=size)
			phi = xp.random.uniform(low=0., high=2.*N.pi, size=size)
			errors = xp.vstack((xp.sin(th)*xp.cos(phi), xp.sin(th)*xp.sin(phi), xp.cos(th)))
		real = rotate_z_to_normal(errors, normals)
		return real/xp.sqrt(xp.sum(real**2, axis=0))

# Distributions ---------------------------------------------------------------------------------
# sample(hit, normals) -> (directions 3 by n, weight): weight is a factor (see the module doc) applied
# to the energy in addition to the absorptance, or None.

def _diffuse(normals, ang_range):
	xp = xp_of(normals)
	directs = sources.pillbox_sunshape_directions(normals.shape[1], ang_range=ang_range, xp=xp)
	return xp.sum(rotation_to_z(normals.T)*directs.T[:,None,:], axis=2).T

def _diffuse_part(hit, normals, ang_range, guide, mask=None):
	"""
	Diffuse directions about the normals of the hits mask (all if None) and their weights: 1
	without guide; with a guide (tracer.backward.guiding.Guide), directions partly drawn towards
	emitters and weights keeping the estimate unbiased.
	"""
	if guide is None:
		return _diffuse(normals, ang_range), 1.
	from tracer.backward.guiding import guided_cosine_directions
	points = hit.geometry.get_intersection_points_global()
	xp = xp_of(normals)
	if xp is not N: # guided on the device as well (emitters sampled with CuPy)
		points = xp.asarray(points)
	if mask is not None:
		points = points[:,mask]
	return guided_cosine_directions(points, normals, ang_range, guide)

def _weights(n, mask, w):
	"""Per-ray weights: w on the rays mask, 1 elsewhere; None if all 1."""
	if N.ndim(w) == 0 and w == 1.:
		return None
	out = xp_of(w, mask).ones(n)
	out[mask] = w
	return out

class Specular(object):
	"""Specular reflection."""
	wavelengths = None
	def sample(self, hit, normals):
		return optics.reflections(hit.directions, normals), None

class Straight(object):
	"""
	Rays continue undeflected: transmission through a thin filter (optics_callables.Filter), the
	absorptance giving the fraction not transmitted. Next-event estimation sees through it.
	"""
	wavelengths = None
	def sample(self, hit, normals):
		return hit.directions, None

class Diffuse(object):
	"""
	Lambertian (cosine) reflection, within ang_range of the normal.
	guide - optional tracer.backward.guiding.Guide (also for SpecularDiffuse and SemiDiffuse):
		diffuse directions partly drawn towards emitters, with unbiased weights.
	"""
	wavelengths = None
	def __init__(self, ang_range=N.pi/2., guide=None):
		self.ang_range = ang_range
		self.guide = guide
	def sample(self, hit, normals):
		directs, w = _diffuse_part(hit, normals, self.ang_range, self.guide)
		return directs, _weights(hit.n, slice(None), w)

class SpecularDiffuse(object):
	"""
	Specular reflection with probability specularity, Lambertian otherwise.

	specularity - a number, or a table against the incidence angles thetas (piecewise linear).
	"""
	wavelengths = None
	ang_range = N.pi/2.
	def __init__(self, specularity=0.5, thetas=None, guide=None):
		self.guide = guide
		if N.ndim(specularity) > 0:
			if thetas is None or N.shape(thetas) != N.shape(specularity):
				raise ValueError("A specularity table needs thetas of the same length")
			thetas = N.asarray(thetas, dtype=float)
		self.specularity = specularity
		self.thetas = thetas

	def get_specularity(self, directions, normals):
		if N.ndim(self.specularity) == 0:
			return self.specularity
		xp = xp_of(directions, normals)
		cos_theta = xp.abs(xp.sum(directions*normals, axis=0))
		return xp.interp(xp.arccos(xp.clip(cos_theta, 0., 1.)), xp.asarray(self.thetas), xp.asarray(self.specularity))

	def sample(self, hit, normals):
		in_directs = hit.directions
		xp = xp_of(in_directs, normals) # NumPy or CuPy (and its random generator)
		directs = xp.zeros(in_directs.shape)
		specular = xp.random.rand(hit.n) < self.get_specularity(in_directs, normals)
		directs[:,specular] = optics.reflections(in_directs[:,specular], normals[:,specular])
		diffuse = xp.flatnonzero(~specular)
		directs[:,diffuse], w = _diffuse_part(hit, normals[:,diffuse], self.ang_range, self.guide, diffuse)
		return directs, _weights(hit.n, diffuse, w)

class SemiDiffuse(object):
	"""Lambertian reflection of rays incident within angular_range of the normal, specular beyond."""
	wavelengths = None
	def __init__(self, angular_range=N.pi/2., ang_range=N.pi/2., guide=None):
		self.angular_range = angular_range
		self.ang_range = ang_range
		self.guide = guide

	def sample(self, hit, normals):
		in_directs = hit.directions
		xp = xp_of(in_directs, normals)
		angs = xp.arccos(xp.clip(-xp.sum(in_directs*normals, axis=0), -1., 1.))
		glancing = angs > self.angular_range
		directs = xp.empty_like(in_directs)
		directs[:,glancing] = optics.reflections(in_directs[:,glancing], normals[:,glancing])
		diffuse = xp.flatnonzero(~glancing)
		directs[:,diffuse], w = _diffuse_part(hit, normals[:,diffuse], self.ang_range, self.guide, diffuse)
		return directs, _weights(hit.n, diffuse, w)

# Adjoint samplers (backward tracing) -----------------------------------------------------------
# Distributions whose choice between diffuse and specular reflection depends on the incidence angle
# are not reciprocal: for backward rays (direction d, the physical light leaving along -d and
# arriving from the sampled w) the physical incidence angle is that of w. These samplers draw w for
# backward rays from the physical BRDF; tracer.backward.bsdf uses them in place of the
# distribution, and gives the matching densities for next-event estimation.

def _angles(directions, normals):
	xp = xp_of(directions, normals)
	return xp.arccos(xp.clip(xp.abs(xp.sum(directions*normals, axis=0)), 0., 1.))

class AdjointSemiDiffuse(object):
	"""
	Backward view of SemiDiffuse(angular_range R, ang_range A): light arriving within R of the
	normal is reflected diffusely into the cone A (f = 1/(pi sin^2 A)), beyond R specularly. For a
	backward ray at angle theta_d: specular if theta_d > R; diffuse towards w within R if theta_d <= A
	(w cosine-sampled in the cone R, weight sin^2 R/sin^2 A). Both: one picked with probability
	proportional to its weight.
	"""
	wavelengths = None
	def __init__(self, dist):
		self.dist = dist

	@property
	def guide(self):
		return self.dist.guide

	@guide.setter
	def guide(self, guide):
		self.dist.guide = guide

	def ratio(self):
		return N.sin(self.dist.angular_range)**2/N.sin(self.dist.ang_range)**2

	def specular_probability(self, theta_d):
		xp = xp_of(theta_d)
		spec_ok, diff_ok = theta_d > self.dist.angular_range, theta_d <= self.dist.ang_range
		return xp.where(spec_ok & diff_ok, 1./(1. + self.ratio()), xp.where(spec_ok, 1., 0.))

	def sample(self, hit, normals):
		d = hit.directions
		xp = xp_of(d, normals)
		theta_d = _angles(d, normals)
		q = self.specular_probability(theta_d)
		spec = xp.random.uniform(size=hit.n) < q
		directs = xp.empty_like(d)
		weight = xp.zeros(hit.n)
		directs[:,spec] = optics.reflections(d[:,spec], normals[:,spec])
		weight[spec] = 1./q[spec]
		diffuse = xp.flatnonzero(~spec)
		if len(diffuse):
			directs[:,diffuse], w = _diffuse_part(hit, normals[:,diffuse], self.dist.angular_range, self.guide, diffuse)
			ok = theta_d[diffuse] <= self.dist.ang_range
			weight[diffuse] = xp.where(ok, w*self.ratio()/xp.where(ok, 1. - q[diffuse], 1.), 0.)
		return directs, weight

class AdjointSpecularDiffuse(object):
	"""
	Backward view of SpecularDiffuse with a specularity table s(theta): specular with weight s at
	the backward ray's angle (the same angle as the light's), diffuse with f = (1 - s(theta_w))/pi at
	the light's angle. Specular picked with probability s(theta_d)/(s(theta_d) + 1 - s_mean), s_mean
	the cosine-weighted mean of s over the hemisphere, so that the diffuse part is sampled even
	where s(theta_d) = 1.
	"""
	wavelengths = None
	def __init__(self, dist):
		self.dist = dist
		th = N.linspace(0., N.pi/2., 2001)
		self.s_mean = N.trapezoid(N.interp(th, dist.thetas, dist.specularity)*N.sin(2.*th), th)

	@property
	def guide(self):
		return self.dist.guide

	@guide.setter
	def guide(self, guide):
		self.dist.guide = guide

	def specular_probability(self, s_d):
		xp = xp_of(s_d)
		den = s_d + 1. - self.s_mean
		return xp.where(den > 0., s_d/xp.where(den > 0., den, 1.), 1.)

	def sample(self, hit, normals):
		d = hit.directions
		xp = xp_of(d, normals)
		s_d = self.dist.get_specularity(d, normals)
		q = self.specular_probability(s_d)
		spec = xp.random.uniform(size=hit.n) < q
		directs = xp.empty_like(d)
		weight = xp.zeros(hit.n)
		directs[:,spec] = optics.reflections(d[:,spec], normals[:,spec])
		weight[spec] = s_d[spec]/q[spec]
		diffuse = xp.flatnonzero(~spec)
		if len(diffuse):
			directs[:,diffuse], w = _diffuse_part(hit, normals[:,diffuse], N.pi/2., self.guide, diffuse)
			s_w = self.dist.get_specularity(directs[:,diffuse], normals[:,diffuse])
			weight[diffuse] = w*(1. - s_w)/(1. - q[diffuse])
		return directs, weight

# Applying factors ------------------------------------------------------------------------------

def combine(*factors):
	"""Product of factors, None meaning 1."""
	out = None
	for f in factors:
		if f is None:
			continue
		out = f if out is None else out*f
	return 1. if out is None else out

def outgoing(hit, factor, **props):
	"""
	Outgoing bundle of the hitting rays with their energy (and spectra) scaled by factor.
	props - other properties of the new bundle (vertices, direction, ...).
	"""
	xp = xp_of(factor, hit.energy) # NumPy, or CuPy for rays kept on the GPU
	factor = xp.asarray(factor, dtype=float)
	rays, selector = hit.rays, hit.selector
	if hit.hyperspectral and (factor.ndim == 2 or hit.refined):
		spectra = hit.spectra*(factor if factor.ndim == 2 else xp.broadcast_to(factor, (hit.n,)))
		return rays.inherit(selector, energy=spectral.integrate(spectra, hit.grid), spectra=spectra,
			spectral_grid=hit.grid, parents=selector, **props)
	if factor.ndim == 2:
		raise ValueError('Spectral factor given for rays without spectra')
	outg = rays.inherit(selector, energy=hit.energy*factor, parents=selector, **props)
	# Spectra kept consistent with the energy (also for spectra without a grid, as scale_spectra).
	if outg.has_property('spectra') and outg.get_spectra() is not None:
		outg.set_spectra(outg.get_spectra()*factor)
	return outg
