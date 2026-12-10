# -*- coding: utf-8 -*-
# A collection of callables and tools for creating them, that may be used for
# the optics-callable part of a Surface object.

from tracer import optics, ray_bundle, sources, spectral
from .spatial_geometry import rotation_to_z
import numpy as N
from scipy.interpolate import RegularGridInterpolator
#from BDRF_models import Cook_Torrance, regular_grid_Cook_Torrance
from tracer.ray_bundle import RayBundle
from ray_trace_utils.sampling import BDRF_distribution, Henyey_Greenstein
from ray_trace_utils.vector_manipulations import get_angle, rotate_z_to_normal
from tracer.spatial_geometry import rotz, general_axis_rotation
from abc import ABC, abstractmethod
from itertools import combinations
from copy import deepcopy

import sys, inspect

'''
#TODO: THIS NEEDS TO BE REVIEWED, A lot has been done already.

Refraction callables: unify fixed index and wavelength dependent callables, subclass more efficiently for scattering and attenuation and simplify output code.

Systematize creation based on keywords: WIP ideas
Accountant declaration: mix energy, direction and spectral accounting with keywords.
They have to be compatible to automatically subclass.
By defaults all accountants store ray positions for now as fluxmapping is the basic use of these.
- Energy accounting: Need to make these compatibles
	- Absorption accountant: counts what is absorbed locally. Receiver
	- Scattered accountant: counts what leaves the interaction. Scatterer
	- Spectral accountant: stores ray wavelengths. Spectro
	- Polychromatic absorption accountant: stores the absorbed spectra. PolychromaticAbsorber
	- Polychromatic attenuation accountant: stores the spectra lost in the medium. PolychromaticAttenuator
- Location accountant: stores the hits
- Directions accounting:
	- Direction accountant: incident direction stored. Directional
	- Bidirectional accountant: incident and scattered. Bidirectional
 
Accountants shortname examples to append at then end of the optical callable for automatic instancing:
Option: Use the capital letters instead of teh full name? 
SpectroDirectionalReceiver (SDR): stores the hit location, absorbed energy, direction and wavelength of the rays
BidirectionalScatterer (BS): stores the hit location, the incident and scattering direction of the rays.

Polychromatic optical managers (done, see tracer.spectral): each bundle has one wavelength grid
(spectral_grid) and each ray a piecewise linear spectrum on it (spectra); the energy is its integral.
Optics with tabulated spectral properties refine the grid with their wavelengths (lossless), bundles
with different grids are joined on the merged grid. Non-dispersive optics only: refractive optics
with wavelength-dependent materials reject polychromatic rays. Not done: spectrally dependent
scattering (mu_s(lambda), g(lambda)), e.g. with spectral weighting of a single sampled path.

Optical behaviours: dictates how ras are handled
- Incident directions: 
	- nothing = isotropic property
	- Directional = Depends on Phi and theta
	- DirectionalAxisymmetric = depends on theta
- Reflected directions: 
	- Lambertian = diffuse
	- Specular = specular
	- Real = ideal normal modified with a gaussian error in a given angular range (bivariate or conical)
	- Directional = depends on phi and theta
	- DirectionalAxisymmetric = depends on theta
- Transmitted directions:
	- Nothing = opaque surface
	- Transparent = nothing happens, light goes through
	- Refractive = fresnel refraction
	- Absorbant = attenuation in the medium
	- Scattering = scattering in the medium
- Spectrum:
	- Nothing = Spectral band approximation, properties valid for all rays
	- Spectral = one wl per ray
	- Polychromatic = Rays carry full piecewise linear spectra
	
Then we can introduce more general wrappers:
- BSDF: informs about the whole behaviour.

How to do this:
- Make module hosted functions of:
 	- energy: attenuation, reflection, absorption, make them compatible with array operations for spectral and polychromatic operations
 	- normals: add error to normal vectors
 	- directions: specular reflections, refraction, bxdf sampling
- Use these functions in order to modify surface properties or energy output at the right location in the optics_callable calls.

Optical manager lock to automaticlaly prevent issues with a single optical manager assigned to more than two surfaces. 
'''
def copy_optical_manager(opt):
	'''
	To easily make copies of the same setup for several objects
	'''
	newopt = deepcopy(opt)
	if hasattr(newopt, 'reset'):
		newopt.reset()
	return newopt

def scale_spectra(outg, factor):
	"""
	Keep the spectra of a polychromatic bundle consistent with its energy (see tracer.spectral).

	Arguments:
	outg - outgoing bundle; nothing is done if it carries no spectra.
	factor - fraction applied to the spectra: scalar or per ray (n_rays,) for a grey change, the
		energy having been scaled by the same factor; or per wavelength and ray (n_wl, n_rays),
		in which case the energy is set to the integral of the new spectra.
	"""
	if not outg.has_property('spectra') or outg.get_spectra() is None:
		return
	factor = N.asarray(factor, dtype=float)
	spectra = outg.get_spectra()*factor # new array: never modifies the parent bundle's spectra
	outg.set_spectra(spectra)
	if factor.ndim == 2:
		outg.set_energy(spectral.integrate(spectra, outg.spectral_grid))

def spectra_on_refined_grid(rays, selector, wavelengths):
	"""
	Grid of a polychromatic bundle refined with the wavelengths an optics property is tabulated
	on (within the bundle's range), and the spectra of the selected rays resampled on it
	(lossless). The incoming bundle is not modified.

	Returns grid, spectra (len(grid), len(selector)).
	"""
	grid = rays.spectral_grid
	new = spectral.merge_grids(grid, wavelengths, within=(grid[0], grid[-1]))
	return new, spectral.resample(rays.get_spectra(selector), grid, new)

def reject_polychromatic(optics_manager, rays, reason):
	"""Raise a ValueError if rays are polychromatic: the optics manager does not support them."""
	if spectral.is_polychromatic(rays):
		raise ValueError('%s does not support polychromatic rays: %s' % (type(optics_manager).__name__, reason))

class Transparent(object):
	"""
	Generates a function that simply intercepts rays but does not change any of their properties.
	
	Arguments:
	- /
	
	Returns:
	a function with the signature required by Surface.
	"""
	def __init__(self):
		pass
	
	def __call__(self, geometry, rays, selector):
		outg = rays.inherit(selector,
			vertices=geometry.get_intersection_points_global(),
			direction=rays.get_directions(selector),
			energy=rays.get_energy(selector),
			parents=selector)

		return outg


class AngularVariation(object):
	"""
	Mixin for reflectors whose absorptance or reflectance varies with the incidence
	angle theta (angle between the incident ray and the surface normal).

	Arguments (keywords of the reflectors using it):
	absorptivity - the absorptance at normal incidence, or at all angles if ang_var is None.
	ang_var - None (no angular variation), 'absorptance' or 'reflectance': the property that
		varies with the incidence angle.
	IAM - (a_r, c) or a_r alone (c=1): Martin and Ruiz incidence angle modifier
		IAM(theta) = (1 - exp(-cos(theta)**c/a_r))/(1 - exp(-1/a_r)), applied to the property:
		- 'absorptance': absorptance = absorptivity*IAM(theta) (Martin and Ruiz model),
			reflected fraction 1 - absorptivity*IAM(theta).
		- 'reflectance': reflectance = (1 - absorptivity)*IAM(theta) (tapering reflectance).
	thetas, values - piecewise linear table of the property (values) against the incidence
		angle (thetas, radians between 0 and pi/2, increasing), used instead of IAM. The
		absorptivity argument is not used with a table.
	"""
	ang_vars = (None, 'absorptance', 'reflectance')

	def _set_angular_variation(self, absorptivity, ang_var=None, IAM=None, thetas=None, values=None):
		if ang_var not in self.ang_vars:
			raise ValueError("ang_var must be None, 'absorptance' or 'reflectance', got %r" % (ang_var,))
		if ang_var is None and (IAM is not None or values is not None):
			raise ValueError("IAM or values given without ang_var: set ang_var to 'absorptance' or 'reflectance'")
		if ang_var is not None:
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
		self._abs = absorptivity
		self._ang_var = ang_var
		self._IAM = IAM
		self._thetas = None if thetas is None else N.asarray(thetas, dtype=float)
		self._values = None if values is None else N.asarray(values, dtype=float)

	def reflected_fraction(self, directions, normals):
		"""
		Fraction of the incident energy reflected by each ray (a scalar if there is no
		angular variation).

		Arguments:
		directions, normals - 3 by n incident directions and surface normals.
		"""
		if self._ang_var is None:
			return 1. - self._abs
		cos_theta = N.abs(N.sum(directions*normals, axis=0))
		if self._IAM is not None:
			a_r, c = self._IAM
			modifier = (1. - N.exp(-cos_theta**c/a_r))/(1. - N.exp(-1./a_r))
			if self._ang_var == 'absorptance':
				return 1. - self._abs*modifier
			return (1. - self._abs)*modifier
		value = N.interp(N.arccos(N.clip(cos_theta, 0., 1.)), self._thetas, self._values)
		if self._ang_var == 'absorptance':
			return 1. - value
		return value

	def _scale_spectra(self, outg, fraction):
		scale_spectra(outg, fraction)

class Reflective(AngularVariation):
	"""
	Generates a function that represents the optics of an opaque, absorptive
	surface with specular reflections.

	Arguments:
	absorptivity - the amount of energy absorbed before reflection.
	ang_var, IAM, thetas, values - optional angular variation of the absorptance or
		reflectance, see AngularVariation.

	Returns:
	a function with the signature required by Surface.
	"""
	def __init__(self, absorptivity=0., ang_var=None, IAM=None, thetas=None, values=None):
		self._set_angular_variation(absorptivity, ang_var, IAM, thetas, values)

	def __call__(self, geometry, rays, selector):
		directions = rays.get_directions(selector=selector)
		normals = geometry.get_normals()
		fraction = self.reflected_fraction(directions, normals)
		outg = rays.inherit(selector,
			vertices=geometry.get_intersection_points_global(),
			direction=optics.reflections(directions, normals),
			energy=rays.get_energy(selector)*fraction,
			parents=selector)
		self._scale_spectra(outg, fraction)
		return outg


class Lambertian(AngularVariation):
	"""
	Represents the optics of an ideal diffuse (lambertian) surface, i.e. one
	that reflects rays in a random direction (uniform distribution of
	directions in 3D, see tracer.sources.pillbox_sunshape_directions)

	Arguments:
	absorptivity - the amount of energy absorbed before reflection.
	ang_range - maximum angle of the reflected rays to the normal.
	ang_var, IAM, thetas, values - optional angular variation of the absorptance or
		reflectance, see AngularVariation.
	guide - optional tracer.backward.guiding.Guide: reflected directions are partly drawn
		towards emitters, with weights keeping the estimate unbiased (backward tracing).
	"""
	guide = None

	def __init__(self, absorptivity=0., ang_range=N.pi/2., ang_var=None, IAM=None, thetas=None, values=None, guide=None):
		self._set_angular_variation(absorptivity, ang_var, IAM, thetas, values)
		self._ang_range = ang_range
		self.guide = guide

	def _diffuse_directions(self, geometry, normals, idx=None):
		"""
		Diffuse directions about the normals (of the hits idx, all if None) and the weight of
		each ray: 1 without guide.
		"""
		if self.guide is None:
			directs = sources.pillbox_sunshape_directions(normals.shape[1], ang_range=self._ang_range)
			return N.sum(rotation_to_z(normals.T) * directs.T[:, None, :], axis=2).T, 1.
		from tracer.backward.guiding import guided_cosine_directions
		points = geometry.get_intersection_points_global()
		if idx is not None:
			points = points[:,idx]
		return guided_cosine_directions(points, normals, self._ang_range, self.guide)

	def __call__(self, geometry, rays, selector):
		"""
		Arguments:
		geometry - a GeometryManager which knows about surface normals, hit
			points etc.
		rays - the incoming ray bundle (all of it, not just rays hitting this
			surface)
		selector - indices into ``rays`` of the hitting rays.
		"""
		normals = geometry.get_normals()
		fraction = self.reflected_fraction(rays.get_directions(selector), normals)
		directs, weights = self._diffuse_directions(geometry, normals)
		fraction = fraction*weights
		outg = rays.inherit(selector,
							vertices=geometry.get_intersection_points_global(),
							energy=rays.get_energy(selector)*fraction,
							direction=directs,
							parents=selector)
		self._scale_spectra(outg, fraction)
		return outg

class Reflective_spectral(object):
	"""
	Specular reflections off an opaque surface whose absorptance depends on wavelength,
	interpolated linearly (constant beyond the table) from tabulated values.

	Rays with one wavelength each (property wavelengths) have their energy scaled by the
	reflectance at their wavelength. Polychromatic rays (see tracer.spectral) have their grid
	refined with the table's wavelengths and their spectra scaled node by node.

	Arguments:
	absorptances - absorptance at each of the wavelengths.
	wavelengths - increasing wavelengths of the table.
	"""
	def __init__(self, absorptances, wavelengths):
		self._wavelengths = N.asarray(wavelengths, dtype=float)
		self._absorptances = N.asarray(absorptances, dtype=float)

	def __call__(self, geometry, rays, selector):
		directions = optics.reflections(rays.get_directions(selector=selector), geometry.get_normals())
		if spectral.is_polychromatic(rays):
			grid, spectra = spectra_on_refined_grid(rays, selector, self._wavelengths)
			spectra = spectra*(1. - N.interp(grid, self._wavelengths, self._absorptances))[:, None]
			return rays.inherit(selector,
							vertices=geometry.get_intersection_points_global(),
							direction=directions,
							energy=spectral.integrate(spectra, grid),
							spectra=spectra,
							spectral_grid=grid,
							parents=selector)
		energy = rays.get_energy(selector)
		wavelengths = rays.get_wavelengths(selector)
		energy = energy * (1. - N.interp(wavelengths, self._wavelengths, self._absorptances))
		outg = rays.inherit(selector,
							vertices=geometry.get_intersection_points_global(),
							direction=directions,
							energy=energy,
							parents=selector)
		return outg

class OneSidedReflective(Reflective):
	"""
	This optics manager behaves similarly to the ReflectiveReceiver class,
	but adds directionality. In this way a simple one-side receiver doesn't
	necessitate an extra surface in the back.
	"""
	def __call__(self, geometry, rays, selector):
		"""
		Rays coming from the "up" side are reflected like in a Reflective
		instance, rays coming from the "down" side have their energy set to 0.
		As usual, "up" is the surface's Z axis.
		"""
		outg = Reflective.__call__(self, geometry, rays, selector)
		energy = outg.get_energy()
		proj = N.sum(rays.get_directions(selector) * geometry.up()[:,None], axis=0)
		energy[proj > 0] = 0
		outg.set_energy(energy)
		scale_spectra(outg, proj <= 0)
		return outg

class RealReflective(AngularVariation):
	'''
	Generates a function that represents the optics of an opaque absorptive surface with specular reflections and realistic surface slope error. The surface slope error is considered equal in both x and y directions. The consequent distribution of standard deviation is described by a radial bivariate normal distribution law.

	Arguments:
	absorptivity - the amount of energy absorbed before reflection
	sigma - Standard deviation of the reflected ray in the local x and y directions.
	bi_var - if True, independent normal slope errors on the local x and y axes, otherwise
		a normally distributed tilt angle in a uniformly distributed direction.
	ang_var, IAM, thetas, values - optional angular variation of the absorptance or
		reflectance, evaluated on the ideal normals, see AngularVariation.

	Returns:
	Reflective - a function with the signature required by surface
	'''
	def __init__(self, absorptivity, sigma, bi_var=False, ang_var=None, IAM=None, thetas=None, values=None):
		self._set_angular_variation(absorptivity, ang_var, IAM, thetas, values)
		self._sig = sigma
		self.bi_var = bi_var

	def __call__(self, geometry, rays, selector):
		ideal_normals = geometry.get_normals()

		if self._sig > 0.:
			if self.bi_var == True:
				# Creates projection of error_normal on the surface (x can be horizontal or vertical)
				tanx = N.tan(N.random.normal(scale=self._sig, size=N.shape(ideal_normals[1])))
				tany = N.tan(N.random.normal(scale=self._sig, size=N.shape(ideal_normals[1])))
				# Determine the z coordinate of the normal error
				normal_errors_z = (1. / (1. + tanx ** 2. + tany ** 2.)) ** 0.5
				normal_errors_x = tanx * normal_errors_z
				normal_errors_y = tany * normal_errors_z
			else:
				th = N.random.normal(scale=self._sig, size=N.shape(ideal_normals[1]))
				phi = N.random.uniform(low=0., high=2. * N.pi, size=N.shape(ideal_normals[1]))
				normal_errors_z = N.cos(th)
				normal_errors_x = N.sin(th) * N.cos(phi)
				normal_errors_y = N.sin(th) * N.sin(phi)

			normal_errors = N.vstack((normal_errors_x, normal_errors_y, normal_errors_z))

			# Determine rotation matrices for each normal:
			real_normals = rotate_z_to_normal(normal_errors, ideal_normals)
			real_normals = real_normals / N.sqrt(N.sum(real_normals ** 2, axis=0))
		else:
			real_normals = ideal_normals

		directions = rays.get_directions(selector)
		fraction = self.reflected_fraction(directions, ideal_normals)
		# Creates outgoing bundle
		outg = rays.inherit(selector,
							vertices=geometry.get_intersection_points_global(),
							direction=optics.reflections(directions, real_normals),
							energy=rays.get_energy(selector)*fraction,
							parents=selector)
		self._scale_spectra(outg, fraction)
		return outg




class Reflective_IAM(Reflective):
	'''
	Specular reflections from an opaque absorptive surface whose absorptance follows the
	Incidence Angle Modifier from Martin and Ruiz: https://pvpmc.sandia.gov/modeling-steps/1-weather-design-inputs/shading-soiling-and-reflection-losses/incident-angle-reflection-losses/martin-and-ruiz-model/.
	Same as Reflective(absorptivity, ang_var='absorptance', IAM=(a_r, c)).
	'''
	def __init__(self, absorptivity, a_r, c=1):
		Reflective.__init__(self, absorptivity, ang_var='absorptance', IAM=(a_r, c))

class Lambertian_IAM(Lambertian):
	'''
	Diffuse reflections from an opaque absorptive surface whose absorptance follows the
	Incidence Angle Modifier from Martin and Ruiz (see Reflective_IAM).
	Same as Lambertian(absorptivity, ang_var='absorptance', IAM=(a_r, c)).
	'''
	def __init__(self, absorptivity, a_r, c=1):
		Lambertian.__init__(self, absorptivity, ang_var='absorptance', IAM=(a_r, c))

class RealReflective_IAM(RealReflective):
	'''
	Specular reflections with slope errors from an opaque absorptive surface whose
	absorptance follows the Incidence Angle Modifier from Martin and Ruiz (see Reflective_IAM).
	Same as RealReflective(absorptivity, sigma, bi_var, ang_var='absorptance', IAM=a_r).
	'''
	def __init__(self, absorptivity, a_r, sigma, bi_var=False):
		RealReflective.__init__(self, absorptivity, sigma, bi_var, ang_var='absorptance', IAM=a_r)



class Lambertian_directional_axisymmetric_piecewise(Lambertian):
	'''
	Diffuse reflections off opaque surfaces whose angular absorptance (axisymmetrical) is
	interpolated from discrete angular values.
	Same as Lambertian(ang_var='absorptance', thetas=thetas, values=absorptance_th).

	Arguments:
	thetas - incidence angles to the normal, increasing, between 0 and pi/2 rad.
	absorptance_th - absorptance at these angles.
	specularity - not used (kept for backward compatibility).
	'''
	def __init__(self, thetas, absorptance_th, specularity=0.):
		Lambertian.__init__(self, ang_var='absorptance', thetas=thetas, values=absorptance_th)

class Lambertian_directional_axisymmetric_piecewise_spectral(object):
	'''
	Diffuse reflections off opaque surfaces whose spectral angular absorptance (axisymmetrical)
	is interpolated linearly from a table over incidence angle and wavelength (constant beyond
	the table's wavelengths).

	Rays with one wavelength each (property wavelengths) have their energy scaled by the
	reflectance at their incidence angle and wavelength. Polychromatic rays (see
	tracer.spectral) have their grid refined with the table's wavelengths and their spectra
	scaled node by node; their energy is the integral of the new spectra.

	Arguments:
	thetas - incidence angles to the normal of the table (radians, 0 to pi/2).
	absorptance - absorptance values, shape (len(thetas), len(wavelengths)) or flattened.
	wavelengths - wavelengths of the table.
	ang_range - maximum angle of the reflected rays to the normal.
	'''
	def __init__(self, thetas, absorptance, wavelengths, ang_range=N.pi/2.):
		thetas, wavelengths = N.unique(thetas), N.unique(wavelengths)
		absorptance = N.reshape(absorptance, (len(thetas), len(wavelengths)))
		points = (thetas, wavelengths)
		self._wavelengths = wavelengths
		self._ang_range = ang_range
		self.interpolator = RegularGridInterpolator(points, absorptance)

	def _absorptance(self, thetas, wavelengths):
		"""Absorptance at pairs (thetas[i], wavelengths[i]): bilinear interpolation in the table."""
		table = self.interpolator.values
		th, wl = self.interpolator.grid
		thetas = N.asarray(thetas, dtype=float)
		if N.any(thetas < th[0]) or N.any(thetas > th[-1]):
			raise ValueError('Incidence angles outside the range of the table')
		wavelengths = N.clip(wavelengths, wl[0], wl[-1])
		i = N.clip(N.searchsorted(th, thetas, side='right') - 1, 0, len(th) - 2)
		j = N.clip(N.searchsorted(wl, wavelengths, side='right') - 1, 0, len(wl) - 2)
		a = (thetas - th[i])/(th[i+1] - th[i])
		b = (wavelengths - wl[j])/(wl[j+1] - wl[j])
		return (1. - a)*((1. - b)*table[i, j] + b*table[i, j+1]) + a*((1. - b)*table[i+1, j] + b*table[i+1, j+1])

	def _absorptance_grid(self, thetas, grid):
		"""
		Absorptance at each node of a wavelength grid for each incidence angle, shape
		(len(grid), len(thetas)): the same bilinear interpolation as _absorptance, done
		separably (table to the grid's wavelengths first, then each ray's angle).
		"""
		table = self.interpolator.values
		th = self.interpolator.grid[0]
		thetas = N.asarray(thetas, dtype=float)
		if N.any(thetas < th[0]) or N.any(thetas > th[-1]):
			raise ValueError('Incidence angles outside the range of the table')
		wl = N.clip(grid, self._wavelengths[0], self._wavelengths[-1])
		if N.all(table == table[:1]): # no angular dependence
			return N.broadcast_to(N.interp(wl, self._wavelengths, table[0])[:,None], (len(wl), len(thetas)))
		on_grid = N.array([N.interp(wl, self._wavelengths, row) for row in table])
		i = N.clip(N.searchsorted(th, thetas, side='right') - 1, 0, len(th) - 2)
		a = (thetas - th[i])/(th[i+1] - th[i])
		return ((1. - a)*on_grid[i].T + a*on_grid[i+1].T)

	def __call__(self, geometry, rays, selector):
		normals = geometry.get_normals()
		directions = rays.get_directions(selector)
		thetas_in = N.arccos(N.clip(N.abs(N.sum(directions*normals, axis=0)), 0., 1.))

		directs = sources.pillbox_sunshape_directions(len(selector), ang_range=self._ang_range)
		directs = N.sum(rotation_to_z(normals.T) * directs.T[:,None,:], axis=2).T

		if spectral.is_polychromatic(rays):
			grid, spectra = spectra_on_refined_grid(rays, selector, self._wavelengths)
			spectra = spectra*(1. - self._absorptance_grid(thetas_in, grid))
			return rays.inherit(selector,
				vertices=geometry.get_intersection_points_global(),
				direction=directs,
				energy=spectral.integrate(spectra, grid),
				spectra=spectra,
				spectral_grid=grid,
				parents=selector)

		ang_abss = self._absorptance(thetas_in, rays.get_wavelengths(selector))
		outg = rays.inherit(selector,
			vertices=geometry.get_intersection_points_global(),
			direction=directs,
			energy=rays.get_energy(selector)*(1.-ang_abss),
			parents=selector)
		return outg

# Former name of the polychromatic version, now handled by the same class.
Lambertian_directional_axisymmetric_piecewise_Polychromatic = Lambertian_directional_axisymmetric_piecewise_spectral



perfect_mirror = Reflective(0)


class OneSidedRealReflective(RealReflective):
	"""
	Adds directionality to an optics manager that is modelled to represent the
	optics of an opaque absorptive surface with specular reflections and realistic
	surface slope error.
	"""
	def __call__(self, geometry, rays, selector):
		outg = RealReflective.__call__(self, geometry, rays, selector)
		energy = outg.get_energy()
		proj = N.sum(rays.get_directions(selector)*geometry.up()[:,None], axis = 0)
		energy[proj > 0] = 0 # projection up - set energy to zero
		outg.set_energy(energy) #substitute previous step into ray energy array
		scale_spectra(outg, proj <= 0)
		return outg

class SemiLambertian(Lambertian):
	"""
	Represents the optics of an semi-diffuse surface, i.e. one that absorbs and reflects rays in a random direction if they come in a certain angular range and fully specularly if they come from a larger angle.

	Arguments:
	absorptivity - the amount of energy absorbed before reflection, for both diffuse and specular reflections.
	angular_range - incidence angle (to the normal) up to which rays are reflected diffusely (Lambertian, over the whole hemisphere); beyond it, they are reflected specularly.
	"""
	def __init__(self, absorptivity=0., angular_range=N.pi/2., guide=None):
		Lambertian.__init__(self, absorptivity, guide=guide)
		self._inc_range = angular_range

	def __call__(self, geometry, rays, selector):
		"""
		Arguments:
		geometry - a GeometryManager which knows about surface normals, hit
			points etc.
		rays - the incoming ray bundle (all of it, not just rays hitting this
			surface)
		selector - indices into ``rays`` of the hitting rays.
		"""
		normals = geometry.get_normals()
		in_directs = rays.get_directions(selector)
		angs = N.arccos(N.clip(-N.sum(in_directs*normals, axis=0), -1., 1.))
		glancing = angs > self._inc_range

		directs = N.empty_like(in_directs)
		directs[:,glancing] = optics.reflections(in_directs[:,glancing], normals[:,glancing])
		weights = N.ones(len(selector))
		idx = N.flatnonzero(~glancing)
		directs[:,idx], weights[idx] = self._diffuse_directions(geometry, normals[:,idx], idx)

		fraction = self.reflected_fraction(in_directs, normals)*weights
		outg = rays.inherit(selector,
			vertices=geometry.get_intersection_points_global(),
			energy=rays.get_energy(selector)*fraction,
			direction=directs,
			parents=selector)
		self._scale_spectra(outg, fraction)
		return outg

class LambertianSpecular(AngularVariation):
	"""
	Represents the optics of surface with mixed specular and diffuse characteristics. Specularity is the ratio of incident rays that are specularly reflected to the total number of rays incident on the surface.

	Arguments:
	absorptivity - the amount of energy absorbed before reflection.
	specularity - probability of a specular reflection: a number, or an array of values at the
		incidence angles `thetas` (piecewise linear).
	ang_var, IAM, thetas, values - optional angular variation of the absorptance or
		reflectance, see AngularVariation.
	"""
	guide = None
	_ang_range = N.pi/2.
	_diffuse_directions = Lambertian._diffuse_directions

	def __init__(self, absorptivity=0., specularity=0.5, ang_var=None, IAM=None, thetas=None, values=None, guide=None):
		self._set_angular_variation(absorptivity, ang_var, IAM, thetas, values)
		self.guide = guide
		if N.ndim(specularity) > 0:
			if thetas is None or N.shape(thetas) != N.shape(specularity):
				raise ValueError("A specularity table needs thetas of the same length")
			self._thetas = N.asarray(thetas, dtype=float)
		self.specularity = specularity

	def get_specularity(self, directions, normals):
		if N.ndim(self.specularity) == 0:
			return self.specularity
		cos_theta = N.abs(N.sum(directions*normals, axis=0))
		return N.interp(N.arccos(N.clip(cos_theta, 0., 1.)), self._thetas, self.specularity)

	def __call__(self, geometry, rays, selector):
		"""
		Arguments:
		geometry - a GeometryManager which knows about surface normals, hit
			points etc.
		rays - the incoming ray bundle (all of it, not just rays hitting this
			surface)
		selector - indices into ``rays`` of the hitting rays.
		"""
		in_directs = rays.get_directions(selector)
		normals = geometry.get_normals()
		fraction = self.reflected_fraction(in_directs, normals)
		directs = N.zeros(in_directs.shape)
		specular = N.random.rand(len(selector)) < self.get_specularity(in_directs, normals)
		directs[:,specular] = optics.reflections(in_directs[:,specular], normals[:,specular])
		idx = N.flatnonzero(~specular)
		weights = N.ones(len(selector))
		directs[:,idx], weights[idx] = self._diffuse_directions(geometry, normals[:,idx], idx)
		fraction = fraction*weights
		outg = rays.inherit(selector,
			vertices=geometry.get_intersection_points_global(),
			energy=rays.get_energy(selector)*fraction,
			direction=directs,
			parents=selector)
		self._scale_spectra(outg, fraction)
		return outg
        

class LambertianSpecular_IAM(LambertianSpecular):
	"""
	Mixed specular and diffuse reflections from an opaque surface whose absorptance follows
	the Incidence Angle Modifier from Martin and Ruiz (see Reflective_IAM).
	Same as LambertianSpecular(absorptivity, specularity, ang_var='absorptance', IAM=a_r).
	"""
	def __init__(self, absorptivity=0., specularity=0.5, a_r=0.16):
		LambertianSpecular.__init__(self, absorptivity, specularity, ang_var='absorptance', IAM=a_r)

class LambertianSpecular_directional_axisymmetric_piecewise(LambertianSpecular):
	'''
	Partly specular/diffuse reflections off opaque surfaces whose angular absorptance
	(axisymmetrical) is interpolated from discrete angular values.
	Same as LambertianSpecular(specularity=specularity, ang_var='absorptance', thetas=thetas, values=absorptance_th).
	'''
	def __init__(self, thetas, absorptance_th, specularity=0.):
		LambertianSpecular.__init__(self, specularity=specularity, ang_var='absorptance', thetas=thetas, values=absorptance_th)

class Lambertian_piecewise_Specular_directional_axisymmetric_piecewise(LambertianSpecular):
	'''
	Partly specular/diffuse reflections off opaque surfaces whose angular absorptance and
	specularity (axisymmetrical) are interpolated from discrete angular values.
	Same as LambertianSpecular(specularity=specularity_th, ang_var='absorptance', thetas=thetas, values=absorptance_th).
	'''
	def __init__(self, thetas, absorptance_th, specularity_th):
		LambertianSpecular.__init__(self, specularity=specularity_th, ang_var='absorptance', thetas=thetas, values=absorptance_th)

"""
class BDRF_Cook_Torrance_isotropic(object):
	'''
	# Implements the Cook Torrance BDRF model using linear interpolationsand isotropic assumption
	#Directional absorptance is found by integration of the bdrf
	# Reflected direction by sampling of the normalised interpolated bdrf.
	'''
	def __init__(self, m, alpha, R_Lam, angular_res_deg=5., axisymmetric_i=True):

		ares_rad = angular_res_deg*N.pi/180.
		self._m = m
		self._alpha = alpha
		self.R_lam = R_Lam
		# build BDRFs for the relevant wavelengths and incident angles
		thetas_r, phis_r = N.linspace(0., N.pi/2., int(N.ceil(N.pi/2./ares_rad))), N.linspace(0., 2.*N.pi, int(N.ceil(N.pi/2./ares_rad)))
		thetas_i, phis_i = thetas_r, phis_r
		if axisymmetric_i: # if the bdrf is axisymmetric in incidence angle, no need to do all the phi incident
			phis_i = phis_i[[0,-1]]

		bdrfs = N.zeros((len(thetas_i), len(phis_i), len(thetas_r), len(phis_r)))
		for i, thi in enumerate(thetas_i):
			for j, phi in enumerate(phis_i):
				CT = regular_grid_Cook_Torrance(thetas_r_rad=thetas_r, phis_r_rad=phis_r, th_i_rad=thi, phi_i_rad=phi, m=m, R_dh_Lam=R_Lam, alpha=alpha)
				bdrfs[i,j] = CT[-1].reshape(len(thetas_r), len(phis_r))
		# build a linear interpolator
		points = (thetas_i, phis_i, thetas_r, phis_r)
		self.bdrf = BDRF_distribution(RegularGridInterpolator(points, bdrfs)) # This instance is a BDRF wilth all the necessary functions inclyuded for energy conservative sampling. /!\ Wavelength not included yet!				

	def get_incident_angles(self, directions, normals):
		vertical = N.sum(directions*normals, axis=0)*normals
		return N.arccos(N.sqrt(N.sum(vertical**2, axis=0)))
		
	def project_to_normals(self, directions, normals):
		return N.sum(rotation_to_z(normals.T) * directions.T[:,None,:], axis=2).T

	def __call__(self, geometry, rays, selector):
		# TODO: reflected direction orientation for non axisymmetric bdrf
		# Incident directions in the frame of reference of the geometry
		# find Normals
		normals = geometry.get_normals()
		# find theta_in
		directions = rays.get_directions(selector)
		thetas_in = self.get_incident_angles(directions, normals)
		energy_out = rays.get_energy(selector)
		# sample reflected directions:
		for i, theta_in in enumerate(thetas_in):
			# sample a reflected direction given theta_in		
			dhr = self.bdrf.DHR(theta_in, 0)
			theta_r, phi_r, weights = self.bdrf.sample(theta_in, 0, 1)
			energy_out[i] *= dhr*weights
			directions[:,i] = N.array([N.sin(theta_r)*N.cos(phi_r), N.sin(theta_r)*N.sin(phi_r), N.cos(theta_r)]).T
		### IMPORTANT: need to check for asymmetrical BRDF etc.
		outg = rays.inherit(selector,
			vertices=geometry.get_intersection_points_global(),
			energy=energy_out,
			direction=self.project_to_normals(directions, normals), 
			parents=selector)

		return outg
	#'''
"""
class PeriodicBoundary(object):
	'''
	The ray intersections incident on the surface are translated by a given period in the direction of the surface normal, creating a perdiodic boundary condition.
	'''
	def __init__(self, period):
		'''
		Argument:
		period: distance of periodic repetition. The ray positions are translated of period*normal vector for the next bundle, with same direction and energy.
		'''
		self.period = period

	def __call__(self, geometry, rays, selector):
		# This is done this way so that the rendering knows that there is no ray between the hit on the first BC and the new ray startingaway from that position. With this implementation, the outg rays are cancelled because their energy is 0 and only the outg2 are going forward.
		# set original outgoing energy to 0
		vertices = geometry.get_intersection_points_global()
		outg = rays.inherit(selector,
			vertices=vertices,
			energy=N.zeros(len(selector)),
			direction=rays.get_directions(selector),
			parents=selector)
		# If the bundle is polychromatic, also get and cancel the spectra
		if rays.has_property('spectra'):
			spectra = rays.get_spectra(selector)
			outg._spectra = N.zeros(spectra.shape)
		if rays.has_property('scat_coeff'):
			raise 'Wrong periodic optical manager. Periodic Scattering is needed when dealing with scattering volumes'

		# Create new bundle with the updated positions and all remaining properties identical:
		outg2 = rays.inherit(selector, vertices=vertices+self.period*geometry.get_normals(), parents=selector)

		# concatenate both bundles in one outgoing one
		outg = outg + outg2

		return outg


class Refractive(object):
	"""
	Represents the optics of a surface bordering media with refractive indices defined by a material callable form the optical_constants module on each side. The specific index in which a
	refracted ray moves is determined by toggling between the two possible materials.
	"""

	def __init__(self, material_1, material_2, single_ray=True, sigma=None):
		"""
		Arguments:
		material_1, material_2 - Material classes from the optical_constants module.
								The ray-bundles declared need to have a starting refractive index associated to the rays.
		single_ray - if True, only simulate a reflected or a refracted ray.
		"""
		materials = [material_1, material_2]
		self._materials = materials
		self._single_ray = single_ray
		self._sigma = sigma

	def toggle_ref_idx(self, m1, wavelengths):
		"""
		Determines which refractive index to use based on the refractive index
		rays are currently travelling through.

		Arguments:
		current - an array of the material name strings

		Returns:
		An array of length(n) with the material index in self._materials to use for each ray.
		"""
		mat_0 = self._materials[0].m(wavelengths)
		return N.where(m1 == mat_0, self._materials[1].m(wavelengths), mat_0)

	def _get_ray_data(self, rays, selector):
		reject_polychromatic(self, rays, 'the refractive indices of its materials depend on wavelength, '
			'so the ray paths do (dispersion); use the Homogenous refractive optics with fixed indices')
		return rays.get_directions(selector), rays.get_wavelengths(selector), rays.get_ref_index(selector), rays.get_energy(selector)

	def _get_geom_data(self, geometry):
		return geometry.get_normals(), geometry.get_intersection_points_global()

	def _refract_dirs(self, normals, m1, wavelengths, directions):
		if self._sigma is not None:
			th = N.random.normal(scale=self._sigma, size=N.shape(normals[1]))
			phi = N.random.uniform(low=0., high=2.*N.pi, size=N.shape(normals[1]))
			normal_errors = N.vstack((N.sin(th) * N.cos(phi), N.sin(th) * N.sin(phi), N.cos(th)))

			# Determine rotation matrices for each normal:
			rots_norms = rotation_to_z(normals.T)
			if rots_norms.ndim == 2:
				rots_norms = [rots_norms]

			# Build the normal_error vectors in the local frame.
			for i in range(N.shape(normals)[1]):
				normals[:, i] = N.dot(rots_norms[i], normal_errors[:, i])

		# Check for refractions:
		# determine indices of refraction on both sides of the intersections
		m2 = self.toggle_ref_idx(m1, wavelengths)

		# otherwise
		refr, out_dirs = optics.refractions(m1.real, m2.real, \
											directions, normals)

		return refr, out_dirs, m2

	def _make_output_refraction_bundles(self, inters, directions, normals, energy, rays, selector, refr, out_dirs, R, m2):
		# The output bundle is generated by stacking together the reflected and
		# refracted rays in that order.
		if self._single_ray:
			# Draw probability of reflection or refraction out of the reflected energy of refraction events:
			refl = N.random.uniform(size=R.shape) <= R
			# reflected rays are TIR OR rays selected to go to reflection
			sel_refl = selector[refl] # indices of the rays in the incoming bundle
			sel_refr = selector[~refl]
			dirs_refr = N.zeros((3, len(selector)))
			dirs_refr[:, refr] = out_dirs
			dirs_refr = dirs_refr[:, ~refl]

			if len(sel_refl)>0:
				reflected_rays = rays.inherit(sel_refl, vertices=inters[:, refl],
										  direction=optics.reflections(
											  directions[:, refl],
											  normals[:, refl]),
										  energy=energy[refl],
										  parents=selector[refl])
			else:
				reflected_rays = None

			if len(sel_refr)>0:
				refracted_rays = rays.inherit(sel_refr, vertices=inters[:, ~refl],
										  direction=dirs_refr, parents=selector[~refl],
										  energy=energy[~refl],
										  ref_index=m2[~refl])
			else:
				refracted_rays = None


		else:
			reflected_rays = rays.inherit(selector, vertices=inters,
										  direction=optics.reflections(
											  directions,
											  normals),
										  energy=energy * R,
										  parents=selector)

			refracted_rays = rays.inherit(selector[refr], vertices=inters[:, refr],
										  direction=out_dirs, parents=selector[refr],
										  energy=energy[refr] * (1 - R[refr]),
										  ref_index=m2[refr])

		return reflected_rays,  refracted_rays

	def _make_refraction_bundle(self, geometry, normals, inters, rays, directions, wavelengths, m1, energy, selector):
		# Compute refraction directions
		refr, out_dirs, m2 = self._refract_dirs(normals, m1, wavelengths, directions)
		R = N.ones(len(wavelengths))
		R[refr] = optics.fresnel(directions[:, refr], normals[:, refr], m1[refr], m2[refr])
		# Make output bundle
		return self._make_output_refraction_bundles(inters, directions, normals, energy, rays, selector, refr, out_dirs, R, m2)

	def __call__(self, geometry, rays, selector):
		if len(selector) == 0:
			return RayBundle().empty_bund()
		# get geometry data
		normals, inters = self._get_geom_data(geometry)
		# get ray data:
		directions, wavelengths, m1, energy = self._get_ray_data(rays, selector)
		reflected_rays, refracted_rays = self._make_refraction_bundle(geometry, normals, inters, rays, directions, wavelengths, m1, energy, selector)
		if reflected_rays is None:
			outg = refracted_rays
		elif refracted_rays is None:
			outg = reflected_rays
		else:
			outg = reflected_rays + refracted_rays
		return outg


class Absorbant(object):

	def __init__(self, attenuation_coefficients=None, scaling=1.):
		'''
		:param scaling: is to handle scaled simulations. It needs to be used if we have very small systems and floating point precision can become annoying. If we pre-calculate a changed attenuation coefficient then no need to use the scaling.
		:param attenuation_coefficient: is for imposed values instead of using the complex part of the refractive index of the materials. It is simpler to implement and avoids needing to declare wavelengths in the ray bundles if we do not care..
		'''
		# if we scale the raytrace geometry to avoid floating point errors on intersections, we have to modify attenuations
		self._scaling = scaling
		self.a_c = attenuation_coefficients
		if self.a_c is not None:
			self.a_c = N.atleast_1d(N.array(attenuation_coefficients, dtype=float))

	@staticmethod
	def _coefficient_pair(attenuation_coefficient_1, attenuation_coefficient_2):
		'''
		Attenuation coefficients of the two media of a refractive interface: None (use the
		imaginary part of the refractive indices) if neither is given, otherwise both, a missing
		one meaning a clear medium.
		'''
		if (attenuation_coefficient_1 is None) and (attenuation_coefficient_2 is None):
			return None
		return [0. if a is None else a for a in (attenuation_coefficient_1, attenuation_coefficient_2)]

	def attenuate(self, previous_bundle, new_bundle, path_ends=None):
		'''
		Attenuate the energy of new_bundle along the path travelled from the vertex of each
		parent ray in previous_bundle to path_ends (default: the new vertices). Stores the
		energy lost by each new ray in self.attenuations, and for polychromatic rays the
		spectral power lost in self.spectral_attenuations (None otherwise).
		'''
		poly = spectral.is_polychromatic(new_bundle)
		spectra_before = new_bundle.get_spectra() if poly else None
		self._attenuate(previous_bundle, new_bundle, path_ends)
		self.spectral_attenuations = spectra_before - new_bundle.get_spectra() if poly else None

	def _attenuate(self, previous_bundle, new_bundle, path_ends=None):
		parents = new_bundle.get_parents()
		prev_inters = previous_bundle.get_vertices(parents)
		inters = new_bundle.get_vertices() if path_ends is None else path_ends
		path_lengths = N.sqrt(N.sum((inters - prev_inters) ** 2, axis=0))
		if self._scaling != 1.:
			path_lengths *= self._scaling
		if self.a_c is None and spectral.is_polychromatic(new_bundle):
			# Per wavelength: the medium's absorption index k gives exp(-4 pi k s / lambda) at
			# each node of the spectral grid.
			k = previous_bundle.get_ref_index(parents).imag
			transmittance = N.exp(-4.*N.pi*path_lengths[None,:]*k[None,:]/new_bundle.spectral_grid[:,None])
			energy = new_bundle.get_energy()
			scale_spectra(new_bundle, transmittance)
			self.attenuations = energy - new_bundle.get_energy()
			return
		if self.a_c is None:
			# The medium travelled through is the one of the incoming (parent) ray.
			energy = optics.attenuations(path_lengths=path_lengths, k=previous_bundle.get_ref_index(parents).imag, lambda_0=new_bundle.get_wavelengths(), energy=new_bundle.get_energy())
		else:
			if len(self.a_c)>1:
				if hasattr(self, '_ref_idxs'):
					which = N.array(previous_bundle.get_ref_index(new_bundle.get_parents())==self._ref_idxs[1], dtype=int)
				else:
					ref_1 = self._materials[1].m(new_bundle.get_wavelengths())
					which = N.array(previous_bundle.get_ref_index(new_bundle.get_parents())==ref_1, dtype=int)
				a_c = self.a_c[which]
			else:
				a_c = self.a_c
			energy = new_bundle.get_energy()*N.exp(-a_c*path_lengths)
		# Grey attenuation (a single coefficient): the spectra are scaled like the energy.
		scale_spectra(new_bundle, N.exp(-a_c*path_lengths) if self.a_c is not None else 1.)
		self.attenuations = new_bundle.get_energy() - energy
		new_bundle.set_energy(energy)

class LambertianAbsorbant(Lambertian, Absorbant):
	'''
	Optics of an opaque surface at the boundary of an absorbing volume.
	'''
	def __init__(self, absorptivity=0., attenuation_coefficient=0., ang_range=N.pi/2., scaling=1.):
		self._absorptivity=absorptivity
		Lambertian.__init__(self, absorptivity=0., ang_range=ang_range) # this makes differentiating between attenuationa nd absorption easier.
		Absorbant.__init__(self, attenuation_coefficient, scaling)

	def __call__(self, geometry, rays, selector):
		outg = Lambertian.__call__(self, geometry, rays, selector)
		self.attenuate(rays, outg)
		outg.set_energy(outg.get_energy()*(1.-self._absorptivity))
		scale_spectra(outg, 1.-self._absorptivity)
		return outg

class RefractiveAbsorbant(Refractive, Absorbant):
	'''
	Same as RefractiveHomogenous but with absoption in the medium. This is an approximation where we only consider attenuation in the medium but not its influence on the fresnel coefficients.
	'''

	def __init__(self, material_1, material_2, single_ray=True, sigma=None, attenuation_coefficient_1=None, attenuation_coefficient_2=None, scaling=1.):
		"""
		Arguments:
		material_1, material_2 - Material classes from the optical_constants module.
								The ray-bundles declared need to have a starting material associated to the rays, using the same strings.
		single_ray - if True, only simulate a reflected or a refracted ray.
		"""
		Refractive.__init__(self, material_1, material_2, single_ray, sigma)
		Absorbant.__init__(self, self._coefficient_pair(attenuation_coefficient_1, attenuation_coefficient_2), scaling)

	def __call__(self, geometry, rays, selector):
		if len(selector) == 0:
			return RayBundle().empty_bund()
		# get geometry data
		normals, inters = self._get_geom_data(geometry)
		# get ray data:
		directions, wavelengths, m1, energy = self._get_ray_data(rays, selector)
		reflected_rays, refracted_rays = self._make_refraction_bundle(geometry, normals, inters, rays, directions, wavelengths, m1, energy, selector)
		if reflected_rays is None:
			outg = refracted_rays
		elif refracted_rays is None:
			outg = reflected_rays
		else:
			outg = reflected_rays + refracted_rays
		# Compute attenuation in current medium:
		self.attenuate(rays, outg)
		return outg


class Scattering(object):

	def __init__(self, s_c1, s_c2, g_HG_1, g_HG_2, scaling=1.):
		'''
		Scaling should be used if we simulate very small systems as floating point precision can start to be annoying.
		It should only be changed it the real value sof scattering coefficients are used and not scaled themselves.
		'''
		self._s_cs = [s_c1, s_c2]  # Important: in this implementation, the scattering coefficient dictates alone which media is used. This means that sc_1 and sc_2 cannot be equal with different phase functions.
		self.phase_functions = [Henyey_Greenstein(g_HG_1), Henyey_Greenstein(g_HG_2)]
		self._scaling = scaling

	def get_media(self, current_s_c):
		"""
		Determines the current media teh rays are travelling through based on teh scattering coefficient alone.

		Arguments:
		current_s_c - arrays of the scattering coefficients of the materials each of the rays in a ray bundle is travelling through.

		Returns:
		An array of length(n) with the media index to use for each ray.
		"""
		# The imaginary part of a scattering coefficient (path length left before scattering,
		# see ScatteringPeriodicBoundary) does not change the medium.
		return N.array(N.real(current_s_c) != self._s_cs[0], dtype=int)

	def toggle_scattering_coefficients(self, current_s_c):
		return N.where(N.real(current_s_c) == self._s_cs[0],
					   self._s_cs[1], self._s_cs[0])

	def _scatter(self, rays, selector, inters, keep_path_lengths=False):
		'''
		Determine which rays scatter before reaching inters.
		Path lengths given to optics.scattering, and the remaining path lengths self.to_scatter
		(kept in the imaginary part of the scattering coefficients), are in physical units,
		i.e. scene units * self._scaling. The returned scattering path lengths are in scene units.
		'''
		prev_inters = rays.get_vertices(selector)
		intersection_path_lengths = N.sqrt(N.sum((inters - prev_inters) ** 2, axis=0))*self._scaling
		s_cs = rays.get_scat_coeff(selector)
		scat_output = optics.scattering(s_cs, intersection_path_lengths, keep_path_lengths)
		if keep_path_lengths:
			scat, scattered_path_lengths, self.to_scatter = scat_output # self.to_scatter is used to keep track of path length already used for the estimation of teh next scattering event, when periodic boundary conditions are used.
		else:
			scat, scattered_path_lengths = scat_output
		return scat, scattered_path_lengths/self._scaling, prev_inters


	def _get_scattering_directions(self, scat, media):

		scat_ths, scat_phis = N.zeros(N.sum(scat)), N.zeros(N.sum(scat))
		media0 = media==0
		media1 = ~media0
		n0, n1 = N.sum(media0), N.sum(media1)
		if n0>0:
			scat_ths[media0], scat_phis[media0] = self.phase_functions[0].sample(n0)
		if n1>0:
			scat_ths[media1], scat_phis[media1] = self.phase_functions[1].sample(n1)
		return N.array([N.sin(scat_ths) * N.cos(scat_phis),
								   N.sin(scat_ths) * N.sin(scat_phis),
								   N.cos(scat_ths)])


	def _make_output_scattering_bundles(self, prev_inters, scat, scattered_path_lengths, directions, rays, selector):
		scat_vertices = prev_inters[:, scat] + scattered_path_lengths[scat] * directions[:, scat]
		media = self.get_media(rays.get_scat_coeff(selector[scat]))
		scat_directions = self._get_scattering_directions(scat, media)
		scat_directions = rotate_z_to_normal(scat_directions,
											 directions[:, scat])  # rotate with z pointing in directions

		scattered_rays = rays.inherit(selector[scat], vertices=scat_vertices,
									  direction=scat_directions,
									  parents=selector[scat],
									  scat_coeff=N.real(rays.get_scat_coeff(selector[scat]))) # remaining path length used up
		return scattered_rays

	def _make_scattering_bundle(self, rays, selector, inters, directions, keep_path_lengths=False):
		'''

		:return: a tuple containing the scattered bundle, the boolean index array of non-scattered rays in the selected ray-properties data and the scattering coefficients of the full selected bundle.

		'''
		# scatter:
		scat, scattered_path_lengths, prev_inters = self._scatter(rays, selector, inters, keep_path_lengths)
		# Make output bundle
		if scat.any():
			return self._make_output_scattering_bundles(prev_inters, scat, scattered_path_lengths, directions,
																  rays, selector), ~scat
		else:
			return None, ~scat

class ScatteringPeriodicBoundary(PeriodicBoundary, Scattering):
	'''
	The ray intersections incident on the surface are translated by a given period in the direction of the surface normal, creating a perdiodic boundary condition.
	Rays can scatter in the medium before reaching the boundary. The path length left before scattering of the translated rays is kept in the imaginary part of their scattering coefficient.
	'''

	def __init__(self, period, sc, g_HG, scaling=1.):
		'''
		Argument:
		period: distance of periodic repetition. The ray positions are translated of period*normal vector for the next bundle, with same direction and energy.
		sc: scattering coefficient of the medium
		g_HG: phase function parameter of the medium
		'''
		self.period = period
		Scattering.__init__(self, sc, None, g_HG, None, scaling=scaling)

	def _periodic_scattering(self, geometry, rays, selector):
		'''
		Returns the outgoing bundle and the end points (3 by n) of the path travelled in the
		medium by each outgoing ray: the scattering point, or the boundary hit for the
		translated rays.
		'''
		inters = geometry.get_intersection_points_global()
		directions = rays.get_directions(selector)
		scattered_rays, nonscat = self._make_scattering_bundle(rays, selector, inters, directions, keep_path_lengths=True)
		bundles, ends = [], []
		if scattered_rays is not None:
			bundles.append(scattered_rays)
			ends.append(scattered_rays.get_vertices())
		# if we have nonscattered rays hitting a periodic bc, the path length left before scattering is kept as the imaginary part of the scattering coefficients of the translated rays.
		if nonscat.any():
			# This is done this way so that the rendering knows that there is no ray between the hit on the first BC and the new ray starting from the second. The outg rays are cancelled because their energy is 0 and only the outg2 are going forward.
			sel = selector[nonscat]
			new_s_cs = N.real(rays.get_scat_coeff(sel)) + self.to_scatter[nonscat]*1j
			outg = rays.inherit(sel,
								vertices=inters[:,nonscat],
								energy=N.zeros(len(sel)),
								direction=directions[:,nonscat],
								parents=sel,
								scat_coeff=new_s_cs)
			# If the bundle is polychromatic, also get and cancel the spectra
			if rays.has_property('spectra'):
				outg._spectra = N.zeros(rays.get_spectra(sel).shape)
			# Create new bundle with the updated positions and all remaining properties identical:
			outg2 = rays.inherit(sel, vertices=inters[:,nonscat] + self.period*geometry.get_normals()[:,nonscat],
				parents=sel, scat_coeff=new_s_cs)
			bundles += [outg, outg2]
			ends += [inters[:,nonscat], inters[:,nonscat]]
		outg = bundles[0]
		for b in bundles[1:]:
			outg = outg + b
		return outg, N.hstack(ends)

	def __call__(self, geometry, rays, selector):
		return self._periodic_scattering(geometry, rays, selector)[0]

class AbsorbantPeriodicBoundary(PeriodicBoundary, Absorbant):
	'''
	PeriodicBoundary in an absorbing medium: the rays are attenuated along their path to the boundary.
	'''
	def __init__(self, period, attenuation_coefficient=None, scaling=1.):
		PeriodicBoundary.__init__(self, period)
		Absorbant.__init__(self, attenuation_coefficient, scaling)

	def __call__(self, geometry, rays, selector):
		outg = PeriodicBoundary.__call__(self, geometry, rays, selector)
		# Path to the boundary hit, for both the stopped and the translated copies.
		inters = geometry.get_intersection_points_global()
		self.attenuate(rays, outg, path_ends=N.hstack((inters, inters)))
		return outg

class ScatteringAbsorbantPeriodicBoundary(ScatteringPeriodicBoundary, Absorbant):
	def __init__(self, period, sc, g_HG, attenuation_coefficient=None, scaling=1.):
		ScatteringPeriodicBoundary.__init__(self, period, sc, g_HG, scaling)
		Absorbant.__init__(self, attenuation_coefficient, scaling)

	def __call__(self, geometry, rays, selector):
		outg, ends = self._periodic_scattering(geometry, rays, selector)
		# Attenuate ray energy along the path travelled in the medium:
		self.attenuate(rays, outg, path_ends=ends)
		return outg


class RefractiveScattering(Refractive, Scattering):
	'''
	Same as RefractiveHomogenous but with scattering in the medium.

	On interaction:
	1 - check if thee is any scattering
		1 - a) if scattering, perform the calculation of the scattering directions using H-G.
	2 - If there is some non-scattered light, it reaches a surface
		2 - a) Evaluate the refraction at that surface: rays can totally internally reflect
		or refract
		2 - b) If refraction event, choose whether to reflect or refract out of the surface
		based on a random number
	3 - regroup rays and output bundle

	Currently scattering is handled using a scattering coefficient and a Henyey-Greenstein phase function.

	Arguments:
	n1, n2 - scalars representing the homogenous refractive index on each
			side of the surface (order doesn't matter).
	s_c1, s_c2 - Scattering coefficients of medium 1 and medium 2 in m-1
	g_HG - asymmetry factor for the Henyey-Greenstein phase function, from -1 to 1. 0 is anisotropic scattering.
	'''

	def __init__(self, material_1, material_2, s_c1, s_c2, g_HG_1, g_HG_2, single_ray=True, sigma=None):
		Refractive.__init__(self, material_1, material_2, single_ray, sigma)
		Scattering.__init__(self, s_c1, s_c2, g_HG_1, g_HG_2)

	def __call__(self, geometry, rays, selector):
		if len(selector) == 0:
			return RayBundle().empty_bund()
		# get geometry data
		normals, inters = self._get_geom_data(geometry)
		# get ray data:
		directions, wavelengths, m1, energy = self._get_ray_data(rays, selector)
		# make scattering bundle:
		scattered_rays, nonscat = self._make_scattering_bundle(rays, selector, inters, directions)

		hits = nonscat.any()
		scat = scattered_rays is not None

		output_bundle = 0
		if scat:
			output_bundle = scattered_rays
		# if any ray is not scattered:
		if hits:
			reflected_rays, refracted_rays = self._make_refraction_bundle(geometry, normals[:,nonscat], inters[:,nonscat], rays, directions[:,nonscat], wavelengths[nonscat], m1[nonscat], energy[nonscat], selector[nonscat])

			if reflected_rays is not None:
				# Back in the same medium: any remaining path length to scattering is used up.
				reflected_rays.set_scat_coeff(N.real(reflected_rays.get_scat_coeff()))
				if output_bundle != 0:
					output_bundle +=  reflected_rays
				else:
					output_bundle = reflected_rays

			if refracted_rays is not None:
				refracted_rays.set_scat_coeff(self.toggle_scattering_coefficients(refracted_rays.get_scat_coeff()))
				if output_bundle != 0:
					output_bundle +=  refracted_rays
				else:
					output_bundle = refracted_rays

		return output_bundle

class RefractiveScatteringAbsorbant(RefractiveScattering, Absorbant):
	def __init__(self, material_1, material_2, s_c1, s_c2, g_HG_1, g_HG_2, attenuation_coefficient_1=None, attenuation_coefficient_2=None, single_ray=True, sigma=None, scaling=1.):
		RefractiveScattering.__init__(self, material_1, material_2, s_c1, s_c2, g_HG_1, g_HG_2, single_ray, sigma)
		Absorbant.__init__(self, self._coefficient_pair(attenuation_coefficient_1, attenuation_coefficient_2), scaling)

	def __call__(self, geometry, rays, selector):
		out_rays = super().__call__(geometry, rays, selector)
		self.attenuate(rays, out_rays)
		return out_rays

class RefractiveHomogenous(Refractive):
	"""
	Represents the optics of a surface bordering homogenous media with
	constant refractive index on each side. The specific index in which a
	refracted ray moves is determined by toggling between the two possible
	indices.
	"""

	def __init__(self, n1, n2, single_ray=True, sigma=None):
		"""
		Arguments:
		n1, n2 - scalars representing the homogenous refractive index on each
			side of the surface (order doesn't matter).
		single_ray - if True, only simulate a reflected or a refracted ray.
		"""
		self._ref_idxs = (n1, n2)
		Refractive.__init__(self, n1, n2, single_ray=single_ray, sigma=sigma)

	def toggle_ref_idx(self, current, wavelengths=None):
		"""
		Determines which refractive index to use based on the refractive index
		rays are currently travelling through.

		Arguments:
		current - an array of the refractive indices of the materials each of
			the rays in a ray bundle is travelling through.
		wavelengths - here for compatibilty with subclass methods inherited

		Returns:
		An array of length(n) with the index to use for each ray.
		"""
		return N.where(current == self._ref_idxs[0],
					   self._ref_idxs[1], self._ref_idxs[0])
					   
	def _get_ray_data(self, rays, selector):
		return rays.get_directions(selector), N.ones(len(selector)), rays.get_ref_index(selector), rays.get_energy(selector)

	def _get_geom_data(self, geometry):
		return geometry.get_normals(), geometry.get_intersection_points_global()

	def _refract_dirs(self, normals, n1, wavelengths, directions):
		if self._sigma is not None:
			th = N.random.normal(scale=self._sigma, size=N.shape(normals[1]))
			phi = N.random.uniform(low=0., high=2.*N.pi, size=N.shape(normals[1]))
			normal_errors = N.vstack((N.sin(th) * N.cos(phi), N.sin(th) * N.sin(phi), N.cos(th)))

			# Determine rotation matrices for each normal:
			rots_norms = rotation_to_z(normals.T)
			if rots_norms.ndim == 2:
				rots_norms = [rots_norms]

			# Build the normal_error vectors in the local frame.
			for i in range(N.shape(normals)[1]):
				normals[:, i] = N.dot(rots_norms[i], normal_errors[:, i])

		# Check for refractions:
		# determine indices of refraction on both sides of the intersections
		n2 = self.toggle_ref_idx(n1, wavelengths)

		# otherwise
		refr, out_dirs = optics.refractions(n1, n2, \
											directions, normals)

		return refr, out_dirs, n2

	def _make_output_refraction_bundles(self, inters, directions, normals, energy, rays, selector, refr, out_dirs, R, n2):
		# The output bundle is generated by stacking together the reflected and
		# refracted rays in that order.
		if self._single_ray:
			# Draw probability of reflection or refraction out of the reflected energy of refraction events:
			refl = N.random.uniform(size=R.shape) <= R
			# reflected rays are TIR OR rays selected to go to reflection
			sel_refl = selector[refl] # indices of the rays in the incoming bundle
			sel_refr = selector[~refl]
			dirs_refr = N.zeros((3, len(selector)))
			dirs_refr[:, refr] = out_dirs
			dirs_refr = dirs_refr[:, ~refl]

			if len(sel_refl)>0:
				reflected_rays = rays.inherit(sel_refl, vertices=inters[:, refl],
										  direction=optics.reflections(
											  directions[:, refl],
											  normals[:, refl]),
										  energy=energy[refl],
										  parents=selector[refl])
			else:
				reflected_rays = None

			if len(sel_refr)>0:
				refracted_rays = rays.inherit(sel_refr, vertices=inters[:, ~refl],
										  direction=dirs_refr, parents=selector[~refl],
										  energy=energy[~refl],
										  ref_index=n2[~refl])
			else:
				refracted_rays = None


		else:
			reflected_rays = rays.inherit(selector, vertices=inters,
										  direction=optics.reflections(
											  directions,
											  normals),
										  energy=energy * R,
										  parents=selector)
			scale_spectra(reflected_rays, R)

			refracted_rays = rays.inherit(selector[refr], vertices=inters[:, refr],
										  direction=out_dirs, parents=selector[refr],
										  energy=energy[refr] * (1. - R[refr]),
										  ref_index=n2[refr])
			scale_spectra(refracted_rays, 1. - R[refr])
		# Single-ray mode: with fixed indices R does not depend on wavelength, so the chosen
		# branch carries the whole spectrum unchanged (unbiased).

		return reflected_rays,  refracted_rays

class RefractiveAbsorbantHomogenous(RefractiveHomogenous, Absorbant):
	'''
	Same as RefractiveHomogenous but with absoption in the medium. This is an approximation
	where we only consider attenuation in the medium but not its influence on the fresnel coefficients.
	There is WIP to add this small efect in the optics module.
	'''
	def __init__(self, m1, m2, single_ray=True, sigma=None, attenuation_coefficient_1=None, attenuation_coefficient_2=None, scaling=1.):
		"""
		Arguments:
		m1, m2 - scalars representing the homogenous complex refractive index on each
			side of the surface (order doesn't matter).
		single_ray - if True, refraction or reflection is decided for each ray
			    based on the amount of reflection coefficient and only a single
			    ray is launched in the next bundle. Otherwise, the ray is split into
			    two in the next bundle.
		"""
		RefractiveHomogenous.__init__(self, m1, m2, single_ray, sigma)
		Absorbant.__init__(self, self._coefficient_pair(attenuation_coefficient_1, attenuation_coefficient_2), scaling)

	def __call__(self, geometry, rays, selector):
		out_rays = RefractiveHomogenous.__call__(self, geometry, rays, selector)
		self.attenuate(rays, out_rays)
		return out_rays

class RefractiveTransmissiveHomogenous(RefractiveHomogenous, Absorbant):
	'''
	Same as RefractiveHomogenous but with absoption in the medium. This is an approximation
	where we only consider attenuation in the medium but not its influence on the fresnel coefficients.
	There is WIP to add this small efect in the optics module.
	'''
	def __init__(self, n1, n2, attenuation_coefficients, single_ray=True, sigma=None, scaling=1.):
		"""
		Arguments:
		m1, m2 - scalars representing the homogenous complex refractive index on each
			side of the surface (order doesn't matter).
		single_ray - if True, refraction or reflection is decided for each ray
			    based on the amount of reflection coefficient and only a single
			    ray is launched in the next bundle. Otherwise, the ray is split into
			    two in the next bundle.
		"""
		RefractiveHomogenous.__init__(self, n1, n2, single_ray, sigma)
		Absorbant.__init__(self, scaling=scaling, attenuation_coefficients=attenuation_coefficients)

	def __call__(self, geometry, rays, selector):
		out_rays = RefractiveHomogenous.__call__(self, geometry, rays, selector)
		self.attenuate(rays, out_rays)
		return out_rays

class RefractiveScatteringHomogenous(RefractiveHomogenous, Scattering):
	'''
	Same as RefractiveHomogenous but with sacttering in the medium.

	On interaction:
	1 - check if thee is any scattering
		1 - a) if scattering, perform the calculation of teh scattering directions using H-G.
	2 - If there is some non-scatterred light, it reaches a surface
		2 - a) Evaluate the refraction at that surface: rays can totally internally reflect
		or refract
		2 - b) If refraction event, choose wether to reflect or refract out of the surfcae
		based on a random number
	3 - regroup rays and output bundle

	Currently scattering is handled using a scattering coefficient and a Henyey-Greenstein phase function.

	Arguments:
	n1, n2 - scalars representing the homogenous refractive index on each
			side of the surface (order doesn't matter).
	s_c1, s_c2 - Scattering coefficients of medium 1 and medium 2 in m-1
	g_HG - asymmetry factor for the Henyey-Greenstein phase function, from -1 to 1. 0 is anisotropic scatter ing.
	'''

	def __init__(self, n1, n2, s_c1, s_c2, g_HG_1, g_HG_2, single_ray=True, sigma=None):
		RefractiveHomogenous.__init__(self, n1, n2, single_ray, sigma)
		Scattering.__init__(self, s_c1, s_c2, g_HG_1, g_HG_2)

	def __call__(self, geometry, rays, selector):
		return RefractiveScattering.__call__(self, geometry, rays, selector)

	'''
	def` toggle_media(self, current_ref_idx, current_s_c):
		"""
		Determines which refractive index to use based on the refractive index and scattering
		coefficient of the rays currently travelling through.

		Arguments:
		current_ref_idx, current_s_c - arrays of the refractive indices and scattering
		coefficients of the materials each of the rays in a ray bundle is travelling through.

		Returns:
		An array of length(n) with the index to use for each ray.
		"""
		new_idx = self.toggle_ref_idx(current_ref_idx)
		new_s_c = N.where(current_s_c == self._s_cs[0],
						  self._s_cs[1], self._s_cs[0])

		return new_idx, new_s_c

	def __call__(self, geometry, rays, selector):
		if len(selector) == 0:
			return RayBundle().empty_bund()

		# General raybundle variables
		normals = geometry.get_normals()  # one normal per intresection found
		inters = geometry.get_intersection_points_global()  # one vertex per intresection found
		directions = rays.get_directions()  # one unit direction vector per ray
		energy = rays.get_energy()  # value per ray

		# Check for scattering
		prev_inters = rays.get_vertices(selector)
		intersection_path_lengths = N.sqrt(N.sum((inters - prev_inters) ** 2, axis=0))
		s_cs = rays.get_scat_coeff(selector)

		# Determine which ray gets scattered:
		scat, scattered_path_lengths = optics.scattering(s_cs, intersection_path_lengths)
		sel_scat = selector[scat]  # indices of the scattered rays in the whole incident bundle
		sel_nonscat = selector[~scat]  # indices of the non-scattered rays in the whole incident bundle

		# The output bundle is generated by stacking together the scattered, reflected and
		# refracted rays in that order.

		# Scattered rays:
		if len(sel_scat):
			scat_vertices = prev_inters[:, scat] + scattered_path_lengths[scat] * directions[:, sel_scat]
			scat_ths, scat_phis = self.phase_function.sample(N.sum(scat))
			scat_directions = N.array([N.sin(scat_ths) * N.cos(scat_phis),
									   N.sin(scat_ths) * N.sin(scat_phis),
									   N.cos(scat_ths)])
			scat_directions = rotate_z_to_normal(scat_directions,
												 directions[:, sel_scat])  # rotate  with z pointing in directions

			scattered_rays = rays.inherit(sel_scat, vertices=scat_vertices,
										  direction=scat_directions,
										  energy=energy[sel_scat],
										  parents=sel_scat)

		# Are there non-scattered rays?
		if len(sel_nonscat):
			# Check for refractions:
			n1 = rays.get_ref_index(sel_nonscat)
			s_cs = rays.get_scat_coeff(sel_nonscat)
			n2, s_c = self.toggle_media(n1, s_cs)
			refr, refr_dirs = optics.refractions(n1, n2,
												 directions[:, sel_nonscat],
												 normals[:, ~scat])  # refr here notes non TIR situations

			nonscat_inters = inters[:, ~scat]

			all_TIR = not refr.any()

			if all_TIR:  # All TIR in refracted
				reflected_rays = rays.inherit(sel_nonscat,
											  vertices=nonscat_inters,
											  direction=optics.reflections(directions[:, sel_nonscat],
																		   normals[:, ~scat]),
											  energy=energy[sel_nonscat],
											  parents=sel_nonscat)

			else:
				# Reflected energy:
				R = N.ones(len(sel_nonscat))
				R[refr] = optics.fresnel(directions[:, sel_nonscat][:, refr],
										 normals[:, ~scat][:, refr], n1[refr],
										 n2[refr])  # TIR are left to 1 magically here.

				if self._single_ray:
					# Draw probability of reflection or refraction out of the reflected energy of refraction events:
					refl = N.random.uniform(size=R.shape) <= R

					# Reflected rays are TIR OR rays selected to go to reflection.
					# Rays reflect all incident energy or transmit fully
					sel_refl = sel_nonscat[refl]
					sel_refr = sel_nonscat[~refl]

					reflected_rays = rays.inherit(sel_refl,
												  vertices=nonscat_inters[:, refl],
												  direction=optics.reflections(directions[:, sel_refl],
																			   normals[:, ~scat][:, refl]),
												  energy=energy[sel_refl],
												  parents=sel_refl)

					dirs_refr = refr_dirs[:, ~refl[R < 1.]]
					refracted_rays = rays.inherit(sel_refr,
												  vertices=nonscat_inters[:, ~refl],
												  direction=dirs_refr,
												  parents=sel_refr,
												  energy=energy[sel_refr],
												  ref_index=n2[~refl],
												  scat_coeff=s_c[~refl])

				else:
					reflected_rays = rays.inherit(sel_nonscat,
												  vertices=inters,
												  direction=optics.reflections(directions[:, sel_nonscat], normals),
												  energy=energy * R,
												  parents=sel_nonscat)

					refracted_rays = rays.inherit(selector[refr],
												  vertices=inters[:, refr],
												  direction=out_dirs,
												  parents=selector[refr],
												  energy=energy[refr] * (1 - R[refr]),
												  ref_index=n2[refr],
												  scat_coeff=s_c[refr])

		if len(sel_scat):
			if len(sel_nonscat):
				if all_TIR:
					ret_bundle = scattered_rays + reflected_rays
				else:
					ret_bundle = scattered_rays + reflected_rays + refracted_rays
			else:
				ret_bundle = scattered_rays
		else:
			if all_TIR:
				ret_bundle = reflected_rays
			else:
				ret_bundle = reflected_rays + refracted_rays
		return ret_bundle
		'''


class FresnelConductorHomogenous(object):
	'''
	Fresnel equation with a conductive medium instersected. The attenuation is total in a very short range in the intersected metal and refraction is not modelled. Only strictly valid for k2 >> 1 and in situations where the refracted ray is not interacting with the scene again (eg. not traversing thin metal volumes).
	'''
	def __init__(self, n1, material):
		"""
		Arguments:
		n1 - scalar representing the homogenous refractive index of a perfect dielectric (incident medium always as we assume skin depth absorption in the conductor).
		material - a material instance from the optical_constants module.
		"""
		self._n1 = n1
		self._material = material

	def __call__(self, geometry, rays, selector):
		if len(selector) == 0:
			return RayBundle().empty_bund()
		
		inters = geometry.get_intersection_points_global()
		normals = geometry.get_normals()

		directions = rays.get_directions(selector)
		out_dirs = optics.reflections(directions, normals)
		if spectral.is_polychromatic(rays):
			# Reflectance at each node of the spectral grid (unpolarised).
			grid = rays.spectral_grid
			R = N.empty((len(grid), len(selector)))
			for i, wl in enumerate(grid):
				R_p, R_s, theta_ref = optics.fresnel_conductor(directions, normals,
					N.full(len(selector), wl), self._material, n1=self._n1)
				R[i] = (R_p+R_s)/2.
			reflected_rays = rays.inherit(selector, vertices=inters, direction=out_dirs, parents=selector)
			scale_spectra(reflected_rays, R)
			return reflected_rays

		# Reflected energy:
		R_p, R_s, theta_ref = optics.fresnel_conductor(
				directions,
				normals, 
				rays.get_wavelengths(selector),
				self._material, n1=self._n1)

		R = (R_p+R_s)/2. # randomly polarised reflection
		reflected_rays = rays.inherit(selector, vertices=inters,
				direction = out_dirs,
				energy = rays.get_energy(selector)*R,
				parents = selector)
		
		return reflected_rays



class OpticsCallable(object):

	def __init__(self, optics, *args, **kwargs):
		"""
		Callable initialises a superclass for the optics that returns the processed bundle when called.
		Used for composition with the accountant classes.
		Arguments:
		optics - the optics manager class to actually use with input attributes (*args, **kwargs)
		"""
		self._opt = optics(*args, **kwargs)

	def get_optics(self):
		return self._opt

	def __call__(self, geometry, rays, selector):
		newb = self._opt(geometry, rays, selector)
		return newb

class Accountant(ABC):
	def __init__(self):
		# Initialise counter
		self.reset()

	@abstractmethod
	def reset(self):
		# Reset counter
		pass

	@abstractmethod
	def count(self, geometry, rays, selector, new_bundle):
		# Accumulate data, done within OpticsCallable __call__ method
		pass

	@abstractmethod
	def get_data(self):
		# Outputs counter
		return

class LocationAccountant(Accountant):
	"""
	This optics manager remembers all of the locations where rays hit it
	in all iterations.
	"""
	def __init__(self):
		super().__init__()
		self.shorthand = 'Location'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._hits = []

	def count(self, geometry, rays, selector, new_bundle):
		self._hits.append(geometry.get_intersection_points_global())

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.

		Returns:
		hits - the corresponding global coordinates for each hit-point.
		"""
		if not len(self._hits):
			return N.array([]).reshape(3,0)

		return N.hstack([h for h in self._hits if h.shape[1]])

class AbsorptionAccountant(Accountant):
	"""
	This optics manager remembers all of the absorbed energies
	in all iterations.

	The energy absorbed at each hit is the incident energy minus the outgoing energy (and minus
	the volume attenuation, if any), ray by ray: the optics must produce exactly one outgoing ray
	per hit, in selector order. It is therefore not combined with the refractive and periodic
	boundary optics, which do not absorb at the surface and produce several or reordered rays
	per hit (see _blocked_accountant_classes).
	"""
	def __init__(self):
		super().__init__()
		self.shorthand = 'Absorber'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._absorbed = []

	def count(self, geometry, rays, selector, new_bundle, attenuations=None):
		"""
		attenuations - energy lost by each ray in the medium before the hit (optics with
			volume attenuation, see Absorbant): not counted as absorbed by the surface.
		"""
		ein = rays.get_energy(selector)
		eout = new_bundle.get_energy()
		if attenuations is not None:
			ein = ein - attenuations
		self._absorbed.append(ein - eout)

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.

		Returns:
		the energy absorbed by each hit-point

		"""
		if not len(self._absorbed):
			return N.array([])

		return N.hstack([a for a in self._absorbed if len(a)])

class AttenuationAccountant(Accountant):
	'''
	This optics manager remembers all of the energy attenuated ray by ray.
	'''
	def __init__(self):
		super().__init__()
		self.shorthand = 'Attenuator'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._attenuated = []

	def count(self, geometry, rays, selector, new_bundle, attenuations):
		self._attenuated.append(attenuations)

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.

		Returns:
		the energy incident at each hit-point
		"""
		if not len(self._attenuated):
			return N.array([])

		return N.hstack([a for a in self._attenuated if len(a)])


class ReceptionAccountant(Accountant):
	"""
	This optics manager remembers all of the incident energies if ray hits in
	in all iterations.
	"""
	def __init__(self):
		super().__init__()
		self.shorthand = 'Receptor'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._received = []

	def count(self, geometry, rays, selector, new_bundle):
		ein = rays.get_energy(selector)
		self._received.append(ein)

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.

		Returns:
		the energy incident at each hit-point
		"""
		if not len(self._received):
			return N.array([])

		return N.hstack([a for a in self._received if len(a)])

class ScatteringAccountant(Accountant):
	'''
	In all iterations, stores the energy that was scattered (here understood as not absorbed) for each ray.
	'''
	def __init__(self):
		super().__init__()
		self.shorthand = 'Scatterer'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._scattered = []
	
	def count(self, geometry, rays, selector, new_bundle):
		eout = new_bundle.get_energy()
		self._scattered.append(eout)
	
	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.
		
		Returns:
		The energy scattered at each hit-point
		"""
		if not len(self._scattered):
			return N.array([])
		
		return N.hstack([a for a in self._scattered if len(a)])

class DirectionAccountant(Accountant):
	"""
	This optics manager remembers all of the incident directions where rays hit
	in all iterations.
	"""
	def __init__(self):
		super().__init__()
		self.shorthand = 'Directional'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._directions = []
	
	def count(self, geometry, rays, selector, new_bundle):
		self._directions.append(rays.get_directions(selector))

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.
		
		Returns:
		super class method results followed by:
		directions - the corresponding unit vector directions for each hit-point.
		"""

		if not len(self._directions):
			return N.array([]).reshape(3,0)
		
		return N.hstack([d for d in self._directions if d.shape[1]])

class NormalAccountant(Accountant):
	"""
	This optics manager remembers all of the local normals at rays hits
	in all iterations.
	"""

	def __init__(self):
		super().__init__()
		self.shorthand = 'Normal'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._normals = []

	def count(self, geometry, rays, selector, new_bundle):
		self._normals.append(geometry.get_normals())

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.
		Returns:
		and array collating the normal unit vector directions for each hit-point.
		"""
		if not len(self._normals):
			return N.array([]).reshape(3, 0)

		return N.hstack([d for d in self._normals if d.shape[1]])

class SpectralAccountant(Accountant):
	def __init__(self):
		super().__init__()
		self.shorthand = 'Spectral'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._wavelengths = []

	def count(self, geometry, rays, selector, new_bundle):
		self._wavelengths.append(rays.get_wavelengths()[selector])

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.
		
		Returns:
		wavelengths - wavelength of each ray that hit the surface, in hit order.
		"""
		if not len(self._wavelengths):
			return N.array([])

		return N.hstack(self._wavelengths)

class PolychromaticAbsorptionAccountant(Accountant):
	"""
	Records the spectrum absorbed by the surface at each hit of polychromatic rays (see
	tracer.spectral): incident spectrum minus outgoing spectrum, minus the spectral power lost
	in the medium before the hit (volume attenuation, see Absorbant). Like the
	AbsorptionAccountant, it pairs each hit with one outgoing ray, so it is not available for
	refractive and periodic boundary optics (see _blocked_accountant_classes). Hits of rays that
	are not polychromatic are not recorded.
	"""
	def __init__(self):
		super().__init__()
		self.shorthand = 'PolychromaticAbsorber'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._grids = []
		self._spectra = []
	
	def count(self, geometry, rays, selector, new_bundle, spectral_attenuations=None):
		if not (spectral.is_polychromatic(rays) and spectral.is_polychromatic(new_bundle)):
			return
		# The optics may have refined the grid: incident spectra on the outgoing grid (lossless).
		grid = new_bundle.spectral_grid
		incident = spectral.resample(rays.get_spectra(selector), rays.spectral_grid, grid)
		absorbed = incident - new_bundle.get_spectra()
		if spectral_attenuations is not None:
			absorbed = absorbed - spectral_attenuations
		self._grids.append(grid)
		self._spectra.append(absorbed)
	
	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing.

		Returns:
		grid - the wavelength grid (merged grids of all hits).
		absorbed - spectral power absorbed at each hit, shape (len(grid), number of hits),
			piecewise linear on grid; its integral over grid is the absorbed energy.
		"""
		if not len(self._grids):
			return N.array([]), N.zeros((0, 0))
		grid = spectral.union_grid(self._grids)
		return grid, N.hstack([spectral.resample(s, g, grid) for g, s in zip(self._grids, self._spectra)])

class PolychromaticAttenuationAccountant(Accountant):
	"""
	Records, for polychromatic rays (see tracer.spectral), the spectral power lost in the medium
	(volume attenuation, see Absorbant) by each outgoing ray of an attenuating optics, including
	periodic boundaries. One entry per outgoing ray, like the AttenuationAccountant; nothing is
	recorded for optics without volume attenuation or rays that are not polychromatic.
	"""
	def __init__(self):
		super().__init__()
		self.shorthand = 'PolychromaticAttenuator'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._grids = []
		self._spectra = []

	def count(self, geometry, rays, selector, new_bundle, spectral_attenuations=None):
		if spectral_attenuations is None or not spectral.is_polychromatic(new_bundle):
			return
		self._grids.append(new_bundle.spectral_grid)
		self._spectra.append(spectral_attenuations)

	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing.

		Returns:
		grid - the wavelength grid (merged grids of all hits).
		attenuated - spectral power lost in the medium by each outgoing ray, shape
			(len(grid), number of rays), piecewise linear on grid.
		"""
		if not len(self._grids):
			return N.array([]), N.zeros((0, 0))
		grid = spectral.union_grid(self._grids)
		return grid, N.hstack([spectral.resample(s, g, grid) for g, s in zip(self._grids, self._spectra)])

'''
deprecated
class NormalAccountant(Accountant):
	"""
	"""
	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._normals = []
	
	def count(self, geometry, rays, selector, new_bundle):
		self._normals.append(geometry.get_normals())
	
	def get_data(self):
		"""
		Aggregate all hits from all stages of tracing into joined arrays.
		
		Returns:
		absorbed - the energy absorbed by each hit-point
		hits - the corresponding global coordinates for each hit-point.
		directions - the corresponding unit vector directions for each hit-point.
		"""
		if not len(self._absorbed):
			return N.array([]).reshape(3,0)
		
		return N.hstack([n for n in self._normals if n.shape[1]])
'''

class _GeometrySubset(object):
	"""
	View of a geometry manager restricted to some of its selected rays (positions idx in the
	selection), so that an optics only sees the hit points and normals of the rays it handles.
	Other attributes are those of the geometry manager.
	"""
	def __init__(self, geometry, idx):
		self._geometry = geometry
		self._idx = idx

	def get_intersection_points_global(self):
		return self._geometry.get_intersection_points_global()[:,self._idx]

	def get_normals(self):
		return self._geometry.get_normals()[:,self._idx]

	def __getattr__(self, name):
		return getattr(self._geometry, name)

class BiFacial(object):
	'''
	This optical manager separates the optical response between front side (+z in general, depending on the geometry manager) and back side properties.
	Each side's optics (and accountants) only process the rays hitting that side.
	'''
	def __init__(self, OpticsCallable_front, OpticsCallable_back):
		self.OpticsCallable_front = OpticsCallable_front
		self.OpticsCallable_back = OpticsCallable_back

	def __call__(self, geometry, rays, selector):

		proj = N.around(N.sum(rays.get_directions(selector)*geometry.up()[:,None], axis=0), decimals=6)
		back = proj > 0.
		outg = []
		for side, optics_side in ((back, self.OpticsCallable_back), (~back, self.OpticsCallable_front)):
			if side.any():
				idx = N.flatnonzero(side)
				outg.append(optics_side(_GeometrySubset(geometry, idx), rays, selector[idx]))

		if len(outg)>1:
			outg = ray_bundle.concatenate_rays(outg)
		else: 
			outg = outg[0]

		return outg

	def get_all_hits(self):
		"""Accountant data of the front and back optics ([] for a side without accountants)."""
		return tuple(o.get_all_hits() if hasattr(o, 'get_all_hits') else []
			for o in (self.OpticsCallable_front, self.OpticsCallable_back))

	def reset(self):
		for o in (self.OpticsCallable_front, self.OpticsCallable_back):
			if hasattr(o, 'reset'):
				o.reset()

# This stuff automatically generates the classes from optical callables using the relevant Accountants.
'''
def subclass_from_name(name, parent, optics_class):
	class NewClass(parent):
		optics_class = optics_class # this is weird but it works!
		def __init__(self, *args, **kwargs):
			parent.__init__(self, self.optics_class, *args, **kwargs)
	accountant_with_name(name, NewClass, parent)
'''

def accountant_with_name(name, class_template):
	classdict = {}
	for e in class_template.__dict__.items():
		classdict.update({e[0]:e[1]})
	globals()[name] = type(name, (OpticsCallable,), classdict)

def make_mixed_accountant_class(name, accountants, optics_class):
	class NewClass(OpticsCallable):
		optics_class = optics_class # this is very weird but it works! If we do not do this, we cannot pass the optics_class argument as a class name.
		def __init__(self, *args, **kwargs):
			OpticsCallable.__init__(self, self.optics_class, *args, **kwargs)
			self.accountants = [a() for a in accountants]

		def __call__(self, geometry, rays, selector):
			new_bundle = OpticsCallable.__call__(self, geometry, rays, selector)
			# check if we need an additional variable for the count function, used to pass through values from
			# the OpticsCallable to the accountant
			for a in self.accountants:
				kwargs = {'geometry': geometry, 'rays': rays, 'selector': selector, 'new_bundle': new_bundle}
				vars = list(a.count.__code__.co_varnames[:a.count.__code__.co_argcount])
				vars.remove('self')
				for v in vars:
					# Extra count() arguments are taken from the optics. An optional one the
					# optics does not provide keeps its default.
					if v not in kwargs and hasattr(self._opt, v):
						kwargs[v] = getattr(self._opt, v)
				a.count(**kwargs)
			return new_bundle

		def reset(self):
			for a in self.accountants:
				a.reset()

		def get_all_hits(self):
			output = []
			for a in self.accountants:
				output.append(a.get_data())
			return output
	accountant_with_name(name, NewClass)
'''
def make_spectral_accountant_class(name, parent):
	class SpectralAccountant(parent):
		def __init__(self):
			parent.__init__(self)

		def reset(self):
			"""Clear the memory of hits (best done before a new trace)."""
			parent.reset(self)
			self._wavelengths = []

		def __call__(self, geometry, rays, selector):
			self._wavelengths.append(rays.get_wavelengths()[selector])
			newb = parent.__call__(self, geometry, rays, selector)
			return newb
			
		def get_data(self):
			"""
			Aggregate all hits from all stages of tracing into joined arrays.
			
			Returns:

			"""
			if not len(self._absorbed):
				return N.array([])
			
			return N.hstack([w for w in self._wavelengths if len(w)])

	accountant_with_name(name, SpectralAccountant, parent)

def make_polychromatic_accountant_class(name, parent):
	class PolychromaticAccountant(parent):
		def __init__(self, accountant):
			parent.__init__(self)

		def reset(self):
			"""Clear the memory of hits (best done before a new trace)."""
			parent.reset(self)
			self._wavelengths = []
			self._spectra = []

		def __call__(self, geometry, rays, selector):
			oldspectra = rays.get_spectra()[:,selector]
			newb = parent.__call__(self, geometry, rays, selector)
			self._wavelengths.append(newb.get_wavelengths())
			self._spectra.append(oldspectra-newb.get_spectra())
			return newb
			
		def get_data(self):
			"""
			Aggregate all hits from all stages of tracing into joined arrays.
			
			Returns:
			absorbed - the energy absorbed by each hit-point
			hits - the corresponding global coordinates for each hit-point.
			directions - the corresponding unit vector directions for each hit-point.
			wavelengths - values of wavelength that define teh spectrum carried by each ray
			spectra - normalised spectral power at the values defined by wavelengths.
			"""
			if not len(self._absorbed):
				return N.array([]), N.array([]).reshape(4,0), N.array([]).reshape(4,0)
			
			return N.hstack([a for a in self._absorbed]), \
				N.hstack([h for h in self._hits]), \
				N.hstack([d for d in self._directions]), \
				N.concatenate([w for w in self._wavelengths], axis=-1), \
				N.concatenate([s for s in self._spectra], axis=-1)
				
	accountant_with_name(name, PolychromaticAccountant, parent)
	'''
# Optics that must not be combined with an AbsorptionAccountant: they do not absorb energy at the
# surface and produce several (split refraction, periodic copies) or reordered rays per hit, which the
# per-hit absorption bookkeeping cannot handle. Volume absorption is counted with the Attenuator.
no_absorption_accountant = (Refractive, PeriodicBoundary)
_blocked_accountant_classes = {} # name of each class not generated -> name of its optics class

def make_accountant_classes(optical_class):
	block_absorption = issubclass(optical_class, no_absorption_accountant)
	for accs in mixed_accountants:
		names = [a().shorthand for a in accs]
		accountant_name = ''.join(names[::-1])
		newclass = optical_class.__name__ + accountant_name
		make = make_mixed_accountant_class
		if block_absorption and (AbsorptionAccountant in accs or PolychromaticAbsorptionAccountant in accs):
			make = lambda name, accs, optics: _blocked_accountant_classes.__setitem__(name, optics.__name__)
		make(newclass, accs, optical_class)
		# Aliases match whole shorthands (Absorber is not PolychromaticAbsorber).
		alias_check = [k for k in aliases.keys() if all(ak in names for ak in aliases[k])]
		for k in alias_check:
			kept = [n for n in names[::-1] if n not in aliases[k]]
			newclass_alias = optical_class.__name__ + ''.join(kept) + k
			make(newclass_alias, accs, optical_class)

def __getattr__(name):
	"""Explain why an accountant class of a refractive or periodic boundary optics with an absorber does not exist."""
	if name in _blocked_accountant_classes:
		raise AttributeError(f"{name} is not available: {_blocked_accountant_classes[name]} surfaces do not absorb energy "
			"and produce several or reordered rays per hit, which the absorption accountants (Absorber, Receiver, Detector, PolychromaticAbsorber) "
			"cannot handle. Use an Attenuator for the absorption in the volume, or the Location, Transmitter "
			"(Location and Scatterer) or Directional accountants.")
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Make all accountant combinations to then use in making the optics callable classes with accountant composition
# Naming conventions: Start directional then location, then spectral and finish with energy accountants
# Eg.: DirectionalSpectralAbsorber
# opposite order of the output because it reads better when declaring
accountants_raw = Accountant.__subclasses__()
accountants = []
# TODO: decide this, split spectral and polychromatic, associate polychromatic with energy processing and change order decided so far.
# Current order: accountants to respect get_all_hits() output convention: energy (absorbed, attenuated, received or scattered), wavelengths or spectra, hits, directions, normals
ener_accs = ['Absorption', 'Attenuation', 'Reception', 'Scattering']
spectral_acccs = ['PolychromaticAbsorption', 'PolychromaticAttenuation', 'Spectral']
location_accs = ['Location']
directions_accs = ['Direction', 'Normal']
accountant_types = [ener_accs, spectral_acccs, location_accs, directions_accs]
for at in accountant_types:
	for a in at:
		# Exact names: e.g. PolychromaticAbsorptionAccountant is not an AbsorptionAccountant.
		accountants.extend([ax for ax in accountants_raw if ax.__name__ == a + 'Accountant'])
# Aliases to make declaration easier for common accountants and ensure backward compatibility
# TODO: Deal with output order. mostly done but needs checking. Alias is always at the end in order of alias.
aliases = {'Receiver':['Location', 'Absorber'], 'Detector':['Directional','Location','Absorber'], 'Transmitter':['Location','Scatterer']}
mixed_accountants = []
for i in range(1, len(accountants)):
	mix = (list(tup) for tup in combinations(accountants, i))
	# Polychromatic and spectral should be mutually exclusive
	for acc in mix:
		names = [a.__name__ for a in acc]
		# One wavelength per ray and spectra are different ray models.
		if ('SpectralAccountant' in names) and any(n.startswith('Polychromatic') for n in names):
			continue
		mixed_accountants.append(acc)

# The following lines run the accountant making stuff upon loading the module.
not_optics = ['Accountant', 'BiFacial', 'AngularVariation'] # to exclude these classes from the factory
# Find all classes from this module that are optics
names = inspect.getmembers(sys.modules[__name__], lambda member: inspect.isclass(member) and member.__module__ == __name__ and not any(no in member.__name__ for no in not_optics))
# Make all accountants combinations for each optics class
for name, obj in names:
	optics_class = locals()[name]
	make_accountant_classes(optics_class)

# vim: ts=4
