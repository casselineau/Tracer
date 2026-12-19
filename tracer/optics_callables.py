# -*- coding: utf-8 -*-
# A collection of callables and tools for creating them, that may be used for
# the optics-callable part of a Surface object.

from tracer import optics, ray_bundle, sources, spectral, dispersion
from tracer import reflectance as rf, brdf
from tracer.reflectance import Constant, Angular, Spectral, AngularSpectral, FresnelConductor, SlopeError, \
	Specular, Diffuse, SpecularDiffuse, SemiDiffuse
from tracer.brdf import CookTorranceBRDF, BRDFTable, RoughDielectricBSDF, BSDFTable
import numpy as N
from tracer.array_module import to_numpy
from tracer.ray_bundle import RayBundle
from ray_trace_utils.vector_manipulations import rotate_z_to_normal
from tracer.media import Medium, HenyeyGreenstein
from tracer.refraction import Refractor, Smooth, SlopeError, Rough
from ray_trace_utils.sampling import Henyey_Greenstein
from abc import ABC, abstractmethod
from itertools import combinations
import copy
from copy import deepcopy

import sys, inspect

"""
Optics callables: callables optics(geometry, rays, selector) -> outgoing bundle, used by Surface.

Reflective optics are composed with Reflector(absorptance, distribution, normals, one_sided) from the
parts of tracer.reflectance (absorptance models, direction distributions, slope errors) and the BRDFs
of tracer.brdf (CookTorranceBRDF, BRDFTable). The historical reflective classes (Reflective,
Lambertian, RealReflective, LambertianSpecular, ...) are presets of Reflector with their usual
arguments. All parts handle rays with one wavelength each and hyperspectral rays (tracer.spectral).

Accountants: at import, a class is generated for each optics class of this module and each compatible
combination of accountants, named optics name + accountant shorthands (e.g. LambertianReceiver,
ReflectorHyperspectralAbsorber, CookTorranceDetector); get_all_hits() returns the accountants' data in
the order energy, spectral, location, directions. Aliases: Receiver = Location + Absorber, Detector =
Directional + Location + Absorber, Transmitter = Location + Scatterer.

Not done yet: refractive optics and volume (absorbing, scattering) media in the same part-based form;
spectrally dependent scattering (mu_s(lambda), g(lambda)). Refractive, RoughRefractive and the
scattering media (wavelength dependent materials, wavelength independent scattering) take
hyperspectral rays: see tracer.dispersion.
"""
def copy_optical_manager(opt):
	'''
	Optics for another surface, from the same setup: the same optical function (shared, so that
	the engine processes the hits of all these surfaces in one call), with new accountants
	(each surface keeps its own record). Optics without accountants are returned as they are.
	'''
	if isinstance(opt, AccountedOptics):
		return opt.with_new_accountants()
	if isinstance(opt, OpticsCallable):
		newopt = deepcopy(opt)
		if hasattr(newopt, 'reset'):
			newopt.reset()
		return newopt
	return opt

def scale_spectra(outg, factor):
	"""
	Keep the spectra of a hyperspectral bundle consistent with its energy (see tracer.spectral).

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
	Grid of a hyperspectral bundle refined with the wavelengths an optics property is tabulated
	on (within the bundle's range), and the spectra of the selected rays resampled on it
	(lossless). The incoming bundle is not modified.

	Returns grid, spectra (len(grid), len(selector)).
	"""
	grid = rays.spectral_grid
	new = spectral.merge_grids(grid, wavelengths, within=(grid[0], grid[-1]))
	return new, spectral.resample(rays.get_spectra(selector), grid, new)

def reject_hyperspectral(optics_manager, rays, reason):
	"""Raise a ValueError if rays are hyperspectral: the optics manager does not support them."""
	if spectral.is_hyperspectral(rays):
		raise ValueError('%s does not support hyperspectral rays: %s' % (type(optics_manager).__name__, reason))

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


class Reflector(object):
	"""
	Optics of an opaque reflective surface, composed of three parts (see tracer.reflectance and
	tracer.brdf):

	absorptance - fraction of the incident energy absorbed at the hit: a number, or a model:
		Angular (IAM or table against incidence angle), Spectral (table against wavelength),
		AngularSpectral, FresnelConductor.
	distribution - the outgoing directions: Specular() (default), Diffuse(ang_range),
		SpecularDiffuse(specularity), SemiDiffuse(angular_range), or a BRDF (CookTorranceBRDF,
		BRDFTable), which also gives the reflected energy (leave absorptance at 0).
	normals - None (ideal normals) or SlopeError(sigma, bi_var): normals used by the distribution; the
		absorptance is evaluated with the ideal normals.
	one_sided - if True, rays coming from the back side (along the surface's up direction) are
		absorbed.

	All parts handle rays with one wavelength each and hyperspectral rays (see tracer.spectral).
	The accountant factory makes Reflector + accountants classes, e.g.:
		ReflectorReceiver(absorptance=0.1, distribution=SpecularDiffuse(0.8), normals=SlopeError(2e-3))
	"""
	def __init__(self, absorptance=0., distribution=None, normals=None, one_sided=False):
		self.absorptance = rf.as_absorptance(absorptance)
		self.distribution = rf.Specular() if distribution is None else distribution
		self.normals = normals
		self.one_sided = one_sided

	@property
	def guide(self):
		"""
		Guide of the diffuse reflections towards emitters (tracer.backward.guiding), for the
		distributions supporting it (Diffuse, SpecularDiffuse, SemiDiffuse); AttributeError otherwise.
		"""
		if not hasattr(self.distribution, 'guide'):
			raise AttributeError('%s reflections cannot be guided' % type(self.distribution).__name__)
		return self.distribution.guide

	@guide.setter
	def guide(self, guide):
		if not hasattr(self.distribution, 'guide'):
			raise AttributeError('%s reflections cannot be guided' % type(self.distribution).__name__)
		self.distribution.guide = guide

	def reflected_fraction(self, directions, normals):
		"""
		Fraction of the incident energy not absorbed, for absorptances that depend at most on the
		incidence angle (a scalar if constant). directions, normals - 3 by n.
		"""
		a = self.absorptance
		if isinstance(a, rf.Constant):
			return 1. - a.a
		if isinstance(a, rf.Angular):
			return a.fraction(N.abs(N.sum(directions*normals, axis=0)))
		raise TypeError('%s depends on wavelength: use it through the optics call' % type(a).__name__)

	# Parts that also run on CuPy arrays (GPU): see on_device()
	device_parts = (rf.Constant, rf.Angular, rf.Specular, rf.Diffuse, rf.SpecularDiffuse, rf.SlopeError, type(None))

	def on_device(self, hit):
		"""
		True if this hit can be evaluated on a GPU: all parts support it, the rays have one
		wavelength each, and the diffuse reflections are not guided.
		"""
		return (not hit.hyperspectral and getattr(self.distribution, 'guide', None) is None
			and all(type(p) in self.device_parts for p in (self.absorptance, self.distribution, self.normals)))

	def __call__(self, geometry, rays, selector):
		hit = rf.Hit(geometry, rays, selector)
		for part in (self.absorptance, self.distribution):
			hit.refine(getattr(part, 'wavelengths', None))
		host_hit = hit
		xp = getattr(geometry, 'xp', N) # CuPy for grouped hits with the engine's optics_device
		if xp is not N and self.on_device(hit):
			hit = hit.on(xp) # evaluated on the GPU, results brought back below
		normals = hit.normals if self.normals is None else self.normals.perturb(hit.normals)
		directions, weight = self.distribution.sample(hit, normals)
		factor = rf.combine(self.absorptance.reflected_fraction(hit), weight)
		if self.one_sided:
			up = geometry.up()
			if hit is not host_hit:
				up = xp.asarray(up)
			proj = (hit.directions*(up[:,None] if up.ndim == 1 else up)).sum(axis=0) # per ray if several surfaces
			factor = factor*(proj <= 0)
		if hit is not host_hit:
			directions, factor = to_numpy(directions), to_numpy(factor)
		return rf.outgoing(host_hit, factor, vertices=geometry.get_intersection_points_global(), direction=directions)

def _absorptance(absorptivity=0., ang_var=None, IAM=None, thetas=None, values=None):
	"""Absorptance model from the arguments of the reflective presets."""
	if ang_var is None:
		if IAM is not None or values is not None:
			raise ValueError("IAM or values given without ang_var: set ang_var to 'absorptance' or 'reflectance'")
		return rf.Constant(absorptivity)
	return rf.Angular(absorptivity, ang_var, IAM, thetas, values)

# Presets: the reflective optics declared with their usual arguments. Optional arguments common to
# most of them: ang_var, IAM, thetas, values - angular variation of the absorptance or reflectance,
# see reflectance.Angular (ang_var None: constant absorptivity).

class Reflective(Reflector):
	"""Specular reflections off an opaque surface absorbing absorptivity of the incident energy."""
	def __init__(self, absorptivity=0., ang_var=None, IAM=None, thetas=None, values=None):
		Reflector.__init__(self, _absorptance(absorptivity, ang_var, IAM, thetas, values))

class Lambertian(Reflector):
	"""
	Diffuse (Lambertian) reflections off an opaque surface absorbing absorptivity of the incident
	energy, the reflected rays within ang_range of the normal.
	guide - optional tracer.backward.guiding.Guide: reflected directions are partly drawn
		towards emitters, with weights keeping the estimate unbiased.
	"""
	def __init__(self, absorptivity=0., ang_range=N.pi/2., ang_var=None, IAM=None, thetas=None, values=None, guide=None):
		Reflector.__init__(self, _absorptance(absorptivity, ang_var, IAM, thetas, values), rf.Diffuse(ang_range, guide))

class Reflective_spectral(Reflector):
	"""Specular reflections, absorptances tabulated against wavelengths (see reflectance.Spectral)."""
	def __init__(self, absorptances, wavelengths):
		Reflector.__init__(self, rf.Spectral(wavelengths, absorptances))

class OneSidedReflective(Reflector):
	"""Reflective, rays coming from the back side (along the surface's up direction) being absorbed."""
	def __init__(self, absorptivity=0., ang_var=None, IAM=None, thetas=None, values=None):
		Reflector.__init__(self, _absorptance(absorptivity, ang_var, IAM, thetas, values), one_sided=True)

class RealReflective(Reflector):
	'''
	Specular reflections with surface slope errors of standard deviation sigma (see
	reflectance.SlopeError, bi_var: independent errors along local x and y), absorbing absorptivity
	of the incident energy (angular variation evaluated with the ideal normals).
	'''
	def __init__(self, absorptivity, sigma, bi_var=False, ang_var=None, IAM=None, thetas=None, values=None):
		Reflector.__init__(self, _absorptance(absorptivity, ang_var, IAM, thetas, values), normals=rf.SlopeError(sigma, bi_var))

class OneSidedRealReflective(Reflector):
	"""RealReflective, rays coming from the back side being absorbed."""
	def __init__(self, absorptivity, sigma, bi_var=False, ang_var=None, IAM=None, thetas=None, values=None):
		Reflector.__init__(self, _absorptance(absorptivity, ang_var, IAM, thetas, values), normals=rf.SlopeError(sigma, bi_var), one_sided=True)

class Reflective_IAM(Reflective):
	'''
	Specular reflections, absorptance following the Martin and Ruiz Incidence Angle Modifier:
	https://pvpmc.sandia.gov/modeling-steps/1-weather-design-inputs/shading-soiling-and-reflection-losses/incident-angle-reflection-losses/martin-and-ruiz-model/.
	Same as Reflective(absorptivity, ang_var='absorptance', IAM=(a_r, c)).
	'''
	def __init__(self, absorptivity, a_r, c=1):
		Reflective.__init__(self, absorptivity, ang_var='absorptance', IAM=(a_r, c))

class Lambertian_IAM(Lambertian):
	'''Same as Lambertian(absorptivity, ang_var='absorptance', IAM=(a_r, c)).'''
	def __init__(self, absorptivity, a_r, c=1):
		Lambertian.__init__(self, absorptivity, ang_var='absorptance', IAM=(a_r, c))

class RealReflective_IAM(RealReflective):
	'''Same as RealReflective(absorptivity, sigma, bi_var, ang_var='absorptance', IAM=a_r).'''
	def __init__(self, absorptivity, a_r, sigma, bi_var=False):
		RealReflective.__init__(self, absorptivity, sigma, bi_var, ang_var='absorptance', IAM=a_r)

class Lambertian_directional_axisymmetric_piecewise(Lambertian):
	'''
	Same as Lambertian(ang_var='absorptance', thetas=thetas, values=absorptance_th).
	specularity - not used (kept for backward compatibility).
	'''
	def __init__(self, thetas, absorptance_th, specularity=0.):
		Lambertian.__init__(self, ang_var='absorptance', thetas=thetas, values=absorptance_th)

class Lambertian_directional_axisymmetric_piecewise_spectral(Reflector):
	'''
	Diffuse reflections, absorptance tabulated against incidence angle and wavelength (see
	reflectance.AngularSpectral; absorptance shape (len(thetas), len(wavelengths)) or flattened).
	'''
	def __init__(self, thetas, absorptance, wavelengths, ang_range=N.pi/2.):
		Reflector.__init__(self, rf.AngularSpectral(thetas, wavelengths, absorptance), rf.Diffuse(ang_range))

# Former name (master) of the hyperspectral version, now handled by the same class.
Lambertian_directional_axisymmetric_piecewise_Polychromatic = Lambertian_directional_axisymmetric_piecewise_spectral

perfect_mirror = Reflective(0)

class SemiLambertian(Reflector):
	"""
	Diffuse reflections of the rays incident within angular_range of the normal, specular beyond,
	absorbing absorptivity of the incident energy.
	"""
	def __init__(self, absorptivity=0., angular_range=N.pi/2., guide=None):
		Reflector.__init__(self, absorptivity, rf.SemiDiffuse(angular_range, guide=guide))

class LambertianSpecular(Reflector):
	"""
	Specular reflections with probability specularity (a number, or a table against the incidence
	angles thetas), diffuse otherwise, absorbing absorptivity of the incident energy.
	"""
	def __init__(self, absorptivity=0., specularity=0.5, ang_var=None, IAM=None, thetas=None, values=None, guide=None):
		Reflector.__init__(self, _absorptance(absorptivity, ang_var, IAM, thetas, values),
			rf.SpecularDiffuse(specularity, thetas if N.ndim(specularity) > 0 else None, guide))

	@property
	def specularity(self):
		return self.distribution.specularity

class LambertianSpecular_IAM(LambertianSpecular):
	"""Same as LambertianSpecular(absorptivity, specularity, ang_var='absorptance', IAM=a_r)."""
	def __init__(self, absorptivity=0., specularity=0.5, a_r=0.16):
		LambertianSpecular.__init__(self, absorptivity, specularity, ang_var='absorptance', IAM=a_r)

class LambertianSpecular_directional_axisymmetric_piecewise(LambertianSpecular):
	'''Same as LambertianSpecular(specularity=specularity, ang_var='absorptance', thetas=thetas, values=absorptance_th).'''
	def __init__(self, thetas, absorptance_th, specularity=0.):
		LambertianSpecular.__init__(self, specularity=specularity, ang_var='absorptance', thetas=thetas, values=absorptance_th)

class Lambertian_piecewise_Specular_directional_axisymmetric_piecewise(LambertianSpecular):
	'''Same as LambertianSpecular(specularity=specularity_th, ang_var='absorptance', thetas=thetas, values=absorptance_th).'''
	def __init__(self, thetas, absorptance_th, specularity_th):
		LambertianSpecular.__init__(self, specularity=specularity_th, ang_var='absorptance', thetas=thetas, values=absorptance_th)

class FresnelConductorHomogenous(Reflector):
	'''
	Fresnel reflections off a conductor (see reflectance.FresnelConductor): the transmitted part is
	absorbed within a short distance, refraction is not modelled. Only strictly valid for k2 >> 1 and
	when the refracted ray would not interact with the scene again (eg. not traversing thin metal volumes).

	n1 - refractive index of the incident (perfect dielectric) medium.
	material - an optical_constants material.
	'''
	def __init__(self, n1, material):
		Reflector.__init__(self, rf.FresnelConductor(material, n1))

class CookTorrance(Reflector):
	"""
	Cook-Torrance (GGX microfacet) reflections: see brdf.CookTorranceBRDF for the arguments
	(material or m, alpha, R_lam, n1, G). normals - optional SlopeError.
	"""
	def __init__(self, material=None, alpha=0.1, R_lam=0., n1=1., m=None, G='separable', normals=None):
		Reflector.__init__(self, 0., brdf.CookTorranceBRDF(material=material, alpha=alpha, R_lam=R_lam, n1=n1, m=m, G=G), normals)

class TabulatedBRDF(Reflector):
	"""
	Reflections following a tabulated (e.g. measured) isotropic BRDF: see brdf.BRDFTable for the
	arguments (thetas_i, thetas_r, phis, brdf, wavelengths, sampling options), or pass a BRDFTable
	instance as table. normals - optional SlopeError.
	"""
	def __init__(self, *args, table=None, normals=None, **kwargs):
		if table is None:
			table = brdf.BRDFTable(*args, **kwargs)
		Reflector.__init__(self, 0., table, normals)

class TabulatedBSDF(Reflector):
	"""
	Thin scattering sheet with a tabulated BSDF (e.g. a measured diffuser): reflection and
	transmission tables, see brdf.BSDFTable. The rays keep their refractive index.
	reflection, transmission - BRDFTable instances (transmission angles from the far-side normal),
		or table - a BSDFTable. normals - optional SlopeError.
	"""
	def __init__(self, reflection=None, transmission=None, table=None, normals=None):
		if table is None:
			table = brdf.BSDFTable(reflection, transmission)
		Reflector.__init__(self, 0., table, normals)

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
		# If the bundle is hyperspectral, also get and cancel the spectra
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


def _fresnel_nodes(cos_i, n1, n2):
	"""
	Unpolarised Fresnel reflectance as optics.fresnel, for indices n1, n2 of any shape broadcasting
	with cos_i = |cos| of the incidence angle (e.g. (K, n) at K wavelength nodes): the real part, and
	1 where the real indices give total internal reflection (the test of optics.refractions).
	"""
	ratio = N.real(n2)/N.real(n1)
	tir = cos_i**2 < 1. - ratio**2
	sin2 = 1. - cos_i**2
	if not (N.any(N.imag(n1)) or N.any(N.imag(n2))): # real indices: real arithmetic (TIR masked below)
		n1, n2 = N.real(n1), N.real(n2)
		with N.errstate(invalid='ignore', divide='ignore'):
			bar = N.sqrt(1. - (n1/n2)**2*sin2)
			Rs = ((n1*cos_i - n2*bar)/(n1*cos_i + n2*bar))**2
			Rp = ((n1*bar - n2*cos_i)/(n1*bar + n2*cos_i))**2
		return N.where(tir, 1., (Rs + Rp)/2.)
	with N.errstate(invalid='ignore', divide='ignore'):
		bar = N.sqrt(1. - (n1/n2)**2*sin2 + 0j)
		Rs = ((n1*cos_i - n2*bar)/(n1*cos_i + n2*bar))**2
		Rp = ((n1*bar - n2*cos_i)/(n1*bar + n2*cos_i))**2
		R = N.real((Rs + Rp)/2.)
	return N.where(tir, 1., R)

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
		energy lost by each new ray in self.attenuations, and for hyperspectral rays the
		spectral power lost in self.spectral_attenuations (None otherwise).
		'''
		poly = spectral.is_hyperspectral(new_bundle)
		spectra_before = new_bundle.get_spectra() if poly else None
		self._attenuate(previous_bundle, new_bundle, path_ends)
		self.spectral_attenuations = spectra_before - new_bundle.get_spectra() if poly else None

	def _dispersive(self):
		"""Media given by material callables (refractive indices depending on wavelength)."""
		return getattr(self, '_materials', None) is not None and not hasattr(self, '_ref_idxs')

	def _parent_media(self, previous_bundle, parents, grid=None):
		"""Material (0 or 1) of the medium the parent hyperspectral rays travelled through."""
		# the parents' own grid: their ref_index follows the convention on it
		return dispersion.media(self._materials, previous_bundle.get_ref_index(parents),
			previous_bundle.get_spectra(parents), previous_bundle.spectral_grid)

	def _attenuate(self, previous_bundle, new_bundle, path_ends=None):
		parents = new_bundle.get_parents()
		prev_inters = previous_bundle.get_vertices(parents)
		inters = new_bundle.get_vertices() if path_ends is None else path_ends
		path_lengths = N.sqrt(N.sum((inters - prev_inters) ** 2, axis=0))
		if self._scaling != 1.:
			path_lengths *= self._scaling
		if self.a_c is None and spectral.is_hyperspectral(new_bundle):
			# Per wavelength: the medium's absorption index k gives exp(-4 pi k s / lambda) at
			# each node of the spectral grid.
			grid = new_bundle.spectral_grid
			k = previous_bundle.get_ref_index(parents).imag[None,:]
			if self._dispersive():
				# Dispersive media: k at each node of the medium travelled (the parent rays' medium;
				# see tracer.dispersion), the rays' ref_index giving it at one wavelength only.
				side = self._parent_media(previous_bundle, parents, grid)
				k = N.array([N.imag(N.asarray(m.m(grid))*N.ones(len(grid))) for m in self._materials])[side].T
			transmittance = N.exp(-4.*N.pi*path_lengths[None,:]*k/grid[:,None])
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
				elif spectral.is_hyperspectral(previous_bundle):
					which = self._parent_media(previous_bundle, parents, new_bundle.spectral_grid)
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
			# If the bundle is hyperspectral, also get and cancel the spectra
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


# The former refractive classes: presets of tracer.refraction.Refractor with their arguments. -------

def _interface(sigma):
	return Smooth() if sigma is None else SlopeError(sigma)

def _coefficients(attenuation_coefficients):
	"""Former attenuation_coefficients (None, one for both media, or one per medium) as a pair."""
	if attenuation_coefficients is None:
		return None, None
	a = N.atleast_1d(N.array(attenuation_coefficients, dtype=float))
	return (a[0], a[0]) if len(a) == 1 else (a[0], a[1])

def _pair(attenuation_coefficient_1, attenuation_coefficient_2):
	"""Former pair of arguments: neither given, from the indices' k; else a missing one is a clear medium."""
	if attenuation_coefficient_1 is None and attenuation_coefficient_2 is None:
		return None, None
	return tuple(0. if a is None else a for a in (attenuation_coefficient_1, attenuation_coefficient_2))

def _media(indices, attenuations=(None, None), scattering=(None, None), scaling=1.):
	return tuple(Medium(i, attenuation=a, scattering=s, scaling=scaling) for i, a, s in zip(indices, attenuations, scattering))

class Refractive(Refractor):
	"""
	Smooth interface between two media given by material callables (objects with m(wavelengths), the
	complex refractive index): Fresnel reflection or refraction. Preset of tracer.refraction.Refractor;
	the absorption in the media (k) is not modelled (RefractiveAbsorbant does).

	material_1, material_2 - the materials (order does not matter).
	single_ray - if True, one ray per hit, reflected or refracted; else both, weighted.
	sigma - optional slope error (radians) of the normals.
	"""
	def __init__(self, material_1, material_2, single_ray=True, sigma=None):
		self._init(_media((material_1, material_2)), single_ray, sigma, attenuating=False)
		self._materials = [material_1, material_2]

	def _init(self, media, single_ray, sigma, attenuating=True):
		Refractor.__init__(self, media, _interface(sigma), single_ray)
		self._single_ray, self._sigma = single_ray, sigma
		if not attenuating:
			self.attenuating = False

class RefractiveAbsorbant(Refractive, Absorbant):
	"""
	Refractive with absorption in the media: grey coefficients (1/m, a missing one is a clear medium),
	or if neither is given the materials' k per wavelength. scaling - length unit of the scene in m
	(applied to the media's coefficients).
	"""
	def __init__(self, material_1, material_2, single_ray=True, sigma=None, attenuation_coefficient_1=None,
			attenuation_coefficient_2=None, scaling=1.):
		self._init(_media((material_1, material_2), _pair(attenuation_coefficient_1, attenuation_coefficient_2),
			scaling=scaling), single_ray, sigma)
		self._materials = [material_1, material_2]

class RefractiveScattering(Refractive, Scattering):
	"""
	Refractive with scattering in the media: coefficients s_c1, s_c2 (1/m) and Henyey-Greenstein phase
	functions of asymmetry g_HG_1, g_HG_2. Rays scattered before reaching the surface stay in their
	medium.
	"""
	def __init__(self, material_1, material_2, s_c1, s_c2, g_HG_1, g_HG_2, single_ray=True, sigma=None):
		self._init(_media((material_1, material_2), scattering=(HenyeyGreenstein(s_c1, g_HG_1),
			HenyeyGreenstein(s_c2, g_HG_2))), single_ray, sigma, attenuating=False)
		self._materials = [material_1, material_2]

class RefractiveScatteringAbsorbant(RefractiveScattering, Absorbant):
	"""
	RefractiveScattering with absorption in the media (as RefractiveAbsorbant). scaling applies to
	the scattering coefficients too (the former class scaled only the attenuation).
	"""
	def __init__(self, material_1, material_2, s_c1, s_c2, g_HG_1, g_HG_2, attenuation_coefficient_1=None,
			attenuation_coefficient_2=None, single_ray=True, sigma=None, scaling=1.):
		self._init(_media((material_1, material_2), _pair(attenuation_coefficient_1, attenuation_coefficient_2),
			(HenyeyGreenstein(s_c1, g_HG_1), HenyeyGreenstein(s_c2, g_HG_2)), scaling), single_ray, sigma)
		self._materials = [material_1, material_2]

class RefractiveHomogenous(Refractive):
	"""Refractive between media of constant refractive indices n1, n2 (order does not matter)."""
	def __init__(self, n1, n2, single_ray=True, sigma=None):
		self._init(_media((n1, n2)), single_ray, sigma, attenuating=False)
		self._ref_idxs = (n1, n2)

class RefractiveAbsorbantHomogenous(RefractiveHomogenous, Absorbant):
	"""
	RefractiveHomogenous with absorption in the media: grey coefficients, or if neither is given the
	imaginary parts of the (complex) indices m1, m2 at the rays' wavelengths. Absorption does not
	change the Fresnel coefficients (real parts).
	"""
	def __init__(self, m1, m2, single_ray=True, sigma=None, attenuation_coefficient_1=None,
			attenuation_coefficient_2=None, scaling=1.):
		self._init(_media((m1, m2), _pair(attenuation_coefficient_1, attenuation_coefficient_2), scaling=scaling),
			single_ray, sigma)
		self._ref_idxs = (m1, m2)

class RefractiveTransmissiveHomogenous(RefractiveHomogenous, Absorbant):
	"""RefractiveHomogenous with grey absorption: attenuation_coefficients, one for both media or a pair."""
	def __init__(self, n1, n2, attenuation_coefficients, single_ray=True, sigma=None, scaling=1.):
		self._init(_media((n1, n2), _coefficients(attenuation_coefficients), scaling=scaling), single_ray, sigma)
		self._ref_idxs = (n1, n2)

class RefractiveScatteringHomogenous(RefractiveHomogenous, Scattering):
	"""RefractiveScattering between media of constant refractive indices n1, n2."""
	def __init__(self, n1, n2, s_c1, s_c2, g_HG_1, g_HG_2, single_ray=True, sigma=None):
		self._init(_media((n1, n2), scattering=(HenyeyGreenstein(s_c1, g_HG_1), HenyeyGreenstein(s_c2, g_HG_2))),
			single_ray, sigma, attenuating=False)
		self._ref_idxs = (n1, n2)

class RoughRefractiveHomogenous(Refractor):
	"""
	Rough interface between media of constant indices n1, n2: GGX microfacet reflection and refraction
	(Walter et al. 2007, brdf.RoughDielectricBSDF), one ray per hit. Rays sent below the macro-surface
	on the wrong side are absorbed (inter-reflections between microfacets, not modelled).
	alpha - roughness (number or function of the incidence angle); G - Smith masking-shadowing form;
	normals - optional SlopeError of the macro-surface. Preset of tracer.refraction.Refractor.
	"""
	def __init__(self, n1, n2, alpha=0.1, G='separable', normals=None):
		Refractor.__init__(self, _media((n1, n2)), Rough(alpha, G, normals))
		self.attenuating = False
		self._ref_idxs = (n1, n2)

class RoughRefractive(Refractor):
	"""
	RoughRefractiveHomogenous between media given by material callables (dispersion): monochromatic
	rays use the indices at their wavelength; hyperspectral rays keep their spectrum, with one
	direction sampled for the whole spectrum from a mixture of the nodes' densities (see
	tracer.dispersion). Absorption in the media is not modelled.
	"""
	def __init__(self, material_1, material_2, alpha=0.1, G='separable', normals=None):
		Refractor.__init__(self, _media((material_1, material_2)), Rough(alpha, G, normals))
		self.attenuating = False
		self._materials = [material_1, material_2]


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

class AccountedOptics(OpticsCallable):
	"""
	An optical function with accountants recording its hits. The factory classes (e.g.
	LambertianReceiver) build their optical function from their arguments; Receiver(optics),
	Detector(optics), Transmitter(optics) and accounted(optics, ...) wrap a given one, which several
	surfaces can share (see copy_optical_manager), each with its own accountants.
	"""
	def __init__(self, optics, accountants):
		"""optics - an optical function (instance); accountants - Accountant classes."""
		self._opt = optics
		self.accountants = [a() for a in accountants]

	def __call__(self, geometry, rays, selector):
		new_bundle = OpticsCallable.__call__(self, geometry, rays, selector)
		self.count(geometry, rays, selector, new_bundle)
		return new_bundle

	def count(self, geometry, rays, selector, new_bundle):
		"""Record a hit, with the outgoing bundle the optical function produced for it."""
		for a in self.accountants:
			# Extra count() arguments (Accountant.extra) are attributes of the optics; one the optics
			# does not provide keeps its default.
			extra = dict((v, getattr(self._opt, v)) for v in a.extra if hasattr(self._opt, v))
			a.count(geometry=geometry, rays=rays, selector=selector, new_bundle=new_bundle, **extra)

	def with_new_accountants(self):
		"""The same optical function (shared) with new, empty accountants."""
		new = copy.copy(self)
		new.accountants = [type(a)() for a in self.accountants]
		return new

	def reset(self):
		for a in self.accountants:
			a.reset()

	def get_all_hits(self):
		return [a.get_data() for a in self.accountants]

def shared_optics(optics):
	"""
	The optical function of a surface's optics if the engine may process the hits of all the
	surfaces sharing it in one call, else None. That needs an optical function that produces one
	outgoing ray per hit, in order, from the hits' rays, normals, points and up direction only
	(Reflector and its presets, Transparent, without an overriding __call__), and optics that do
	not record per-call state of it (accountant extras).
	"""
	hook = getattr(type(optics), 'shared_function', None)
	if hook is not None: # wrappers that know their shared function (backward.wrappers.AdjointOptics)
		return hook(optics)
	if isinstance(optics, AccountedOptics):
		if type(optics).__call__ is not AccountedOptics.__call__:
			return None
		model = optics._opt
		if any(hasattr(model, v) for a in optics.accountants for v in a.extra):
			return None
	elif isinstance(optics, OpticsCallable):
		return None
	else:
		model = optics
	return model if type(model).__call__ in (Reflector.__call__, Transparent.__call__) else None

class Accountant(ABC):
	# Names of the optics attributes passed to count() as keywords, in addition to geometry, rays,
	# selector and new_bundle (e.g. 'attenuations' of the optics with volume attenuation).
	extra = ()
	# True if count() appends one array per call, its last axis the hits (in selector order), to
	# list attributes: the engine may then count the hits of several surfaces sharing an optical
	# function at once and split the record between their accountants (see split()).
	splittable = False

	def split(self, others, starts):
		"""
		Append to the accountants others (of this class) the parts starts[k]:starts[k+1] of the
		record this accountant made in its last count() (splittable accountants).
		"""
		for attr, val in vars(self).items():
			if isinstance(val, list) and len(val):
				last = val[-1]
				for k, other in enumerate(others):
					getattr(other, attr).append(last[..., starts[k]:starts[k+1]])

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
	splittable = True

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
	extra = ('attenuations',)

	splittable = True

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
	extra = ('attenuations',)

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
	splittable = True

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
	splittable = True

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
	splittable = True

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

	splittable = True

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
	splittable = True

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

class HyperspectralAbsorptionAccountant(Accountant):
	"""
	Records the spectrum absorbed by the surface at each hit of hyperspectral rays (see
	tracer.spectral): incident spectrum minus outgoing spectrum, minus the spectral power lost
	in the medium before the hit (volume attenuation, see Absorbant). Like the
	AbsorptionAccountant, it pairs each hit with one outgoing ray, so it is not available for
	refractive and periodic boundary optics (see _blocked_accountant_classes). Hits of rays that
	are not hyperspectral are not recorded.
	"""
	extra = ('spectral_attenuations',)

	def __init__(self):
		super().__init__()
		self.shorthand = 'HyperspectralAbsorber'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._grids = []
		self._spectra = []
	
	def count(self, geometry, rays, selector, new_bundle, spectral_attenuations=None):
		if not (spectral.is_hyperspectral(rays) and spectral.is_hyperspectral(new_bundle)):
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

class HyperspectralAttenuationAccountant(Accountant):
	"""
	Records, for hyperspectral rays (see tracer.spectral), the spectral power lost in the medium
	(volume attenuation, see Absorbant) by each outgoing ray of an attenuating optics, including
	periodic boundaries. One entry per outgoing ray, like the AttenuationAccountant; nothing is
	recorded for optics without volume attenuation or rays that are not hyperspectral.
	"""
	extra = ('spectral_attenuations',)

	def __init__(self):
		super().__init__()
		self.shorthand = 'HyperspectralAttenuator'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._grids = []
		self._spectra = []

	def count(self, geometry, rays, selector, new_bundle, spectral_attenuations=None):
		if spectral_attenuations is None or not spectral.is_hyperspectral(new_bundle):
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
def accountant_with_name(name, class_template):
	classdict = {}
	for e in class_template.__dict__.items():
		classdict.update({e[0]:e[1]})
	globals()[name] = type(name, (AccountedOptics,), classdict)

def make_mixed_accountant_class(name, accountants, optics_class):
	class NewClass(AccountedOptics):
		optics_class = optics_class # this is very weird but it works! If we do not do this, we cannot pass the optics_class argument as a class name.
		def __init__(self, *args, **kwargs):
			AccountedOptics.__init__(self, self.optics_class(*args, **kwargs), accountants)
	accountant_with_name(name, NewClass)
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
		if block_absorption and (AbsorptionAccountant in accs or HyperspectralAbsorptionAccountant in accs):
			make = lambda name, accs, optics: _blocked_accountant_classes.__setitem__(name, optics.__name__)
		make(newclass, accs, optical_class)
		# Aliases match whole shorthands (Absorber is not HyperspectralAbsorber).
		alias_check = [k for k in aliases.keys() if all(ak in names for ak in aliases[k])]
		for k in alias_check:
			kept = [n for n in names[::-1] if n not in aliases[k]]
			newclass_alias = optical_class.__name__ + ''.join(kept) + k
			make(newclass_alias, accs, optical_class)

def __getattr__(name):
	"""Explain why an accountant class of a refractive or periodic boundary optics with an absorber does not exist."""
	if name in _blocked_accountant_classes:
		raise AttributeError(f"{name} is not available: {_blocked_accountant_classes[name]} surfaces do not absorb energy "
			"and produce several or reordered rays per hit, which the absorption accountants (Absorber, Receiver, Detector, HyperspectralAbsorber) "
			"cannot handle. Use an Attenuator for the absorption in the volume, or the Location, Transmitter "
			"(Location and Scatterer) or Directional accountants.")
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Make all accountant combinations to then use in making the optics callable classes with accountant composition
# Naming conventions: Start directional then location, then spectral and finish with energy accountants
# Eg.: DirectionalSpectralAbsorber
# opposite order of the output because it reads better when declaring
accountants_raw = Accountant.__subclasses__()
accountants = []
# TODO: decide this, split spectral and hyperspectral, associate hyperspectral with energy processing and change order decided so far.
# Current order: accountants to respect get_all_hits() output convention: energy (absorbed, attenuated, received or scattered), wavelengths or spectra, hits, directions, normals
ener_accs = ['Absorption', 'Attenuation', 'Reception', 'Scattering']
spectral_acccs = ['HyperspectralAbsorption', 'HyperspectralAttenuation', 'Spectral']
location_accs = ['Location']
directions_accs = ['Direction', 'Normal']
accountant_types = [ener_accs, spectral_acccs, location_accs, directions_accs]
for at in accountant_types:
	for a in at:
		# Exact names: e.g. HyperspectralAbsorptionAccountant is not an AbsorptionAccountant.
		accountants.extend([ax for ax in accountants_raw if ax.__name__ == a + 'Accountant'])
# Aliases to make declaration easier for common accountants and ensure backward compatibility
# TODO: Deal with output order. mostly done but needs checking. Alias is always at the end in order of alias.
aliases = {'Receiver':['Location', 'Absorber'], 'Detector':['Directional','Location','Absorber'], 'Transmitter':['Location','Scatterer']}
mixed_accountants = []
for i in range(1, len(accountants)):
	mix = (list(tup) for tup in combinations(accountants, i))
	# Hyperspectral and spectral should be mutually exclusive
	for acc in mix:
		names = [a.__name__ for a in acc]
		# One wavelength per ray and spectra are different ray models.
		if ('SpectralAccountant' in names) and any(n.startswith('Hyperspectral') for n in names):
			continue
		mixed_accountants.append(acc)

# The following lines run the accountant making stuff upon loading the module.
not_optics = ['Accountant', 'BiFacial', 'AngularVariation', 'AccountedOptics'] # to exclude these classes from the factory
# Find all classes from this module that are optics
names = inspect.getmembers(sys.modules[__name__], lambda member: inspect.isclass(member) and member.__module__ == __name__ and not any(no in member.__name__ for no in not_optics))
# Make all accountants combinations for each optics class
for name, obj in names:
	optics_class = locals()[name]
	make_accountant_classes(optics_class)

def accounted(optics, *shorthands):
	"""
	An optical function (instance) with accountants, given by their shorthands (Absorber,
	Location, Directional, ...) or aliases (Receiver, Detector, Transmitter), in any order: e.g.
	accounted(Lambertian(0.1), 'Receiver') records like LambertianReceiver(0.1), and several
	surfaces can share the optical function, each with its own record:
		lamb = Lambertian(0.1)
		Surface(geom1, Receiver(lamb)); Surface(geom2, Receiver(lamb))
	get_all_hits() returns the data in the same order as the factory classes.
	"""
	names = []
	for sh in shorthands:
		names.extend(aliases.get(sh, [sh]))
	by_name = dict((a().shorthand, a) for a in accountants)
	unknown = [n for n in names if n not in by_name]
	if unknown:
		raise ValueError('Unknown accountant(s) %s; known: %s and aliases %s' % (unknown, sorted(by_name), sorted(aliases)))
	accs = [a for a in accountants if a().shorthand in names]
	if isinstance(optics, no_absorption_accountant) and any(a in accs for a in (AbsorptionAccountant, HyperspectralAbsorptionAccountant)):
		raise ValueError('%s surfaces do not absorb energy and produce several or reordered rays per hit: '
			'no absorption accountant (see _blocked_accountant_classes)' % type(optics).__name__)
	return AccountedOptics(optics, accs)

def Receiver(optics):
	"""optics with Location and Absorber accountants (see accounted())."""
	return accounted(optics, 'Receiver')

def Detector(optics):
	"""optics with Directional, Location and Absorber accountants (see accounted())."""
	return accounted(optics, 'Detector')

def Transmitter(optics):
	"""optics with Location and Scatterer accountants (see accounted())."""
	return accounted(optics, 'Transmitter')

# vim: ts=4
