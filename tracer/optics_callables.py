# -*- coding: utf-8 -*-
# A collection of callables and tools for creating them, that may be used for
# the optics-callable part of a Surface object.

from tracer import optics, ray_bundle, sources, spectral, dispersion
from tracer import reflectance as rf, brdf
from tracer.reflectance import Constant, Angular, Spectral, AngularSpectral, FresnelConductor, SlopeError, \
	Specular, Diffuse, SpecularDiffuse, SemiDiffuse
from tracer.brdf import CookTorranceBRDF, BRDFTable, RoughDielectricBSDF, BSDFTable
import numpy as N
from tracer.array_module import to_numpy, xp_of
from tracer.ray_bundle import RayBundle, concatenate_rays
from tracer import media
from tracer.media import Medium, HenyeyGreenstein, RaysMedium
from tracer.periodic import Periodic
from tracer.refraction import Refractor, Smooth, SlopeError, Rough
from abc import ABC, abstractmethod
from itertools import combinations
import copy
import contextlib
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
	factor = xp_of(factor, outg.get_spectra()).asarray(factor, dtype=float)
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

	def on_device_rays(self, hyperspectral=False):
		"""Rays kept on the GPU (TracerEngine.ray_tracer) pass through there."""
		return True
	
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
	medium - None, or the medium in front of the surface (tracer.media.Medium; RaysMedium for the
		rays' own): its volume acts on the paths to the surface (scattering on the way, attenuation
		recorded as attenuations), and the reflected rays are in it. Not grouped with other surfaces.

	All parts handle rays with one wavelength each and hyperspectral rays (see tracer.spectral).
	The accountant factory makes Reflector + accountants classes, e.g.:
		ReflectorReceiver(absorptance=0.1, distribution=SpecularDiffuse(0.8), normals=SlopeError(2e-3))
	"""
	def __init__(self, absorptance=0., distribution=None, normals=None, one_sided=False, medium=None):
		self.absorptance = rf.as_absorptance(absorptance)
		self.distribution = rf.Specular() if distribution is None else distribution
		self.normals = normals
		self.one_sided = one_sided
		self.medium = medium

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
	device_parts = (rf.Constant, rf.Angular, rf.Spectral, rf.AngularSpectral, rf.FresnelConductor, rf.Specular, rf.Straight, rf.Diffuse,
		rf.SpecularDiffuse, rf.SemiDiffuse, rf.AdjointSemiDiffuse, rf.AdjointSpecularDiffuse, brdf.CookTorranceBRDF,
		brdf.BRDFTable, brdf.BSDFTable, brdf.MERLSampler, rf.SlopeError, type(None))

	def on_device(self, hit):
		"""
		True if this hit can be evaluated on a GPU: all parts support it (guided diffuse reflections
		included: the emitters are sampled on the GPU; spectral factors of hyperspectral rays computed
		there).
		"""
		return all(type(p) in self.device_parts for p in (self.absorptance, self.distribution, self.normals))

	def on_device_rays(self, hyperspectral=False):
		"""
		True if this optics can take rays kept on the GPU (TracerEngine.ray_tracer) and give its
		outgoing rays there: all parts run on the GPU.
		"""
		return all(type(p) in self.device_parts for p in (self.absorptance, self.distribution, self.normals))

	def __call__(self, geometry, rays, selector):
		m = getattr(self, 'medium', None)
		if m is None:
			return self._surface(geometry, rays, selector)
		return self._through_medium(m, geometry, rays, selector)

	def _through_medium(self, m, geometry, rays, selector):
		"""
		The volume of medium m on the paths to the surface (scattering on the way, attenuation of the
		incident rays up to their scattering point or hit), then the surface acts on what arrives.
		"""
		n = len(selector)
		if n == 0:
			return RayBundle().empty_bund()
		rx = xp_of(selector) # CuPy for rays kept on the GPU: everything there
		side = media.resolve((m,), rays, selector)
		inters = geometry.get_intersection_points_global()
		scat, points, dirs, _ = media.scatter((m,), side, rays, selector, inters, xp=getattr(geometry, 'xp', N))
		ends = inters.copy()
		if scat.any():
			ends[:,scat] = points
		# The incident rays at the end of their path in the medium, attenuated (one per hit).
		arriving = rays.inherit(selector, vertices=ends, parents=selector)
		self.attenuations, self.spectral_attenuations = media.attenuate((m,), rx.zeros(n, dtype=int), rays, arriving,
			xp=getattr(geometry, 'xp', N))
		reach = rx.flatnonzero(~scat)
		if not scat.any():
			outg = self._surface(geometry, arriving, rx.arange(n))
		else:
			parts = [arriving.inherit(rx.flatnonzero(scat), direction=dirs, parents=rx.flatnonzero(scat))]
			if len(reach):
				parts.append(self._surface(_GeometrySubset(geometry, reach), arriving, reach))
			outg = concatenate_rays(parts) if len(parts) > 1 else parts[0]
			outg = outg.inherit(rx.argsort(outg.get_parents(), kind='stable'))
		outg.set_parents(selector[outg.get_parents()]) # positions in the hits -> rays
		media.tag(outg, m)
		return outg

	def _surface(self, geometry, rays, selector):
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
		if hit is not host_hit and xp_of(rays.get_vertices()) is N: # rays on the host: results there
			directions, factor = to_numpy(directions), to_numpy(factor)
		return rf.outgoing(host_hit, factor, vertices=geometry.get_intersection_points_global(), direction=directions)

class Filter(Reflector):
	"""
	A thin filter (e.g. a window pane, a stained glass): the rays go through undeflected, their
	energy times the transmittance 1 - absorptance (a number, or reflectance.Constant or
	reflectance.Spectral). Backward tracing's next-event estimation sees the lights through it.
	"""
	def __init__(self, absorptance=0.):
		Reflector.__init__(self, absorptance, rf.Straight())

PASS_THROUGH_PARTS = (rf.Constant, rf.Spectral)

def pass_through(optics):
	"""
	The absorptance of optics that let rays through undeflected with a transmittance independent
	of the direction (Transparent, Filter, Reflector(..., reflectance.Straight()) with a constant or
	spectral absorptance), else None. Next-event estimation sees through these surfaces; the paths
	going through them keep the sampling density of their last scattering (see tracer.backward.nee).
	"""
	if isinstance(optics, AccountedOptics):
		optics = optics.get_optics()
	if type(optics) is Transparent:
		return rf.Constant(0.)
	if isinstance(optics, Reflector) and type(optics.distribution) is rf.Straight and optics.medium is None \
			and not optics.one_sided and type(optics.absorptance) in PASS_THROUGH_PARTS \
			and type(optics).__call__ is Reflector.__call__:
		return optics.absorptance
	return None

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

def _fresnel_nodes(cos_i, n1, n2):
	"""
	Unpolarised Fresnel reflectance as optics.fresnel, for indices n1, n2 of any shape broadcasting
	with cos_i = |cos| of the incidence angle (e.g. (K, n) at K wavelength nodes): the real part, and
	1 where the real indices give total internal reflection (the test of optics.refractions).
	"""
	xp = xp_of(cos_i, n1, n2) # NumPy or CuPy
	quiet = N.errstate(invalid='ignore', divide='ignore') if xp is N else contextlib.nullcontext()
	ratio = xp.real(n2)/xp.real(n1)
	tir = cos_i**2 < 1. - ratio**2
	sin2 = 1. - cos_i**2
	if not (bool(xp.any(xp.imag(n1))) or bool(xp.any(xp.imag(n2)))): # real indices: real arithmetic (TIR masked below)
		n1, n2 = xp.real(n1), xp.real(n2)
		with quiet:
			bar = xp.sqrt(1. - (n1/n2)**2*sin2)
			Rs = ((n1*cos_i - n2*bar)/(n1*cos_i + n2*bar))**2
			Rp = ((n1*bar - n2*cos_i)/(n1*bar + n2*cos_i))**2
		return xp.where(tir, 1., (Rs + Rp)/2.)
	with quiet:
		bar = xp.sqrt(1. - (n1/n2)**2*sin2 + 0j)
		Rs = ((n1*cos_i - n2*bar)/(n1*cos_i + n2*bar))**2
		Rp = ((n1*bar - n2*cos_i)/(n1*bar + n2*cos_i))**2
		R = xp.real((Rs + Rp)/2.)
	return xp.where(tir, 1., R)

class Absorbant(object):
	"""
	Optics with an absorbing volume (marker of the presets below and of the absorbing refractive ones,
	whose accountants may record attenuations). attenuate() attenuates a bundle along the paths from
	its parents in the rays' own medium: attenuation_coefficients - grey coefficient (one), or None
	for the absorption index of the rays' ref_index; scaling - length unit of the scene in m.
	"""
	def __init__(self, attenuation_coefficients=None, scaling=1.):
		a = attenuation_coefficients
		if a is not None:
			a = N.atleast_1d(N.array(a, dtype=float))
			if len(a) > 1:
				raise ValueError('One attenuation coefficient: the medium of the rays (see tracer.media for two media)')
			a = a[0]
		self._volume = RaysMedium(a, scaling=scaling)

	def attenuate(self, previous_bundle, new_bundle, path_ends=None):
		"""Attenuate new_bundle in place; the losses are in attenuations and spectral_attenuations."""
		self.attenuations, self.spectral_attenuations = media.attenuate((self._volume,),
			N.zeros(new_bundle.get_num_rays(), dtype=int), previous_bundle, new_bundle, path_ends)

class Scattering(object):
	"""Optics with a scattering volume (marker of the scattering presets)."""

class LambertianAbsorbant(Lambertian, Absorbant):
	"""
	Opaque Lambertian surface at the boundary of an absorbing volume: the paths to the surface are
	attenuated (attenuation_coefficient, grey; None: the absorption index of the rays' ref_index),
	then absorptivity of the energy arriving is absorbed at the surface. Preset of
	Reflector(absorptivity, Diffuse(ang_range), medium=RaysMedium(attenuation_coefficient)).
	"""
	def __init__(self, absorptivity=0., attenuation_coefficient=0., ang_range=N.pi/2., scaling=1.):
		Lambertian.__init__(self, absorptivity=absorptivity, ang_range=ang_range)
		self.medium = RaysMedium(attenuation_coefficient, scaling=scaling)

class PeriodicBoundary(Periodic):
	"""
	Periodic boundary (tracer.periodic.Periodic): the rays are translated by period along the surface
	normal, with a stopped copy of no energy at the hit.
	"""
	def __init__(self, period):
		Periodic.__init__(self, period)

class ScatteringPeriodicBoundary(PeriodicBoundary, Scattering):
	"""PeriodicBoundary in a scattering medium: coefficient sc (1/m), Henyey-Greenstein asymmetry g_HG."""
	def __init__(self, period, sc, g_HG, scaling=1.):
		Periodic.__init__(self, period, RaysMedium(0., HenyeyGreenstein(sc, g_HG), scaling))

class AbsorbantPeriodicBoundary(PeriodicBoundary, Absorbant):
	"""PeriodicBoundary in an absorbing medium (grey coefficient; None: the rays' absorption index)."""
	def __init__(self, period, attenuation_coefficient=None, scaling=1.):
		Periodic.__init__(self, period, RaysMedium(attenuation_coefficient, scaling=scaling))

class ScatteringAbsorbantPeriodicBoundary(ScatteringPeriodicBoundary, Absorbant):
	"""PeriodicBoundary in a scattering and absorbing medium."""
	def __init__(self, period, sc, g_HG, attenuation_coefficient=None, scaling=1.):
		Periodic.__init__(self, period, RaysMedium(attenuation_coefficient, HenyeyGreenstein(sc, g_HG), scaling))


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


def grouped_calls():
	"""
	Calls of the optical functions the engine may call once for the hits of all the surfaces sharing
	them (see shared_optics): outgoing rays in hit order, from the hits only.
	"""
	return (Reflector.__call__, Transparent.__call__, Refractor.__call__, Periodic.__call__)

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

	def count(self, geometry, rays, selector, new_bundle, extras=None):
		"""
		Record a hit, with the outgoing bundle the optical function produced for it. extras - the
		optics attributes passed to the accountants (Accountant.extra), if not the optics' own (the
		engine's part of a shared function's call, see optics_extras()).
		"""
		if extras is None:
			extras = optics_extras(self._opt, self.accountants)
		for a in self.accountants:
			extra = dict((v, extras[v]) for v in a.extra if v in extras)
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

def optics_extras(optics, accountants):
	"""
	The extra count() arguments (Accountant.extra) of accountants: attributes of the optics, per
	outgoing ray (None ones and those the optics does not have are left out: the default is kept).
	"""
	names = set(v for a in accountants for v in a.extra)
	return dict((v, getattr(optics, v)) for v in names if getattr(optics, v, None) is not None)

def shared_optics(optics):
	"""
	The optical function of a surface's optics if the engine may process the hits of all the
	surfaces sharing it in one call, else None. That needs an optical function whose outgoing rays
	are in hit order (one or more per hit, with their parents), computed from the hits' rays,
	normals, points and up direction only: Reflector (with or without a medium), Transparent,
	Refractor (one ray per hit) and Periodic, and their presets that do not override the call.
	Accountant extras (attenuations) are per outgoing ray: each surface
	gets its part.
	"""
	hook = getattr(type(optics), 'shared_function', None)
	if hook is not None: # wrappers that know their shared function (backward.wrappers.AdjointOptics)
		return hook(optics)
	if isinstance(optics, AccountedOptics):
		if type(optics).__call__ is not AccountedOptics.__call__:
			return None
		model = optics._opt
	elif isinstance(optics, OpticsCallable):
		return None
	else:
		model = optics
	call = type(model).__call__
	if call is Refractor.__call__ and not model.single_ray: # two rays per hit: per surface (CPU)
		return None
	return model if call in grouped_calls() else None

class Accountant(ABC):
	# Names of the optics attributes passed to count() as keywords, in addition to geometry, rays,
	# selector and new_bundle (e.g. 'attenuations' of the optics with volume attenuation).
	extra = ()
	# True if count() appends one array per call, its last axis the hits (in selector order), to
	# list attributes: the engine may then count the hits of several surfaces sharing an optical
	# function at once and split the record between their accountants (see split()).
	splittable = False
	# What the record's last axis follows: 'hits' (the incident rays, in selector order) or
	# 'outgoing' (the outgoing rays): the engine splits a group's record accordingly.
	per = 'hits'

	def split(self, others, starts):
		"""
		Append to the accountants others (of this class) the parts starts[k]:starts[k+1] of the
		record this accountant made in its last count() (splittable accountants).
		"""
		for attr, val in vars(self).items():
			if isinstance(val, list) and len(val):
				last = val[-1]
				last = to_numpy(last) # records are kept on the host (rays kept on the GPU: one copy)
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
	splittable = True
	per = 'outgoing'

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
	per = 'outgoing'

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
	splittable = True

	def __init__(self):
		super().__init__()
		self.shorthand = 'HyperspectralAbsorber'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._grids = []
		self._spectra = []
		self._counted = False

	def split(self, others, starts):
		if not self._counted:
			return
		last = to_numpy(self._spectra[-1]) # kept on the host (rays on the GPU: one copy)
		for k, other in enumerate(others):
			if starts[k+1] > starts[k]:
				other._grids.append(self._grids[-1])
				other._spectra.append(last[:, starts[k]:starts[k+1]])
	
	def count(self, geometry, rays, selector, new_bundle, spectral_attenuations=None):
		self._counted = spectral.is_hyperspectral(rays) and spectral.is_hyperspectral(new_bundle)
		if not self._counted:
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
	splittable = True
	per = 'outgoing'

	def __init__(self):
		super().__init__()
		self.shorthand = 'HyperspectralAttenuator'

	def reset(self):
		"""Clear the memory of hits (best done before a new trace)."""
		self._grids = []
		self._spectra = []
		self._counted = False

	def count(self, geometry, rays, selector, new_bundle, spectral_attenuations=None):
		self._counted = not (spectral_attenuations is None or not spectral.is_hyperspectral(new_bundle))
		if not self._counted:
			return
		self._grids.append(new_bundle.spectral_grid)
		self._spectra.append(spectral_attenuations)

	def split(self, others, starts):
		if not self._counted:
			return
		last = to_numpy(self._spectra[-1]) # kept on the host (rays on the GPU: one copy)
		for k, other in enumerate(others):
			if starts[k+1] > starts[k]:
				other._grids.append(self._grids[-1])
				other._spectra.append(last[:, starts[k]:starts[k+1]])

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

	def up(self):
		up = self._geometry.up()
		return up[:,to_numpy(self._idx)] if N.ndim(up) == 2 else up # per hit for the hits of several surfaces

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

	@staticmethod
	def _side_on_device(optics, hyperspectral):
		"""A side's optics takes rays kept on the GPU, its accountants (if any) recording them as grouped optics do."""
		if isinstance(optics, AccountedOptics):
			return type(optics).__call__ is AccountedOptics.__call__ and all(a.splittable for a in optics.accountants) \
				and getattr(optics._opt, 'on_device_rays', lambda h=False: False)(hyperspectral)
		return getattr(optics, 'on_device_rays', lambda h=False: False)(hyperspectral)

	def on_device_rays(self, hyperspectral=False):
		"""
		True if both sides' optics take rays kept on the GPU (TracerEngine.ray_tracer): the rays of each
		side processed there, the accountants' records on the host.
		"""
		return all(self._side_on_device(o, hyperspectral) for o in (self.OpticsCallable_front, self.OpticsCallable_back))

	@staticmethod
	def _call_side(optics, geometry, rays, selector):
		if xp_of(selector) is N or not isinstance(optics, AccountedOptics):
			return optics(geometry, rays, selector)
		# Rays on the GPU: the optical function there; each accountant counts the hits as for grouped
		# optics (once, on the GPU arrays) and gives its record to the side's accountant (on the host).
		outg = optics._opt(geometry, rays, selector)
		extras = optics_extras(optics._opt, optics.accountants)
		for acc in optics.accountants:
			tmp = type(acc)()
			tmp.count(geometry=geometry, rays=rays, selector=selector, new_bundle=outg,
				**dict((v, extras[v]) for v in acc.extra if v in extras))
			tmp.split([acc], N.r_[0, outg.get_num_rays() if acc.per == 'outgoing' else len(selector)])
		return outg

	def __call__(self, geometry, rays, selector):
		xp = xp_of(selector) # rays kept on the GPU: processed there
		up = xp.asarray(geometry.up())
		d = rays.get_directions(selector)
		proj = xp.around(xp.sum(d*(up[:,None] if up.ndim == 1 else up), axis=0), decimals=6)
		back = proj > 0.
		outg = []
		for side, optics_side in ((back, self.OpticsCallable_back), (~back, self.OpticsCallable_front)):
			if side.any():
				idx = xp.flatnonzero(side)
				outg.append(self._call_side(optics_side, _GeometrySubset(geometry, idx), rays, selector[idx]))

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
no_absorption_accountant = (Refractive, Periodic) # PeriodicBoundary and the other presets included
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
