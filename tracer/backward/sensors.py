"""
Sensors: where backward rays start. A sensor samples the quantity it measures (importance):
- SurfaceSensor: positions on its area (uniform, or weighted by their density: see
  GeometryManager.sample_weighted), directions cosine-weighted over the sensed
  hemisphere, so that each of the N rays starts with the weight w*pi/N (w the area per sample:
  A for uniform positions) and the scores are fluxes in W;
- PinholeCamera, OrthographicCamera: rays through the pixels (jittered in each pixel), each
  starting with the weight 1/spp, so that the scores are the mean radiance seen by each pixel.

A sensor's generate(nee) returns a Start: the backward bundle (with the per-ray property
sample_id, the index of its path), the Tally, the bin areas and shape, and for next-event
estimation at the sensor's own points (surface sensors), vertex0.
"""
import numpy as N
from tracer.ray_bundle import RayBundle
from tracer.array_module import xp_of, to_numpy
from tracer.flat_surface import RectPlateGM, RoundPlateGM
from tracer.cylinder import FiniteCylinder
from tracer.backward._vectors import cosine_hemisphere
from tracer.sources import make_hyperspectral
from tracer import dispersion
from tracer.backward.tally import Tally
from tracer.backward.wrappers import bare_optics

def _bins(geometry, bins):
	"""
	Built-in bin layouts (local coordinates), as the geometries' fluxmaps:
	RectPlateGM (nx, ny) on x, y; RoundPlateGM (nr, nphi) on the radius and the angle from +x;
	FiniteCylinder (nz, nphi) on z and the angle from +x.
	Returns a function of the local points giving their bin index, the bin areas and the shape.
	"""
	n1, n2 = bins
	if type(geometry) is RectPlateGM:
		w, h = geometry.width, geometry.height
		def index(p):
			i = N.clip(((p[0] + w/2.)/w*n1).astype(int), 0, n1 - 1)
			j = N.clip(((p[1] + h/2.)/h*n2).astype(int), 0, n2 - 1)
			return i*n2 + j
		return index, N.full(n1*n2, w*h/(n1*n2)), (n1, n2)
	if type(geometry) is RoundPlateGM:
		Ri = 0. if geometry._Ri is None else geometry._Ri
		Re = geometry._Re
		r_edges = N.linspace(Ri, Re, n1 + 1)
		def index(p):
			r = N.sqrt(p[0]**2 + p[1]**2)
			phi = N.arctan2(p[1], p[0]) % (2.*N.pi)
			i = N.clip(N.searchsorted(r_edges, r, side='right') - 1, 0, n1 - 1)
			j = N.clip((phi/(2.*N.pi)*n2).astype(int), 0, n2 - 1)
			return i*n2 + j
		areas = N.repeat(N.pi*(r_edges[1:]**2 - r_edges[:-1]**2)/n2, n2)
		return index, areas, (n1, n2)
	if type(geometry) is FiniteCylinder:
		hh = geometry._half_h
		a0, a1 = geometry._ang_range
		def index(p):
			i = N.clip(((p[2] + hh)/(2.*hh)*n1).astype(int), 0, n1 - 1)
			phi = N.arctan2(p[1], p[0]) % (2.*N.pi)
			j = N.clip(((phi - a0)/(a1 - a0)*n2).astype(int), 0, n2 - 1)
			return i*n2 + j
		area = geometry.area()
		return index, N.full(n1*n2, area/(n1*n2)), (n1, n2)
	raise ValueError('No built-in bins for %s: give bins as a function (see SurfaceSensor)' % type(geometry).__name__)

class Start(object):
	"""
	What a sensor gives a backward trace.

	bundle - the backward rays (properties sample_id, and bsdf_pdf for next-event estimation).
	tally - their Tally.
	areas, shape - bin areas (ones for cameras) and shape of the bins.
	vertex0 - None, or (rays, points, f_cos, pdf) for next-event estimation at the sensor points:
		rays whose energy is the importance per unit f_cos, and the functions of directions w of
		the importance (relative) and of the density of the sensor's own directions.
	"""
	def __init__(self, bundle, tally, areas, shape, vertex0=None):
		self.bundle, self.tally, self.areas, self.shape, self.vertex0 = bundle, tally, areas, shape, vertex0

def _spectral_options(spectral_grid, wavelength):
	if spectral_grid is not None and wavelength is not None:
		raise ValueError('Give either spectral_grid or wavelength')
	return (None if spectral_grid is None else N.asarray(spectral_grid, dtype=float),
		None if wavelength is None else float(wavelength))

def _color_option(color_only, spectral_grid):
	if color_only and spectral_grid is None:
		raise ValueError('color_only needs a spectral_grid')
	return bool(color_only)

def _medium_options(sensor, medium, ref_index, scat_coeff):
	"""
	Medium of a sensor (tracer.media.Medium, or None): its index and scattering coefficient stand for
	ref_index and scat_coeff if those are not given.
	"""
	sensor.medium = medium
	if medium is not None:
		if ref_index is None:
			ref_index = medium.index
		if scat_coeff is None and medium.scattering is not None:
			scat_coeff = medium.scat_coeff
	sensor.ref_index, sensor.scat_coeff = ref_index, scat_coeff

def _finish(bundle, n, ref_index, spectral_grid, nee, bsdf_pdf, wavelength=None, spectra_dtype=float, scat_coeff=None,
		medium=None):
	"""Common properties of sensor bundles."""
	xp = xp_of(bundle.get_vertices()) # CuPy for rays generated on the GPU
	if wavelength is not None:
		bundle._create_property('wavelengths', xp.full(n, wavelength))
	if ref_index is not None:
		if dispersion.is_material(ref_index): # dispersive medium: the index per the convention
			bundle.set_ref_index(xp.full(n, dispersion.start_tag(ref_index, spectral_grid, wavelength)))
		else:
			bundle.set_ref_index(xp.full(n, float(ref_index)))
	if scat_coeff is not None:
		bundle._create_property('scat_coeff', xp.full(n, float(scat_coeff)))
	if nee:
		bundle._create_property('bsdf_pdf', bsdf_pdf)
	if spectral_grid is not None:
		# Flat throughput spectra: the spectral density of the weight over the sensor band.
		make_hyperspectral(bundle, spectral_grid, N.ones(len(spectral_grid)), spectra_dtype)
	if medium is not None:
		bundle.set_medium(medium)
	return bundle

class SurfaceSensor(object):
	"""
	Measures the flux reaching a surface (or crossing it, for a virtual surface not in the
	scene), on one side, binned on the surface.

	Arguments:
	surface - a Surface; it may be part of the traced scene (e.g. a receiver) or not (a virtual
		aperture; give its location/rotation as for any surface).
	n_rays - number of backward rays per trace (batch).
	bins - None: one bin (the whole surface); (n1, n2): built-in layout for RectPlateGM,
		RoundPlateGM and FiniteCylinder (see _bins); or a function of the local sample points
		(3 by n) returning (bin index array, bin areas array, shape).
	side - 'front': light arriving on the side of the surface normal (local +z for flat
		surfaces, away from the axis or centre for quadrics), 'back': on the other side.
	absorbed - weight the rays with the absorptance of the surface's optics at their direction
		(optics with a reflected_fraction(directions, normals) method): the result is the absorbed
		flux instead of the incident flux.
	ref_index - refractive index of the medium the rays start in (needed by refractive optics), or
		a material callable (m(wavelengths)) for a sensor in a dispersive medium (then with
		spectral_grid or wavelength): the radiance scaling (n_sensor/n)**2 is then per wavelength.
	scat_coeff - scattering coefficient of the medium the rays start in, for scenes with scattering
		media (optics_callables.Scattering): backward_trace gives the rays 0 (a clear medium) if
		it is not set.
	spectral_grid - wavelength grid: hyperspectral rays, and spectral results on this grid
		(see Batch.spectral). Emitters with a spectrum are then weighted by it.
	wavelength - instead of spectral_grid, a single wavelength (m): monochromatic rays (property
		wavelengths, used by wavelength-dependent optics, including dispersive refraction), and
		results that are spectral densities at this wavelength (e.g. W/m for the flux). All the
		emitters then need a spectrum.
	color_only - with spectral_grid: keep only the CIE XYZ per bin (Batch.xyz, Batch.rgb), not the
		spectral densities (Batch.spectral is None). For colour images: 3 values per bin instead of
		len(spectral_grid). Keep the default (False) for spectral (radiative transfer) results.
	spectra_dtype - precision of the rays' spectra (spectral_grid): float (double), or numpy.float32
		to halve the largest arrays of the trace (the scores are accumulated in double precision).
	medium - the medium the rays start in (tracer.media.Medium): the rays are tagged with it, and its
		index and scattering coefficient stand for ref_index and scat_coeff.
	"""
	def __init__(self, surface, n_rays, bins=None, side='front', absorbed=False, ref_index=None, spectral_grid=None,
			wavelength=None, color_only=False, spectra_dtype=float, scat_coeff=None, medium=None):
		if side not in ('front', 'back'):
			raise ValueError("side must be 'front' or 'back'")
		self.surface = surface
		self.n_rays = int(n_rays)
		self.bins = bins
		self.side = side
		self.absorbed = absorbed
		_medium_options(self, medium, ref_index, scat_coeff)
		self.spectral_grid, self.wavelength = _spectral_options(spectral_grid, wavelength)
		self.color_only = _color_option(color_only, self.spectral_grid)
		self.spectra_dtype = spectra_dtype

	def _absorptance(self, dirs, normals):
		if not self.absorbed:
			return 1.
		opt = bare_optics(self.surface.get_optics_manager())
		if not hasattr(opt, 'reflected_fraction'):
			raise ValueError('absorbed=True needs optics with a reflected_fraction(directions, normals) method')
		return 1. - opt.reflected_fraction(-dirs, normals)

	def on_device(self):
		"""True if generate() can make its rays on the GPU (generate(xp=cupy))."""
		return True

	def generate(self, nee=False, xp=N):
		"""
		The sensor's rays, tally and NEE start. xp - cupy: the rays drawn on the GPU (see on_device()),
		for traces keeping their rays there; the tally stays on the host.
		"""
		n = self.n_rays
		g = self.surface.get_geometry_manager()
		frame = self.surface._temp_frame
		g._working_frame = frame # for clips by bounding volume (global)
		local, normals_local, weights = g.sample_weighted(n, xp=xp)
		keep = weights > 0. # weighted samples: the area per sample, 0 off the surface
		local, normals_local, weights = local[:,keep], normals_local[:,keep], weights[keep]
		drawn, n = n, int(keep.sum())
		if self.bins is None:
			index, areas, shape = (lambda p: N.zeros(p.shape[1], dtype=int)), N.array([g.area()]), (1,)
		elif callable(self.bins):
			index = lambda p: self.bins(p)[0]
			_, areas, shape = self.bins(to_numpy(local))
		else:
			index, areas, shape = _bins(g, self.bins)
		bin_of_sample = N.asarray(index(to_numpy(local))) # bins on the host (functions of the user's)
		# Sort samples by bin, so sample ids follow the bins.
		order = N.argsort(bin_of_sample, kind='stable')
		bin_of_sample = bin_of_sample[order]
		order = xp.asarray(order)
		local, normals_local = local[:,order], normals_local[:,order]
		weights = weights[order]

		R, t = xp.asarray(frame[:3,:3]), xp.asarray(frame[:3,3])
		points = xp.dot(R, local) + t[:,None]
		normals = xp.dot(R, normals_local)
		if self.side == 'back':
			normals = -normals
		dirs = cosine_hemisphere(normals)
		energy = weights*N.pi/drawn*self._absorptance(dirs, normals)
		bundle = RayBundle(vertices=points, directions=dirs, energy=energy, sample_id=xp.arange(n))
		_finish(bundle, n, self.ref_index, self.spectral_grid, nee, (dirs*normals).sum(axis=0)/N.pi, self.wavelength, self.spectra_dtype, self.scat_coeff, self.medium)
		tally = Tally(bin_of_sample, N.size(areas), self.spectral_grid, self.ref_index, self.wavelength is not None,
			self.color_only)
		vertex0 = None
		if nee:
			# Importance of a direction w: (A/N)*cos*absorptance, sampled with the density cos/pi.
			unit = RayBundle(vertices=points, directions=dirs, energy=weights/drawn, sample_id=xp.arange(n))
			_finish(unit, n, self.ref_index, self.spectral_grid, False, None, self.wavelength, self.spectra_dtype, self.scat_coeff, self.medium)
			def f_cos(w):
				c = N.sum(w*normals, axis=0)
				return N.where(c > 0., c, 0.)*self._absorptance(w, normals)
			def pdf(w):
				c = N.sum(w*normals, axis=0)
				return N.where(c > 0., c/N.pi, 0.)
			vertex0 = (unit, points, f_cos, pdf)
		return Start(bundle, tally, N.asarray(areas, dtype=float), shape, vertex0)

class PinholeCamera(object):
	"""
	Perspective camera: an image of the radiance seen through each pixel (W/m2/sr), the mean over
	spp jittered rays per pixel. Arguments as Renderer.set_camera:

	position, target - camera position and the point it looks at.
	up - direction shown upwards.
	height_angle - vertical field of view (radians).
	resolution - (width, height) in pixels.
	spp - rays (samples) per pixel.
	ref_index, spectral_grid, wavelength, color_only, spectra_dtype, scat_coeff - as for SurfaceSensor (color_only=True for
		colour renders: Batch.rgb without the per-pixel spectra).
	rows - None (all pixels), or (r0, r1): trace only the pixel rows r0 to r1 - 1 (from the top), the
		others getting 0, so that a large image can be rendered in bands of bounded memory (see
		tracer.backward.render.render, which sets it).
	spp_map - None, or the samples of each pixel, an integer array (height, width) of at least 1
		(adaptive sampling, see tracer.backward.render.render(adaptive=True)): then each pixel's
		samples are weighted 1/spp_map and spp is not used to generate rays. Settable attribute.
	stratified - with spectral_grid: stratified wavelength collapse. At smooth dispersive interfaces
		(see tracer.dispersion) the spp rays of a pixel collapse in different parts of their spectrum:
		ray k of the pixel draws its node from the k-th of spp equal shares of its energy. Each pixel
		then covers the whole spectrum with the rays it already has: less colour noise behind the
		glass, the same number of rays, and the pixel mean stays unbiased. The rays of a pixel are
		then not independent: use between-batch statistics (render(), several batches), not the
		within-batch ones of a single Batch.

	Batch.values (and .radiance) is the image, shape (height, width), first row at the top.
	"""
	orthographic = False

	def __init__(self, position, target, up=(0., 0., 1.), height_angle=N.pi/4., resolution=(64, 48), spp=4,
			ref_index=None, spectral_grid=None, wavelength=None, color_only=False, rows=None, spectra_dtype=float,
			scat_coeff=None, stratified=False, medium=None):
		if stratified and spectral_grid is None:
			raise ValueError('stratified needs a spectral_grid')
		self.stratified = bool(stratified)
		self.position = N.asarray(position, dtype=float)
		self.target = N.asarray(target, dtype=float)
		self.up = N.asarray(up, dtype=float)
		self.height_angle = height_angle
		self.resolution = tuple(int(r) for r in resolution)
		self.spp = int(spp)
		_medium_options(self, medium, ref_index, scat_coeff)
		self.spectral_grid, self.wavelength = _spectral_options(spectral_grid, wavelength)
		self.color_only = _color_option(color_only, self.spectral_grid)
		self.spectra_dtype = spectra_dtype
		self.rows = rows
		self.spp_map = None

	def _samples(self, r0, r1):
		"""Pixel of each sample of rows r0 to r1 - 1, its index in the pixel, and the pixel's sample count."""
		W, H = self.resolution
		pix = N.arange(r0*W, r1*W)
		if self.spp_map is None:
			counts = N.full(len(pix), self.spp)
		else:
			counts = N.asarray(self.spp_map, dtype=int).reshape(H, W)[r0:r1].ravel()
			if (counts < 1).any():
				raise ValueError('spp_map: at least one sample per pixel')
		pixel = N.repeat(pix, counts)
		k = N.arange(len(pixel)) - N.repeat(N.cumsum(counts) - counts, counts)
		return pixel, k, N.repeat(counts, counts)

	def _frame(self):
		f = self.target - self.position
		f /= N.sqrt(N.sum(f**2))
		r = N.cross(f, self.up)
		norm = N.sqrt(N.sum(r**2))
		if norm < 1e-12:
			raise ValueError('up must not be parallel to the viewing direction')
		r /= norm
		return f, r, N.cross(r, f)

	def _image_plane(self):
		"""Half width and height of the image at unit distance (or in scene units)."""
		W, H = self.resolution
		hh = N.tan(self.height_angle/2.)
		return hh*W/H, hh

	def _rays(self, x, y, f, r, u):
		hw, hh = self._image_plane()
		d = f[:,None] + (x*hw)*r[:,None] + (y*hh)*u[:,None]
		d /= N.sqrt(N.sum(d**2, axis=0))
		return N.tile(self.position[:,None], (1, d.shape[1])), d

	def generate(self, nee=False):
		W, H = self.resolution
		n_pix = W*H
		r0, r1 = (0, H) if self.rows is None else (max(0, int(self.rows[0])), min(H, int(self.rows[1])))
		pixel, k, count = self._samples(r0, r1) # pixel index i*W + j, row i from the top
		n = len(pixel)
		i, j = N.divmod(pixel, W)
		from tracer import qmc
		if self.spp_map is not None:
			qmc.samples(pixel, k) # rendering: the pixel and rank of each sample (sample_id below)
		with qmc.rays(N.arange(n), qmc.CAMERA): # rendering: quasi-random positions in the pixels
			uv = qmc.uniform2(n)
		x = (j + (N.random.uniform(size=n) if uv is None else uv[0]))/W*2. - 1.
		y = 1. - (i + (N.random.uniform(size=n) if uv is None else uv[1]))/H*2.
		f, r, u = self._frame()
		vertices, dirs = self._rays(x, y, f, r, u)
		bundle = RayBundle(vertices=vertices, directions=dirs, energy=1./count, sample_id=N.arange(n))
		_finish(bundle, n, self.ref_index, self.spectral_grid, nee, N.full(n, N.inf), self.wavelength, self.spectra_dtype, self.scat_coeff, self.medium)
		if self.stratified:
			# rank of each ray within its pixel: the strata of the wavelength collapse (dispersion.collapse)
			bundle._create_property('stratum', k)
			bundle._create_property('n_strata', count)
		tally = Tally(pixel, n_pix, self.spectral_grid, self.ref_index, self.wavelength is not None, self.color_only)
		return Start(bundle, tally, N.ones(n_pix), (H, W))

class OrthographicCamera(PinholeCamera):
	"""
	Orthographic camera: parallel rays along the viewing direction from an image rectangle of
	height `height` (scene units) centred on position. Other arguments as PinholeCamera.
	"""
	orthographic = True

	def __init__(self, position, target, height, up=(0., 0., 1.), resolution=(64, 48), spp=4,
			ref_index=None, spectral_grid=None, wavelength=None, color_only=False, rows=None, spectra_dtype=float,
			scat_coeff=None, stratified=False, medium=None):
		PinholeCamera.__init__(self, position, target, up, None, resolution, spp, ref_index, spectral_grid, wavelength,
			color_only, rows, spectra_dtype, scat_coeff, stratified, medium)
		self.height = float(height)

	def _rays(self, x, y, f, r, u):
		W, H = self.resolution
		hh = self.height/2.
		hw = hh*W/H
		vertices = self.position[:,None] + (x*hw)*r[:,None] + (y*hh)*u[:,None]
		return vertices, N.tile(f[:,None], (1, len(x)))

def save_image(image, filename, exposure=None, gamma=2.2):
	"""
	Save an image as a picture (format from the extension): a (height, width) radiance image in
	grey levels, or a (height, width, 3) display colour image (e.g. from
	tracer.backward.color.srgb(xyz_image(batch))), saved as it is.

	exposure - radiance shown as white (default: the 99.5th percentile of the image).
	gamma - display gamma of grey images.
	"""
	import matplotlib.pyplot as plt
	image = N.asarray(image, dtype=float)
	if image.ndim == 3:
		plt.imsave(filename, N.clip(image, 0., 1.))
		return
	if exposure is None:
		exposure = N.percentile(image, 99.5)
		exposure = exposure if exposure > 0. else 1.
	plt.imsave(filename, N.clip(image/exposure, 0., 1.)**(1./gamma), cmap='gray', vmin=0., vmax=1.)
