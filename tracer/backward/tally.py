"""Scoring of the contributions of backward paths."""
import numpy as N
from tracer import spectral
from tracer.array_module import xp_of, to_numpy, device_copy

class Batch(object):
	"""
	Result of one backward trace (one batch), per sensor bin (or camera pixel).

	Attributes:
	values - estimate per bin, shaped as the sensor bins: the flux (W) for surface sensors, the mean
		radiance (W/m2/sr) for cameras.
	flux - the same as values.
	irradiance - values divided by the bin areas (W/m2, surface sensors).
	radiance - the same as values (cameras).
	spectral - for spectral sensors (spectral_grid given): spectral density of the values at the
		nodes of grid, shape bins + (len(grid),), e.g. W/m for the flux; None otherwise, and
		None for colour-only sensors (color_only=True), which keep xyz only.
	grid - the sensor wavelength grid, or None.
	mode - the backward_trace mode: 'exact' (unbiased estimators only) or 'render' (biased
		visual-only options allowed).
	mean, M2, n - flat per-bin statistics of the n independent samples (paths) of the batch,
		for ray_trace_utils.estimator.Estimator.merge(); mean equals values (flattened).

	Use Estimator.update(batch.values.ravel(), batch.n) for between-batch statistics (the
	reference), or Estimator.merge(batch.mean, batch.M2, batch.n) to also use the statistics
	of the samples within each batch.

	Colour (spectral sensors and cameras), linear in the spectral values, so that batches
	can be averaged and given uncertainties as the values (Estimator.update(batch.rgb.ravel(),
	batch.n)); convert the final mean for display with tracer.backward.color.encode():
	xyz - CIE XYZ per bin, shape bins + (3,), Y the luminance (cd/m2 for radiance images).
	rgb - linear sRGB (D65) per bin, shape bins + (3,), on the scale of Y.
	"""
	def __init__(self, values, bin_areas, mean, M2, n, shape, spectral_values=None, grid=None, xyz_values=None):
		self.values = values.reshape(shape)
		self.flux = self.values
		self.radiance = self.values
		self.irradiance = (values/bin_areas).reshape(shape)
		self.spectral = None if spectral_values is None else spectral_values.reshape(tuple(shape) + (len(grid),))
		self.grid = grid
		self._xyz = None if xyz_values is None else xyz_values.reshape(tuple(shape) + (3,))
		self.mean = mean
		self.M2 = M2
		self.n = n

	@property
	def xyz(self):
		if self._xyz is not None:
			return self._xyz
		from tracer.backward.color import xyz_image
		return xyz_image(self)

	@property
	def rgb(self):
		from tracer.backward.color import xyz_to_rgb
		return xyz_to_rgb(self.xyz)

def _ref_index(rays, selector):
	"""Real refractive index of the medium of the rays selector, None if the rays have none."""
	try:
		n = rays.get_ref_index(selector)
	except KeyError:
		return None
	if n is None:
		return None
	return N.real(n).astype(float)

class Tally(object):
	"""
	Scoring buffer of one backward trace: one running total per sensor sample (path), so
	that the contributions of a path at several bounces are summed before any statistics.

	Arguments:
	bin_of_sample - bin index of each sample (sensor ray), 1D integer array of length N.
	n_bins - number of bins.
	grid - wavelength grid of a spectral sensor (hyperspectral rays): the spectral densities of
		the contributions are also accumulated per bin at these nodes.
	ref_index - refractive index of the medium the sensor rays start in, or None; or a material
		callable (m(wavelengths)) for a sensor in a dispersive medium. Radiance divided by the
		square of the refractive index is what is conserved along rays: an emitter reached in a
		medium of index n contributes its radiance times (n_sensor/n)**2 (e.g. light entering glass
		is concentrated in the narrower refracted cone). Per wavelength node for hyperspectral rays
		when the sensor's medium or the rays' medium is dispersive (see media).
	monochromatic - the rays carry one wavelength each (property wavelengths): emitters score
		their spectral radiance at it, L*s(lambda), and must have a spectrum.
	color - with a grid: accumulate the CIE XYZ of the contributions per bin instead of their
		spectral densities (3 values per bin instead of len(grid)), for colour images. The same
		linear map as color.xyz_image(), applied to each contribution.
	"""
	def __init__(self, bin_of_sample, n_bins, grid=None, ref_index=None, monochromatic=False, color=False):
		self.monochromatic = monochromatic
		from tracer import dispersion
		# medium: the sensor's material callable (dispersive medium), or None
		self.medium = ref_index if dispersion.is_material(ref_index) else None
		self.ref_index = None if ref_index is None else (1. if self.medium is not None else float(ref_index))
		# media: dispersion.Media of the scene's dispersive materials, set by backward_trace (None:
		# the rays' ref_index is their medium's index at every wavelength)
		self.media = None
		self.bin_of_sample = N.asarray(bin_of_sample, dtype=int)
		self.n_bins = int(n_bins)
		self.totals = N.zeros(len(self.bin_of_sample))
		self.direct = None # contributions scored per bin, not per path (light tracing, see caustics)
		self.grid = None if grid is None else N.asarray(grid, dtype=float)
		if color and grid is None:
			raise ValueError('Colour accumulation needs a spectral grid')
		self.spectral = None if grid is None or color else N.zeros((self.n_bins, len(self.grid)))
		self.xyz = None
		if color:
			from tracer.backward.color import cie_xyz, K_M
			self.xyz = N.zeros((self.n_bins, 3))
			# XYZ of a piecewise linear spectral density on grid: trapezoid weights times the
			# colour matching functions at the nodes (as color.xyz_image()).
			self._to_xyz = K_M*spectral.trapezoid_weights(self.grid)[None,:]*cie_xyz(self.grid)

	def score(self, sample_ids, contributions):
		"""Add contributions (W) to the paths sample_ids."""
		if not len(sample_ids):
			return
		xp = xp_of(sample_ids)
		if xp is N:
			self.totals += N.bincount(sample_ids, weights=contributions, minlength=len(self.totals))
			return
		# rays kept on the GPU: summed there, added to totals when the batch is read (_gather)
		add = xp.bincount(sample_ids, weights=contributions, minlength=len(self.totals))
		self._device_totals = add if getattr(self, '_device_totals', None) is None else self._device_totals + add

	def _gather(self):
		"""Scores kept on the GPU added to totals (and spectral or colour bins)."""
		if getattr(self, '_device_totals', None) is not None:
			self.totals += to_numpy(self._device_totals)
			self._device_totals = None
		if getattr(self, '_device_bins', None) is not None:
			(self.xyz if self.xyz is not None else self.spectral)[...] += to_numpy(self._device_bins)
			self._device_bins = None

	def _bin_spectra(self, ids, at_nodes):
		"""Add spectral values at_nodes (len(self.grid), n) of the samples ids to the spectral or colour bins."""
		xp = xp_of(ids, at_nodes)
		if self.xyz is not None:
			at_nodes = xp.dot(device_copy(self, 'to_xyz', self._to_xyz, xp), at_nodes) # (3, n)
		K = at_nodes.shape[0]
		index = device_copy(self, 'bin_of_sample', self.bin_of_sample, xp)[ids]*K + xp.arange(K)[:,None] # (K, n): bin-major
		add = xp.bincount(index.ravel(), weights=at_nodes.ravel(), minlength=self.n_bins*K).reshape(self.n_bins, K)
		if xp is N:
			(self.xyz if self.xyz is not None else self.spectral)[...] += add
		else: # rays kept on the GPU: summed there, added when the batch is read (_gather)
			self._device_bins = add if getattr(self, '_device_bins', None) is None else self._device_bins + add

	def score_emission(self, rays, selector, factor, spectrum=None):
		"""
		Score the rays selector reaching an emitter: their throughput times factor (the radiance,
		possibly with geometric and MIS factors), times the emitter's relative spectrum for
		hyperspectral rays of spectral sensors. factor: per ray, or per node of the rays' grid and
		ray (e.g. a spectral reflectance, for hyperspectral rays).
		"""
		if not len(selector):
			return
		ids = rays.get_sample_id(selector)
		xp = xp_of(ids, selector) # rays kept on the GPU: scored there
		factor = xp.asarray(factor, dtype=float)
		spectral_factor = factor.ndim == 2 # per node of the rays' grid and ray
		if not spectral_factor:
			factor = factor*xp.ones(len(selector))
		g = self.index_factor(rays, selector)
		if g is not None:
			if N.ndim(g) == 2 and not spectral_factor:
				factor, spectral_factor = factor[None,:]*g, True
			else:
				factor = factor*g
		if not spectral.is_hyperspectral(rays):
			if spectral_factor:
				raise ValueError('Spectral factors need hyperspectral rays')
			if self.monochromatic:
				if spectrum is None:
					raise ValueError('A monochromatic sensor (wavelength=) measures spectral densities: '
						'every emitter needs a spectrum')
				wl, s = spectrum
				factor = factor*xp.interp(rays.get_wavelengths(selector), xp.asarray(wl), xp.asarray(s), left=0., right=0.)
			self.score(ids, rays.get_energy(selector)*factor)
			return
		grid = rays.spectral_grid
		contrib = rays.get_spectra(selector)*factor # a new array, modified in place below
		if spectrum is not None:
			# The rays' spectra are throughput densities W*tau(lambda)/band: times band*s(lambda).
			wl, s = spectrum
			new = spectral.merge_grids(grid, wl, within=(grid[0], grid[-1]))
			contrib = spectral.resample(contrib, grid, new)
			grid = new
			band = self.grid[-1] - self.grid[0] if self.grid is not None else grid[-1] - grid[0]
			contrib *= xp.asarray(band*N.interp(grid, wl, s, left=0., right=0.))[:,None]
		# (grey emitter: the radiance is spread as the throughput spectra)
		self.score(ids, spectral.integrate(contrib, grid))
		if self.spectral is not None or self.xyz is not None:
			same = len(grid) == len(self.grid) and N.array_equal(grid, self.grid)
			self._bin_spectra(ids, contrib if same else spectral.resample(contrib, grid, self.grid))

	def index_factor(self, rays, selector):
		"""
		(n_sensor/n)**2 for the rays selector scored where they are (n: their medium's index), None
		if the sensor has no medium or the rays no ref_index. Per node of the rays' grid, shape
		(n_wl, n), for hyperspectral rays when the sensor's medium is dispersive or the scene has
		dispersive media; per ray otherwise.
		"""
		if self.ref_index is None:
			return None
		n = _ref_index(rays, selector)
		if n is None:
			return None
		poly = spectral.is_hyperspectral(rays)
		if poly and (self.medium is not None or self.media is not None):
			grid = rays.spectral_grid
			xp = xp_of(n)
			if self.media is not None:
				nn = self.media.node_indices(rays.get_ref_index(selector), rays.get_spectra(selector), grid)
			else:
				nn = n[None,:]*xp.ones((len(grid), 1))
			ns = xp.asarray(self._sensor_index(grid))[:,None] if self.medium is not None else self.ref_index
			return (ns/nn)**2
		if self.medium is not None:
			if not rays.has_property('wavelengths'):
				raise ValueError('A sensor in a dispersive medium needs monochromatic or hyperspectral rays')
			ns = self._sensor_index(rays.get_wavelengths(selector))
		else:
			ns = self.ref_index
		return (ns/n)**2

	def _sensor_index(self, wavelengths):
		xp = xp_of(wavelengths)
		w = N.atleast_1d(N.asarray(to_numpy(wavelengths), dtype=float))
		return xp.asarray(N.real(N.asarray(self.medium.m(w))*N.ones(len(w))).astype(float))

	def score_bins(self, bins, energy, spectra=None, grid=None):
		"""
		Add contributions straight to bins (light-traced caustics): energy (n,) per contribution, and
		for spectral sensors its spectral density spectra (len(grid), n) on grid.
		"""
		if not len(bins):
			return
		if self.direct is None:
			self.direct = N.zeros(self.n_bins)
		self.direct += N.bincount(bins, weights=energy, minlength=self.n_bins)
		if spectra is None or (self.spectral is None and self.xyz is None):
			return
		same = len(grid) == len(self.grid) and N.array_equal(grid, self.grid)
		at_nodes = spectra if same else spectral.resample(spectra, grid, self.grid)
		target = self.spectral
		if self.xyz is not None:
			at_nodes, target = N.dot(self._to_xyz, at_nodes), self.xyz
		K = at_nodes.shape[0]
		index = N.asarray(bins)*K + N.arange(K)[:,None]
		target += N.bincount(index.ravel(), weights=at_nodes.ravel(), minlength=self.n_bins*K).reshape(self.n_bins, K)

	def batch(self, bin_areas, shape):
		"""
		Per-bin estimates of this batch. Each sample s gives, for each bin b, the independent
		value Y_sb = N*X_s if s is in b (0 otherwise), X_s being its path total: their mean over
		the N samples is the bin value sum(X_s, s in b) and M2 = N**2*sum(X_s**2) - N*value**2.
		"""
		self._gather()
		n = len(self.totals)
		values = N.bincount(self.bin_of_sample, weights=self.totals, minlength=self.n_bins)
		sq = N.bincount(self.bin_of_sample, weights=self.totals**2, minlength=self.n_bins)
		M2 = N.clip(n**2*sq - n*values**2, 0., None)
		if self.direct is not None:
			# light-traced contributions: in the values, not in the per-path statistics (M2)
			values = values + self.direct
		return Batch(values, N.ravel(bin_areas), values.copy(), M2, n, shape, self.spectral, self.grid, self.xyz)
