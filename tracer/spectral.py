"""
Hyperspectral rays: each ray carries a spectrum instead of a single wavelength.

Model:
- A hyperspectral RayBundle has one wavelength grid for all its rays, the bundle attribute
  ``spectral_grid`` (1D, increasing), and a per-ray property ``spectra`` of shape
  (len(spectral_grid), n_rays): the spectral power of each ray at the grid nodes.
- Spectra are piecewise linear in wavelength between the grid nodes, and the ray energy is their
  integral over the grid (see integrate()).
- Refining the grid (adding nodes) and interpolating linearly gives exactly the same piecewise
  linear spectra, so the energy is unchanged: grids can be refined on the fly, e.g. when an optics
  whose property is tabulated on its own wavelengths is met (see refine()), or when bundles with
  different grids are concatenated.
- Hyperspectral rays share one path: at non-dispersive optics only the spectral power changes at
  each interaction. Dispersive optics (refractive indices depending on wavelength) collapse the
  rays to one wavelength (smooth interfaces) or weight each node for a shared sampled direction
  (rough interfaces): see tracer.dispersion.
"""
import numpy as N
from tracer.array_module import xp_of

def is_hyperspectral(bundle):
	"""True if the bundle carries spectra on a spectral grid."""
	return getattr(bundle, 'spectral_grid', None) is not None and bundle.has_property('spectra')

def merge_grids(*grids, within=None, rtol=1e-9):
	"""
	Sorted union of wavelength grids.

	Arguments:
	grids - 1D arrays of wavelengths.
	within - optional (lmin, lmax): nodes outside this range are dropped (a bundle has no energy
		outside its grid's range, so finer nodes there are useless).
	rtol - nodes closer than rtol times the grid span are merged (avoids tiny intervals from
		rounding differences).
	"""
	g = N.unique(N.concatenate([N.ravel(N.asarray(x, dtype=float)) for x in grids]))
	if within is not None:
		lo, hi = within
		g = g[(g >= lo) & (g <= hi)]
	if len(g) > 1:
		tol = rtol*(g[-1] - g[0])
		g = g[N.r_[True, N.diff(g) > tol]]
	return g

def resample(spectra, grid, new_grid):
	"""
	Spectra (n_wl, n_rays) given on grid, linearly interpolated at new_grid. Exact (no change in
	the piecewise linear spectra) when new_grid contains grid and spans the same range. Outside
	the range of grid the spectra are zero.
	"""
	xp = xp_of(spectra) # spectra on the GPU: resampled there (grids on the host)
	spectra = xp.asarray(spectra, dtype=float)
	grid, new_grid = N.asarray(grid, dtype=float), N.asarray(new_grid, dtype=float)
	if len(grid) == len(new_grid) and N.all(grid == new_grid):
		return spectra
	# Linear interpolation of all rays at once: locate each new node between two old nodes.
	idx = N.clip(N.searchsorted(grid, new_grid, side='right') - 1, 0, len(grid) - 2)
	x0, x1 = grid[idx], grid[idx + 1]
	w = xp.asarray(((new_grid - x0)/(x1 - x0))[:, None])
	idx = xp.asarray(idx)
	out = (1. - w)*spectra[idx] + w*spectra[idx + 1]
	outside = N.flatnonzero((new_grid < grid[0]) | (new_grid > grid[-1]))
	if len(outside):
		out[xp.asarray(outside)] = 0.
	return out

def trapezoid_weights(grid):
	"""Weights w of the nodes such that the integral of a piecewise linear spectrum is w.spectrum."""
	grid = N.asarray(grid, dtype=float)
	w = N.zeros(len(grid))
	dx = N.diff(grid)/2.
	w[:-1] += dx
	w[1:] += dx
	return w

def integrate(spectra, grid):
	"""Energy of each ray: integral of its piecewise linear spectrum over the grid."""
	xp = xp_of(spectra)
	return xp.dot(xp.asarray(trapezoid_weights(grid)), spectra)

def common_grid(bundles):
	"""
	Merged grid of hyperspectral bundles (None if none is hyperspectral), see union_grid().
	"""
	grids = [b.spectral_grid for b in bundles if getattr(b, 'spectral_grid', None) is not None]
	return union_grid(grids) if grids else None

def union_grid(grids):
	"""
	Merged grid of wavelength grids spanning the same range. Raises ValueError if their ranges
	differ: the spectra would have to be extended with zeros, which is not piecewise linear
	between the grids' ranges.
	"""
	lo, hi = grids[0][0], grids[0][-1]
	tol = 1e-9*(hi - lo)
	for g in grids[1:]:
		if abs(g[0] - lo) > tol or abs(g[-1] - hi) > tol:
			raise ValueError('Hyperspectral bundles with different wavelength ranges ([%g, %g] and [%g, %g]) '
				'cannot be joined; give them a common grid.' % (lo, hi, g[0], g[-1]))
	return merge_grids(*grids, within=(lo, hi))

def refine(bundle, wavelengths):
	"""
	Add the given wavelengths (e.g. those an optics property is tabulated on) to the grid of a
	hyperspectral bundle, within its range, and resample its spectra in place. Lossless.

	Returns the bundle's (new) grid.
	"""
	grid = bundle.spectral_grid
	new = merge_grids(grid, wavelengths, within=(grid[0], grid[-1]))
	if len(new) != len(grid) or N.any(new != grid):
		bundle.set_spectra(resample(bundle.get_spectra(), grid, new))
		bundle.spectral_grid = new
	return bundle.spectral_grid
