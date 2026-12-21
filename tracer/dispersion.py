"""
Dispersion with hyperspectral rays: optics whose ray paths depend on wavelength (refractive indices
from material callables, see optics_callables.Refractive and RoughRefractive).

A hyperspectral ray carries a spectrum on a grid (tracer.spectral) along one path. Where the path
depends on wavelength, two unbiased estimators keep the rays hyperspectral:

- Smooth (delta) interfaces: wavelength collapse. Each wavelength leaves in its own direction, so
  only one can follow the ray. Node j of the grid is drawn with probability p_j = w_j S_j / E
  (w the trapezoid weights, S the spectrum, E = w.S the energy), and the ray continues with the
  spectrum S_j/p_j at node j and 0 elsewhere. E[S'_k] = S_k at every node and the energy is kept
  exactly. A ray non-zero at a single node keeps it (p_j = 1): once collapsed, a ray follows the
  path of its wavelength at every later dispersive interface. With a stratified camera
  (PinholeCamera(stratified=True)), the rays of a pixel draw their nodes in different shares of
  their energy (strata()), so that each pixel covers the whole spectrum.
- Rough interfaces: proxy sampling with a mixture proxy. One direction is sampled for the whole
  spectrum, with the index of a node drawn with probability c_k = w_k S_k / E, and node k is
  weighted f_k |cos| / p_mix with p_mix = sum_m c_m p_m: the one-sample balance heuristic over the
  wavelengths (spectral multiple importance sampling). Weights are bounded by f_k |cos| / (c_k p_k).
  A collapsed ray (c a single node) is sampled exactly for its wavelength.

Dispersion is resolved at the grid nodes: a collapsed ray follows the path of its node's wavelength.
If the grid is refined during the trace (optics tabulated on other wavelengths, see
spectral.refine), a collapsed spectrum is interpolated onto the new nodes like any spectrum, and a
later collapse may pick one of them: give the rays a grid containing those wavelengths to keep the
paths exactly per node.

Medium of a hyperspectral ray (its ref_index, which the optics use to tell the sides of an
interface): for a collapsed ray, the index of its medium at its wavelength; for other rays, the
index at the first node of the grid (grid refinements keep the grid's range). Rays starting in a
dispersive medium must follow this convention. Monochromatic rays carry the index at their
wavelength, as before.
"""
import numpy as N
from tracer import spectral
from tracer.array_module import xp_of, to_numpy

def single_node(spectra):
	"""Index of the only non-zero node of each spectrum (n_wl, n), -1 where there are 0 or several."""
	xp = xp_of(spectra)
	nz = spectra != 0.
	one = xp.sum(nz, axis=0) == 1
	return xp.where(one, xp.argmax(nz, axis=0), -1)

def node_probabilities(spectra, grid):
	"""
	Probabilities c (n_wl, n) of the nodes, proportional to their share of the ray energy w_k S_k.
	Rays without energy get uniform probabilities (their weights are 0 anyway).
	"""
	xp = xp_of(spectra)
	p = xp.asarray(trapezoid(grid))[:,None]*xp.clip(spectra, 0., None)
	tot = xp.sum(p, axis=0)
	return xp.where(tot > 0., p/xp.where(tot > 0., tot, 1.), 1./len(grid))

def trapezoid(grid):
	return spectral.trapezoid_weights(grid)

def draw_nodes(c, u=None):
	"""
	One node per ray from the probabilities c (n_wl, n), by inverse CDF of the uniform numbers u in
	[0, 1) (drawn if None; given for stratified draws).
	"""
	xp = xp_of(c)
	cdf = xp.cumsum(c, axis=0)
	if u is None:
		u = xp.random.uniform(size=c.shape[1])
	u = u*cdf[-1]
	return xp.minimum(xp.sum(cdf <= u[None,:], axis=0), c.shape[0] - 1)

def collapse(spectra, grid, u=None):
	"""
	Wavelength collapse (unbiased): node j drawn with probability w_j S_j / E; the spectrum becomes
	E/w_j at node j, 0 elsewhere. Returns the nodes (n,) and the new spectra (n_wl, n), same dtype.
	u - None, or the uniform numbers in [0, 1) of the draws (see strata()).
	"""
	c = node_probabilities(spectra, grid)
	j = draw_nodes(c, u)
	n = spectra.shape[1]
	xp = xp_of(spectra)
	E = spectral.integrate(spectra, grid)
	new = xp.zeros_like(spectra)
	new[j, xp.arange(n)] = (E/xp.asarray(trapezoid(grid))[j]).astype(new.dtype, copy=False)
	return j, new

def strata(rays, selector):
	"""
	Uniform numbers of the collapse draws of the rays selector: stratified, (k + U)/K, for rays of
	a stratified camera (properties stratum k and n_strata K: ray k of a pixel's K rays draws from
	the k-th of K equal shares of its energy, so that the pixel's rays cover the whole spectrum);
	None (independent draws) otherwise. The pixel mean stays unbiased: the K rays of a pixel are
	identically distributed up to their collapse (independent jitter) and take every stratum once,
	so their sum has the expectation of K independent draws.
	"""
	if not rays.has_property('stratum') or rays.get_stratum() is None:
		return None
	k = rays.get_stratum(selector)
	K = rays.get_n_strata(selector)
	return (k + xp_of(k).random.uniform(size=len(k)))/K

def tag_wavelengths(spectra, grid):
	"""Wavelength at which each ray's medium index (ref_index) is given: its node if collapsed, else grid[0]."""
	j = single_node(spectra)
	xp = xp_of(j)
	return xp.where(j >= 0, xp.asarray(grid)[xp.maximum(j, 0)], float(grid[0]))

def media(materials, ref_index, spectra, grid):
	"""
	Which of the two materials (0 or 1) each hyperspectral ray is in, from its ref_index (either
	convention: at its own node or at grid[0]). Raises ValueError for rays in neither.
	"""
	n = len(ref_index)
	lam = tag_wavelengths(spectra, grid)
	side = N.full(n, -1)
	for lam_t in (lam, N.full(n, grid[0])):
		for k in (0, 1):
			m = N.asarray(materials[k].m(lam_t))*N.ones(n)
			side = N.where((side == -1) & N.isclose(ref_index, m, rtol=1e-12, atol=0.), k, side)
	if N.any(side == -1):
		raise ValueError('Hyperspectral rays with a ref_index matching neither material of a dispersive '
			'interface (see tracer.dispersion for the convention in dispersive media): %s'
			% N.unique(ref_index[side == -1])[:5])
	return side

def mono_media(materials, ref_index, wavelengths):
	"""Which material (0 or 1) monochromatic rays are in (as Refractive: material 1 unless material 0 matches)."""
	return N.where(ref_index == materials[0].m(wavelengths), 0, 1)

def tags(materials, side, spectra, grid):
	"""ref_index of hyperspectral rays in the materials side (0 or 1), per the convention."""
	xp = xp_of(spectra)
	lam = to_numpy(tag_wavelengths(spectra, grid)) # materials on the host
	m0, m1 = (xp.asarray(N.asarray(materials[k].m(lam))*N.ones(len(side))) for k in (0, 1))
	return xp.where(xp.asarray(side) == 0, m0, m1)

def node_indices(materials, side, grid):
	"""Real refractive indices (n_wl, n) of the materials side at the grid nodes."""
	m = N.array([N.real(N.asarray(materials[k].m(grid))*N.ones(len(grid))) for k in (0, 1)]) # (2, n_wl)
	return xp_of(side).asarray(m)[side].T

def is_material(medium):
	"""A material callable (an object with m(wavelengths)), as opposed to a scalar refractive index."""
	return hasattr(medium, 'm') and callable(medium.m)

def start_tag(medium, grid=None, wavelength=None):
	"""
	ref_index of rays starting in medium (a scalar index or a material callable): the material's
	index at the rays' wavelength, or for hyperspectral rays (grid) at grid[0], per the convention.
	"""
	if not is_material(medium):
		return medium
	if wavelength is not None:
		return complex(N.asarray(medium.m(N.atleast_1d(float(wavelength))))[0])
	if grid is None:
		raise ValueError('Rays starting in a dispersive medium need a wavelength or a spectral grid')
	return complex(N.asarray(medium.m(N.atleast_1d(float(grid[0]))))[0])

class Media(object):
	"""
	Refractive index per node of the medium hyperspectral rays are in, from their ref_index: the
	dispersive materials of a scene are recognised by their index at the rays' tag wavelength (see
	the convention above); any other ref_index is a non-dispersive medium, the same at every node.

	materials - the material callables of the scene's dispersive optics.
	"""
	def __init__(self, materials):
		seen, self.materials = set(), []
		for m in materials:
			if id(m) not in seen:
				seen.add(id(m))
				self.materials.append(m)
		self._grid = None

	def _table(self, grid):
		if self._grid is None or len(self._grid) != len(grid) or N.any(self._grid != grid):
			self._grid = N.array(grid, dtype=float)
			self._m = N.array([N.asarray(m.m(self._grid))*N.ones(len(self._grid)) for m in self.materials],
				dtype=complex).reshape(len(self.materials), len(self._grid))
		return self._m

	def node_indices(self, ref_index, spectra, grid):
		"""Real refractive indices (n_wl, n) of the rays' media at the grid nodes."""
		xp = xp_of(ref_index, spectra) # rays on the GPU: there (the table of indices from the host)
		ref_index = xp.asarray(ref_index)
		n = len(ref_index)
		out = ref_index.real.astype(float)[None,:]*xp.ones((len(grid), 1))
		if not self.materials or not n:
			return out
		m = xp.asarray(self._table(grid)) # (n_mat, n_wl)
		j = single_node(spectra)
		found = xp.zeros(n, dtype=bool)
		for nodes in (xp.maximum(j, 0), xp.zeros(n, dtype=int)): # either convention, as media()
			for k in range(len(self.materials)):
				match = ~found & xp.isclose(ref_index, m[k, nodes], rtol=1e-12, atol=0.)
				if match.any():
					out[:, match] = m[k].real[:,None]
					found |= match
		return out
