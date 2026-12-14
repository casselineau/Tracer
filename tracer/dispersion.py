"""
Dispersion with polychromatic rays: optics whose ray paths depend on wavelength (refractive indices
from material callables, see optics_callables.Refractive and RoughRefractive).

A polychromatic ray carries a spectrum on a grid (tracer.spectral) along one path. Where the path
depends on wavelength, two unbiased estimators keep the rays polychromatic:

- Smooth (delta) interfaces: wavelength collapse. Each wavelength leaves in its own direction, so
  only one can follow the ray. Node j of the grid is drawn with probability p_j = w_j S_j / E
  (w the trapezoid weights, S the spectrum, E = w.S the energy), and the ray continues with the
  spectrum S_j/p_j at node j and 0 elsewhere. E[S'_k] = S_k at every node and the energy is kept
  exactly. A ray non-zero at a single node keeps it (p_j = 1): once collapsed, a ray follows the
  path of its wavelength at every later dispersive interface.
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

Medium of a polychromatic ray (its ref_index, which the optics use to tell the sides of an
interface): for a collapsed ray, the index of its medium at its wavelength; for other rays, the
index at the first node of the grid (grid refinements keep the grid's range). Rays starting in a
dispersive medium must follow this convention. Monochromatic rays carry the index at their
wavelength, as before.
"""
import numpy as N
from tracer import spectral

def single_node(spectra):
	"""Index of the only non-zero node of each spectrum (n_wl, n), -1 where there are 0 or several."""
	nz = spectra != 0.
	one = N.sum(nz, axis=0) == 1
	return N.where(one, N.argmax(nz, axis=0), -1)

def node_probabilities(spectra, grid):
	"""
	Probabilities c (n_wl, n) of the nodes, proportional to their share of the ray energy w_k S_k.
	Rays without energy get uniform probabilities (their weights are 0 anyway).
	"""
	p = trapezoid(grid)[:,None]*N.clip(spectra, 0., None)
	tot = N.sum(p, axis=0)
	return N.where(tot > 0., p/N.where(tot > 0., tot, 1.), 1./len(grid))

def trapezoid(grid):
	return spectral.trapezoid_weights(grid)

def draw_nodes(c):
	"""One node per ray from the probabilities c (n_wl, n)."""
	cdf = N.cumsum(c, axis=0)
	u = N.random.uniform(size=c.shape[1])*cdf[-1]
	return N.minimum(N.sum(cdf <= u[None,:], axis=0), c.shape[0] - 1)

def collapse(spectra, grid):
	"""
	Wavelength collapse (unbiased): node j drawn with probability w_j S_j / E; the spectrum becomes
	E/w_j at node j, 0 elsewhere. Returns the nodes (n,) and the new spectra (n_wl, n), same dtype.
	"""
	c = node_probabilities(spectra, grid)
	j = draw_nodes(c)
	n = spectra.shape[1]
	E = spectral.integrate(spectra, grid)
	new = N.zeros_like(spectra)
	new[j, N.arange(n)] = E/trapezoid(grid)[j]
	return j, new

def tag_wavelengths(spectra, grid):
	"""Wavelength at which each ray's medium index (ref_index) is given: its node if collapsed, else grid[0]."""
	j = single_node(spectra)
	return N.where(j >= 0, grid[N.maximum(j, 0)], grid[0])

def media(materials, ref_index, spectra, grid):
	"""
	Which of the two materials (0 or 1) each polychromatic ray is in, from its ref_index (either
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
		raise ValueError('Polychromatic rays with a ref_index matching neither material of a dispersive '
			'interface (see tracer.dispersion for the convention in dispersive media): %s'
			% N.unique(ref_index[side == -1])[:5])
	return side

def mono_media(materials, ref_index, wavelengths):
	"""Which material (0 or 1) monochromatic rays are in (as Refractive: material 1 unless material 0 matches)."""
	return N.where(ref_index == materials[0].m(wavelengths), 0, 1)

def tags(materials, side, spectra, grid):
	"""ref_index of polychromatic rays in the materials side (0 or 1), per the convention."""
	lam = tag_wavelengths(spectra, grid)
	m0, m1 = (N.asarray(materials[k].m(lam))*N.ones(len(side)) for k in (0, 1))
	return N.where(side == 0, m0, m1)

def node_indices(materials, side, grid):
	"""Real refractive indices (n_wl, n) of the materials side at the grid nodes."""
	m = N.array([N.real(N.asarray(materials[k].m(grid))*N.ones(len(grid))) for k in (0, 1)]) # (2, n_wl)
	return m[side].T
