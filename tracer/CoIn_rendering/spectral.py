"""
Spectra of flux-mapped surfaces, for the results explorer.

Surfaces whose optics record wavelengths (a Spectral accountant: one wavelength per ray, e.g.
ReflectiveSpectralReceiver) or spectra (a HyperspectralAbsorber accountant: a spectrum per ray, see tracer.spectral) have a
spectrum on every fluxmap cell: the power absorbed in each wavelength band, binned on the cells
as get_fluxmap() bins the total, divided by the cell area (W/m2 per band). A group of cells
has the area-weighted average spectrum: sum(flux*area)/sum(area) in each band.

Polychromatic spectra are piecewise linear between their wavelength nodes, and binning on
cells is linear: the spectrum of a cell (sum over its hits of energy * s(wl) / integral(s),
over its area) is piecewise linear on the rays' nodes, and is computed there exactly
(cell_node_spectra()), with no wavelength bins; band integrals of it are exact too. With one
wavelength per ray, the only estimate is a histogram over wavelength bands.

Wavelengths are in metres in Tracer (see ray_trace_utils.electromagnetics.Planck); data in
nm or um are recognised by their magnitude (data_scale()).
"""
import re
import numpy as N

WL_UNITS = {'nm': 1e-9, 'um': 1e-6, 'm': 1.}
UNIT_TEXT = {'nm': 'nm', 'um': 'µm', 'm': 'm'}
QUANTITIES = ('density', 'band') # W/m2/<wavelength unit>, W/m2 per band

def data_scale(wavelengths):
	"""Metres per unit of wavelength values: 1 (metres), 1e-6 (um) or 1e-9 (nm)."""
	w = N.asarray(wavelengths, dtype=float)
	w = w[N.isfinite(w) & (w > 0.)]
	if not len(w):
		return 1.
	m = float(N.median(w))
	return 1. if m < 1e-3 else 1e-6 if m < 50. else 1e-9

def parse_numbers(text):
	"""
	Numbers of text: separated by commas, semicolons or spaces; start:stop:step expands to
	start, start + step, ... up to stop included (within rounding).
	"""
	out = []
	for tok in re.split(r'[,;\s]+', text.strip()):
		if not tok:
			continue
		if ':' in tok:
			parts = [float(p) for p in tok.split(':')]
			if len(parts) != 3 or parts[2] <= 0. or parts[1] < parts[0]:
				raise ValueError('range %r: start:stop:step with step > 0 and stop >= start' % tok)
			a, b, step = parts
			n = int(N.floor((b - a)/step + 1e-9))
			out.extend(a + step*N.arange(n + 1))
			if b - (a + n*step) > 1e-9*max(abs(b), 1.):
				out.append(b)
		else:
			out.append(float(tok))
	return out

class Bands(object):
	"""
	Wavelength bands: lo and hi edges in metres. mode 'bands': contiguous bands between the
	sorted edges; 'values': bands of width centred on each value.
	"""
	def __init__(self, lo, hi, mode='bands', text='', unit='nm', width=None):
		self.lo, self.hi = N.asarray(lo, dtype=float), N.asarray(hi, dtype=float)
		self.mode, self.text, self.unit, self.width = mode, text, unit, width

	@classmethod
	def parse(cls, text, mode='bands', unit='nm', width=10.):
		"""
		text in unit ('nm', 'um' or 'm'): band edges (mode 'bands', at least two) or wavelength
		values (mode 'values', each the centre of a band of width, in unit).
		"""
		scale = WL_UNITS[unit]
		v = N.array(parse_numbers(text), dtype=float)
		if mode == 'bands':
			v = N.unique(v)
			if len(v) < 2:
				raise ValueError('at least two band edges')
			lo, hi = v[:-1], v[1:]
		elif mode == 'values':
			if not len(v):
				raise ValueError('no wavelength')
			if not width or width <= 0.:
				raise ValueError('the band width must be positive')
			v = N.unique(v)
			lo, hi = v - width/2., v + width/2.
		else:
			raise ValueError('mode: bands or values')
		if (lo < 0.).any():
			raise ValueError('negative wavelength')
		return cls(lo*scale, hi*scale, mode, text, unit, width)

	@classmethod
	def even(cls, lo, hi, n=20, unit='nm'):
		"""About n equal bands covering lo to hi (metres), the step the nearest round number in unit (1, 2, 2.5 or 5 times a power of ten)."""
		scale = WL_UNITS[unit]
		a, b = lo/scale, hi/scale
		step = (b - a)/n
		if step > 0.:
			mag = 10.**N.floor(N.log10(step))
			step = mag*min((1., 2., 2.5, 5., 10.), key=lambda f: abs(N.log(f*mag/step)))
		else:
			step = 1.
		a = N.floor(a/step)*step
		b = N.ceil(b/step)*step
		text = '%g:%g:%g' % (a, b, step)
		return cls.parse(text, 'bands', unit)

	def __len__(self):
		return len(self.lo)

	@property
	def centers(self):
		return (self.lo + self.hi)/2.

	@property
	def widths(self):
		return self.hi - self.lo

	def key(self):
		return (tuple(self.lo), tuple(self.hi))

	def label(self, k, unit=None):
		unit = unit or self.unit
		s = WL_UNITS[unit]
		return '%g-%g %s' % (self.lo[k]/s, self.hi[k]/s, UNIT_TEXT[unit])

def spectral_hits(surface):
	"""
	The spectral record of a surface's optics, or None: dict(kind='spectral' or
	'polychromatic', energy (n), positions (3, n) global, wavelengths (n) or (k, n), spectra
	None or (k, n), scale: metres per wavelength unit of the data).
	"""
	o = surface.get_optics_manager()
	accs = getattr(o, 'accountants', None)
	if accs is None or not hasattr(o, 'get_all_hits'):
		return None
	names = [type(a).__name__ for a in accs]
	k_spec = next((i for i, n in enumerate(names) if 'Spectral' in n or 'HyperspectralAbsorption' in n), None)
	if k_spec is None:
		return None
	hits = o.get_all_hits()
	energy = N.asarray(hits[0], dtype=float)
	if not len(energy):
		return None
	xyz = next((h for h in hits[1:] if not isinstance(h, tuple) and N.ndim(h) == 2 and N.shape(h)[0] == 3), None)
	if xyz is None:
		return None
	data = hits[k_spec]
	if 'HyperspectralAbsorption' in names[k_spec]: # (grid, absorbed spectral power per hit)
		wls, spectra = (N.asarray(d, dtype=float) for d in data)
		if wls.ndim == 1:
			wls = N.tile(wls[:, None], (1, len(energy)))
		return dict(kind='polychromatic', energy=energy, positions=N.asarray(xyz, dtype=float), wavelengths=wls,
			spectra=spectra, scale=data_scale(wls[:, 0]))
	wl = N.asarray(data, dtype=float)
	if wl.shape != energy.shape:
		return None
	return dict(kind='spectral', energy=energy, positions=N.asarray(xyz, dtype=float), wavelengths=wl, spectra=None,
		scale=data_scale(wl))

def _cumulative(wls, spectra):
	"""Running trapezoid integral (k, n) of spectra over wls, 0 at the first wavelength."""
	inc = (spectra[1:] + spectra[:-1])/2.*N.diff(wls, axis=0)
	return N.vstack((N.zeros((1, wls.shape[1])), N.cumsum(inc, axis=0)))

def _at(wls, spectra, cum, e):
	"""
	Integral of each ray's piecewise-linear spectrum from its first wavelength to e (exact:
	the last part, inside a segment, is a trapezoid to the interpolated value at e).
	"""
	if N.allclose(wls, wls[:, :1]): # one grid for all rays: at once
		return _partial(wls[:, 0], spectra, cum, e)
	return N.array([_partial(wls[:, j], spectra[:, j:j+1], cum[:, j:j+1], e)[0] for j in range(wls.shape[1])])

def _partial(grid, spectra, cum, e):
	if e <= grid[0]:
		return N.zeros(spectra.shape[1])
	if e >= grid[-1]:
		return cum[-1].copy()
	i = int(N.searchsorted(grid, e, side='right'))
	g0 = grid[i-1]
	t = (e - g0)/(grid[i] - g0)
	s0 = spectra[i-1]
	se = s0 + t*(spectra[i] - s0)
	return cum[i-1] + (e - g0)*(s0 + se)/2.

def band_power(hits, bands):
	"""
	Power of each hit in each band (len(bands), n). One wavelength per ray: the ray's energy
	in the band holding it. A spectrum per ray: the energy split as the spectrum's integral
	over each band (a spectrum without integral puts nothing in any band).
	"""
	e = hits['energy']
	lo, hi = bands.lo/hits['scale'], bands.hi/hits['scale']
	if hits['kind'] == 'spectral':
		wl = hits['wavelengths']
		return N.where((wl[None] >= lo[:, None]) & (wl[None] < hi[:, None]), e[None], 0.)
	wls, spectra = hits['wavelengths'], hits['spectra']
	cum = _cumulative(wls, spectra)
	total = cum[-1]
	frac = N.divide(e, total, out=N.zeros_like(e), where=total != 0.)
	return N.array([(_at(wls, spectra, cum, b) - _at(wls, spectra, cum, a))*frac for a, b in zip(lo, hi)])

def wavelength_range(hits):
	"""Smallest and largest wavelength of the hits, in metres."""
	w = hits['wavelengths']
	return float(N.amin(w))*hits['scale'], float(N.amax(w))*hits['scale']

def _binned(surface, hits, W, resolution):
	"""Each row of weights W (k, n) binned on the surface's fluxmap cells: a list (one per mesh) of (cells, k)."""
	g = surface.get_geometry_manager()
	if hasattr(g, 'normal_resolution'):
		resolution = g.normal_resolution(resolution)
	local = surface.global_to_local(hits['positions'])[:3]
	rows = []
	for w in W:
		f = g.get_fluxmap(w, local, resolution)
		if not hasattr(f[0], '__len__'):
			f = [f]
		rows.append([N.ravel(x) for x in f])
	return [N.stack([rows[b][m] for b in range(len(W))], axis=-1) for m in range(len(rows[0]))]

def cell_spectra(surface, bands, resolution, hits=None):
	"""
	Flux in each band on the cells of each fluxmap of the surface: a list (one per mesh) of
	(cells, bands) arrays in W/m2 per band, in get_fluxmap() order; None without spectral
	data or a fluxmap.
	"""
	hits = spectral_hits(surface) if hits is None else hits
	if hits is None or not hasattr(surface.get_geometry_manager(), 'get_fluxmap'):
		return None
	return _binned(surface, hits, band_power(hits, bands), resolution)

# Grids of piecewise-linear functions that may jump: wavelengths x (increasing, a jump
# repeated: once for the value just below it, side -1, once for just above, side +1) and
# their sides (0 where the function is continuous). A spectrum is 0 outside its nodes, so
# sums of spectra on different grids jump where one of them starts or ends.

def union_nodes(grids):
	"""
	(x, sides) holding every node of grids, a list of (x, sides), with a jump wherever one
	of them starts, ends or jumps inside the others' range: functions on the grids keep
	their exact values there (see evaluate()).
	"""
	x0, s0 = grids[0]
	if all(len(x) == len(x0) and N.array_equal(x, x0) and N.array_equal(s, s0) for x, s in grids):
		return N.asarray(x0, dtype=float), N.asarray(s0, dtype=int)
	allx = N.unique(N.concatenate([x for x, s in grids]))
	lo, hi = allx[0], allx[-1]
	breaks = set()
	for x, s in grids:
		breaks.update((float(x[0]), float(x[-1])))
		breaks.update(float(v) for v in N.asarray(x)[N.asarray(s) != 0])
	breaks.discard(float(lo))
	breaks.discard(float(hi))
	U, S = [], []
	for u in allx:
		if float(u) in breaks:
			U += [u, u]
			S += [-1, 1]
		else:
			U.append(u)
			S.append(0)
	return N.array(U), N.array(S, dtype=int)

def evaluate(x, sides, values, U, U_sides):
	"""
	Rows of values (..., len(x)), piecewise linear on the grid (x, sides) and 0 outside it,
	at the points U on the sides U_sides (the limit from below for -1, from above for +1).
	"""
	x = N.asarray(x, dtype=float)
	V = N.atleast_2d(values)
	out = N.zeros((V.shape[0], len(U)))
	for j, (u, su) in enumerate(zip(U, U_sides)):
		a = int(N.searchsorted(x, u, side='left'))
		b = int(N.searchsorted(x, u, side='right'))
		if a < b: # on nodes of x: below or above if repeated, else the node (0 just outside the ends)
			if (a == 0 and su < 0) or (b == len(x) and su > 0):
				continue
			out[:, j] = V[:, a] if su < 0 or b - a == 1 else V[:, b - 1]
		elif 0 < a < len(x):
			t = (u - x[a-1])/(x[a] - x[a-1])
			out[:, j] = V[:, a-1] + t*(V[:, a] - V[:, a-1])
	return out

def node_grid(hits):
	"""
	The wavelength nodes (metres) of polychromatic hits, as (x, sides) (see union_nodes()):
	their common grid, or the union of their grids.
	"""
	wls = hits['wavelengths']*hits['scale']
	if N.allclose(wls, wls[:, :1], rtol=1e-12, atol=0.):
		return wls[:, 0].copy(), N.zeros(len(wls), dtype=int)
	grids = {}
	for j in range(wls.shape[1]):
		grids.setdefault(wls[:, j].tobytes(), wls[:, j])
	z = N.zeros(len(wls), dtype=int)
	return union_nodes([(g, z) for g in grids.values()])

def node_density(hits, grid):
	"""
	Spectral power density (W per metre of wavelength) of each polychromatic hit on grid
	(x, sides) (k, n): energy * s(wl) / integral(s), s piecewise linear between the ray's
	nodes and 0 outside them.
	"""
	scale = hits['scale']
	wls, spectra, e = hits['wavelengths']*scale, hits['spectra'], hits['energy']
	total = _cumulative(wls, spectra)[-1]
	frac = N.divide(e, total, out=N.zeros_like(e), where=total != 0.)
	U, S = grid
	if N.allclose(wls, wls[:, :1], rtol=1e-12, atol=0.) and len(U) == len(wls) and N.allclose(U, wls[:, 0]):
		return spectra*frac[None]
	z = N.zeros(len(wls), dtype=int)
	cols = {}
	out = N.empty((len(U), len(e)))
	for j in range(len(e)):
		key = wls[:, j].tobytes()
		if key not in cols:
			cols[key] = [j]
		else:
			cols[key].append(j)
	for key, js in cols.items():
		out[:, js] = evaluate(wls[:, js[0]], z, spectra[:, js].T, U, S).T*frac[js][None]
	return out

def integrate(x, values):
	"""Integral of rows of piecewise-linear values over the grid x (repeated nodes add nothing)."""
	return N.trapezoid(values, x, axis=-1)

def cell_node_spectra(surface, resolution, hits=None):
	"""
	Exact spectra of the fluxmap cells of a surface with polychromatic hits: (grid (x in
	metres, sides; see union_nodes()), a list (one per mesh) of (cells, nodes) arrays in W/m2
	per metre of wavelength), piecewise linear between the nodes; None without polychromatic
	data or a fluxmap.
	"""
	hits = spectral_hits(surface) if hits is None else hits
	if hits is None or hits['kind'] != 'polychromatic' or not hasattr(surface.get_geometry_manager(), 'get_fluxmap'):
		return None
	grid = node_grid(hits)
	return grid, _binned(surface, hits, node_density(hits, grid), resolution)

def hit_mean_wavelengths(hits):
	"""
	Mean wavelength (metres) of each hit: its wavelength (one per ray), or for polychromatic
	hits integral(wl*s)/integral(s), exact for s piecewise linear (NaN where integral(s) = 0).
	"""
	scale = hits['scale']
	if hits['kind'] != 'polychromatic':
		return hits['wavelengths']*scale
	x, s = hits['wavelengths']*scale, hits['spectra']
	x0, x1, s0, s1 = x[:-1], x[1:], s[:-1], s[1:]
	# Per segment: integral of x*s = (x1 - x0)/6*(x0*(2 s0 + s1) + x1*(s0 + 2 s1)).
	first = N.sum((x1 - x0)/6.*(x0*(2.*s0 + s1) + x1*(s0 + 2.*s1)), axis=0)
	zeroth = N.sum((x1 - x0)/2.*(s0 + s1), axis=0)
	return N.divide(first, zeroth, out=N.full_like(first, N.nan), where=zeroth != 0.)

def cell_mean_wavelengths(surface, resolution, hits=None):
	"""
	Flux-weighted mean wavelength (metres) of the fluxmap cells of a surface: a list (one per
	mesh) of arrays, NaN on cells without flux; None without spectral data or a fluxmap.
	"""
	hits = spectral_hits(surface) if hits is None else hits
	if hits is None or not hasattr(surface.get_geometry_manager(), 'get_fluxmap'):
		return None
	lam = hit_mean_wavelengths(hits)
	e = N.where(N.isfinite(lam), hits['energy'], 0.)
	cells = _binned(surface, hits, N.vstack((e*N.nan_to_num(lam), e)), resolution)
	return [N.divide(c[:, 0], c[:, 1], out=N.full(len(c), N.nan), where=c[:, 1] != 0.) for c in cells]

def photopic(wavelengths):
	"""
	CIE 1924 photopic luminous efficiency V at wavelengths (metres), from the Gaussian
	approximation V = 1.019 exp(-285.4 (wl[um] - 0.559)^2) (within a few % of the table in
	the visible; to weigh bands, not for photometry).
	"""
	um = N.asarray(wavelengths, dtype=float)*1e6
	return 1.019*N.exp(-285.4*(um - .559)**2)

# Weightings of band values (see band_weights()).
WEIGHTINGS = {'uniform': 'Uniform', 'photopic': 'Photopic V(\u03bb)', 'custom': 'Custom...'}

def band_weights(bands, weighting='uniform', custom=None, unit='nm'):
	"""
	Weights of the bands: 'uniform' (1 each), 'photopic' (V at the band centres) or 'custom':
	custom is a list of one weight per band, a text of them ('1, 0.5, ...'), or the path of a
	CSV file of two columns, wavelength (in unit) and weight, interpolated at the band centres
	(0 outside it).
	"""
	n = len(bands)
	if weighting == 'uniform':
		return N.ones(n)
	if weighting == 'photopic':
		return photopic(bands.centers)
	if weighting != 'custom':
		raise ValueError('weighting is one of %s, not %r' % (', '.join(WEIGHTINGS), weighting))
	if isinstance(custom, str):
		import os
		if os.path.isfile(custom.strip()):
			d = N.genfromtxt(custom.strip(), delimiter=',', comments='#', invalid_raise=False)
			d = d[N.all(N.isfinite(d[:, :2]), axis=1)] if d.ndim == 2 else N.zeros((0, 2))
			if len(d) < 2:
				raise ValueError('%s: no two columns of numbers (wavelength, weight)' % custom)
			order = N.argsort(d[:, 0])
			return N.interp(bands.centers/WL_UNITS[unit], d[order, 0], d[order, 1], left=0., right=0.)
		custom = parse_numbers(custom)
	w = N.asarray(custom, dtype=float).ravel()
	if len(w) != n:
		raise ValueError('%i weights for %i bands' % (len(w), n))
	return w

def weighted_average(flux, weights):
	"""Weighted average over the bands (last axis) of flux (cells, bands)."""
	weights = N.asarray(weights, dtype=float)
	if weights.sum() == 0.:
		raise ValueError('the weights add up to 0')
	return N.dot(flux, weights)/weights.sum()

def cell_areas(surface, resolution):
	"""Exact areas of the fluxmap cells (a list, one array per mesh), or None if the geometry does not give them."""
	g = surface.get_geometry_manager()
	if not hasattr(g, 'cell_areas'):
		return None
	if hasattr(g, 'normal_resolution'):
		resolution = g.normal_resolution(resolution)
	a = g.cell_areas(resolution)
	return [N.ravel(a)] if not hasattr(a[0], '__len__') else [N.ravel(x) for x in a]

def quad_areas(X, Y, Z):
	"""Areas of the quads of a mesh of points (rows x columns): half the cross product of the diagonals."""
	P = N.stack((X, Y, Z), axis=-1)
	d1 = P[1:, 1:] - P[:-1, :-1]
	d2 = P[:-1, 1:] - P[1:, :-1]
	return (N.linalg.norm(N.cross(d1, d2), axis=-1)/2.).ravel()

def average(flux, areas):
	"""Area-weighted average of flux (cells, bands) over the cells."""
	areas = N.asarray(areas, dtype=float)
	A = areas.sum()
	if A <= 0.:
		return N.full(N.shape(flux)[-1], N.nan)
	return N.dot(areas, flux)/A

def to_quantity(flux, bands, quantity, unit):
	"""flux per band (W/m2) as 'band' (unchanged) or 'density' (divided by the band widths in unit)."""
	if quantity == 'band':
		return flux
	return flux/(bands.widths/WL_UNITS[unit])

def quantity_label(quantity, unit):
	if quantity == 'band':
		return 'Band flux (W/m²)'
	return 'Spectral flux (W/m²/%s)' % UNIT_TEXT[unit]

def write_csv(path, spectrum, quantity='density', unit='nm'):
	if spectrum.get('native'):
		return _write_node_csv(path, spectrum, unit)
	return _write_band_csv(path, spectrum, quantity, unit)

def _header(f, spectrum):
	f.write('# Tracer spectrum: %i cells on %i surfaces, area %.6g m2, %.6g W\n'
		% (spectrum['cells'], spectrum['surfaces'], spectrum['area'], spectrum['total']))

def _write_node_csv(path, spectrum, unit):
	"""Exact polychromatic spectra: one row per wavelength node, piecewise linear between rows."""
	s = WL_UNITS[unit]
	names = ['average'] + [name.replace(',', ' ') for name, c in spectrum['curves']]
	cols = [spectrum['average']] + [c for name, c in spectrum['curves']]
	with open(path, 'w') as f:
		_header(f, spectrum)
		f.write('# values: %s at the wavelength nodes of the spectra, linear between them (a repeated '
			'wavelength: the value just below, then just above); average: area-weighted over the cells\n'
			% quantity_label('density', unit))
		f.write(','.join(['wavelength_%s' % unit] + names) + '\n')
		for k, w in enumerate(spectrum['grid']):
			f.write(','.join('%.9g' % v for v in [w/s] + [c[k]*s for c in cols]) + '\n')

def _write_band_csv(path, spectrum, quantity, unit):
	"""
	Write a selection spectrum (Explorer.selection_spectrum()) as CSV: comment lines (#) with
	what was selected, then one row per band: its edges and centre in unit, the average and
	one column per surface, in quantity ('density' or 'band').
	"""
	bands = spectrum['bands']
	s = WL_UNITS[unit]
	q = quantity_label(quantity, unit)
	cols = [to_quantity(spectrum['average'], bands, quantity, unit)] + \
		[to_quantity(c, bands, quantity, unit) for name, c in spectrum['curves']]
	names = ['average'] + [name.replace(',', ' ') for name, c in spectrum['curves']]
	with open(path, 'w') as f:
		_header(f, spectrum)
		f.write('# values: %s%s; average: area-weighted over the cells\n' % (q,
			', histogram of the ray wavelengths' if spectrum.get('kind') == 'spectral' else
			', exact integrals of the piecewise-linear spectra'))
		f.write(','.join(['lo_%s' % unit, 'hi_%s' % unit, 'center_%s' % unit] + names) + '\n')
		for k in range(len(bands)):
			row = [bands.lo[k]/s, bands.hi[k]/s, bands.centers[k]/s] + [c[k] for c in cols]
			f.write(','.join('%.9g' % v for v in row) + '\n')
