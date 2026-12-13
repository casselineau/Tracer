"""
Spectra of flux-mapped surfaces, for the results explorer.

Surfaces whose optics record wavelengths (a Spectral accountant: one wavelength per ray, e.g.
ReflectiveSpectralReceiver) or spectra (a Polychromatic accountant: a spectrum per ray) have a
spectrum on every fluxmap cell: the power absorbed in each wavelength band, binned on the cells
as get_fluxmap() bins the total, divided by the cell area (W/m2 per band). A group of cells
has the area-weighted average spectrum: sum(flux*area)/sum(area) in each band.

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
	k_spec = next((i for i, n in enumerate(names) if 'Spectral' in n or 'Polychromatic' in n), None)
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
	if 'Polychromatic' in names[k_spec]:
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

def _at(wls, cum, e):
	"""cum interpolated at wavelength e for each ray (column), constant outside its grid."""
	grid = wls[:, 0]
	if N.allclose(wls, grid[:, None]): # one grid for all rays: interpolated at once
		return _interp_rows(grid, cum, e)
	return N.array([N.interp(e, wls[:, j], cum[:, j]) for j in range(wls.shape[1])])

def _interp_rows(grid, values, e):
	"""Linear interpolation at e of the columns of values (k, n), sampled on grid (k)."""
	if e <= grid[0]:
		return values[0].copy()
	if e >= grid[-1]:
		return values[-1].copy()
	i = int(N.searchsorted(grid, e))
	t = (e - grid[i-1])/(grid[i] - grid[i-1])
	return values[i-1] + t*(values[i] - values[i-1])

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
	return N.array([(_at(wls, cum, b) - _at(wls, cum, a))*frac for a, b in zip(lo, hi)])

def wavelength_range(hits):
	"""Smallest and largest wavelength of the hits, in metres."""
	w = hits['wavelengths']
	return float(N.amin(w))*hits['scale'], float(N.amax(w))*hits['scale']

def cell_spectra(surface, bands, resolution, hits=None):
	"""
	Flux in each band on the cells of each fluxmap of the surface: a list (one per mesh) of
	(cells, bands) arrays in W/m2 per band, in get_fluxmap() order; None without spectral
	data or a fluxmap.
	"""
	hits = spectral_hits(surface) if hits is None else hits
	g = surface.get_geometry_manager()
	if hits is None or not hasattr(g, 'get_fluxmap'):
		return None
	if hasattr(g, 'normal_resolution'):
		resolution = g.normal_resolution(resolution)
	local = surface.global_to_local(hits['positions'])[:3]
	P = band_power(hits, bands)
	per_band = []
	for b in range(len(bands)):
		f = g.get_fluxmap(P[b], local, resolution)
		if not hasattr(f[0], '__len__'):
			f = [f]
		per_band.append([N.ravel(x) for x in f])
	return [N.stack([per_band[b][m] for b in range(len(bands))], axis=-1) for m in range(len(per_band[0]))]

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
		f.write('# Tracer spectrum: %i %s, %i cells on %i surfaces, area %.6g m2\n'
			% (len(spectrum['curves']) if spectrum['what'] == 'surfaces' else spectrum['cells'],
			spectrum['what'], spectrum['cells'], spectrum['surfaces'], spectrum['area']))
		f.write('# values: %s; average: area-weighted over the cells\n' % q)
		f.write(','.join(['lo_%s' % unit, 'hi_%s' % unit, 'center_%s' % unit] + names) + '\n')
		for k in range(len(bands)):
			row = [bands.lo[k]/s, bands.hi[k]/s, bands.centers[k]/s] + [c[k] for c in cols]
			f.write(','.join('%.9g' % v for v in row) + '\n')
