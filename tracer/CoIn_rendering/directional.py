"""
Directions of the absorbed light on surfaces, for the interactive explorer.

Optics that record the incident directions of their hits (a DirectionAccountant, e.g.
LambertianDirectionalReceiver, ..._spectralDirectionalHyperspectralAbsorberReceiver) let the
explorer show where the absorbed light came from, seen from the surface:

- theta: angle between the direction the light came from and the surface normal (0: normal
  incidence, pi/2: grazing), on whichever side the light hit;
- phi: azimuth of that direction about the normal, from the surface's first mesh direction
  (e.g. the plate's local x, a cylinder's axis or a dish's radius: the direction of the mesh
  rows; counter-clockwise seen from the side that was hit).

The normal at each hit is the one recorded by the optics (a NormalAccountant) when there is
one, else that of the drawn fluxmap cell the hit is in (exact on flat surfaces, the cell's
facet on curved ones). Hits are given to the cell whose centre is nearest.

The hemisphere is binned in equal solid angles: n_theta rings of equal solid angle (equal
steps of cos(theta)) times n_phi sectors. Values per bin:
- 'sr': absorbed flux per steradian, W/m2/sr (E/(A*omega));
- 'radiance': per projected steradian, W/m2/sr (E/(A*omega_projected), omega_projected the
  integral of cos(theta) over the bin), the radiance-like quantity of the incident light
  as it was absorbed.
"""
import numpy as N

def direction_hits(surface):
	"""
	dict(energy (n), positions (3, n) global, directions (3, n) global incident directions,
	normals (3, n) global or None) of a surface whose optics record directions, else None.
	"""
	o = surface.get_optics_manager()
	accs = getattr(o, 'accountants', None)
	if accs is None or not hasattr(o, 'get_all_hits'):
		return None
	names = [type(a).__name__ for a in accs]
	if 'DirectionAccountant' not in names:
		return None
	hits = o.get_all_hits()
	energy = N.asarray(hits[0], dtype=float)
	if not len(energy):
		return None
	def arr(name):
		if name not in names:
			return None
		a = N.asarray(hits[names.index(name)], dtype=float)
		return a if a.shape == (3, len(energy)) else None
	pos, dirs = arr('LocationAccountant'), arr('DirectionAccountant')
	if pos is None or dirs is None:
		return None
	return dict(energy=energy, positions=pos, directions=dirs, normals=arr('NormalAccountant'))

def mesh_frames(points, quads):
	"""
	Unit normals and first mesh directions (tangents) of quads (faces, 4) of points (n, 3):
	Newell normals; tangent along the quad's first edge (corner 0 to 1), made normal to it.
	"""
	V = points[quads]
	W = N.roll(V, -1, axis=1)
	n = N.stack([N.sum((V[..., 1] - W[..., 1])*(V[..., 2] + W[..., 2]), axis=1),
		N.sum((V[..., 2] - W[..., 2])*(V[..., 0] + W[..., 0]), axis=1),
		N.sum((V[..., 0] - W[..., 0])*(V[..., 1] + W[..., 1]), axis=1)], axis=1)
	n /= N.maximum(N.linalg.norm(n, axis=1), 1e-300)[:, None]
	t = (V[:, 1] - V[:, 0]) + (V[:, 2] - V[:, 3]) # the two edges along the first direction
	t -= N.sum(t*n, axis=1)[:, None]*n
	L = N.linalg.norm(t, axis=1)
	# Degenerate first edges (a pole): any direction normal to n.
	bad = L < 1e-12*N.maximum(N.linalg.norm(V[:, 2] - V[:, 0], axis=1), 1e-300)
	if bad.any():
		alt = N.where(N.abs(n[bad, :1]) < .9, [[1., 0., 0.]], [[0., 1., 0.]])
		alt -= N.sum(alt*n[bad], axis=1)[:, None]*n[bad]
		t[bad] = alt
		L[bad] = N.linalg.norm(alt, axis=1)
	return n, t/L[:, None]

def hit_angles(hits, frame, centers, normals, tangents):
	"""
	(theta, phi, face) of each hit: angles (radians) of the direction the light came from,
	in the frame of the nearest drawn face (centers, normals, tangents in the surface's local
	coordinates, frame its global 4x4 transform); hits' own normals when recorded.
	"""
	from scipy.spatial import cKDTree
	R, o = frame[:3, :3], frame[:3, 3]
	local = N.dot(R.T, hits['positions'] - o[:, None]).T
	face = cKDTree(centers).query(local)[1]
	v = -N.dot(R.T, hits['directions']).T # towards where the light came from, local
	v /= N.maximum(N.linalg.norm(v, axis=1), 1e-300)[:, None]
	if hits.get('normals') is not None:
		n = N.dot(R.T, hits['normals']).T
		n /= N.maximum(N.linalg.norm(n, axis=1), 1e-300)[:, None]
		t = tangents[face] - N.sum(tangents[face]*n, axis=1)[:, None]*n
		t /= N.maximum(N.linalg.norm(t, axis=1), 1e-300)[:, None]
	else:
		n, t = normals[face], tangents[face]
	c = N.sum(v*n, axis=1)
	side = N.where(c < 0., -1., 1.) # the side that was hit
	n = n*side[:, None]
	b = N.cross(n, t)
	theta = N.arccos(N.clip(N.abs(c), 0., 1.))
	phi = N.arctan2(N.sum(v*b, axis=1), N.sum(v*t, axis=1))
	return theta, phi, face

def theta_edges(n_theta):
	"""Edges (radians) of n_theta rings of equal solid angle over the hemisphere."""
	return N.arccos(N.clip(1. - N.arange(n_theta + 1)/float(n_theta), 0., 1.))

def phi_edges(n_phi):
	return N.linspace(-N.pi, N.pi, n_phi + 1)

def hemisphere(theta, phi, energy, n_theta=9, n_phi=12):
	"""Energy (n_theta, n_phi) absorbed from each bin of the hemisphere, and the bin edges."""
	te, pe = theta_edges(n_theta), phi_edges(n_phi)
	E, _, _ = N.histogram2d(N.clip(theta, 0., N.pi/2.), N.clip(phi, -N.pi, N.pi), bins=(te, pe), weights=energy)
	return E, te, pe

def bin_solid_angles(te, pe, projected=False):
	"""Solid angles (n_theta, n_phi) of the bins: of the directions, or projected (cos-weighted)."""
	dphi = N.diff(pe)[None, :]
	if projected:
		ring = .5*N.diff(N.sin(te)**2) # integral of cos(theta) sin(theta) dtheta
	else:
		ring = -N.diff(N.cos(te))
	return ring[:, None]*dphi

def to_quantity(E, area, te, pe, quantity='sr'):
	"""Energy per bin (n_theta, n_phi) as W/m2/sr ('sr') or per projected sr ('radiance')."""
	if area <= 0.:
		return N.full(E.shape, N.nan)
	return E/(area*bin_solid_angles(te, pe, quantity == 'radiance'))

QUANTITIES = {'sr': 'W/m²/sr', 'radiance': 'W/m²/sr (projected: radiance)'}

def in_filter(theta, phi, filt):
	"""
	Mask of the hits inside a direction filter (radians): dict(theta=(lo, hi), phi=(lo, hi)
	or None; phi may wrap), or dict(bins=[(theta lo, hi, phi lo, hi)...]) (any of the bins;
	each half-open, closed at the hemisphere's edges, so that adjacent bins share nothing).
	"""
	m = N.ones(len(theta), dtype=bool)
	if filt is None:
		return m
	if 'bins' in filt:
		theta, phi = N.asarray(theta), N.asarray(phi)
		m = N.zeros(len(theta), dtype=bool)
		for t0, t1, p0, p1 in filt['bins']:
			inside = (theta >= t0) & ((theta < t1) | (t1 >= N.pi/2. - 1e-12))
			if p1 - p0 < 2.*N.pi - 1e-12:
				inside &= (phi >= p0) & ((phi < p1) | (p1 >= N.pi - 1e-12))
			m |= inside
		return m
	lo, hi = filt.get('theta', (0., N.pi/2.))
	m &= (theta >= lo) & (theta <= hi)
	if filt.get('phi') is not None:
		a, b = filt['phi']
		if b - a < 2.*N.pi: # from a counter-clockwise to b, across -180/180 deg if b < a
			m &= N.mod(phi - a, 2.*N.pi) <= N.mod(b - a, 2.*N.pi)
	return m

def filter_text(filt):
	if filt is None:
		return 'all directions'
	if 'bins' in filt:
		b = N.degrees(N.asarray(filt['bins']))
		if len(b) == 1:
			t = '\u03b8 %.4g-%.4g\u00b0' % tuple(b[0, :2])
			return t + ('' if b[0, 3] - b[0, 2] >= 360. - 1e-9 else ', \u03c6 %.4g-%.4g\u00b0' % tuple(b[0, 2:]))
		return '%i bins (\u03b8 %.4g-%.4g\u00b0)' % (len(b), b[:, 0].min(), b[:, 1].max())
	lo, hi = N.degrees(filt['theta'])
	t = 'θ %.4g-%.4g°' % (lo, hi)
	if filt.get('phi') is not None:
		a, b = N.degrees(filt['phi'])
		t += ', φ %.4g-%.4g°' % (a, b)
	return t

def write_csv(path, grid):
	"""CSV of a hemisphere grid (Explorer.selection_directions()): one row per bin."""
	from tracer.CoIn_rendering.spectral import _header
	te, pe, Q = grid['theta_edges'], grid['phi_edges'], grid['values']
	with open(path, 'w') as f:
		_header(f, grid)
		f.write('# values: %s; hemisphere bins of equal solid angle; theta from the surface normal, '
			'phi about it from the first mesh direction; directions: %s\n'
			% (QUANTITIES[grid['quantity']], filter_text(grid.get('filter'))))
		f.write('theta_lo_deg,theta_hi_deg,phi_lo_deg,phi_hi_deg,energy_W,value\n')
		for i in range(len(te) - 1):
			for j in range(len(pe) - 1):
				f.write('%.6g,%.6g,%.6g,%.6g,%.9g,%.9g\n' % (N.degrees(te[i]), N.degrees(te[i + 1]),
					N.degrees(pe[j]), N.degrees(pe[j + 1]), grid['energy'][i, j], Q[i, j]))
