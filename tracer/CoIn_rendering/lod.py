"""
Level of detail of the meshes drawn by the interactive explorer.

Surface meshes are grids of points (rows x columns), often much finer than what can be seen
from afar: the walls of Fresnel lens teeth, for instance, are fractions of a millimetre high
and meshed with as many rows as columns. Each mesh drawn for the explorer (see
Surface.get_scene_graph() with a registry) gets coarser versions, kept in a Coin SoLOD node:
along each grid direction separately, every 4th, 16th... row or column is kept, and a
coarser version is drawn from the camera distance where its longest edge, measured along
the surface (so that a closed ring never collapses to a segment), spans about LOD_PIXELS
pixels. The distance is counted from the mesh's centre plus its radius, so that no part of
a large mesh is coarsened too early.

Only drawing changes: picks (clicks, cells) always use the full mesh, through an invisible
copy, and the coarse faces show the colour and transparency of the full face at their
centre (fluxmaps, selection colours), through their material index.

SoLOD measures distances to the camera position, which an orthographic camera does not move
when zooming: set_lod_enabled(False) draws every mesh at full detail (the explorer window does so
in orthographic views).
"""
import numpy as N

LOD_PIXELS = 3.        # longest edge of a coarse level, in pixels, when it starts being drawn
PIXELS_PER_RADIAN = 1200. # of the view: a window about 1000 pixels high with a 45 degree camera
STRIDE_FACTOR = 4      # each coarser level keeps one row (column) in this many
MIN_FACES = 16         # meshes with fewer faces are drawn as they are

_master = {}

def master_switch():
	"""The SoSwitch whose whichChild every mesh's detail switch follows: 0 full, 1 level of detail."""
	from pivy import coin
	if 'node' not in _master:
		sw = coin.SoSwitch()
		sw.whichChild = 1
		sw.ref()
		_master['node'] = sw
	return _master['node']

def set_lod_enabled(on=True):
	master_switch().whichChild = 1 if on else 0

def lod_enabled():
	return master_switch().whichChild.getValue() == 1

def _strides(n, closed=False):
	"""
	Strides along a direction of n points: 1, STRIDE_FACTOR, ... and n - 1 (its two ends
	only). closed (the first and last points are the same, as around a ring): at least 3
	segments are kept, so that the ring does not collapse.
	"""
	out, s = [1], STRIDE_FACTOR
	while s < n - 1:
		out.append(s)
		s *= STRIDE_FACTOR
	if n - 1 > 1:
		out.append(n - 1)
	if closed:
		out = [s for s in out if len(_kept(n, s)) - 1 >= 3] or [1]
	return out

def _closed(P, axis):
	"""True if the grid P (rows, cols, 3) closes on itself along axis (first and last lines equal)."""
	first, last = N.take(P, 0, axis=axis), N.take(P, -1, axis=axis)
	size = N.nanmax(P.reshape(-1, 3), axis=0) - N.nanmin(P.reshape(-1, 3), axis=0)
	gap = N.abs(first - last)
	return bool(N.all(N.isfinite(gap))) and bool(N.all(gap <= 1e-9*max(float(N.max(size)), 1e-300)))

def _kept(n, s):
	idx = N.arange(0, n, s)
	return idx if idx[-1] == n - 1 else N.r_[idx, n - 1]

def _path_lengths(P, axis):
	"""Cumulative length along the grid direction axis of P (rows, cols, 3), NaN points counted as 0."""
	d = N.linalg.norm(N.diff(P, axis=axis), axis=-1)
	d = N.where(N.isfinite(d), d, 0.)
	shape = list(d.shape)
	shape[axis] = 1
	return N.concatenate([N.zeros(shape), N.cumsum(d, axis=axis)], axis=axis)

def _longest(cum, kept, axis):
	"""Longest path between consecutive kept points along axis, over all lines."""
	c = N.take(cum, kept, axis=axis)
	return float(N.max(N.diff(c, axis=axis))) if c.shape[axis] > 1 else 0.

def lod_levels(X, Y, Z, valid, face_ok):
	"""
	Coarse versions of a mesh grid (X, Y, Z: rows x columns; valid: finite points; face_ok:
	drawn faces, flattened). Returns (center, ranges, levels): the mesh's centre, the SoLOD
	switching distances, and per coarse level (points (n, 3), coordIndex list, material index
	of each face: the drawn full face at its centre). ([], [], []) if not worth it.
	"""
	nr, nc = X.shape
	if N.count_nonzero(face_ok) < MIN_FACES:
		return None, [], []
	P = N.stack([N.where(valid, A, N.nan) for A in (X, Y, Z)], axis=-1)
	pts = P[valid]
	lo, hi = pts.min(axis=0), pts.max(axis=0)
	center, radius = (lo + hi)/2., N.linalg.norm(hi - lo)/2.
	scale = PIXELS_PER_RADIAN/LOD_PIXELS
	cum_r, cum_c = _path_lengths(P, 0), _path_lengths(P, 1)
	# distance from which each stride is fine, per direction
	dr = [(s, scale*_longest(cum_r, _kept(nr, s), 0) + radius) for s in _strides(nr, _closed(P, 0))]
	dc = [(s, scale*_longest(cum_c, _kept(nc, s), 1) + radius) for s in _strides(nc, _closed(P, 1))]
	def choose(options, d):
		return max(s for s, t in options if s == 1 or t <= d)
	breaks = sorted(set(t for s, t in dr[1:] + dc[1:]))
	drawn = N.cumsum(face_ok) - 1 # drawn index of each grid face
	ranges, levels, last = [], [], (1, 1)
	for d in breaks:
		sr, sc = choose(dr, d), choose(dc, d)
		if (sr, sc) == last:
			continue
		last = (sr, sc)
		ir, ic = _kept(nr, sr), _kept(nc, sc)
		v = valid[N.ix_(ir, ic)]
		ok = (v[:-1, :-1] & v[:-1, 1:] & v[1:, 1:] & v[1:, :-1]).ravel()
		if not ok.any():
			break
		mr, mc = len(ir), len(ic)
		i, j = N.divmod(N.flatnonzero(ok), mc - 1)
		quads = N.c_[i*mc + j, i*mc + j + 1, (i + 1)*mc + j + 1, (i + 1)*mc + j, N.full(len(i), -1)]
		# the full face at the centre of each coarse face, as a drawn face index
		fr = N.minimum((ir[i] + ir[i + 1])//2, nr - 2)
		fc = N.minimum((ic[j] + ic[j + 1])//2, nc - 2)
		g = fr*(nc - 1) + fc
		mat_index = N.where(face_ok[g], drawn[g], 0)
		Q = N.stack([N.where(v, A[N.ix_(ir, ic)], 0.) for A in (X, Y, Z)], axis=-1).reshape(-1, 3)
		ranges.append(d)
		levels.append((Q, quads.ravel(), mat_index))
	return center, ranges, levels

def build_lod(full_shape, X, Y, Z, valid, face_ok):
	"""
	Nodes to draw a mesh with level of detail, after its coordinates, shape hints, material
	and binding in the mesh's separator. full_shape: its SoIndexedFaceSet. Returns (nodes,
	coarse binding or None, pick shape node): nodes to append in order. Without coarse
	levels: just the full shape.
	"""
	from pivy import coin
	center, ranges, levels = lod_levels(X, Y, Z, valid, face_ok)
	if not levels:
		return [full_shape], None, None
	# picks: the full mesh, not drawn
	pick = coin.SoSeparator()
	ds = coin.SoDrawStyle()
	ds.style = coin.SoDrawStyle.INVISIBLE
	pick.addChild(ds)
	pick.addChild(full_shape)
	# drawing: the full mesh, or the level chosen by the distance; not pickable
	full = coin.SoSeparator()
	ps = coin.SoPickStyle()
	ps.style = coin.SoPickStyle.UNPICKABLE
	full.addChild(ps)
	full.addChild(full_shape)
	lod = coin.SoLOD()
	lod.center = coin.SbVec3f(*center.tolist())
	lod.range.setValues(0, len(ranges), [float(r) for r in ranges])
	lod.addChild(full)
	bind = coin.SoMaterialBinding()
	bind.value = coin.SoMaterialBinding.OVERALL
	for Q, idx, mat_index in levels:
		sep = coin.SoSeparator()
		sep.addChild(ps)
		c = coin.SoCoordinate3()
		c.point.setValues(0, len(Q), Q.tolist())
		sep.addChild(c)
		sep.addChild(bind)
		ifs = coin.SoIndexedFaceSet()
		ifs.coordIndex.setValues(0, len(idx), idx.tolist())
		ifs.materialIndex.setValues(0, len(mat_index), mat_index.tolist())
		sep.addChild(ifs)
		lod.addChild(sep)
	sw = coin.SoSwitch()
	sw.addChild(full)
	sw.addChild(lod)
	sw.whichChild.connectFrom(master_switch().whichChild)
	return [pick, sw], bind, full_shape

def coarse_binding(value):
	"""Binding of the coarse levels for the full mesh's binding value."""
	from pivy import coin
	B = coin.SoMaterialBinding
	return B.PER_FACE_INDEXED if value in (B.PER_FACE, B.PER_FACE_INDEXED) else B.OVERALL
