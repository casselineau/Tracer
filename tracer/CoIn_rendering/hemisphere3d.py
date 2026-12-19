"""
The directions of the absorbed light in 3D, drawn with Coin (pivy): each direction of the
hemisphere above the surface at a distance from the origin equal to its value (W/m2/sr or
radiance), coloured by the value of its bin. z: the surface normal; x: the first mesh
direction (phi 0); y: phi 90 deg. See directional.py and the Analysis tab (qt_panel).
"""
import numpy as N
from pivy import coin

def corner_values(V):
	"""Values (n_theta + 1, n_phi + 1) at the bin corners: means of the bins around each (phi wraps, one at the pole)."""
	nt, nph = V.shape
	Vp = N.c_[V[:, -1:], V, V[:, :1]]
	along = .5*(Vp[:, :-1] + Vp[:, 1:]) # (nt, nph + 1): at the phi edges, along each ring
	C = N.empty((nt + 1, nph + 1))
	C[0] = V[0].mean()
	if nt > 1:
		C[1:-1] = .5*(along[:-1] + along[1:])
	C[-1] = along[-1]
	return C

def hemisphere_mesh(te, pe, Q, points=(36, 72)):
	"""
	The surface r(theta, phi) of the bin values Q (n_theta, n_phi) on the edges te, pe
	(radians): vertices (n, 3), quads (m, 4) and the bin (i, j) of each quad (m, 2). Each bin
	is cut in pieces (about points[0] x points[1] over the hemisphere); radii are bilinear
	between the corner values, so that the surface is continuous.
	"""
	V = N.nan_to_num(N.asarray(Q, dtype=float))
	nt, nph = V.shape
	C = corner_values(V)
	kt = max(1, int(N.ceil(points[0]/float(nt))))
	kp = max(1, int(N.ceil(points[1]/float(nph))))
	tt = N.concatenate([N.linspace(te[i], te[i + 1], kt + 1)[:-1] for i in range(nt)] + [te[-1:]])
	pp = N.concatenate([N.linspace(pe[j], pe[j + 1], kp + 1)[:-1] for j in range(nph)] + [pe[-1:]])
	ui = N.arange(len(tt))/float(kt)
	uj = N.arange(len(pp))/float(kp)
	i0 = N.minimum(N.floor(ui).astype(int), nt - 1)
	j0 = N.minimum(N.floor(uj).astype(int), nph - 1)
	a, b = (ui - i0)[:, None], (uj - j0)[None, :]
	R = ((1 - a)*(1 - b)*C[i0][:, j0] + a*(1 - b)*C[i0 + 1][:, j0] + (1 - a)*b*C[i0][:, j0 + 1]
		+ a*b*C[i0 + 1][:, j0 + 1])
	T, P = N.meshgrid(tt, pp, indexing='ij')
	X = N.stack((R*N.sin(T)*N.cos(P), R*N.sin(T)*N.sin(P), R*N.cos(T)), axis=-1).reshape(-1, 3)
	nr, nc = len(tt), len(pp)
	i, j = N.divmod(N.arange((nr - 1)*(nc - 1)), nc - 1)
	quads = N.c_[i*nc + j, i*nc + j + 1, (i + 1)*nc + j + 1, (i + 1)*nc + j]
	bins = N.c_[N.minimum(i//kt, nt - 1), N.minimum(j//kp, nph - 1)]
	return X, quads, bins

def face_colors(Q, bins, cmap, norm, inside=None):
	"""RGB of each quad: its bin's colour; with inside (n_theta, n_phi) masks, the bins out dimmed, those in tinted."""
	V = N.nan_to_num(N.asarray(Q, dtype=float))
	rgb = cmap(norm(V[bins[:, 0], bins[:, 1]]))[:, :3]
	if inside is not None:
		k = N.asarray(inside)[bins[:, 0], bins[:, 1]]
		rgb[~k] = .45*rgb[~k] + .55*.8
		rgb[k] = .75*rgb[k] + .25*N.r_[1., .55, .1]
	return rgb

def _line(points, rgb, width=1.):
	sep = coin.SoSeparator()
	ds = coin.SoDrawStyle()
	ds.lineWidth = width
	sep.addChild(ds)
	lm = coin.SoLightModel()
	lm.model = coin.SoLightModel.BASE_COLOR
	sep.addChild(lm)
	mat = coin.SoMaterial()
	mat.diffuseColor = tuple(rgb)
	sep.addChild(mat)
	co = coin.SoCoordinate3()
	co.point.setValues(0, len(points), N.asarray(points, dtype=float).tolist())
	sep.addChild(co)
	ls = coin.SoLineSet()
	ls.numVertices.setValue(len(points))
	sep.addChild(ls)
	return sep

FONT = 'DejaVu Sans'

def _label(text, at, rgb=(.15, .15, .15)):
	sep = coin.SoSeparator()
	mat = coin.SoMaterial()
	mat.diffuseColor = tuple(rgb)
	sep.addChild(mat)
	t = coin.SoTranslation()
	t.translation = tuple(float(x) for x in at)
	sep.addChild(t)
	font = coin.SoFont()
	font.name = FONT # Coin's default font has no Greek letters
	font.size = 12.
	sep.addChild(font)
	txt = coin.SoText2()
	txt.string = text
	sep.addChild(txt)
	return sep

def reference_frame(size):
	"""
	Axes (normal, phi 0, phi 90) and the hemisphere of radius size, as a graticule: meridians
	every 30 deg of phi (labelled around the equator) and parallels every 15 deg of theta
	(labelled along the phi -45 deg meridian).
	"""
	sep = coin.SoSeparator()
	ps = coin.SoPickStyle()
	ps.style = coin.SoPickStyle.UNPICKABLE
	sep.addChild(ps)
	a = 1.15*size
	sep.addChild(_line([(0, 0, 0), (0, 0, a)], (.1, .1, .1), 2.))
	sep.addChild(_line([(0, 0, 0), (a, 0, 0)], (.75, .2, .2), 2.))
	sep.addChild(_line([(0, 0, 0), (0, a, 0)], (.2, .55, .2), 2.))
	grey, light = (.55, .55, .55), (.8, .8, .8)
	s = N.linspace(0., 2.*N.pi, 145)
	for t in range(15, 91, 15): # parallels (90: the equator)
		st, ct = N.sin(N.radians(t)), N.cos(N.radians(t))
		sep.addChild(_line(N.c_[size*st*N.cos(s), size*st*N.sin(s), N.full(len(s), size*ct)],
			grey if t in (30, 60, 90) else light))
	h = N.radians(N.linspace(0., 90., 31))
	for p in range(0, 360, 30): # meridians
		cp, sp = N.cos(N.radians(p)), N.sin(N.radians(p))
		sep.addChild(_line(N.c_[size*N.sin(h)*cp, size*N.sin(h)*sp, size*N.cos(h)], grey if p % 90 == 0 else light))
	sep.addChild(_label('normal (\u03b8 0\u00b0)', (0., 0., 1.05*a)))
	sep.addChild(_label('\u03c6 0\u00b0', (1.05*a, 0., 0.), (.6, .1, .1)))
	sep.addChild(_label('\u03c6 90\u00b0', (0., 1.05*a, 0.), (.1, .45, .1)))
	for p in range(30, 360, 30): # phi around the equator (signed, as in the filters)
		if p == 90:
			continue
		q = N.radians(p)
		sep.addChild(_label('\u03c6 %i\u00b0' % (p if p <= 180 else p - 360), (1.06*size*N.cos(q), 1.06*size*N.sin(q), 0.),
			(.35, .35, .35)))
	q = N.radians(-45.)
	for t in range(15, 91, 15): # theta along a meridian
		r = N.radians(t)
		sep.addChild(_label('\u03b8 %i\u00b0' % t, (size*N.sin(r)*N.cos(q), size*N.sin(r)*N.sin(q), size*N.cos(r)), (.3, .3, .5)))
	return sep

def hemisphere_scene(te, pe, Q, cmap, norm, inside=None, shader=None, points=(36, 72)):
	"""
	(SoSeparator, bins): the surface of the values Q with its bin colours, under shader (an
	SoShaderProgram or None), and the reference frame; bins: the bin (i, j) of each face, for
	picking (face index of the SoIndexedFaceSet).
	"""
	X, quads, bins = hemisphere_mesh(te, pe, Q, points)
	rgb = face_colors(Q, bins, cmap, norm, inside)
	root = coin.SoSeparator()
	surf = coin.SoSeparator()
	surf.setName('hemisphere_values')
	if shader is not None:
		surf.addChild(shader)
	sh = coin.SoShapeHints()
	sh.vertexOrdering = coin.SoShapeHintsElement.COUNTERCLOCKWISE
	sh.shapeType = coin.SoShapeHintsElement.UNKNOWN_SHAPE_TYPE
	sh.creaseAngle = .8 # smooth normals: a shape cue
	surf.addChild(sh)
	co = coin.SoCoordinate3()
	co.point.setValues(0, len(X), X.tolist())
	surf.addChild(co)
	mat = coin.SoMaterial()
	mat.diffuseColor.setValues(0, len(rgb), rgb.tolist())
	surf.addChild(mat)
	mb = coin.SoMaterialBinding()
	mb.value = coin.SoMaterialBinding.PER_FACE
	surf.addChild(mb)
	idx = N.c_[quads, N.full(len(quads), -1)].ravel().tolist()
	fs = coin.SoIndexedFaceSet()
	fs.coordIndex.setValues(0, len(idx), idx)
	surf.addChild(fs)
	root.addChild(surf)
	top = float(N.nanmax(N.linalg.norm(X, axis=1))) if len(X) else 1.
	root.addChild(reference_frame(top if top > 0. else 1.))
	return root, bins

def shaded_program(depth):
	"""The explorer's 'shaded' lighting (exact colours face-on, darker edge-on) as an SoShaderProgram."""
	from tracer.CoIn_rendering.interactive import Explorer
	sp = coin.SoShaderProgram()
	vs, fs = coin.SoVertexShader(), coin.SoFragmentShader()
	for obj, src in ((vs, Explorer.SHADED_VERTEX), (fs, Explorer.SHADED_FRAGMENT)):
		obj.sourceType = coin.SoShaderObject.GLSL_PROGRAM
		obj.sourceProgram = src
	d = coin.SoShaderParameter1f()
	d.name = 'depth'
	d.value = float(depth)
	fs.parameter.set1Value(0, d)
	sp.shaderObject.set1Value(0, vs)
	sp.shaderObject.set1Value(1, fs)
	return sp

def picked_bin(picked_point, bins):
	"""The bin (i, j) of a picked point on the surface (SoPickedPoint), or None."""
	if picked_point is None:
		return None
	d = picked_point.getDetail()
	if d is None or not d.isOfType(coin.SoFaceDetail.getClassTypeId()):
		return None
	k = coin.cast(d, 'SoFaceDetail').getFaceIndex()
	return tuple(int(x) for x in bins[k]) if 0 <= k < len(bins) else None
