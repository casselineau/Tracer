"""
Coin3D (pivy) rendering of Tracer scenes and traces.

	r = Renderer(engine)                 # engine traced with ray_tracer(..., tree=True)
	r.show_rays(max_rays=100)            # interactive viewer: geometry and rays
	r.explore(groups={'receiver': [rec]}) # pick surfaces, fluxmaps with colour bar (see interactive)

	r = Renderer(engine, axes=False, background=(1., 1., 1.))
	r.geom(infinite_size=2.)             # scene graph of the geometry
	r.rays(color=(0., 0., 1.), fade=True)
	r.set_camera(position=(3., -4., 2.), target=(0., 0., 0.))
	image = r.screenshot('scene.png', size=(800, 600))

The GUI binding (pivy.sogui: SoQt...) is imported only when a window is needed, so scene
graphs can be built without a display. ray_segments() needs no pivy at all.

Screenshots: Coin's SoOffscreenRenderer needs GLX pbuffers or pixmaps, which some systems lack
(e.g. WSLg, where it crashes the process). The default 'window' method instead opens a viewer
window to get an OpenGL context, renders the scene into it with a separate SoGLRenderAction,
from a callback node, and reads the pixels back with glReadPixels.

Reference:
[1] The Inventor Mentor, Josie Wernecke (https://webdocs.cs.ualberta.ca/~graphics/books/mentor.pdf)
"""
import sys

import logging
import numpy as N
from pivy import coin

__all__ = ['Renderer', 'ray_segments']

def ray_segments(tree, max_rays=None, min_energy=0., escaping_len=.02):
	"""
	Line segments of the rays of a trace.

	Each ray of each tree level gives one segment, from its vertex to the vertex of one of its
	children (its next hit point), or of length escaping_len along its direction if it has no
	children (it left the scene). A ray with several children (e.g. reflected and refracted
	parts, which all start at its hit point) gives one segment. With periodic boundaries the
	zero-energy child, which starts at the hit point, is preferred over the translated one.

	Arguments:
	tree - the RayTree of a trace (TracerEngine.tree).
	max_rays - number of source rays drawn (random subset), with all their descendants.
		None: all.
	min_energy - rays with this energy or less are not drawn (their descendants may be).
	escaping_len - length of the segments of rays that leave the scene.

	Returns a dict of arrays, one entry per segment:
	starts, ends - (n, 3) end points; energy - energy of the ray; level - tree level of the
	ray (0: source); escaping - True for rays that leave the scene.
	"""
	nlev = tree.num_bunds()
	out = dict(starts=[], ends=[], energy=[], level=[], escaping=[])
	shown = None
	for level in range(nlev):
		bund = tree[level]
		v, d, e = bund.get_vertices(), bund.get_directions(), bund.get_energy()
		n = len(e)
		if level == 0:
			shown = N.zeros(n, dtype=bool)
			if max_rays is None or max_rays >= n:
				shown[:] = True
			else:
				shown[N.random.choice(n, int(max_rays), replace=False)] = True

		child = N.full(n, -1)
		if level < nlev - 1:
			nxt = tree[level + 1]
			par = N.asarray(nxt.get_parents(), dtype=int)
			if len(par):
				# Children sorted by parent, zero-energy ones first; keep the first per parent.
				order = N.lexsort((nxt.get_energy() != 0., par))
				uniq, first = N.unique(par[order], return_index=True)
				child[uniq] = order[first]
			ends = N.where(child >= 0, nxt.get_vertices()[:, N.maximum(child, 0)], v + escaping_len*d)
			next_shown = shown[par] if len(par) else N.zeros(0, dtype=bool)
		else:
			ends = v + escaping_len*d
			next_shown = None

		draw = shown & (e > min_energy)
		out['starts'].append(v[:, draw].T)
		out['ends'].append(ends[:, draw].T)
		out['energy'].append(e[draw])
		out['level'].append(N.full(draw.sum(), level))
		out['escaping'].append(child[draw] < 0)
		shown = next_shown

	if not nlev:
		return dict(starts=N.zeros((0, 3)), ends=N.zeros((0, 3)), energy=N.zeros(0),
			level=N.zeros(0, dtype=int), escaping=N.zeros(0, dtype=bool))
	return {k: N.concatenate(a) for k, a in out.items()}

def clip_segments(starts, ends, box):
	"""
	Clip segments to an axis-aligned box (Liang-Barsky).

	Arguments:
	starts, ends - (n, 3) segment end points.
	box - ((xmin, ymin, zmin), (xmax, ymax, zmax)).

	Returns the clipped starts and ends, and a boolean array of the segments kept (those
	with a part inside the box); the clipped arrays only hold the kept segments.
	"""
	lo, hi = N.asarray(box, dtype=float)
	delta = ends - starts
	t0, t1 = N.zeros(len(starts)), N.ones(len(starts))
	with N.errstate(divide='ignore', invalid='ignore'):
		for k in range(3):
			for p, q in ((-delta[:, k], starts[:, k] - lo[k]), (delta[:, k], hi[k] - starts[:, k])):
				r = q/p
				parallel = p == 0.
				t0 = N.where(~parallel & (p < 0.), N.maximum(t0, r), t0)
				t1 = N.where(~parallel & (p > 0.), N.minimum(t1, r), t1)
				t1 = N.where(parallel & (q < 0.), -1., t1) # parallel and outside
	keep = t0 <= t1
	return starts[keep] + t0[keep, None]*delta[keep], starts[keep] + t1[keep, None]*delta[keep], keep

def axes_node(length=1.):
	"""x, y and z axes from the origin, in red, green and blue, with labels at their tips."""
	sep = coin.SoSeparator()
	lm = coin.SoLightModel()
	lm.model = coin.SoLightModel.BASE_COLOR
	sep.addChild(lm)
	ds = coin.SoDrawStyle()
	ds.lineWidth = 3
	sep.addChild(ds)
	for label, axis in (('x', (1., 0., 0.)), ('y', (0., 1., 0.)), ('z', (0., 0., 1.))):
		tip = tuple(length*a for a in axis)
		ax = coin.SoSeparator()
		ma = coin.SoMaterial()
		ma.diffuseColor = axis
		ax.addChild(ma)
		co = coin.SoCoordinate3()
		co.point.setValues(0, 2, [(0., 0., 0.), tip])
		ax.addChild(co)
		ls = coin.SoLineSet()
		ls.numVertices.setValues(0, 1, [2])
		ax.addChild(ls)
		tr = coin.SoTranslation()
		tr.translation = tip
		ax.addChild(tr)
		txt = coin.SoText2()
		txt.string = label
		ax.addChild(txt)
		sep.addChild(ax)
	return sep

# The GUI is initialised once per process.
_gui = {}

def _gui_window():
	from pivy.sogui import SoGui
	if 'window' not in _gui:
		win = SoGui.init(sys.argv[0] if sys.argv and sys.argv[0] else 'Tracer')
		# With PySide2 (shiboken2) installed, pivy first tries to convert the widgets passed to
		# it as PySide2 objects, and prints an error for its own SWIG ones: give it PySide2.
		try:
			import shiboken2
			from PySide2 import QtWidgets
			win = shiboken2.wrapInstance(int(win.this), QtWidgets.QWidget)
		except (ImportError, AttributeError):
			pass
		_gui['window'] = win
	return _gui['window']

def _libgl():
	import ctypes, ctypes.util
	if sys.platform.startswith('win'):
		gl = ctypes.WinDLL('opengl32')
	elif sys.platform == 'darwin':
		gl = ctypes.CDLL('/System/Library/Frameworks/OpenGL.framework/OpenGL')
	else:
		gl = ctypes.CDLL(ctypes.util.find_library('GL') or 'libGL.so.1')
	gl.glClearColor.argtypes = [ctypes.c_float]*4
	return gl

def boundary_boxes(assembly):
	"""Global axis-aligned boxes (n, 2, 3) of the BoundaryBox boundaries of the assembly's objects."""
	boxes = []
	for obj in assembly.get_objects():
		for b in obj.get_boundaries():
			if hasattr(b, '_AABB'):
				boxes.append(N.asarray(b._AABB, dtype=float))
	return N.array(boxes).reshape(-1, 2, 3)

def kd_tree_cells(kd, empty=False):
	"""
	Cells (n, 2, 3) of a KdTree's leaves, rebuilt from its root box and splits, and their tree
	levels; empty: also the leaves without surfaces.
	"""
	boxes, levels = [], []
	stack = [(0, N.ravel(kd.minpoint).astype(float), N.ravel(kd.maxpoint).astype(float), 0)]
	while stack:
		i, lo, hi, level = stack.pop()
		node = kd.nodes[i]
		if node.flag == 3:
			if empty or len(node.surfaces_idxs):
				boxes.append((lo, hi))
				levels.append(level)
			continue
		axis, split = node.flag, node.split
		hi1, lo2 = hi.copy(), lo.copy()
		hi1[axis] = split
		lo2[axis] = split
		stack.append((node.child, lo, hi1, level + 1))
		stack.append((node.child + 1, lo2, hi, level + 1))
	return N.array(boxes, dtype=float).reshape(-1, 2, 3), N.array(levels, dtype=int)

def wire_boxes(boxes, color=None, levels=None, cmap='turbo'):
	"""
	Wireframes of axis-aligned boxes (n, 2, 3), unpickable: one colour, or coloured by levels
	through a colour map. None if there are no boxes.
	"""
	boxes = N.asarray(boxes, dtype=float).reshape(-1, 2, 3)
	if not len(boxes):
		return None
	(x0, y0, z0), (x1, y1, z1) = boxes[:, 0].T, boxes[:, 1].T
	corners = N.stack([N.stack([x, y, z], axis=-1) for x, y, z in ( # 12 edges, 2 ends each
		(x0, y0, z0), (x1, y0, z0), (x1, y0, z0), (x1, y1, z0), (x1, y1, z0), (x0, y1, z0), (x0, y1, z0), (x0, y0, z0),
		(x0, y0, z1), (x1, y0, z1), (x1, y0, z1), (x1, y1, z1), (x1, y1, z1), (x0, y1, z1), (x0, y1, z1), (x0, y0, z1),
		(x0, y0, z0), (x0, y0, z1), (x1, y0, z0), (x1, y0, z1), (x1, y1, z0), (x1, y1, z1), (x0, y1, z0), (x0, y1, z1))],
		axis=1).reshape(-1, 3)
	sep = coin.SoSeparator()
	ps = coin.SoPickStyle()
	ps.style = coin.SoPickStyle.UNPICKABLE
	sep.addChild(ps)
	lm = coin.SoLightModel()
	lm.model = coin.SoLightModel.BASE_COLOR
	sep.addChild(lm)
	mat = coin.SoMaterial()
	if levels is not None:
		import matplotlib
		lv = N.asarray(levels, dtype=float)
		t = (lv - lv.min())/max(lv.max() - lv.min(), 1.)
		rgb = matplotlib.colormaps[cmap](.1 + .8*t)[:, :3]
		mat.diffuseColor.setValues(0, len(rgb), rgb.tolist())
		mb = coin.SoMaterialBinding()
		mb.value = coin.SoMaterialBinding.PER_PART # one colour per box (12 edges each)
		sep.addChild(mat)
		sep.addChild(mb)
	else:
		mat.diffuseColor = tuple(color if color is not None else (0., 0., 0.))
		sep.addChild(mat)
	co = coin.SoCoordinate3()
	co.point.setValues(0, len(corners), corners.tolist())
	sep.addChild(co)
	ls = coin.SoLineSet()
	if levels is not None: # PER_PART colours polylines: one 24-point polyline per box would join
		# edges, so keep 12 segments per box and repeat each colour 12 times.
		rgb12 = N.repeat(rgb, 12, axis=0)
		mat.diffuseColor.setValues(0, len(rgb12), rgb12.tolist())
	ls.numVertices.setValues(0, 12*len(boxes), [2]*(12*len(boxes)))
	sep.addChild(ls)
	return sep

class Renderer(object):
	'''
	Renders a scene and its last trace with Coin3D, in an interactive viewer window or to
	an image.

	Arguments:
	sim - the TracerEngine (its assembly, and its ray tree and minimum energy after a trace
		with tree=True).
	axes - draw the x, y, z axes at the origin.
	axes_length - length of the axes, in scene units.
	background - RGB background colour, components in [0, 1].

	The scene graph is self.r: geom() and rays() add to it, in the order they are called.
	'''
	def __init__(self, sim, axes=True, axes_length=1., background=None):
		self.sim = sim
		# None: light (.9, .9, .8) for show() and screenshots, the sky gradient in explore().
		self._background_given = background is not None
		self.background = tuple(background) if background is not None else (.9, .9, .8)
		self.camera = None
		self.r = coin.SoSeparator()
		if axes:
			self.r.addChild(axes_node(axes_length))

	def geom(self, resolution=None, fluxmap=None, trans=False, vmin=None, vmax=None, bounding_boxes=None,
			light_intensity=.35, infinite_size=None):
		"""
		Add the geometry of the scene to the scene graph.

		Arguments:
		resolution - mesh resolution (None: each geometry's default).
		fluxmap - colour the receiving surfaces by the absorbed flux.
		trans - transparency mode: False, True (fluxmap transparency) or 'quarter'.
		vmin, vmax - fluxmap colour scale limits.
		bounding_boxes - draw the boundary boxes of the objects.
		light_intensity - intensity of each of the six directional lights along the axes.
		infinite_size - side of the square patch drawn for infinite planes (None: not drawn).
		See Surface.get_scene_graph() for details.
		"""
		sep = coin.SoSeparator()
		# Six dimmed lights along the axes (plus the viewer's headlight): at full
		# intensity they saturate every surface to white.
		for d in ((0,0,1), (0,1,0), (1,0,0), (0,0,-1), (0,-1,0), (-1,0,0)):
			li = coin.SoDirectionalLight()
			li.direction = d
			li.intensity = light_intensity
			sep.addChild(li)
		sep.addChild(self.sim._asm.get_scene_graph(resolution, fluxmap, trans, vmin, vmax, bounding_boxes, infinite_size))
		self.r.addChild(sep)
		return sep

	def rays(self, escaping_len=.02, max_rays=None, resolution=None, color='level', line_width=1., fade=False,
			clip=None, transparency=0., style='lines', point_size=3., cmap='plasma', seed=None, parent=None):
		"""
		Add the rays of the last trace to the scene graph. Needs a trace with tree=True.

		Arguments:
		escaping_len - length drawn for rays that leave the scene.
		max_rays - number of source rays drawn (random subset), with their descendants.
		resolution - unused, kept for compatibility.
		color - 'level': red, darker at each tree level; 'energy': colour map cmap over the
			ray energy relative to the highest source ray energy; an RGB tuple: one colour;
			or a function f(starts, ends, energy, level) of the segments' arrays (see
			ray_segments()) returning (n, 3) RGB colours.
		line_width - line width in pixels.
		fade - if True, colours fade towards the background as the ray energy drops,
			relative to the highest source ray energy.
		clip - None, or a box ((xmin, ymin, zmin), (xmax, ymax, zmax)) the segments are
			clipped to.
		transparency - of the rays, in [0, 1].
		style - 'lines': segments; 'points': their end points (ray vertices and hits).
		point_size - size of the points in pixels (style 'points').
		cmap - matplotlib colour map name for color='energy'.
		seed - random seed for the subset of max_rays (None: the global random state), so
			that rebuilt rays are the same subset.
		parent - group node the rays are added to (default: the scene graph self.r).
		"""
		tree = self.sim.tree
		if seed is not None:
			state = N.random.get_state()
			N.random.seed(seed)
		try:
			seg = ray_segments(tree, max_rays, getattr(self.sim, 'minener', 0.), escaping_len)
		finally:
			if seed is not None:
				N.random.set_state(state)
		starts, ends, energy, level = seg['starts'], seg['ends'], seg['energy'], seg['level']
		if clip is not None:
			starts, ends, keep = clip_segments(starts, ends, clip)
			energy, level = energy[keep], level[keep]
		parent = self.r if parent is None else parent
		sep = coin.SoSeparator()
		if not len(starts):
			parent.addChild(sep)
			return sep

		e0 = N.amax(tree[0].get_energy()) if tree.num_bunds() else 1.
		if isinstance(color, str):
			if color == 'level':
				nlev = max(tree.num_bunds(), 1)
				rgb = N.c_[1. - .8*level/nlev, N.zeros(len(level)), N.zeros(len(level))]
			elif color == 'energy':
				import matplotlib
				rgb = matplotlib.colormaps[cmap](N.clip(energy/e0, 0., 1.))[:, :3]
			else:
				raise ValueError("color must be 'level', 'energy', an RGB tuple or a function, not %r" % color)
		elif callable(color):
			rgb = N.asarray(color(starts, ends, energy, level), dtype=float)
		else:
			rgb = N.tile(N.asarray(color, dtype=float), (len(starts), 1))
		if fade:
			f = (.2 + .8*N.clip(energy/e0, 0., 1.))[:, None]
			rgb = f*rgb + (1. - f)*N.asarray(self.background)
			# Strongest rays last, on top.
			order = N.argsort(energy, kind='stable')
			starts, ends, rgb = starts[order], ends[order], rgb[order]
		if style not in ('lines', 'points'):
			raise ValueError("style must be 'lines' or 'points', not %r" % style)

		lm = coin.SoLightModel()
		lm.model = coin.SoLightModel.BASE_COLOR # lines are not lit
		sep.addChild(lm)
		ds = coin.SoDrawStyle()
		ds.style = coin.SoDrawStyle.LINES if style == 'lines' else coin.SoDrawStyle.POINTS
		ds.lineWidth = line_width
		ds.pointSize = point_size
		sep.addChild(ds)
		mat = coin.SoMaterial()
		mat.diffuseColor.setValues(0, len(rgb), rgb.tolist())
		if transparency:
			mat.transparency.setValues(0, len(rgb), [float(transparency)]*len(rgb))
		sep.addChild(mat)
		bind = coin.SoMaterialBinding()
		bind.value = coin.SoMaterialBinding.PER_PART
		sep.addChild(bind)
		co = coin.SoCoordinate3()
		pts = N.stack((starts, ends), axis=1).reshape(-1, 3)
		co.point.setValues(0, len(pts), pts.tolist())
		sep.addChild(co)
		ls = coin.SoLineSet()
		ls.numVertices.setValues(0, len(starts), [2]*len(starts))
		sep.addChild(ls)
		parent.addChild(sep)
		return sep

	def set_camera(self, position, target, up=(0., 0., 1.), height_angle=None, orthographic=False, height=None):
		"""
		Set the camera used by show() and screenshot(). Without it, the whole scene is viewed.

		Arguments:
		position, target - camera position and the point it looks at.
		up - direction shown upwards.
		height_angle - vertical field of view in radians (perspective camera).
		orthographic - use an orthographic camera.
		height - height of the view volume in scene units (orthographic camera).
		"""
		cam = coin.SoOrthographicCamera() if orthographic else coin.SoPerspectiveCamera()
		cam.position = coin.SbVec3f(*map(float, position))
		cam.pointAt(coin.SbVec3f(*map(float, target)), coin.SbVec3f(*map(float, up)))
		dist = float(N.linalg.norm(N.subtract(position, target)))
		cam.nearDistance, cam.farDistance = dist/100., dist*10.
		if orthographic and height is not None:
			cam.height = height
		if not orthographic and height_angle is not None:
			cam.heightAngle = height_angle
		self.camera = cam
		return cam

	def _view_root(self, viewport, headlight=True):
		"""Scene graph with camera and headlight, for an action applied outside a viewer."""
		root = coin.SoSeparator()
		cam = self.camera
		if cam is None:
			cam = coin.SoPerspectiveCamera()
			cam.viewAll(self.r, viewport)
		root.addChild(cam)
		if headlight:
			li = coin.SoDirectionalLight()
			li.direction = cam.orientation.getValue().multVec(coin.SbVec3f(0., 0., -1.))
			root.addChild(li)
		root.addChild(self.r)
		return root

	def show(self, title='Tracer', size=None, explorer=None):
		"""
		Open the scene graph in an interactive examiner viewer (blocks until it is closed).
		explorer - an Explorer (see explorer()) to attach to the viewer's events.
		"""
		from pivy.sogui import SoGui, SoGuiExaminerViewer
		win = _gui_window()
		viewer = SoGuiExaminerViewer(win)
		viewer.setBackgroundColor(coin.SbColor(*self.background))
		root = coin.SoSeparator()
		if self.camera is not None:
			root.addChild(self.camera) # the viewer uses the first camera of the graph
		root.addChild(self.r)
		viewer.setSceneGraph(root)
		if explorer is not None:
			explorer.attach(viewer)
		viewer.setTitle(title)
		if size is not None:
			viewer.setSize(coin.SbVec2s(*map(int, size)))
		viewer.show()
		SoGui.show(win)
		SoGui.mainLoop()

	def screenshot(self, filename=None, size=(800, 600), supersampling=2, method='window', headlight=True,
			timeout=20.):
		"""
		Render the scene graph to an image.

		Arguments:
		filename - if given, the image is saved there (format from the extension).
		size - (width, height) of the image in pixels.
		supersampling - the scene is rendered this many times larger in each direction and
			averaged down, for antialiasing. Line widths are scaled accordingly.
		method - 'window': render in a viewer window and read the pixels back (needs a
			display, works where GLX offscreen contexts do not); 'offscreen': Coin's
			SoOffscreenRenderer (no window, needs GLX pbuffers or pixmaps).
		headlight - add a light shining along the view direction.
		timeout - seconds to wait for the window to reach its size ('window' method).

		Returns the image as a (height, width, 3) array of uint8.
		"""
		ss = max(int(supersampling), 1)
		w, h = int(size[0])*ss, int(size[1])*ss
		vp = coin.SbViewportRegion(w, h)
		root = self._view_root(vp, headlight)

		# Scale the line widths for supersampling, restored afterwards.
		search = coin.SoSearchAction()
		search.setType(coin.SoDrawStyle.getClassTypeId())
		search.setInterest(coin.SoSearchAction.ALL)
		search.apply(self.r)
		styles = [search.getPaths()[k].getTail() for k in range(search.getPaths().getLength())]
		widths = [s.lineWidth.getValue() for s in styles]
		for s, lw in zip(styles, widths):
			s.lineWidth = max(lw, 1.)*ss
		# And the font sizes (text of the overlays, which are drawn from their own node).
		fonts = []
		for node in [self.r] + [e.overlay for e in [getattr(self, 'explorer_state', None)] if e is not None]:
			search.reset()
			search.setType(coin.SoFont.getClassTypeId())
			search.setInterest(coin.SoSearchAction.ALL)
			search.apply(node)
			fonts += [search.getPaths()[k].getTail() for k in range(search.getPaths().getLength())]
		sizes = [f.size.getValue() for f in fonts]
		for f, size in zip(fonts, sizes):
			f.size = size*ss
		try:
			if method == 'window':
				img = self._capture_window(root, w, h, timeout)
			elif method == 'offscreen':
				img = self._capture_offscreen(root, vp, w, h)
			else:
				raise ValueError("method must be 'window' or 'offscreen', not %r" % method)
		finally:
			for s, lw in zip(styles, widths):
				s.lineWidth = lw
			for f, size in zip(fonts, sizes):
				f.size = size

		if ss > 1:
			img = img.reshape(h//ss, ss, w//ss, ss, 3).mean(axis=(1, 3)).round().astype(N.uint8)
		if filename is not None:
			import matplotlib.image
			matplotlib.image.imsave(filename, img)
		return img

	def _render_action(self, vp):
		ra = coin.SoGLRenderAction(vp)
		ra.setTransparencyType(coin.SoGLRenderAction.SORTED_OBJECT_BLEND)
		ra.setSmoothing(True)
		return ra

	def _capture_offscreen(self, root, vp, w, h):
		off = coin.SoOffscreenRenderer(self._render_action(vp))
		off.setViewportRegion(vp)
		off.setComponents(coin.SoOffscreenRenderer.RGB)
		off.setBackgroundColor(coin.SbColor(*self.background))
		if not off.render(root):
			raise RuntimeError('SoOffscreenRenderer failed; try method="window".')
		buf = N.frombuffer(bytes(off.getBuffer()), dtype=N.uint8)
		return buf[:w*h*3].reshape(h, w, 3)[::-1].copy()

	def _capture_window(self, root, w, h, timeout):
		import ctypes
		from pivy.sogui import SoGui, SoGuiExaminerViewer
		GL_VIEWPORT, GL_SCISSOR_TEST, GL_RGB, GL_UNSIGNED_BYTE, GL_PACK_ALIGNMENT = 0x0BA2, 0x0C11, 0x1907, 0x1401, 0x0D05
		GL_COLOR_DEPTH = 0x4000 | 0x0100
		gl = _libgl()
		win = _gui_window()
		if 'viewer' not in _gui:
			_gui['viewer'] = SoGuiExaminerViewer(win)
			_gui['viewer'].setDecoration(False)
		viewer = _gui['viewer']
		state = dict(armed=False, image=None, tries=0)
		action = self._render_action(coin.SbViewportRegion(w, h))

		def draw(userdata, act):
			# Runs while the viewer's OpenGL context is current. The viewer's own scene is
			# only this callback: the real scene is rendered here by a separate action.
			if not act.isOfType(coin.SoGLRenderAction.getClassTypeId()) or not state['armed'] or state['image'] is not None:
				return
			vpix = (ctypes.c_int*4)()
			gl.glGetIntegerv(GL_VIEWPORT, vpix)
			if vpix[2] < w or vpix[3] < h:
				return # window not at its size yet
			gl.glDisable(GL_SCISSOR_TEST)
			gl.glClearColor(*(list(self.background) + [1.]))
			gl.glClear(GL_COLOR_DEPTH)
			action.apply(root)
			buf = (ctypes.c_ubyte*(w*h*3))()
			gl.glPixelStorei(GL_PACK_ALIGNMENT, 1)
			gl.glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, buf)
			state['image'] = N.frombuffer(buf, N.uint8).reshape(h, w, 3)[::-1].copy()

		def poll(userdata, sensor):
			state['armed'] = True
			viewer.render()
			state['tries'] += 1
			if state['image'] is not None or state['tries']*.2 > timeout:
				SoGui.exitMainLoop()
			else:
				state['sensor'] = coin.SoAlarmSensor(poll, None)
				state['sensor'].setTimeFromNow(coin.SbTime(.2))
				state['sensor'].schedule()

		graph = coin.SoSeparator()
		cb = coin.SoCallback()
		cb.setCallback(draw)
		graph.addChild(cb)
		viewer.setSceneGraph(graph)
		viewer.setSize(coin.SbVec2s(w, h))
		viewer.show()
		SoGui.show(win)
		# Wait before the first capture: the window's buffers are resized after its first paints.
		state['sensor'] = coin.SoAlarmSensor(poll, None)
		state['sensor'].setTimeFromNow(coin.SbTime(.5))
		state['sensor'].schedule()
		SoGui.mainLoop()
		SoGui.hide(win)
		viewer.setSceneGraph(coin.SoSeparator())
		if state['image'] is None:
			raise RuntimeError('No image captured within %g s: the window may not fit %i x %i pixels on '
				'the screen (reduce size or supersampling).' % (timeout, w, h))
		return state['image']

	def explorer(self, groups=None, resolution=None, trans=False, vmin=None, vmax=None, rays=False,
			max_rays=None, label='Flux', bounding_boxes=None, light_intensity=.35, infinite_size=None,
			cmap='viridis', lit=None, lighting=None, shading=.4, **ray_kw):
		"""
		Build the scene for interactive exploration, without opening a window (see explore()).
		Adds the geometry (with a registry of the drawn surfaces), optionally the rays (not
		pickable), and the event and overlay nodes. Returns the Explorer.
		"""
		from tracer.CoIn_rendering.interactive import Explorer
		# Rays in their own holder, rebuilt by the Explorer (set_rays()); not pickable.
		holder = coin.SoSwitch()
		holder.whichChild = coin.SO_SWITCH_ALL
		self.r.addChild(holder)
		def build_rays(show, settings):
			holder.removeAllChildren()
			if show:
				sep = self.rays(parent=holder, **settings)
				ps = coin.SoPickStyle()
				ps.style = coin.SoPickStyle.UNPICKABLE
				sep.insertChild(ps, 0)
		registry = []
		sep = coin.SoSeparator()
		for d in ((0,0,1), (0,1,0), (1,0,0), (0,0,-1), (0,-1,0), (-1,0,0)):
			li = coin.SoDirectionalLight()
			li.direction = d
			li.intensity = light_intensity
			sep.addChild(li)
		sep.addChild(self.sim._asm.get_scene_graph(resolution, False, trans, vmin, vmax, bounding_boxes,
			infinite_size, registry=registry))
		self.r.addChild(sep)
		ex = Explorer(registry, groups=groups, vmin=vmin, vmax=vmax, trans=trans, label=label,
			background=self.background, cmap=cmap, lit=lit, scene_root=self.r, resolution=resolution,
			infinite_size=infinite_size, lighting=lighting, shading=shading)
		self.r.insertChild(ex.events, 0)
		self.r.insertChild(ex.background_node, 0) # gradient background, drawn first
		self.r.addChild(ex.overlay_node)
		kd = getattr(self.sim, 'Kd_Tree', None)
		if kd is not None: # only after a trace with accel=True: the tree that was used
			def kd_cells():
				boxes, levels = kd_tree_cells(kd)
				return wire_boxes(boxes, levels=levels)
			ex.add_box_layer('kd', 'Kd-tree cells', kd_cells)
		def background(rgb):
			self.background = tuple(rgb)
			if ex.viewer is not None:
				ex.viewer.setBackgroundColor(coin.SbColor(*rgb))
		ex.hooks['background'] = background
		if not self._background_given: # the explorer's default: the sky gradient
			name, bottom, top = next(b for b in ex.BACKGROUNDS if b[0].startswith('Sky'))
			ex.set_background(bottom, top)
		if getattr(self.sim, 'tree', None) is not None and self.sim.tree.num_bunds():
			ex._rays_builder = build_rays
			ex.n_source_rays = len(self.sim.tree[0].get_energy())
			ray_kw = dict(ray_kw)
			if max_rays is not None:
				ray_kw['max_rays'] = max_rays
			ex.ray_settings.update({k: v for k, v in ray_kw.items() if k in ex.ray_settings})
			if rays:
				ex.set_rays(show=True)
		elif rays:
			raise ValueError('rays=True needs a trace with tree=True')
		self.registry, self.explorer_state = registry, ex
		return ex

	def explore(self, groups=None, resolution=None, trans=False, vmin=None, vmax=None, rays=False,
			max_rays=None, label='Flux', title='Tracer', size=None, panel=True, **kw):
		"""
		Open an interactive viewer to inspect surfaces and their fluxmaps (blocks until closed).

		Tab switches the viewer between viewing (camera) and selection (a thin white fade along
		the window frame). In selection mode a click on a surface shows its information (place in
		the assembly, position and rotation, geometry manager and optics callable with their
		parameters); shift+click adds or removes surfaces; o and a widen the selection to the
		object or assembly. Right-click, in both modes, opens a menu to select the surface, its
		object or assemblies, and to change the mesh and fluxmap resolution and re-render. f
		shows the fluxmap of the selection on one colour scale, with a colour bar that can be
		dragged; [ ] and - = step vmin and vmax, v and V or a click on a limit's label take
		typed values, r resets them; z frames the selection and Z the whole scene; h lists the
		keys. See tracer.CoIn_rendering.interactive.
		Large scenes: meshes are drawn coarser from afar (level of detail, see
		tracer.CoIn_rendering.lod; picks always use the full meshes), and while the camera moves
		transparent surfaces are drawn unsorted, then sorted again once it stops.

		Arguments:
		groups - None or a dict {name: list of Surface, AssembledObject or Assembly}: keys 1
			to 9 select these groups and show their fluxmap.
		resolution, trans, infinite_size, bounding_boxes - as in geom(); trans: False, True
			(fluxmap transparency) or 'quarter'.
		vmin, vmax - colour scale limits of the first fluxmap shown (None: its data range).
		rays - also draw the rays of the last trace (max_rays and other rays() arguments).
		label - title of the colour bar.
		title, size - window title and size (of the 3D view).
		panel - with PySide2: show the side panel at start (View > Explorer panel or p shows
			and hides it). Without PySide2 the viewer opens alone, controlled from the keyboard
			and the overlay menu.
		Other arguments go to explorer(): cmap (colour map name), lighting ('shaded', the
		default: shaded by the view direction, exact fluxmap colours face-on, smooth normals; 'flat': unlit
		fluxmaps; 'lights': the scene lights) and shading (depth of 'shaded', default .4), lit
		(True: 'lights', False: 'flat'), light_intensity, infinite_size, bounding_boxes, and
		rays() arguments.
		Exported results (results.load_results()) open the same way, without what needs the
		simulation (greyed out in the panel).
		Returns the Explorer, whose state (selection, group, vmin, vmax) is kept after closing.
		"""
		ex = self.explorer(groups, resolution, trans, vmin, vmax, rays, max_rays, label, **kw)
		try:
			from tracer.CoIn_rendering.qt_panel import ExplorerWindow
		except ImportError: # no PySide2
			self.show(title=title, size=size, explorer=ex)
		else:
			self.window = ExplorerWindow(self, ex, title=title, size=size, panel=panel)
			self.window.show()
		return ex

	def show_geom(self, resolution=None, fluxmap=False, trans=False, vmin=None, vmax=None, bounding_boxes=None,
			infinite_size=None):
		self.geom(resolution, fluxmap, trans, vmin, vmax, bounding_boxes, infinite_size=infinite_size)
		self.show()

	def show_rays(self, escaping_len=.02, max_rays=None, resolution=None, fluxmap=None, trans=False, vmin=None,
			vmax=None, bounding_boxes=None, only_rays=False, infinite_size=None):
		self.rays(escaping_len, max_rays)
		if not only_rays:
			self.geom(resolution, fluxmap, trans, vmin, vmax, bounding_boxes, infinite_size=infinite_size)
		self.show()
