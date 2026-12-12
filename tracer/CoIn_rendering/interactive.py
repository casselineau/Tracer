"""
Interactive exploration of a scene in the Coin3D viewer: surface picking with information,
and fluxmaps of a surface or a group of surfaces on one colour scale, with a colour bar and
limits changed from the keyboard. Opened by Renderer.explore().

In the examiner viewer, Esc switches between orbiting (mouse moves the camera) and selecting
(mouse and keys go to the scene). In selection mode:

	click           select the surface under the pointer and show its information
	shift+click     add or remove a surface
	o / a           widen the selection to the object / the assembly of the last clicked
	                surface (a again: one assembly up)
	1 .. 9          select a group given in Python, and show its fluxmap
	f               show or hide the fluxmap of the selection (it becomes the group)
	[ / ]           vmin down / up by 5 % of the group's flux range
	- / = (+)       vmax down / up
	v / V           type vmin / vmax, Enter applies, any other key cancels
	r               reset vmin and vmax to the group's flux range
	c               clear the selection
	h               show or hide this help

Fluxmap faces are drawn unlit by default, so that their colours are exactly those of the
colour bar (Renderer.explore(lit=True) shades them with the scene lights).

Explorer holds the state and is driven through click() and key(), which take no Coin events:
the Coin callbacks only translate events into these calls.
"""
import numpy as N
from pivy import coin

from tracer.surface import face_colors
from tracer.object import AssembledObject

__all__ = ['Explorer', 'surface_info', 'entry_for_path']

HELP = [
	'Esc: orbit / select mode',
	'click: select, shift+click: add/remove',
	'o / a: widen to object / assembly',
	'1-9: groups, f: fluxmap of selection',
	'[ ]: vmin -/+,  - =: vmax -/+',
	'v / V: type vmin / vmax, Enter',
	'r: reset limits, c: clear, h: help',
]

def entry_for_path(registry, path):
	"""
	The registry entry of the surface on a Coin path (SoPath of a pick), from the innermost
	node named 'tracer_sfc_<index>'; None if there is none.
	"""
	for i in range(path.getLength() - 1, -1, -1):
		name = path.getNode(i).getName().getString()
		if name.startswith('tracer_sfc_'):
			k = int(name[len('tracer_sfc_'):])
			if 0 <= k < len(registry):
				return registry[k]
	return None

# Information on surfaces

def _fmt(x):
	if isinstance(x, (bool, N.bool_)):
		return str(bool(x))
	if isinstance(x, (int, N.integer)):
		return str(int(x))
	if isinstance(x, (float, N.floating)):
		return '%.6g' % x
	return str(x)

def _is_tracer_object(v):
	mod = getattr(type(v), '__module__', '') or ''
	return hasattr(v, '__dict__') and (mod.startswith('tracer') or mod.startswith('ray_trace_utils'))

def describe(obj, depth=2, indent='  ', max_items=6):
	"""
	Lines describing the attributes of a geometry manager or optics callable: numbers,
	strings and short arrays by value, long arrays and lists by their size, and Tracer
	objects (e.g. the optics wrapped by a receiver) by class, with their own attributes up
	to depth levels. None values and functions are left out.
	"""
	lines = []
	for k, v in sorted(vars(obj).items()):
		name = k.lstrip('_')
		if v is None or callable(v) and not _is_tracer_object(v):
			continue
		if isinstance(v, (str, bool, int, float, N.number, N.bool_)):
			lines.append('%s%s = %s' % (indent, name, _fmt(v)))
		elif isinstance(v, N.ndarray):
			if v.size <= 9 and v.dtype.kind in 'biuf':
				vals = ', '.join(_fmt(x) for x in N.ravel(v))
				lines.append('%s%s = [%s]%s' % (indent, name, vals, '' if v.ndim <= 1 else ' (%s)' % 'x'.join(map(str, v.shape))))
			else:
				lines.append('%s%s: array %s' % (indent, name, 'x'.join(map(str, v.shape))))
		elif isinstance(v, (list, tuple)):
			if len(v) and len(v) <= max_items and all(isinstance(x, (int, float, N.number)) for x in v):
				lines.append('%s%s = [%s]' % (indent, name, ', '.join(_fmt(x) for x in v)))
			elif len(v) and len(v) <= max_items and all(_is_tracer_object(x) for x in v):
				for i, x in enumerate(v):
					lines.append('%s%s[%i]: %s' % (indent, name, i, type(x).__name__))
					if depth > 0:
						lines.extend(describe(x, depth - 1, indent + '  ', max_items))
			else:
				lines.append('%s%s: %s of %i' % (indent, name, type(v).__name__, len(v)))
		elif _is_tracer_object(v):
			lines.append('%s%s: %s' % (indent, name, type(v).__name__))
			if depth > 0:
				lines.extend(describe(v, depth - 1, indent + '  ', max_items))
		else:
			lines.append('%s%s: %s' % (indent, name, type(v).__name__))
	return lines

def _axis_angle(R):
	angle = N.arccos(N.clip((N.trace(R) - 1.)/2., -1., 1.))
	if angle < 1e-9:
		return None, 0.
	axis = N.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
	if N.linalg.norm(axis) < 1e-9: # angle ~ pi: axis from the symmetric part
		w, v = N.linalg.eigh((R + R.T)/2.)
		axis = v[:, N.argmax(w)]
	return axis/N.linalg.norm(axis), angle

def path_label(entry):
	"""Place of the surface in the assembly tree, e.g. "Assembly / AssembledObject 2 'dish' / surface 1"."""
	parts = []
	for c, k in entry.parents:
		label = type(c).__name__ + ('' if k is None else ' %i' % k)
		if getattr(c, 'name', None):
			label += " '%s'" % c.name
		parts.append(label)
	if entry.index is not None:
		parts.append('surface %i' % entry.index)
	return ' / '.join(parts)

def surface_info(entry, max_lines=45):
	"""Text lines on a registry entry's surface: identity, frame, geometry and optics."""
	s = entry.surface
	lines = ['Surface' + (" '%s'" % s.name if getattr(s, 'name', None) else '')]
	label = path_label(entry)
	if label:
		lines.append('  ' + label)
	frame = getattr(s, '_temp_frame', s.get_transform())
	lines.append('  position = %s' % N.array2string(frame[:3, 3], precision=4, separator=', '))
	axis, angle = _axis_angle(frame[:3, :3])
	if axis is None:
		lines.append('  rotation: none')
	else:
		lines.append('  rotation = %.4g deg about %s' % (N.degrees(angle), N.array2string(axis, precision=3, separator=', ')))
	g, o = s.get_geometry_manager(), s.get_optics_manager()
	lines.append('Geometry: %s' % type(g).__name__)
	lines.extend(describe(g))
	lines.append('Optics: %s' % type(o).__name__)
	lines.extend(describe(o))
	if not entry.has_flux():
		lines.append('(no fluxmap: optics without hits or geometry without get_fluxmap)')
	if len(lines) > max_lines:
		lines = lines[:max_lines - 1] + ['  ... (%i more lines)' % (len(lines) - max_lines + 1)]
	return lines

# Explorer

class Explorer(object):
	"""
	State and scene graph nodes of the interactive viewer.

	Arguments:
	registry - the SurfaceEntry list filled by Assembly.get_scene_graph(..., registry=...).
	groups - None or a dict {name: list of Surface, AssembledObject or Assembly}, bound to
		keys 1..9 in order.
	vmin, vmax - colour scale limits for the first fluxmap shown (None: its data range).
	trans - fluxmap transparency, as in Surface.get_scene_graph() (True or False).
	label - title of the colour bar.
	background - RGB background colour, for the text colour.
	cmap - matplotlib colour map name.
	lit - shade fluxmap faces with the scene lights. False (default): unlit, so that face
		colours are exactly those of the colour bar.

	Nodes: self.events (an SoEventCallback, to put in the scene graph) and self.overlay
	(screen overlays: info panel, colour bar, status line, help), drawn by self.overlay_node,
	a node to put at the end of the scene graph.
	"""
	def __init__(self, registry, groups=None, vmin=None, vmax=None, trans=False, label='Flux',
			background=(.9, .9, .8), cmap='viridis', lit=False):
		self.registry = registry
		self.lit = lit
		self._unlit_switches = {}
		self.trans = trans
		self.label = label
		self.cmap = cmap
		self.groups = []
		for name, members in (groups or {}).items():
			self.groups.append((name, self.entries_of(members)))
		if len(self.groups) > 9:
			raise ValueError('at most 9 groups (keys 1 to 9)')
		self.selection = []    # selected entries, in selection order
		self.current = None    # last clicked entry
		self.asm_level = 0     # assembly widening level of the last 'a'
		self.group = []        # entries whose fluxmap is shown
		self.vmin, self.vmax = vmin, vmax
		self._initial_limits = (vmin, vmax)
		self.typing = None     # None, or ['vmin' | 'vmax', text]
		self.message = ''
		self.show_help = False
		self._colored = set()
		self._outlines = {}
		lum = .2126*background[0] + .7152*background[1] + .0722*background[2]
		self.text_rgb = (0., 0., 0.) if lum > .5 else (1., 1., 1.)
		self._build_overlay()
		self._build_events()
		self.update()

	# Selection

	def entries_of(self, members):
		"""Registry entries of a list of Surface, AssembledObject or Assembly objects."""
		if not isinstance(members, (list, tuple)):
			members = [members]
		ids = set(id(m) for m in members)
		return [e for e in self.registry if id(e.surface) in ids or any(id(c) in ids for c, k in e.parents)]

	def entries_in(self, container):
		return [e for e in self.registry if any(c is container for c, k in e.parents)]

	def click(self, entry, shift=False):
		"""A click on a surface (entry), or on nothing (None)."""
		self.typing = None
		self.asm_level = 0
		if entry is None:
			if not shift:
				self.selection, self.current = [], None
			self.message = ''
		elif shift:
			if entry in self.selection:
				self.selection.remove(entry)
				self.current = self.selection[-1] if self.selection else None
			else:
				self.selection.append(entry)
				self.current = entry
		else:
			self.selection, self.current = [entry], entry
		self.update()

	def widen(self, kind):
		"""Select every surface of the object ('object') or assembly ('assembly') of the last clicked surface."""
		if self.current is None:
			self.message = 'click a surface first'
			return self.update()
		chain = self.current.parents
		if kind == 'object':
			objs = [c for c, k in chain if isinstance(c, AssembledObject)]
			container = objs[-1] if objs else None
			self.asm_level = 0
		else:
			asms = [c for c, k in chain if not isinstance(c, AssembledObject)]
			if not asms:
				container = None
			else:
				self.asm_level = min(self.asm_level + 1, len(asms))
				container = asms[-self.asm_level]
		if container is None:
			self.message = 'no %s' % kind
		else:
			self.selection = self.entries_in(container)
			n = len(self.selection)
			self.message = '%s %s%s: %i surface%s' % (kind, type(container).__name__,
				" '%s'" % container.name if getattr(container, 'name', None) else '', n, 's' if n != 1 else '')
		self.update()

	def select_group(self, k):
		if k >= len(self.groups):
			self.message = 'no group %i' % (k + 1)
			return self.update()
		name, entries = self.groups[k]
		self.selection = list(entries)
		self.current = entries[-1] if entries else None
		self.message = "group '%s': %i surfaces" % (name, len(entries))
		self.show_group(entries, reset=True)

	# Fluxmap scale

	def data_range(self, entries=None):
		"""Minimum and maximum face flux over entries (default: the group); None if no flux."""
		fl = [m.flux for e in (self.group if entries is None else entries) for m in e.meshes if m.flux is not None]
		if not fl or not sum(len(f) for f in fl):
			return None
		allf = N.concatenate(fl)
		return float(N.amin(allf)), float(N.amax(allf))

	def show_group(self, entries, reset=True):
		"""Show the fluxmap of entries on one colour scale (reset: limits to their data range)."""
		self.group = list(entries)
		if reset:
			lo, hi = self._initial_limits
			self._initial_limits = (None, None)
			dr = self.data_range() or (0., 1.)
			self.vmin = dr[0] if lo is None else lo
			self.vmax = dr[1] if hi is None else hi
			if self.vmax <= self.vmin:
				self.vmax = self.vmin + (abs(self.vmin) or 1.)*1e-6
		nflux = sum(e.has_flux() for e in self.group)
		if self.group and nflux < len(self.group):
			self.message = (self.message + '; ' if self.message else '') + \
				'%i of %i surfaces without fluxmap (no hits, or no get_fluxmap)' % (len(self.group) - nflux, len(self.group))
		self.update()

	def toggle_flux(self):
		if self.group and set(map(id, self.group)) == set(map(id, self.selection)):
			self.group = []
			self.message = 'fluxmap hidden'
			return self.update()
		if not self.selection:
			self.message = 'select surfaces first'
			return self.update()
		self.message = ''
		self.show_group(self.selection, reset=True)

	def _step(self):
		dr = self.data_range()
		span = (dr[1] - dr[0]) if dr else 0.
		if span <= 0.:
			span = self.vmax - self.vmin
		return .05*span

	def set_limits(self, vmin=None, vmax=None):
		"""Set vmin and/or vmax; refused (False, with a message) if vmin >= vmax would follow."""
		lo = self.vmin if vmin is None else float(vmin)
		hi = self.vmax if vmax is None else float(vmax)
		if not N.isfinite(lo) or not N.isfinite(hi) or lo >= hi:
			self.message = 'refused: vmin (%s) must be below vmax (%s)' % (_fmt(lo), _fmt(hi))
			self.update()
			return False
		self.vmin, self.vmax = lo, hi
		self.message = ''
		self.update()
		return True

	def step(self, which, sign):
		if not self.group:
			self.message = 'no fluxmap shown (f)'
			return self.update()
		d = sign*self._step()
		if which == 'vmin':
			self.set_limits(vmin=self.vmin + d)
		else:
			self.set_limits(vmax=self.vmax + d)

	def reset_limits(self):
		dr = self.data_range()
		if dr is None:
			self.message = 'no flux in the group'
			return self.update()
		self.vmin, self.vmax = dr
		if self.vmax <= self.vmin:
			self.vmax = self.vmin + (abs(self.vmin) or 1.)*1e-6
		self.message = ''
		self.update()

	# Keys

	def key(self, ch):
		"""
		A key press: ch is the printable character, or 'Enter', 'Backspace', 'Escape'.
		Returns True if the key was used (the viewer should then not act on it).
		"""
		if self.typing is not None:
			which, text = self.typing
			if ch == 'Enter':
				self.typing = None
				try:
					value = float(text)
				except ValueError:
					self.message = 'not a number: %r' % text
					self.update()
					return True
				self.set_limits(**{which: value})
			elif ch == 'Backspace':
				self.typing[1] = text[:-1]
				self.update()
			elif len(ch) == 1 and (ch.isdigit() or ch in '.-+eE'):
				self.typing[1] = text + ch
				self.update()
			else:
				self.typing = None
				self.message = 'cancelled'
				self.update()
			return True
		if ch in ('v', 'V'):
			if not self.group:
				self.message = 'no fluxmap shown (f)'
				self.update()
			else:
				self.typing = ['vmin' if ch == 'v' else 'vmax', '']
				self.message = ''
				self.update()
		elif ch == '[':
			self.step('vmin', -1)
		elif ch == ']':
			self.step('vmin', +1)
		elif ch == '-':
			self.step('vmax', -1)
		elif ch in ('=', '+'):
			self.step('vmax', +1)
		elif ch == 'r':
			self.reset_limits()
		elif ch == 'f':
			self.toggle_flux()
		elif ch == 'o':
			self.widen('object')
		elif ch == 'a':
			self.widen('assembly')
		elif ch == 'c':
			self.selection, self.current, self.message = [], None, ''
			self.update()
		elif ch == 'h':
			self.show_help = not self.show_help
			self.update()
		elif len(ch) == 1 and ch in '123456789':
			self.select_group(int(ch) - 1)
		else:
			return False
		return True

	# Scene updates

	def update(self):
		"""Apply the state to the scene: fluxmap colours, highlights and overlays."""
		self._apply_colors()
		self._apply_highlight()
		self._update_overlay()

	def _apply_colors(self):
		shown = set(id(e) for e in self.group if e.has_flux())
		for e in self.registry:
			if id(e) in shown:
				for m in e.meshes:
					if m.flux is None:
						continue
					rgb, alpha = face_colors(m.flux, self.vmin, self.vmax, self.trans, self.cmap)
					n = len(rgb)
					m.material.diffuseColor.setValues(0, n, rgb.tolist())
					m.material.diffuseColor.setNum(n)
					a = alpha if alpha is not None else m.plain_alpha
					if a is not None:
						m.material.transparency.setValues(0, n, N.asarray(a, dtype=float).tolist())
						m.material.transparency.setNum(n)
					else:
						m.material.transparency.setValue(m.base.get('transparency', 0.))
					m.binding.value = coin.SoMaterialBinding.PER_FACE
					if not self.lit:
						self._unlit(m).whichChild = coin.SO_SWITCH_ALL
			elif id(e) in self._colored:
				for m in e.meshes:
					self._restore(m)
					if id(m) in self._unlit_switches:
						self._unlit_switches[id(m)].whichChild = coin.SO_SWITCH_NONE
		self._colored = shown

	def _unlit(self, m):
		"""Switch, first in the mesh's separator, with a BASE_COLOR light model (made on first use)."""
		if id(m) not in self._unlit_switches:
			sw = coin.SoSwitch() # a switch does not isolate its state: the light model applies to the mesh
			lm = coin.SoLightModel()
			lm.model = coin.SoLightModel.BASE_COLOR
			sw.addChild(lm)
			sw.whichChild = coin.SO_SWITCH_NONE
			m.sep.insertChild(sw, 0)
			self._unlit_switches[id(m)] = sw
		return self._unlit_switches[id(m)]

	@staticmethod
	def _restore(m):
		mat = m.material
		mat.diffuseColor.setValue(*m.base['diffuseColor'])
		mat.transparency.setValue(m.base.get('transparency', 0.))
		if m.plain_rgb is not None:
			n = len(m.plain_rgb)
			mat.diffuseColor.setValues(0, n, N.asarray(m.plain_rgb, dtype=float).tolist())
			if m.plain_alpha is not None:
				mat.transparency.setValues(0, n, N.asarray(m.plain_alpha, dtype=float).tolist())
			m.binding.value = coin.SoMaterialBinding.PER_FACE
		else:
			m.binding.value = coin.SoMaterialBinding.OVERALL

	def _outline(self, entry):
		"""Switches holding the border lines of each mesh of entry, made on first use."""
		if id(entry) in self._outlines:
			return self._outlines[id(entry)]
		switches = []
		for m in entry.meshes:
			idx = N.reshape(m.coord_index, (-1, 5))[:, :4]
			edges = N.stack([idx, N.roll(idx, -1, axis=1)], axis=-1).reshape(-1, 2)
			key = N.sort(edges, axis=1)
			uniq, inv, cnt = N.unique(key, axis=0, return_inverse=True, return_counts=True)
			border = edges[cnt[N.ravel(inv)] == 1]
			sw = coin.SoSwitch()
			sep = coin.SoSeparator()
			ps = coin.SoPickStyle()
			ps.style = coin.SoPickStyle.UNPICKABLE
			sep.addChild(ps)
			lm = coin.SoLightModel()
			lm.model = coin.SoLightModel.BASE_COLOR
			sep.addChild(lm)
			ds = coin.SoDrawStyle()
			ds.lineWidth = 3.
			sep.addChild(ds)
			mat = coin.SoMaterial()
			mat.diffuseColor = (1., .45, 0.)
			sep.addChild(mat)
			b = coin.SoMaterialBinding()
			b.value = coin.SoMaterialBinding.OVERALL
			sep.addChild(b)
			ils = coin.SoIndexedLineSet()
			lines = N.c_[border, N.full(len(border), -1)].ravel().tolist()
			ils.coordIndex.setValues(0, len(lines), lines)
			sep.addChild(ils)
			sw.addChild(sep)
			sw.whichChild = coin.SO_SWITCH_NONE
			m.sep.addChild(sw)
			switches.append(sw)
		self._outlines[id(entry)] = switches
		return switches

	def _apply_highlight(self):
		sel = set(id(e) for e in self.selection)
		for e in self.registry:
			if id(e) in sel or id(e) in self._outlines:
				on = coin.SO_SWITCH_ALL if id(e) in sel else coin.SO_SWITCH_NONE
				for sw in self._outline(e):
					sw.whichChild = on

	# Overlays

	def _text(self, x, y, justification=coin.SoText2.LEFT):
		sep = coin.SoSeparator()
		tr = coin.SoTranslation()
		tr.translation = (x, y, 0.)
		sep.addChild(tr)
		t = coin.SoText2()
		t.justification = justification
		sep.addChild(t)
		self.overlay.addChild(sep)
		return t

	def _build_overlay(self):
		self.overlay = coin.SoSeparator()
		cam = coin.SoOrthographicCamera()
		# Normalised device coordinates: x and y in [-1, 1] over the whole viewport.
		cam.viewportMapping = coin.SoCamera.LEAVE_ALONE
		cam.aspectRatio = 1.
		cam.height = 2.
		cam.position = (0., 0., 5.)
		cam.nearDistance, cam.farDistance = 1., 10.
		self.overlay.addChild(cam)
		lm = coin.SoLightModel()
		lm.model = coin.SoLightModel.BASE_COLOR
		self.overlay.addChild(lm)
		font = coin.SoFont()
		font.size = 13.
		self.overlay.addChild(font)
		mat = coin.SoMaterial()
		mat.diffuseColor = self.text_rgb
		self.overlay.addChild(mat)
		self.info_text = self._text(-.98, .95)
		self.status_text = self._text(-.98, -.95)
		self.help_text = self._text(.98, -.70, coin.SoText2.RIGHT)

		# Colour bar: a quad strip with per-vertex colours, and its labels.
		self.bar_switch = coin.SoSwitch()
		bar = coin.SoSeparator()
		x0, x1, y0, y1, nseg = .86, .90, -.55, .55, 32
		ys = N.linspace(y0, y1, nseg + 1)
		pts = N.c_[N.repeat([x0, x1], 1)[None].repeat(nseg + 1, 0).reshape(-1), N.repeat(ys, 2), N.zeros(2*(nseg + 1))]
		co = coin.SoCoordinate3()
		co.point.setValues(0, len(pts), pts.tolist())
		bar.addChild(co)
		import matplotlib
		rgb = matplotlib.colormaps[self.cmap](N.repeat(N.linspace(0., 1., nseg + 1), 2))[:, :3]
		bmat = coin.SoMaterial()
		bmat.diffuseColor.setValues(0, len(rgb), rgb.tolist())
		bar.addChild(bmat)
		bb = coin.SoMaterialBinding()
		bb.value = coin.SoMaterialBinding.PER_VERTEX
		bar.addChild(bb)
		qm = coin.SoQuadMesh()
		qm.verticesPerRow = 2
		qm.verticesPerColumn = nseg + 1
		bar.addChild(qm)
		self.bar_switch.addChild(bar)
		self.overlay.addChild(self.bar_switch)
		self.bar_labels = [self._text(.84, y, coin.SoText2.RIGHT) for y in (y0, .5*(y0 + y1), y1)]
		self.bar_title = self._text(.88, y1 + .06, coin.SoText2.CENTER)
		self.bar_range = self._text(.98, y0 - .08, coin.SoText2.RIGHT)

		# Drawn with its own render action, from a callback under an annotation (after the
		# scene, transparent objects included): the overlay is not part of the scene for
		# bounding boxes (view all) or picking.
		self.overlay_node = coin.SoAnnotation()
		cb = coin.SoCallback()
		cb.setCallback(self._draw_overlay)
		self.overlay_node.addChild(cb)
		self._overlay_action = None

	def _draw_overlay(self, userdata, action):
		if not action.isOfType(coin.SoGLRenderAction.getClassTypeId()):
			return
		vp = coin.SoViewportRegionElement.get(action.getState())
		if self._overlay_action is None:
			self._overlay_action = coin.SoGLRenderAction(vp)
		self._overlay_action.setViewportRegion(vp)
		try:
			from tracer.CoIn_rendering.rendering import _libgl
			gl = _libgl()
		except OSError:
			gl = None
		if gl is not None:
			# The viewer's GL state (e.g. blending of transparent objects) must not leak into
			# the overlay's action, nor the overlay's into the viewer's.
			gl.glPushAttrib(0x000FFFFF) # GL_ALL_ATTRIB_BITS
			# A fresh action assumes default GL state, so it would not switch these off itself.
			gl.glDisable(0x0BE2) # GL_BLEND
			gl.glDisable(0x0B50) # GL_LIGHTING
			gl.glClear(0x0100) # depth buffer: the overlay is drawn over the scene
		try:
			self._overlay_action.apply(self.overlay)
		finally:
			if gl is not None:
				gl.glPopAttrib()

	@staticmethod
	def _set_lines(text_node, lines):
		text_node.string.setValues(0, len(lines), [str(l) for l in lines])
		text_node.string.setNum(len(lines))

	def info_lines(self):
		if self.current is None:
			if self.selection:
				return ['%i surfaces selected' % len(self.selection)]
			return []
		lines = surface_info(self.current)
		if len(self.selection) > 1:
			lines = ['%i surfaces selected; last clicked:' % len(self.selection)] + lines
		return lines

	def status_line(self):
		if self.typing is not None:
			return '%s = %s_   (Enter: apply, other key: cancel)' % tuple(self.typing)
		parts = []
		if self.group:
			parts.append('fluxmap: %i surface%s, vmin %s, vmax %s' % (len(self.group),
				's' if len(self.group) > 1 else '', _fmt(self.vmin), _fmt(self.vmax)))
		if self.message:
			parts.append(self.message)
		parts.append('h: help')
		return ' | '.join(parts)

	def _update_overlay(self):
		self._set_lines(self.info_text, self.info_lines())
		self._set_lines(self.status_text, [self.status_line()])
		self._set_lines(self.help_text, HELP if self.show_help else [''])
		on = bool(self.group) and any(e.has_flux() for e in self.group)
		self.bar_switch.whichChild = coin.SO_SWITCH_ALL if on else coin.SO_SWITCH_NONE
		if on:
			vals = (self.vmin, .5*(self.vmin + self.vmax), self.vmax)
			for t, v in zip(self.bar_labels, vals):
				self._set_lines(t, [_fmt(float('%.4g' % v))])
			self._set_lines(self.bar_title, [self.label])
			dr = self.data_range()
			self._set_lines(self.bar_range, ['data %s to %s' % (_fmt(float('%.4g' % dr[0])), _fmt(float('%.4g' % dr[1])))] if dr else [''])
		else:
			for t in self.bar_labels + [self.bar_title, self.bar_range]:
				self._set_lines(t, [''])

	# Coin events

	def _build_events(self):
		self.events = coin.SoEventCallback()
		self.events.addEventCallback(coin.SoMouseButtonEvent.getClassTypeId(), self._on_mouse, None)
		self.events.addEventCallback(coin.SoKeyboardEvent.getClassTypeId(), self._on_key, None)

	def _on_mouse(self, userdata, node):
		ev = node.getEvent()
		if not coin.SoMouseButtonEvent.isButtonPressEvent(ev, coin.SoMouseButtonEvent.BUTTON1):
			return
		pp = node.getPickedPoint()
		entry = entry_for_path(self.registry, pp.getPath()) if pp is not None else None
		self.click(entry, shift=ev.wasShiftDown())
		node.setHandled()

	_SPECIAL = None

	def _on_key(self, userdata, node):
		ev = node.getEvent()
		if ev.getState() != coin.SoButtonEvent.DOWN:
			return
		if Explorer._SPECIAL is None:
			K = coin.SoKeyboardEvent
			Explorer._SPECIAL = {K.RETURN: 'Enter', K.PAD_ENTER: 'Enter', K.BACKSPACE: 'Backspace',
				K.ESCAPE: 'Escape'}
		ch = Explorer._SPECIAL.get(ev.getKey())
		if ch is None:
			ch = ev.getPrintableCharacter()
			if not ch or ch == '\x00':
				return
		if self.key(ch):
			node.setHandled()
