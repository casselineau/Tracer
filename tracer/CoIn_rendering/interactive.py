"""
Interactive exploration of a scene in the Coin3D viewer: surface picking with information,
and fluxmaps of a surface or a group of surfaces on one colour scale, with a colour bar and
limits changed from the keyboard. Opened by Renderer.explore().

Tab switches the viewer between viewing (the mouse moves the camera) and selection (a thin
fade along the window frame shows this mode, light on dark backgrounds and dark on light
ones). Esc clears the selection (it no longer switches modes).

	click           select the surface under the pointer and show its information (selection mode)
	shift+click     add or remove a surface (selection mode)
	drag            box selection: the surfaces whose centre is in the box (selection mode;
	                shift: add to the selection)
	right-click     context menu, in both modes: select the surface, its object or one of its
	                assemblies; show the fluxmap; change the mesh and fluxmap resolution of the
	                surface (or of the selection, if the surface is in it) and re-render;
	                on empty space: background colours and gradients
	o / a           widen the selection to the object / the assembly of the last clicked
	                surface (a again: one assembly up)
	1 .. 9          select a group given in Python, and show its fluxmap
	f               show or hide the fluxmap of the selection (it becomes the group)
	[ / ]           vmin down / up by 5 % of the group's flux range
	- / = (+)       vmax down / up
	v / V           type vmin / vmax (also: click the vmin or vmax label of the colour bar);
	                Enter applies, Esc or another key cancels
	drag the bar    move the colour bar
	r               reset vmin and vmax to the group's flux range
	Esc / c         clear the selection (Esc first cancels typing or closes the menu)
	h               show or hide this help

Keys and the colour bar work in both modes once the viewer is attached (Renderer.explore()).

Surfaces are shaded by the view direction by default: faces seen face-on show their
exact fluxmap colour (that of the colour bar), faces seen at grazing angles are darker, and
curved surfaces get smooth normals (see Explorer.set_lighting(): 'flat' draws the fluxmaps
unlit, 'lights' under the scene lights).

Explorer holds the state and is driven through click(), key(), mouse_press(), mouse_move(),
mouse_release() and menu_choose(), which take no Coin events: the callbacks only translate
events into these calls.
"""
import numpy as N
from pivy import coin

from tracer.surface import face_colors
from tracer.object import AssembledObject
from tracer.CoIn_rendering.results import is_object

__all__ = ['Explorer', 'surface_info', 'entry_for_path']

HELP = [
	'Tab: view / select mode',
	'click: select, shift+click: add/remove',
	'drag (select mode): box selection, shift: add',
	'ctrl+click / ctrl+drag: cells (spectra),',
	'  ctrl+shift: add / remove cells',
	'right-click: menu (selection, resolution;',
	'  on empty space: background)',
	'o / a: widen to object / assembly',
	'1-9: groups, f: fluxmap of selection',
	'[ ]: vmin -/+,  - =: vmax -/+',
	'v / V or click a limit: type it, Enter',
	'drag the colour bar to move it',
	'r: reset limits, Esc or c: clear, h: help',
	'p: show / hide the side panel (Qt)',
	's: seek mode (the next click flies the camera to the point)',
	'z: view the selection, Z: view all',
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
		kind = getattr(c, 'kind', None) # exported results: 'assembly' or 'object'
		label = (kind or type(c).__name__) + ('' if k is None else ' %i' % k)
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
	frame = getattr(s, '_temp_frame', None)
	if frame is None:
		frame = s.get_transform()
	lines.append('  position = %s' % N.array2string(frame[:3, 3], precision=4, separator=', '))
	axis, angle = _axis_angle(frame[:3, :3])
	if axis is None:
		lines.append('  rotation: none')
	else:
		lines.append('  rotation = %.4g deg about %s' % (N.degrees(angle), N.array2string(axis, precision=3, separator=', ')))
	g, o = s.get_geometry_manager(), s.get_optics_manager()
	if hasattr(s, 'info_lines'): # exported results: classes and values only
		lines = lines[:2] + s.info_lines() + ['Geometry: %s' % type(g).__name__, 'Optics: %s' % type(o).__name__]
		if not entry.has_flux():
			lines.append('(no fluxmap exported)')
		return lines[:max_lines]
	lines.append('Geometry: %s' % type(g).__name__)
	lines.extend(describe(g))
	lines.append('Optics: %s' % type(o).__name__)
	lines.extend(describe(o))
	if not entry.has_flux():
		lines.append('(no fluxmap: optics without hits or geometry without get_fluxmap)')
	if len(lines) > max_lines:
		lines = lines[:max_lines - 1] + ['  ... (%i more lines)' % (len(lines) - max_lines + 1)]
	return lines

def _gl_save(gl):
	"""
	Save the GL state an action of our own changes (all attributes, and the projection and
	model-view matrices, which the scene's action does not set again), before applying it in
	the middle of the scene's rendering.
	"""
	gl.glPushAttrib(0x000FFFFF) # GL_ALL_ATTRIB_BITS
	for mode in (0x1701, 0x1700): # GL_PROJECTION, GL_MODELVIEW
		gl.glMatrixMode(mode)
		gl.glPushMatrix()

def _gl_restore(gl):
	for mode in (0x1701, 0x1700):
		gl.glMatrixMode(mode)
		gl.glPopMatrix()
	gl.glPopAttrib() # also the matrix mode (GL_TRANSFORM_BIT)

_QT_FILTER = []

def _qt_filter_class():
	"""A QObject event filter calling a Python function f(obj, event) -> bool (PySide2, made once)."""
	if not _QT_FILTER:
		from PySide2 import QtCore
		class EventFilter(QtCore.QObject):
			def __init__(self, f):
				QtCore.QObject.__init__(self)
				self.f = f
			def eventFilter(self, obj, ev):
				return bool(self.f(obj, ev))
		_QT_FILTER.append(EventFilter)
	return _QT_FILTER[0]

# Explorer

class Explorer(object):
	"""
	State and scene graph nodes of the interactive viewer.

	Arguments:
	registry - the SurfaceEntry list filled by Assembly.get_scene_graph(..., registry=...).
	groups - None or a dict {name: list of Surface, AssembledObject or Assembly}, bound to
		keys 1..9 in order.
	vmin, vmax - colour scale limits for the first fluxmap shown (None: its data range).
	trans - transparency mode the geometry was built with (False, True or 'quarter'); True:
		fluxmap faces are more transparent where the flux is lower.
	label - title of the colour bar.
	background - RGB background colour, for the text colour.
	cmap - matplotlib colour map name.
	lighting - 'shaded' (default), 'flat' or 'lights' (see set_lighting()); lit=True is
		'lights', lit=False 'flat' (the earlier options).
	shading - depth of the 'shaded' lighting, in [0, 1]: colour c*(1 - shading +
		shading*|cos|) (default .4: 60 % of the colour at grazing angles).
	scene_root - the scene graph holding the geometry, where surfaces are rebuilt when their
		resolution changes (set_resolution()).
	resolution - resolution the geometry was built with (None: each geometry's default).
	infinite_size - as in Surface.get_scene_graph(), for rebuilt surfaces.

	Nodes: self.events (an SoEventCallback, to put in the scene graph) and self.overlay
	(screen overlays: info panel, colour bar, status line, help, context menu, viewing-mode
	fade), drawn by self.overlay_node, a node to put at the end of the scene graph.
	attach(viewer) connects the viewer's raw events (Tab, right-click menu, colour bar).
	"""
	RESOLUTIONS = (5, 10, 20, 40, 80, 160)
	MAX_CELLS = 3e6 # set_resolution() refuses more mesh cells than this at once
	FADE_PX = 14. # width of the selection-mode fade along the window frame
	FONT = 'DejaVu Sans' # overlay font (Coin falls back to its own if it is not found)

	# Text metrics of the overlay font, for hit tests and layout: average character width and
	# line height in pixels.
	@property
	def CHAR_PX(self):
		return .6*self.font_size

	@property
	def LINE_PX(self):
		return round(1.3*self.font_size)

	# Lighting of the surfaces (see set_lighting()).
	LIGHTINGS = {
		'shaded': 'Shaded: colours exact where faces face the view, darker edge-on',
		'flat': 'Flat: fluxmap colours unlit (no shape cue)',
		'lights': 'Scene lights (fluxmap colours differ from the colour bar)',
	}
	CREASE_ANGLE = .8 # radians: smooth normals across mesh edges up to this angle (shaded, lights)

	@property
	def lit(self):
		return self.lighting != 'flat'

	def __init__(self, registry, groups=None, vmin=None, vmax=None, trans=False, label='Flux',
			background=(.9, .9, .8), cmap='viridis', lit=None, scene_root=None, resolution=None,
			infinite_size=None, lighting=None, shading=.4):
		self.registry = registry
		# Exported results opened again (results.py): what needs the hits is not available.
		self.results_only = any(self.is_stored(e) for e in registry)
		if lighting is None:
			lighting = 'shaded' if lit is None else ('lights' if lit else 'flat')
		if lighting not in self.LIGHTINGS:
			raise ValueError('lighting is one of %s, not %r' % (', '.join(self.LIGHTINGS), lighting))
		self.lighting = lighting
		self.shading = float(N.clip(shading, 0., 1.))
		self._unlit_switches = {}
		self._shader_switches = {}
		self._shader = None    # (shader program, depth parameter), made on first use
		self.build_trans = trans
		self.trans = trans is True
		self.label = label
		self.cmap = cmap
		self.scene_root = scene_root
		self.default_resolution = resolution
		self.infinite_size = infinite_size
		self.resolutions = {} # id(surface): resolution set from the viewer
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
		self._auto_limits = vmin is None and vmax is None
		self.typing = None     # None, or ['vmin' | 'vmax', text]
		self.message = ''
		self.show_help = False
		self.viewer = None
		self._viewing = True   # without a viewer (tests, screenshots)
		self._seek = False     # seek mode (see set_seek())
		self.fade_without_viewer = False
		self.background = tuple(background)
		self.transparency = {} # id(surface): transparency set from the viewer
		self.appearance, self.appearance_rgb = 'optics', (.8, .8, .8) # see set_appearance()
		self.appearances = {} # id(surface): (mode, rgb) set for some surfaces
		self.cell_colors = {} # cell key (see _cell_key): {drawn face: rgb} set for some cells
		self.cell_alpha = {}  # cell key: {drawn face: transparency}
		self.listeners = []    # functions called after each update (e.g. the Qt panel)
		self.hooks = {}        # 'menu': f(items) shows a native menu; 'panel': f() shows/hides
		                       # a panel; 'background': f(rgb) applies a background colour;
		                       # 'drag_outline': f(rect or None) shows where a dragged colour bar
		                       # goes (x0, y0, x1, y1 in normalised coordinates), the bar then
		                       # moves on release only; 'cursor': f(None | 'move' | 'grab' |
		                       # 'text') sets the pointer shape over the overlay
		self.overlay_info = True   # info panel and status line in the overlay (False: shown
		self.overlay_status = True # elsewhere, e.g. by the Qt panel)
		self.rays_shown = False
		self.ray_settings = dict(max_rays=200, color='level', line_width=1., point_size=3., fade=False,
			transparency=0., style='lines', cmap='plasma', seed=0)
		self.n_source_rays = 0 # rays of the source bundle, for the ray count control
		self._rays_builder = None # f(show, settings), set by Renderer.explorer()
		self.menu = None       # None, or dict(items=[(text, action)], origin=(x, y), hover=index)
		self.bar_offset = N.zeros(2)
		self._drag = None      # None, or (start position, start offset) of a colour bar drag
		self._hover = None     # what of the overlay the pointer is over (for the cursor)
		self.font_size = 14.
		self.size = (800, 600) # viewport size in pixels, updated when drawn
		self._colored = set()
		self._box = None       # None, or dict(start, active, shift) of a box selection drag
		self.background_top = None # top colour of a vertical gradient background (None: plain)
		self._centers = {}     # id(surface): global centre of its mesh, without explosion
		self.explode = dict(surfaces=0., objects=0., only=None) # see set_explode()
		self._explode_nodes = {} # id(surface): SoTranslation inserted in its node
		self._explode_disp = {}  # id(surface): its global displacement
		self.box_layers = {}   # name: (label, builder() -> node or None, SoSwitch or None)
		# Spectra (see spectral.py): selected cells (Ctrl+click / Ctrl+drag), wavelength bands,
		# the plotted quantity and wavelength unit, and the band shown as fluxmap (None: total).
		self.cells = {}        # (id(surface), mesh index): set of drawn face indices
		self._cell_marks = {}  # id(mesh entry): (mesh entry, separator of the cell outlines)
		self.bands = None
		self.spectral_quantity = 'density'
		self.wl_unit = None    # 'nm' or 'um' (None: chosen from the data)
		self.band = None       # band shown as fluxmap (flux_view 'band'), else None
		self.flux_view = dict(kind='total') # what the fluxmaps show (see show_flux_view())
		self.flux_quantity = 'flux' # 'flux' (per unit area) or 'power' (per cell): see set_flux_quantity()
		self.direction_filter = None # dict(theta=(lo, hi), phi=None or (lo, hi)) radians: only these directions
		self._filter_caches = {} # repr(filter): (token, spectral caches) of spectra_by_directions()
		self._spec_hits = {}   # id(surface): (surface, hits or None)
		self._spec_cells = {}  # id(entry): (entry, bands key, [(flux (faces, bands), areas (faces))] per mesh)
		self._outlines = {}
		lum = .2126*background[0] + .7152*background[1] + .0722*background[2]
		self.text_rgb = (0., 0., 0.) if lum > .5 else (1., 1., 1.)
		self._build_overlay()
		self._build_background()
		self._build_events()
		for e in self.registry:
			self._prepare(e)
		self.update()

	@staticmethod
	def is_stored(entry):
		"""True for a surface of exported results (results.StoredSurface): values, no hits."""
		return hasattr(entry.surface, 'stored_kind')

	def _refuse_stored(self, entries):
		if any(self.is_stored(e) for e in entries):
			self.message = 'exported results: resolution as exported'
			self.update()
			return True
		return False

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

	@staticmethod
	def _container_label(kind, c, index=False):
		"""e.g. "object AssembledObject 2 'dish'"; index: its index in its parent, None for the top one."""
		label = type(c).__name__
		if index is None:
			label = 'top ' + label
		elif index is not False:
			label += ' %i' % index
		return '%s %s%s' % (kind, label, " '%s'" % c.name if getattr(c, 'name', None) else '')

	def select_container(self, container, kind='assembly'):
		self.selection = self.entries_in(container)
		n = len(self.selection)
		self.message = '%s: %i surface%s' % (self._container_label(kind, container), n, 's' if n != 1 else '')
		self.update()

	def widen(self, kind):
		"""Select every surface of the object ('object') or assembly ('assembly') of the last clicked surface."""
		if self.current is None:
			self.message = 'click a surface first'
			return self.update()
		chain = self.current.parents
		if kind == 'object':
			objs = [c for c, k in chain if is_object(c)]
			container = objs[-1] if objs else None
			self.asm_level = 0
		else:
			asms = [c for c, k in chain if not is_object(c)]
			if not asms:
				container = None
			else:
				self.asm_level = min(self.asm_level + 1, len(asms))
				container = asms[-self.asm_level]
		if container is None:
			self.message = 'no %s' % kind
			return self.update()
		self.select_container(container, kind)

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

	def flux_faces(self, e, m):
		"""
		The drawn faces of mesh m (on entry e) that the fluxmap shows: None (all) when no cell
		is selected, else the selected cells of m (maybe none).
		"""
		if not any(self.cells.values()):
			return None
		return N.array(sorted(self.cells.get(self._cell_key(e, m), ())), dtype=int)

	def _shown_flux(self, e, m, values=None):
		"""Values (default: m.flux) of the faces the fluxmap shows (see flux_faces())."""
		v = m.flux if values is None else values
		k = self.flux_faces(e, m)
		return v if k is None else N.asarray(v)[k]

	def data_range(self, entries=None):
		"""Minimum and maximum face flux over entries (default: the group; the selected cells if any); None if no flux."""
		fl = [self._shown_flux(e, m) for e in (self.group if entries is None else entries) for m in e.meshes
			if m.flux is not None]
		if not fl or not sum(len(f) for f in fl):
			return None
		allf = N.concatenate(fl)
		allf = allf[N.isfinite(allf)] # NaN: no value (e.g. no mean wavelength without flux)
		if not len(allf):
			return None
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
			self._auto_limits = lo is None and hi is None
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
		self._auto_limits = False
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
		self._auto_limits = True
		self.message = ''
		self.update()

	def start_typing(self, which):
		if not self.group:
			self.message = 'no fluxmap shown (f)'
		else:
			self.typing = [which, '']
			self.message = ''
		self.update()

	# Resolution

	def resolution_of(self, entry):
		"""
		Resolution entry's surface is drawn with: set from the viewer, else the surface's own
		(Surface.resolution), else the scene's (None: the geometry's default).
		"""
		r = self.resolutions.get(id(entry.surface))
		if r is None:
			r = getattr(entry.surface, 'resolution', None)
		return self.default_resolution if r is None else r

	@staticmethod
	def resolution_text(r):
		from tracer.geometry_manager import Nodes
		def one(v):
			if isinstance(v, Nodes):
				return '%i' % int(v) if v.law == 'uniform' else '%i %s' % (int(v), v.text())
			return '%g' % v
		if r is None:
			return 'default'
		if not isinstance(r, Nodes) and N.ndim(r):
			return '%s x %s' % tuple(one(v) for v in r)
		return one(r)

	def nodes_of(self, entry):
		"""The Nodes along the two directions entry is drawn with, or None for geometries without resolution_axes."""
		gm = entry.surface.get_geometry_manager()
		if not getattr(gm, 'resolution_axes', None):
			return None
		return gm.axis_nodes(gm.normal_resolution(self.resolution_of(entry)))

	@staticmethod
	def _compact(gm, nodes, number=None):
		"""The simplest resolution giving nodes on gm: number, a pair of ints, or the Nodes pair."""
		if number is not None and gm.axis_nodes(number) == tuple(nodes):
			return number
		ints = tuple(int(v) for v in nodes)
		if gm.axis_nodes(ints) == tuple(nodes):
			return ints
		return tuple(nodes)

	def set_counts(self, entries, counts, quiet=False):
		"""
		Change the numbers of bins of entries, keeping how their nodes are spaced: counts a
		number (both directions, as a single resolution: a sphere then has n x 2n bins) or a
		pair (n1, n2), None in it to keep that direction. Geometries without resolution_axes
		take the number (the larger of the pair).
		"""
		entries = list(entries)
		if self._refuse_stored(entries):
			return []
		groups = {}
		for e in entries:
			gm = e.surface.get_geometry_manager()
			cur = self.nodes_of(e)
			if cur is None:
				n = counts if N.ndim(counts) == 0 else max(int(c) for c in counts if c is not None) \
					if any(c is not None for c in counts) else None
				if n is None:
					continue
				r = int(n)
			elif N.ndim(counts) == 0:
				want = gm.axis_nodes(int(counts))
				r = self._compact(gm, tuple(c.with_count(int(w)) for c, w in zip(cur, want)), int(counts))
			else:
				r = self._compact(gm, tuple(c if n is None else c.with_count(int(n)) for c, n in zip(cur, counts)))
			groups.setdefault(r, []).append(e)
		changed = []
		for r, es in groups.items():
			changed += self.set_resolution(es, r, quiet=True)
		if not quiet:
			self.message = 'resolution: %s' % ', '.join(sorted(set(self.resolution_text(self.resolution_of(e))
				for e in changed))) if changed else 'resolution unchanged'
			self.update()
		return changed

	def set_nodes(self, entries, axis, law, ratio=4., fractions=None):
		"""
		Space the nodes of entries along direction axis (0, 1, or None for both) by law
		('uniform', 'cosine', 'start', 'end', or 'custom' with fractions: see Nodes), keeping
		their numbers of bins (custom: the fractions give the number). Geometries without
		resolution_axes are left as they are.
		"""
		entries = list(entries)
		if self._refuse_stored(entries):
			return []
		from tracer.geometry_manager import Nodes
		groups = {}
		skipped = 0
		for e in entries:
			cur = self.nodes_of(e)
			if cur is None:
				skipped += 1
				continue
			new = list(cur)
			for k in ((0, 1) if axis is None else (axis,)):
				new[k] = Nodes(law='custom', fractions=fractions) if law == 'custom' else Nodes(int(cur[k]), law, ratio)
			r = self._compact(e.surface.get_geometry_manager(), tuple(new))
			groups.setdefault(r, []).append(e)
		changed = []
		for r, es in groups.items():
			changed += self.set_resolution(es, r, quiet=True)
		n = len(changed)
		self.message = 'nodes %s: %i surface%s%s' % (law if law != 'custom' else 'custom',
			n, 's' if n != 1 else '', '; %i without directions left as they are' % skipped if skipped else '')
		self.update()
		return changed

	@staticmethod
	def axes_of(entries):
		"""Names of the two resolution directions shared by the entries' geometries, or None."""
		axes = set(getattr(e.surface.get_geometry_manager(), 'resolution_axes', None) for e in entries)
		return axes.pop() if len(axes) == 1 else None

	def refine(self, entries, axis, factor):
		"""
		Multiply the number of bins of entries along one resolution direction (axis 0 or 1;
		None: both) by factor (e.g. 2 or 0.5), from the bins they are drawn with. Geometries
		without resolution_axes change their single number.
		"""
		entries = list(entries)
		if self._refuse_stored(entries):
			return []
		groups = {}
		for e in entries:
			gm = e.surface.get_geometry_manager()
			cur = self.nodes_of(e)
			if cur is not None:
				new = list(cur)
				for k in ((0, 1) if axis is None else (axis,)):
					new[k] = cur[k].with_count(max(int(round(int(cur[k])*factor)), 1))
				r = self._compact(gm, tuple(new))
			else:
				cur = self.resolution_of(e)
				if cur is None:
					cur = 40
				cur = max(int(v) for v in cur) if N.ndim(cur) else int(cur)
				r = max(int(round(cur*factor)), 2)
			groups.setdefault(r, []).append(e)
		changed = []
		for r, es in groups.items():
			changed += self.set_resolution(es, r, quiet=True)
		self.message = 'resolution: %s' % ', '.join(sorted(set(self.resolution_text(self.resolution_of(e))
			for e in changed))) if changed else 'resolution unchanged'
		self.update()

	def set_resolution(self, entries, resolution, quiet=False):
		"""
		Rebuild the meshes and fluxmaps of entries with a new resolution (passed to the
		geometry managers' mesh and get_fluxmap): a number, a pair of bin counts along the two
		directions of geometries with resolution_axes, or None for each surface's default.
		Keeps the selection, group and limits (limits follow the data range if they were not
		set by hand). Returns the new entries.
		"""
		from tracer.geometry_manager import Nodes
		entries = list(entries)
		if self._refuse_stored(entries):
			return []
		if resolution is not None and not isinstance(resolution, Nodes) and N.ndim(resolution):
			resolution = tuple(v if isinstance(v, Nodes) else int(v) for v in resolution)
		if resolution is not None:
			# Rough count of the cells asked for (a sphere has twice as many for a number).
			pair = not isinstance(resolution, Nodes) and N.ndim(resolution)
			cells = len(list(entries))*(int(resolution[0])*int(resolution[1]) if pair else 2*int(resolution)**2)
			if cells > self.MAX_CELLS:
				self.message = 'resolution %s refused: about %.3g mesh cells for %i surfaces (limit %.3g); ' \
					'select fewer surfaces or a lower resolution' % (self.resolution_text(resolution), cells,
					len(list(entries)), self.MAX_CELLS)
				self.update()
				return []
		if self.scene_root is None:
			raise RuntimeError('set_resolution() needs the scene_root the geometry is in')
		entries = list(entries)
		changed = []
		for old in entries:
			k = self.registry.index(old)
			search = coin.SoSearchAction()
			search.setNode(old.node)
			search.apply(self.scene_root)
			path = search.getPath()
			if path is None:
				continue
			parent = path.getNodeFromTail(1)
			tmp = []
			res = resolution
			if res is None:
				res = getattr(old.surface, 'resolution', None)
				if res is None:
					res = self.default_resolution
			node = old.surface.get_scene_graph(res, False, self.build_trans, None, None, self.infinite_size,
				registry=tmp, parents=old.parents, index=old.index)
			if not tmp: # nothing drawn at this resolution: keep the old mesh
				continue
			new = tmp[0]
			node.setName('tracer_sfc_%i' % k)
			parent.replaceChild(parent.findChild(old.node), node)
			self.registry[k] = new
			changed.append(new)
			if resolution is None:
				self.resolutions.pop(id(old.surface), None)
			else:
				self.resolutions[id(old.surface)] = resolution
			for lst in [self.selection, self.group] + [g for name, g in self.groups]:
				for i, e in enumerate(lst):
					if e is old:
						lst[i] = new
			if self.current is old:
				self.current = new
			self._prepare(new)
			self._apply_transparency(new)
			if self.appearance_of(new)[0] != 'optics' and id(old) not in self._colored:
				for m in new.meshes:
					self._restore(m, new)
			self._forget_cells(old)
			self._spec_cells.pop(id(old), None)
			for key in [k for k in self._spec_cells if isinstance(k, tuple) and k[1] == id(old)]:
				del self._spec_cells[key] # node spectra, mean wavelengths, directions...
			if self.flux_view['kind'] != 'total' or self.flux_quantity == 'power' or self.direction_filter is not None:
				self._set_band_flux(new)
			self._colored.discard(id(old))
			self._outlines.pop(id(old), None)
			self.__dict__.get("_outline_shown", {}).pop(id(old), None)
			for m in old.meshes:
				self._unlit_switches.pop(id(m), None)
		if self._auto_limits and self.group and self.data_range():
			self.vmin, self.vmax = self.data_range()
			if self.vmax <= self.vmin:
				self.vmax = self.vmin + (abs(self.vmin) or 1.)*1e-6
		if changed and (self.explode['surfaces'] or self.explode['objects']):
			self._apply_explode()
		if not quiet:
			n = len(changed)
			self.message = 'resolution %s: %i surface%s' % (self.resolution_text(resolution), n, 's' if n != 1 else '')
			self.update()
		return changed

	# Keys

	def key(self, ch):
		"""
		A key press: ch is the printable character, or 'Enter', 'Backspace', 'Escape', 'Tab'.
		Returns True if the key was used (the viewer should then not act on it).
		"""
		if ch == 'Tab':
			self.toggle_viewing()
			return True
		if self.menu is not None:
			self.close_menu()
			return True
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
		if ch == 'Escape': # (the viewer's own Esc mode switch is replaced by Tab)
			self.clear_selection()
			return True
		if ch in ('v', 'V'):
			self.start_typing('vmin' if ch == 'v' else 'vmax')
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
			self.clear_selection()
		elif ch == 'h':
			self.show_help = not self.show_help
			self.update()
		elif ch == 'p' and 'panel' in self.hooks:
			self.hooks['panel']()
		elif ch == 's':
			self.set_seek(not self.seeking)
		elif ch == 'z':
			self.view_selection()
		elif ch == 'Z':
			self.view_all()
		elif len(ch) == 1 and ch in '123456789':
			self.select_group(int(ch) - 1)
		else:
			return False
		return True

	# Viewing mode

	@property
	def viewing(self):
		return self.viewer.isViewing() if self.viewer is not None else self._viewing

	SEEK_TIME = .8      # seconds of the flight to a point (seek mode)
	SEEK_DISTANCE = .5  # the camera ends at this fraction of its distance to the point

	@property
	def seeking(self):
		"""True while the next click flies the camera to the point clicked (seek mode)."""
		return self._seek

	def set_seek(self, on=True):
		"""
		Seek mode (s): the next click on the scene flies the camera towards the point clicked,
		which ends at the centre of the view, at half its distance (in view mode, switched to
		if needed); the pointer is a cross meanwhile. (pivy does not expose the viewer's own
		seek mode: done here.)
		"""
		on = bool(on)
		if self.viewer is None or on == self._seek:
			return
		if on and not self.viewer.isViewing():
			self.viewer.setViewing(True)
		self._seek = on
		self.message = 'seek: click a point to fly towards it' if on else ''
		if 'seek' in self.hooks:
			self.hooks['seek'](on)
		self.update()

	def bounds_of(self, entries):
		"""(lo, hi) global corners of the bounding box of entries' meshes, as drawn (explosion included); None if none."""
		pts = []
		for e in entries:
			b = [m.bounds for m in e.meshes if getattr(m, 'bounds', None) is not None]
			if not b:
				continue
			lo = N.min([x[0] for x in b], axis=0)
			hi = N.max([x[1] for x in b], axis=0)
			corners = N.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2], 1.]
				for i in (0, 1) for j in (0, 1) for k in (0, 1)])
			pts.append(N.dot(self.frame_of(e), corners.T)[:3].T + self._displacement(e))
		if not pts:
			return None
		pts = N.vstack(pts)
		return pts.min(axis=0), pts.max(axis=0)

	def view_selection(self):
		"""
		Frame the selected surfaces (z), as view all (Z) frames the scene: the camera keeps
		its direction and moves (perspective) or zooms (orthographic) so that they fill the view.
		"""
		if self.viewer is None:
			return
		b = self.bounds_of(self.selection)
		if b is None:
			self.message = 'select surfaces first'
			self.update()
			return
		lo, hi = b
		pad = 1e-6*max(1., float(N.max(N.abs(hi - lo)))) # flat selections: a box with some thickness
		box = coin.SbBox3f(*(list(map(float, lo - pad)) + list(map(float, hi + pad))))
		cam = self.viewer.getCamera()
		w, h = self.size
		cam.viewBoundingBox(box, float(w)/max(h, 1), 1.)
		n = len(self.selection)
		self.message = 'view: %i surface%s' % (n, 's' if n != 1 else '')
		self.update()

	def view_all(self):
		"""Frame the whole scene (Z), as the viewer's view all."""
		if self.viewer is not None:
			self.viewer.viewAll()
			self.message = 'view all'
			self.update()

	def _seek_point(self, pixel):
		"""Global point of the scene at a viewport pixel, or None."""
		pa = coin.SoRayPickAction(self.viewer.getViewportRegion())
		pa.setPoint(coin.SbVec2s(int(pixel[0]), int(pixel[1])))
		pa.apply(self.viewer.getSceneManager().getSceneGraph())
		pp = pa.getPickedPoint()
		return None if pp is None else N.array(pp.getPoint().getValue(), dtype=float)

	def seek_to(self, point, steps=None):
		"""
		Fly the camera towards a global point: it ends looking at it, at SEEK_DISTANCE of its
		distance, in SEEK_TIME seconds (steps: frames; 0 jumps there at once).
		"""
		cam = self.viewer.getCamera()
		p0 = N.array(cam.position.getValue(), dtype=float)
		q0 = coin.SbRotation(cam.orientation.getValue().getValue())
		view = N.array(q0.multVec(coin.SbVec3f(0., 0., -1.)).getValue(), dtype=float)
		d = N.asarray(point, dtype=float) - p0
		dist = float(N.linalg.norm(d))
		if dist <= 0.:
			return
		q1 = q0*coin.SbRotation(coin.SbVec3f(*view), coin.SbVec3f(*(d/dist)))
		p1 = N.asarray(point) - d/dist*dist*self.SEEK_DISTANCE
		f1 = dist*self.SEEK_DISTANCE
		steps = int(round(self.SEEK_TIME/.02)) if steps is None else steps
		def frame(t):
			s = .5 - .5*N.cos(N.pi*t) # ease in and out
			cam.position = coin.SbVec3f(*(p0 + s*(p1 - p0)))
			cam.orientation = coin.SbRotation.slerp(q0, q1, float(s))
			if hasattr(cam, 'focalDistance'):
				cam.focalDistance = float(dist + s*(f1 - dist))
		if steps <= 0 or 'timer' not in self.hooks:
			frame(1.)
			return
		k = [0]
		def tick():
			k[0] += 1
			frame(min(k[0]/float(steps), 1.))
			return k[0] < steps
		self.hooks['timer'](tick, 20)

	def _seek_click(self, pos):
		"""The click of seek mode at pos (normalised coordinates): fly there; seek mode ends."""
		pixel = ((pos[0] + 1.)/2.*self.size[0], (pos[1] + 1.)/2.*self.size[1])
		point = self._seek_point(pixel)
		self.set_seek(False)
		if point is None:
			self.message = 'seek: nothing there'
		else:
			self.seek_to(point)
		self.update()

	def toggle_viewing(self):
		if self.seeking and self.viewing: # leaving view mode ends seek mode
			self.set_seek(False)
		if self.viewer is not None:
			self.viewer.setViewing(not self.viewer.isViewing())
		else:
			self._viewing = not self._viewing
		self.update()

	# Mouse (positions in normalised device coordinates, x and y in [-1, 1])

	def _px(self):
		"""Size of a pixel in normalised device coordinates."""
		return 2./max(self.size[0], 1), 2./max(self.size[1], 1)

	def overlay_hit(self, pos):
		"""What of the overlay is at pos: ('menu', index), ('label', 'vmin' | 'vmax'), ('bar',) or None."""
		x, y = pos
		px, py = self._px()
		if self.menu is not None:
			x0, y0 = self.menu['origin']
			w, n = self.menu['width'], len(self.menu['items'])
			if x0 <= x <= x0 + w and y0 - n*self.LINE_PX*py <= y <= y0:
				return ('menu', int((y0 - y)/(self.LINE_PX*py)))
		if not self._bar_on():
			return None
		ox, oy = self.bar_offset
		for which, t, (ax, ay) in (('vmin', self.bar_labels[0], self._label_pos[0]),
				('vmax', self.bar_labels[2], self._label_pos[2])):
			ax, ay = ax + ox, ay + oy
			w = (len(t.string[0].getString()) + 1)*self.CHAR_PX*px
			if ax - w - 4*px <= x <= ax + 4*px and ay - 5*py <= y <= ay + 15*py:
				return ('label', which)
		x0, x1, y0, y1 = self.BAR
		if x0 + ox - 4*px <= x <= x1 + ox + 4*px and y0 + oy <= y <= y1 + oy + .08:
			return ('bar',)
		return None

	def mouse_press(self, pos, button=1, entry=None, shift=False, ctrl=False):
		"""
		A mouse button press at pos (normalised device coordinates). button 1: left, 2:
		right; entry: the surface under the pointer, for the context menu. Returns True if
		the press was used (the viewer should then not act on it).
		"""
		hit = self.overlay_hit(pos)
		if self._seek and button == 1 and hit is None:
			self._seek_click(pos)
			return True
		if button == 2:
			self.open_menu(entry, pos)
			return True
		if button != 1:
			return False
		if self.menu is not None:
			if hit and hit[0] == 'menu':
				self.menu_choose(hit[1])
			else:
				self.close_menu()
			return True
		if hit and hit[0] == 'label':
			self.start_typing(hit[1])
			return True
		if hit is None and not self.viewing:
			# Maybe a box selection: decided once the pointer moves (a click stays a click).
			self._box = dict(start=N.array(pos, dtype=float), active=False, shift=shift, ctrl=ctrl)
		if hit and hit[0] == 'bar':
			self._drag = (N.array(pos, dtype=float), self.bar_offset.copy())
			self._set_cursor('grab')
			if 'drag_outline' in self.hooks:
				self.hooks['drag_outline'](self.bar_rect())
			return True
		if self.typing is not None:
			self.typing = None
			self.message = 'cancelled'
			self.update()
		return False

	def bar_rect(self, offset=None):
		"""Colour bar with its labels, (x0, y0, x1, y1) in normalised coordinates."""
		ox, oy = self.bar_offset if offset is None else offset
		x0, x1, y0, y1 = self.BAR
		px, py = self._px()
		label_w = 10*self.CHAR_PX*px # room for the tick labels on the left
		return (x0 + ox - label_w, y0 + oy - 3*self.LINE_PX*py, x1 + ox + 4*px, y1 + oy + 2.5*self.LINE_PX*py)

	def _set_cursor(self, shape):
		if 'cursor' in self.hooks:
			self.hooks['cursor'](shape)

	@staticmethod
	def box_rect_from(start, pos):
		return (min(start[0], pos[0]), min(start[1], pos[1]), max(start[0], pos[0]), max(start[1], pos[1]))

	def box_rect(self, pos):
		x0, y0 = self._box['start']
		return (min(x0, pos[0]), min(y0, pos[1]), max(x0, pos[0]), max(y0, pos[1]))

	def mouse_move(self, pos):
		if self._box is not None:
			px, py = self._px()
			dx, dy = N.abs(N.array(pos) - self._box['start'])/(px, py)
			if self._box['active'] or max(dx, dy) >= self.BOX_MIN_PX:
				self._box['active'] = True
				if 'box_outline' in self.hooks:
					self.hooks['box_outline'](self.box_rect(pos))
				return True
		if self._drag is not None:
			start, off = self._drag
			self.bar_offset = off + (N.array(pos, dtype=float) - start)
			if 'drag_outline' in self.hooks: # outline only: the scene is redrawn on release
				self.hooks['drag_outline'](self.bar_rect())
			else:
				self._place_bar()
			return True
		if self.menu is not None:
			hit = self.overlay_hit(pos)
			hover = hit[1] if hit and hit[0] == 'menu' else None
			if hover != self.menu.get('hover'):
				self.menu['hover'] = hover
				self._draw_menu_hover()
			return True
		hit = self.overlay_hit(pos)
		hover = None if hit is None else 'text' if hit[0] == 'label' else 'move'
		if hover != self._hover:
			self._hover = hover
			self._set_cursor(hover)
		return False

	def mouse_release(self, pos, button=1):
		if button == 1 and self._box is not None:
			box, self._box = self._box, None
			if box['active']:
				if 'box_outline' in self.hooks:
					self.hooks['box_outline'](None)
				if box.get('ctrl'):
					self.select_cells_box(self.box_rect_from(box['start'], pos), add=box['shift'])
				else:
					self.select_box(self.box_rect_from(box['start'], pos), add=box['shift'])
				return True
		if button == 1 and self._drag is not None:
			start, off = self._drag
			self.bar_offset = off + (N.array(pos, dtype=float) - start)
			self._drag = None
			if 'drag_outline' in self.hooks:
				self.hooks['drag_outline'](None)
			self._place_bar()
			self._hover = 'move'
			self._set_cursor('move')
			return True
		return button == 2

	# Surface centres and projection

	def _path_to(self, node):
		search = coin.SoSearchAction()
		search.setNode(node)
		search.apply(self.scene_root)
		return search.getPath()

	@staticmethod
	def frame_of(entry, surface=True):
		"""Global 4x4 frame of entry's surface (surface=False: of the object it is in)."""
		M = N.eye(4)
		for c, k in entry.parents:
			M = N.dot(M, c.get_transform())
		if surface:
			M = N.dot(M, entry.surface.get_transform())
		return M

	def center_of(self, entry):
		"""Global centre of the bounding box of entry's meshes, without explosion; cached."""
		key = id(entry.surface)
		if key not in self._centers:
			b = [m.bounds for m in entry.meshes if getattr(m, 'bounds', None) is not None]
			lo = N.min([x[0] for x in b], axis=0)
			hi = N.max([x[1] for x in b], axis=0)
			corners = N.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2], 1.]
				for i in (0, 1) for j in (0, 1) for k in (0, 1)])
			g = N.dot(self.frame_of(entry), corners.T)[:3]
			self._centers[key] = (g.min(axis=1) + g.max(axis=1))/2.
		return self._centers[key]

	@staticmethod
	def _node_has(parent, child):
		return parent.findChild(child) >= 0

	def project(self, points):
		"""
		Normalised device coordinates (x, y in [-1, 1]) of global points (n, 3), seen by the
		viewer's camera (self.camera if set, e.g. in tests).
		"""
		cam = getattr(self, 'camera', None)
		if cam is None:
			cam = self.viewer.getCamera() if self.viewer is not None else None
		if cam is None:
			raise RuntimeError('project() needs a camera')
		vv = cam.getViewVolume(float(self.size[0])/max(self.size[1], 1))
		out = []
		for p in N.atleast_2d(points):
			x, y, z = vv.projectToScreen(coin.SbVec3f(*[float(v) for v in p])).getValue()
			out.append((2.*x - 1., 2.*y - 1.))
		return N.array(out)

	# Box selection (selection mode: drag a rectangle)

	BOX_MIN_PX = 5. # a press moved less than this is a click

	def select_box(self, rect, add=False):
		"""
		Select the surfaces whose centre is inside rect (x0, y0, x1, y1 in normalised
		coordinates, any corner order); add: to the selection. Returns the surfaces found.
		"""
		x0, x1 = sorted((rect[0], rect[2]))
		y0, y1 = sorted((rect[1], rect[3]))
		entries = list(self.registry)
		centers = N.array([self.center_of(e) + self._displacement(e) for e in entries])
		xy = self.project(centers) if len(entries) else N.zeros((0, 2))
		inside = [e for e, (x, y) in zip(entries, xy) if x0 <= x <= x1 and y0 <= y <= y1]
		if add:
			ids = set(map(id, self.selection))
			self.selection = self.selection + [e for e in inside if id(e) not in ids]
		else:
			self.selection = list(inside)
		self.current = inside[-1] if inside else (self.selection[-1] if self.selection else None)
		self.message = '%i surface%s in the box' % (len(inside), 's' if len(inside) != 1 else '')
		self.update()
		return inside

	def project_many(self, points):
		"""project() of many points at once, from the camera's view volume matrix."""
		cam = getattr(self, 'camera', None)
		if cam is None:
			cam = self.viewer.getCamera() if self.viewer is not None else None
		if cam is None:
			raise RuntimeError('project_many() needs a camera')
		vv = cam.getViewVolume(float(self.size[0])/max(self.size[1], 1))
		M = N.array(vv.getMatrix().getValue(), dtype=float) # row vectors: [p 1] M
		P = N.c_[N.atleast_2d(points), N.ones(len(N.atleast_2d(points)))].dot(M)
		w = N.where(N.abs(P[:, 3]) > 1e-300, P[:, 3], 1e-300)
		return P[:, :2]/w[:, None]

	# Cells (Ctrl+click, Ctrl+drag in selection mode): for spectra

	def cell_at(self, entry, picked_point):
		"""(mesh entry, drawn face index) under a Coin picked point on entry, or None."""
		path = picked_point.getPath()
		tail = path.getTail()
		mesh = next((m for m in entry.meshes if m.owns(tail)), None)
		if mesh is None:
			return None
		d = picked_point.getDetail()
		if d is None or not d.isOfType(coin.SoFaceDetail.getClassTypeId()):
			return None
		return mesh, int(coin.cast(d, 'SoFaceDetail').getFaceIndex())

	def _cell_key(self, entry, mesh):
		return (id(entry.surface), mesh.mesh_index)

	def click_cell(self, entry, mesh, face, add=False):
		"""Select one cell (drawn face index face of mesh, on entry); add: add or remove it."""
		key = self._cell_key(entry, mesh)
		if not add:
			self.clear_cells(quiet=True)
		faces = self.cells.setdefault(key, set())
		if add and face in faces:
			faces.discard(face)
		else:
			faces.add(face)
		self._draw_cells(entry)
		self.current = entry
		self.message = self._cells_message()
		self._cells_changed()
		self.update()

	def select_cells_box(self, rect, add=False):
		"""Select the cells whose centre is inside rect (normalised coordinates); add: to the cells selected."""
		x0, x1 = sorted((rect[0], rect[2]))
		y0, y1 = sorted((rect[1], rect[3]))
		if not add:
			self.clear_cells(quiet=True)
		found = 0
		touched = []
		for e in self.registry:
			M = self.frame_of(e)
			d = self._displacement(e)
			for m in e.meshes:
				if m.centers is None or not len(m.centers):
					continue
				g = N.dot(M[:3, :3], m.centers.T).T + M[:3, 3] + d
				xy = self.project_many(g)
				inside = N.flatnonzero((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
				if len(inside):
					self.cells.setdefault(self._cell_key(e, m), set()).update(inside.tolist())
					found += len(inside)
					if e not in touched:
						touched.append(e)
		for e in touched:
			self._draw_cells(e)
		self.message = '%i cell%s in the box; %s' % (found, 's' if found != 1 else '', self._cells_message())
		self._cells_changed()
		self.update()
		return found

	def clear_cells(self, quiet=False):
		self.cells = {}
		for key, (m, sep) in list(self._cell_marks.items()):
			if m.sep.findChild(sep) >= 0:
				m.sep.removeChild(sep)
		self._cell_marks = {}
		self._cells_changed()
		if not quiet:
			self.message = 'cells cleared'
			self.update()

	def _cells_changed(self):
		"""The fluxmap shows the selected cells: its limits follow them while automatic."""
		if self.group and getattr(self, '_auto_limits', False):
			dr = self.data_range()
			if dr is not None:
				self.vmin, self.vmax = dr
				if self.vmax <= self.vmin:
					self.vmax = self.vmin + (abs(self.vmin) or 1.)*1e-6

	def _forget_cells(self, entry):
		"""Drop entry's selected cells and the colours and transparency set on its cells (its cells change)."""
		for m in entry.meshes:
			self.cells.pop(self._cell_key(entry, m), None)
			self.cell_colors.pop(self._cell_key(entry, m), None)
			self.cell_alpha.pop(self._cell_key(entry, m), None)
			mark = self._cell_marks.pop(id(m), None)
			if mark is not None and m.sep.findChild(mark[1]) >= 0:
				m.sep.removeChild(mark[1])

	def selected_cells(self):
		"""[(entry, mesh entry, drawn face indices)] of the selected cells."""
		out = []
		for e in self.registry:
			for m in e.meshes:
				faces = self.cells.get(self._cell_key(e, m))
				if faces:
					out.append((e, m, N.array(sorted(faces), dtype=int)))
		return out

	def _cells_message(self):
		sel = self.selected_cells()
		n = sum(len(f) for e, m, f in sel)
		ns = len(set(id(e) for e, m, f in sel))
		return '%i cell%s selected on %i surface%s' % (n, 's' if n != 1 else '', ns, 's' if ns != 1 else '')

	def _draw_cells(self, entry):
		"""Outline the selected cells of entry (thick lines in the highlight colour)."""
		for m in entry.meshes:
			mark = self._cell_marks.pop(id(m), None)
			if mark is not None and m.sep.findChild(mark[1]) >= 0:
				m.sep.removeChild(mark[1])
			faces = self.cells.get(self._cell_key(entry, m))
			if not faces:
				continue
			quads = N.reshape(m.coord_index, (-1, 5))[sorted(faces), :4]
			lines = N.c_[quads, quads[:, :1], N.full(len(quads), -1)].ravel().tolist()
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
			mat.diffuseColor = self.CELL_COLOR
			sep.addChild(mat)
			b = coin.SoMaterialBinding()
			b.value = coin.SoMaterialBinding.OVERALL
			sep.addChild(b)
			ils = coin.SoIndexedLineSet()
			ils.coordIndex.setValues(0, len(lines), lines)
			sep.addChild(ils)
			m.sep.addChild(sep)
			self._cell_marks[id(m)] = (m, sep)

	CELL_COLOR = (1., 0., .8)

	# Spectra

	def spectral_hits(self, entry):
		"""
		spectral.spectral_hits() of entry's surface, cached (None: no spectral data); with a
		direction filter, the energy of the hits from other directions is 0 (None for
		surfaces whose optics do not record directions).
		"""
		from tracer.CoIn_rendering import spectral
		s = entry.surface
		if self.is_stored(entry): # exported values: the kind only (see entry_spectra())
			kind = s.stored_kind()
			return None if kind is None or self.direction_filter is not None else dict(kind=kind, stored=True)
		got = self._spec_hits.get(id(s))
		if got is None or got[0] is not s:
			got = (s, spectral.spectral_hits(s))
			self._spec_hits[id(s)] = got
		hits = got[1]
		if hits is None or self.direction_filter is None:
			return hits
		mask = self.direction_mask(entry)
		if mask is None or len(mask) != len(hits['energy']):
			return None
		return dict(hits, energy=hits['energy']*mask)

	# Directions of the absorbed light (see directional.py)

	def has_directions(self):
		return any(self.entry_angles(e) is not None for e in self.registry)

	def entry_angles(self, entry):
		"""
		dict(theta, phi (radians, see directional.py), mesh (index in entry.meshes), face (drawn
		face index), energy) of the hits of entry's surface, or None if its optics do not
		record directions; cached until the mesh is rebuilt.
		"""
		from tracer.CoIn_rendering import directional
		key = ('dir', id(entry))
		got = self._spec_cells.get(key)
		if got is not None and got[0] is entry:
			return got[2]
		hits = directional.direction_hits(entry.surface)
		out = None
		if hits is not None and entry.meshes:
			C, Nn, T, owner, face = [], [], [], [], []
			for k, m in enumerate(entry.meshes):
				coords = next(m.sep.getChild(i) for i in range(m.sep.getNumChildren())
					if m.sep.getChild(i).isOfType(coin.SoCoordinate3.getClassTypeId()))
				P = N.array([tuple(p) for p in coords.point.getValues()])
				quads = N.reshape(m.coord_index, (-1, 5))[:, :4]
				n, t = directional.mesh_frames(P, quads)
				C.append(m.centers)
				Nn.append(n)
				T.append(t)
				owner.append(N.full(len(quads), k))
				face.append(N.arange(len(quads)))
			frame = getattr(entry.surface, '_temp_frame', None)
			if frame is None:
				frame = self.frame_of(entry)
			theta, phi, f = directional.hit_angles(hits, frame, N.vstack(C), N.vstack(Nn), N.vstack(T))
			out = dict(theta=theta, phi=phi, mesh=N.concatenate(owner)[f], face=N.concatenate(face)[f],
				energy=hits['energy'], hits=hits)
		self._spec_cells[key] = (entry, None, out)
		return out

	def direction_mask(self, entry):
		"""Mask of entry's hits inside the direction filter (all True without one); None without directions."""
		from tracer.CoIn_rendering import directional
		a = self.entry_angles(entry)
		if a is None:
			return None
		return directional.in_filter(a['theta'], a['phi'], self.direction_filter)

	def set_direction_filter(self, theta=None, phi=None, bins=None):
		"""
		Only the light from some directions: theta (lo, hi) and phi (lo, hi) in degrees (phi
		counter-clockwise from lo to hi, across 180 if hi < lo; None: all), or bins: a list of
		(theta lo, theta hi, phi lo, phi hi) in degrees, the directions of any of them (cells
		of the hemisphere map). The spectra and the fluxmaps then count only the hits from these
		directions, on surfaces whose optics record directions (others are left out).
		No argument: all directions.
		"""
		from tracer.CoIn_rendering import directional
		if bins is not None:
			bins = [tuple(float(x) for x in N.radians(b)) for b in bins]
			filt = dict(bins=sorted(set(bins))) if bins else None
		elif theta is None and phi is None:
			filt = None
		else:
			t = N.radians(theta if theta is not None else (0., 90.))
			if not 0. <= t[0] <= t[1] <= N.pi/2. + 1e-12:
				self.message = 'directions: theta from 0 to 90 deg, low <= high'
				return self.update()
			filt = dict(theta=(float(t[0]), float(t[1])), phi=None if phi is None else tuple(float(x) for x in N.radians(phi)))
		self.direction_filter = filt
		for key in [k for k in self._spec_cells if not (isinstance(k, tuple) and k[0] == 'dir')]:
			del self._spec_cells[key] # spectra and fluxes of the hits kept
		self._show_view(dict(self.flux_view), quiet=True)
		self.message = 'directions: %s' % directional.filter_text(filt)
		self.update()

	def spectra_by_directions(self, filters, native=None):
		"""
		[(label, spectrum)]: selection_spectrum(native) of the light from each direction filter
		(dicts as direction_filter, radians), whatever the current filter: the flux absorbed
		from these directions over the whole selection's area (the curves of ranges sharing
		out the hemisphere add up to the spectrum of all directions). Cached per filter.
		"""
		from tracer.CoIn_rendering import directional
		out = []
		for filt in filters:
			out.append((directional.filter_text(filt), self._with_filter(filt, lambda: self.selection_spectrum(native))))
		return out

	def _with_filter(self, filt, fn):
		"""fn() computed with the direction filter filt and its own spectral caches (fluxmaps untouched)."""
		saved_filter, saved_cells = self.direction_filter, self._spec_cells
		token = (None if self.bands is None else self.bands.key(), tuple(id(e) for e in self.registry))
		got = self._filter_caches.get(repr(filt))
		if got is None or got[0] != token:
			got = (token, dict((k, v) for k, v in saved_cells.items() if isinstance(k, tuple) and k[0] == 'dir'))
		self.direction_filter, self._spec_cells = filt, got[1]
		try:
			return fn()
		finally:
			for k, v in got[1].items(): # hit angles, shared by all filters
				if isinstance(k, tuple) and k[0] == 'dir':
					saved_cells.setdefault(k, v)
			if len(self._filter_caches) > 24:
				self._filter_caches.clear()
			self._filter_caches[repr(filt)] = got
			self.direction_filter, self._spec_cells = saved_filter, saved_cells

	def _face_areas(self, e, m):
		"""Areas of mesh m's drawn faces: the geometry's exact cell areas, else the drawn faces'; cached per mesh."""
		from tracer.CoIn_rendering import spectral
		cache = self.__dict__.setdefault('_area_cache', {})
		got = cache.get(id(m))
		if got is not None and got[0] is m:
			return got[1]
		exact = spectral.cell_areas(e.surface, self.resolution_of(e))
		if exact is not None and m.mesh_index < len(exact) and len(exact[m.mesh_index]) > (m.cells.max() if len(m.cells) else -1):
			out = exact[m.mesh_index][m.cells]
		else:
			out = m.face_areas
		cache[id(m)] = (m, out)
		return out

	# Analysis in steps: the per-surface caches of selection_directions() and
	# selection_spectrum() filled one surface at a time, so that a window can stay responsive
	# and show the progress (qt_panel runs these a time slice at a time).

	def _target_entries(self):
		seen, out = set(), []
		for e, m, f in self.spectrum_targets()[0]:
			if id(e) not in seen:
				seen.add(id(e))
				out.append(e)
		return out

	def directions_work(self):
		"""
		Generator: fills the caches of selection_directions() one selected surface per step,
		yielding (done, total) steps; selection_directions() is then fast.
		"""
		ents = self._target_entries()
		yield 0, len(ents)
		for k, e in enumerate(ents):
			if self.entry_angles(e) is not None:
				for m in e.meshes:
					self._face_areas(e, m)
			yield k + 1, len(ents)

	def spectrum_work(self, native=None, filters=()):
		"""
		Generator: fills the caches of selection_spectrum(native) and of
		spectra_by_directions(filters, native) one surface per step, yielding (done, total)
		steps; these are then fast. The bands, when not chosen yet, need the hits of every
		surface of the scene first.
		"""
		ents = self._target_entries()
		first = list(self.registry) if self.bands is None else ents
		total = len(first) + len(ents)*(1 + len(filters))
		done = 0
		yield done, total
		for e in first:
			self.spectral_hits(e)
			done += 1
			yield done, total
		kind = self.spectral_kind()
		if native is None:
			native = kind == 'polychromatic' and self.spectral_quantity == 'density'
		if not native and self.ensure_bands() is None:
			return
		def fill(e):
			if native:
				self.entry_node_spectra(e)
			else:
				self.entry_spectra(e)
		for e in ents:
			fill(e)
			done += 1
			yield done, total
		for filt in filters:
			for e in ents:
				self._with_filter(filt, lambda e=e: fill(e))
				done += 1
				yield done, total

	def selection_directions(self, n_theta=9, n_phi=12, quantity='sr'):
		"""
		Where the light absorbed on the selected cells (or the selected surfaces) came from: a
		dict of energy (n_theta, n_phi) W per hemisphere bin (all directions), values in
		quantity ('sr' or 'radiance', see directional.py), theta_edges, phi_edges, profile
		(n_theta,) values per ring, inside (n_theta, n_phi) bool bins in the direction filter,
		area (m2), total (W), cells, surfaces, skipped (without directions), what, filter.
		"""
		from tracer.CoIn_rendering import directional
		targets, what = self.spectrum_targets()
		th, ph, en = [], [], []
		area, cells, ents, skipped = 0., 0, set(), set()
		for e, m, faces in targets:
			a = self.entry_angles(e)
			if a is None:
				skipped.add(id(e))
				continue
			k = e.meshes.index(m)
			sel = (a['mesh'] == k) & N.isin(a['face'], faces)
			th.append(a['theta'][sel])
			ph.append(a['phi'][sel])
			en.append(a['energy'][sel])
			area += float(N.sum(self._face_areas(e, m)[faces]))
			cells += len(faces)
			ents.add(id(e))
		te, pe = directional.theta_edges(n_theta), directional.phi_edges(n_phi)
		if not ents:
			return dict(energy=None, values=None, theta_edges=te, phi_edges=pe, profile=None, inside=None, area=0.,
				total=0., cells=0, surfaces=0, skipped=len(skipped), what=what, quantity=quantity,
				filter=self.direction_filter)
		E, te, pe = directional.hemisphere(N.concatenate(th), N.concatenate(ph), N.concatenate(en), n_theta, n_phi)
		Q = directional.to_quantity(E, area, te, pe, quantity)
		ring = directional.to_quantity(E.sum(axis=1)[:, None], area, te, N.r_[-N.pi, N.pi], quantity)[:, 0]
		tc = .5*(te[:-1] + te[1:])
		pc = .5*(pe[:-1] + pe[1:])
		T, P = N.meshgrid(tc, pc, indexing='ij')
		inside = directional.in_filter(T.ravel(), P.ravel(), self.direction_filter).reshape(T.shape)
		return dict(energy=E, values=Q, theta_edges=te, phi_edges=pe, profile=ring, inside=inside, area=area,
			total=float(E.sum()), cells=cells, surfaces=len(ents), skipped=len(skipped), what=what, quantity=quantity,
			filter=self.direction_filter)

	def spectral_entries(self):
		return [e for e in self.registry if self.spectral_hits(e) is not None]

	def has_spectra(self):
		return any(self.spectral_hits(e) is not None for e in self.registry)

	def ensure_bands(self):
		"""The bands; first: 20 even bands over the wavelengths of the data."""
		from tracer.CoIn_rendering import spectral
		if self.bands is None and self.results_only:
			stored = [e.surface for e in self.spectral_entries() if self.is_stored(e)]
			got = next((b for b in (s.stored_bands() for s in stored) if b is not None), None)
			if got is not None:
				lo = float(got.lo.min())
				self.wl_unit = self.wl_unit or ('um' if got.hi.max() > 20e-6 else 'nm')
				got.unit = self.wl_unit
				self.bands = got
				return got
			grids = [g for g in (s.stored_nodes() for s in stored) if g is not None]
			if grids:
				lo, hi = min(g[0][0] for g in grids), max(g[0][-1] for g in grids)
				self.wl_unit = self.wl_unit or ('um' if hi > 20e-6 else 'nm')
				self.bands = spectral.Bands.even(lo, hi*(1. + 1e-9), 20, self.wl_unit)
			return self.bands
		if self.bands is None:
			rng = [spectral.wavelength_range(self.spectral_hits(e)) for e in self.spectral_entries()]
			if not rng:
				return None
			lo, hi = min(r[0] for r in rng), max(r[1] for r in rng)
			if hi <= lo:
				lo, hi = lo*.99, hi*1.01
			if self.wl_unit is None:
				self.wl_unit = 'um' if hi > 20e-6 else 'nm'
			self.bands = spectral.Bands.even(lo, hi*(1. + 1e-9), 20, self.wl_unit)
		return self.bands

	def set_bands(self, bands):
		"""Wavelength bands (spectral.Bands, or its text parsed in the current mode and unit)."""
		self.bands = bands
		self._spec_cells = {}
		v = dict(self.flux_view)
		if v['kind'] == 'band':
			v['band'] = min(v['band'], len(bands) - 1)
		if v['kind'] == 'weighted' and v.get('weighting') == 'custom' and not isinstance(v.get('weights'), str) \
				and len(v.get('weights', ())) != len(bands):
			v = dict(kind='total') # custom weights for other bands
		if v['kind'] != 'total' or self.flux_view['kind'] != 'total':
			self._show_view(v, quiet=True)
		self.message = '%i band%s' % (len(bands), 's' if len(bands) != 1 else '')
		self.update()

	def set_spectral_quantity(self, quantity=None, unit=None):
		"""quantity: 'density' (W/m2/unit) or 'band' (W/m2 per band); unit: 'nm' or 'um'."""
		if quantity is not None:
			self.spectral_quantity = quantity
		if unit is not None:
			self.wl_unit = unit
		if self.flux_view['kind'] in ('weighted', 'wavelength', 'mean_wavelength'): # values or units change
			self._show_view(dict(self.flux_view), quiet=True)
		self.update()

	def entry_spectra(self, entry):
		"""
		[(flux (drawn faces, bands) in W/m2 per band, face areas)] per mesh of entry, or None
		without spectral data. Areas: the geometry's exact cell areas, else the drawn faces'.
		"""
		from tracer.CoIn_rendering import spectral
		bands = self.ensure_bands()
		hits = self.spectral_hits(entry)
		if bands is None or hits is None:
			return None
		got = self._spec_cells.get(id(entry))
		if got is not None and got[0] is entry and got[1] == bands.key():
			return got[2]
		if hits.get('stored'):
			out = [self._stored_bands(entry.surface, m, bands) for m in entry.meshes]
			self._spec_cells[id(entry)] = (entry, bands.key(), out)
			return out
		res = self.resolution_of(entry)
		cs = spectral.cell_spectra(entry.surface, bands, res, hits)
		if cs is None:
			return None
		exact = spectral.cell_areas(entry.surface, res)
		out = []
		for m in entry.meshes:
			if m.mesh_index >= len(cs) or len(cs[m.mesh_index]) <= (m.cells.max() if len(m.cells) else -1):
				out.append(None)
				continue
			flux = cs[m.mesh_index][m.cells]
			areas = exact[m.mesh_index][m.cells] if exact is not None and m.mesh_index < len(exact) \
				and len(exact[m.mesh_index]) == len(cs[m.mesh_index]) else m.face_areas
			out.append((flux, areas))
		self._spec_cells[id(entry)] = (entry, bands.key(), out)
		return out

	@staticmethod
	def _node_hits(x, S):
		"""Cell spectra S (faces, nodes) on the grid x as polychromatic 'hits' of spectral.py (one per cell)."""
		total = N.trapezoid(S, x, axis=1)
		return dict(kind='polychromatic', energy=total, wavelengths=N.tile(x[:, None], (1, len(S))), spectra=S.T,
			scale=1.)

	def _stored_bands(self, surface, m, bands):
		"""(flux (faces, bands) W/m2 per band, areas) of an exported mesh: exact from its spectra, else its band values."""
		from tracer.CoIn_rendering import spectral
		S = surface.stored_spectra(m.stored)
		if S is not None:
			x = surface.stored_nodes()[0]
			return spectral.band_power(self._node_hits(x, S), bands).T, m.face_areas
		F = surface.stored_band_flux(m.stored)
		b = surface.stored_bands()
		if F is None or b is None or b.key() != bands.key():
			return None
		return F, m.face_areas

	def bands_fixed(self):
		"""True when the bands cannot change: exported band values without the exact spectra."""
		return self.results_only and any(self.is_stored(e) and e.surface.stored_kind() == 'spectral'
			for e in self.registry)

	def spectrum_targets(self):
		"""[(entry, mesh entry, drawn face indices)]: the selected cells, else every cell of the selected surfaces."""
		cells = self.selected_cells()
		if cells:
			return cells, 'cells'
		return [(e, m, N.arange(len(m.cells))) for e in self.selection for m in e.meshes], 'surfaces'

	def entry_node_spectra(self, entry):
		"""
		(grid in metres, [(flux (drawn faces, nodes) in W/m2/m, face areas)] per mesh): the exact
		piecewise-linear spectra of entry's cells, for polychromatic results; else None.
		"""
		from tracer.CoIn_rendering import spectral
		hits = self.spectral_hits(entry)
		if hits is None or hits['kind'] != 'polychromatic':
			return None
		got = self._spec_cells.get(('nodes', id(entry)))
		if got is not None and got[0] is entry:
			return got[2]
		if hits.get('stored'):
			grid = entry.surface.stored_nodes()
			out = []
			for m in entry.meshes:
				S = entry.surface.stored_spectra(m.stored)
				out.append(None if S is None else (S, m.face_areas))
			self._spec_cells[('nodes', id(entry))] = (entry, None, (grid, out))
			return grid, out
		res = self.resolution_of(entry)
		got = spectral.cell_node_spectra(entry.surface, res, hits)
		if got is None:
			return None
		grid, cs = got
		exact = spectral.cell_areas(entry.surface, res)
		out = []
		for m in entry.meshes:
			if m.mesh_index >= len(cs) or len(cs[m.mesh_index]) <= (m.cells.max() if len(m.cells) else -1):
				out.append(None)
				continue
			areas = exact[m.mesh_index][m.cells] if exact is not None and m.mesh_index < len(exact) \
				and len(exact[m.mesh_index]) == len(cs[m.mesh_index]) else m.face_areas
			out.append((cs[m.mesh_index][m.cells], areas))
		self._spec_cells[('nodes', id(entry))] = (entry, None, (grid, out))
		return grid, out

	def spectral_kind(self, entries=None):
		"""'spectral', 'polychromatic', 'mixed' or None: the kind of spectral results of entries (default: the spectrum's targets)."""
		if entries is None:
			entries = [e for e, m, f in self.spectrum_targets()[0]]
		kinds = set(h['kind'] for h in (self.spectral_hits(e) for e in entries) if h is not None)
		return kinds.pop() if len(kinds) == 1 else ('mixed' if kinds else None)

	def selection_spectrum(self, native=None):
		"""
		Spectrum of the selected cells (or of the selected surfaces' cells), or None.
		native (default: polychromatic results shown as W/m2/nm): exact piecewise-linear
		spectra at the rays' wavelength nodes; else per band (one wavelength per ray: a
		histogram of the ray wavelengths; polychromatic: exact band integrals).
		A dict of: native, kind, grid (metres, native) or bands, average (area-weighted: W/m2
		per metre of wavelength at the nodes, or W/m2 per band), curves [(label, values)] one
		per surface, cells, surfaces, area (m2), power (W per band, bands only), total (W),
		skipped (surfaces without spectral data), what ('cells' or 'surfaces').
		"""
		kind = self.spectral_kind()
		if native is None:
			native = kind == 'polychromatic' and self.spectral_quantity == 'density'
		if native:
			return self._node_spectrum(kind)
		from tracer.CoIn_rendering import spectral
		bands = self.ensure_bands()
		if bands is None:
			return None
		targets, what = self.spectrum_targets()
		by_entry = {}
		order = []
		skipped = set()
		for e, m, faces in targets:
			data = self.entry_spectra(e)
			k = e.meshes.index(m)
			if data is None or data[k] is None:
				skipped.add(id(e))
				continue
			flux, areas = data[k]
			if id(e) not in by_entry:
				by_entry[id(e)] = (e, [], [])
				order.append(id(e))
			by_entry[id(e)][1].append(flux[faces])
			by_entry[id(e)][2].append(areas[faces])
		if not order:
			return dict(native=False, kind=kind, bands=bands, average=None, curves=[], cells=0, surfaces=0, area=0.,
				power=None, total=0., skipped=len(skipped), what=what)
		F = N.vstack([f for i in order for f in by_entry[i][1]])
		A = N.concatenate([a for i in order for a in by_entry[i][2]])
		curves = []
		for i in order:
			e, fl, ar = by_entry[i]
			curves.append((self._surface_name(e), spectral.average(N.vstack(fl), N.concatenate(ar))))
		power = N.dot(A, F)
		return dict(native=False, kind=kind, bands=bands, average=spectral.average(F, A), curves=curves, cells=len(A),
			surfaces=len(order), area=float(A.sum()), power=power, total=float(power.sum()), skipped=len(skipped),
			what=what)

	def _node_spectrum(self, kind):
		"""selection_spectrum() at the wavelength nodes of polychromatic results (exact)."""
		from tracer.CoIn_rendering import spectral
		targets, what = self.spectrum_targets()
		per = {}
		order = []
		skipped = set()
		for e, m, faces in targets:
			got = self.entry_node_spectra(e)
			k = e.meshes.index(m)
			if got is None or got[1][k] is None:
				skipped.add(id(e))
				continue
			grid, data = got
			flux, areas = data[k]
			if id(e) not in per:
				per[id(e)] = (e, grid, [], [])
				order.append(id(e))
			per[id(e)][2].append(flux[faces])
			per[id(e)][3].append(areas[faces])
		if not order:
			return dict(native=True, kind=kind, grid=None, average=None, curves=[], cells=0, surfaces=0, area=0.,
				power=None, total=0., skipped=len(skipped), what=what)
		# One grid: the union of the surfaces' nodes (piecewise-linear sums stay exact there).
		grid, sides = spectral.union_nodes([per[i][1] for i in order])
		Fs, As, curves = [], [], []
		for i in order:
			e, (g, gs), fl, ar = per[i]
			F = N.vstack(fl)
			if not (len(g) == len(grid) and N.array_equal(g, grid) and N.array_equal(gs, sides)):
				F = spectral.evaluate(g, gs, F, grid, sides)
			A = N.concatenate(ar)
			Fs.append(F)
			As.append(A)
			curves.append((self._surface_name(e), spectral.average(F, A)))
		F, A = N.vstack(Fs), N.concatenate(As)
		avg = spectral.average(F, A)
		total = float(spectral.integrate(grid, avg)*A.sum())
		return dict(native=True, kind=kind, grid=grid, sides=sides, average=avg, curves=curves, cells=len(A), surfaces=len(order),
			area=float(A.sum()), power=None, total=total, skipped=len(skipped), what=what)

	def export_scene(self, path, selection=False, spectra=True):
		"""
		Write the scene (selection=True: the selected surfaces) with its results to a 3D file,
		in the format of its extension (.vtm, .vtp, .glb, .ply, .obj, .stl; see
		ray_trace_utils.mesh_io): faces are the fluxmap cells at the current resolutions,
		coloured as shown, with their flux, area, power, band fluxes (the Analysis tab's bands)
		and exact spectra of polychromatic results. Returns the meshes written.
		"""
		from ray_trace_utils import mesh_io, scene_export
		entries = list(self.selection) if selection else None
		if selection and not entries:
			self.message = 'nothing selected to export'
			self.update()
			return []
		meshes = scene_export.explorer_meshes(self, entries, spectra)
		mesh_io.write(path, meshes)
		self.message = '%i surface mesh%s written to %s' % (len(meshes), 'es' if len(meshes) != 1 else '', path)
		self.update()
		return meshes

	@staticmethod
	def _surface_name(e):
		s = e.surface
		return getattr(s, 'name', None) or '%s %s' % (type(s.get_geometry_manager()).__name__, e.index)

	FLUX_VIEWS = {
		'total': 'Total flux',
		'band': 'One band',
		'wavelength': 'At a wavelength',
		'weighted': 'Weighted average of the bands',
		'mean_wavelength': 'Mean wavelength',
		'exported': 'As exported',
	}

	def exported_view(self):
		"""What the exported 'shown' values are (the spectral view shown at export), or None."""
		for e in self.registry:
			if self.is_stored(e) and any('shown' in m.stored.cell_data for m in e.meshes):
				return str(e.surface.fields.get('shown') or 'as exported')
		return None

	def flux_view_available(self, kind):
		"""Whether a flux view can be shown (exported results: from the values in the file)."""
		if kind == 'exported':
			return self.exported_view() is not None
		if kind == 'total':
			return True
		if not self.has_spectra():
			return False
		if not self.results_only:
			return True
		kinds = set(e.surface.stored_kind() for e in self.registry if self.is_stored(e)) - {None}
		if kind == 'mean_wavelength':
			return 'polychromatic' in kinds
		return bool(kinds)

	def show_band(self, k):
		"""Colour the fluxmaps by the flux in band k (None: the total flux, as traced)."""
		return self.show_flux_view('total') if k is None else self.show_flux_view('band', band=k)

	def show_flux_view(self, kind='total', band=None, wavelength=None, weighting='uniform', weights=None):
		"""
		What the fluxmaps show, on surfaces with spectral results (others are then plain):
		- 'total': the absorbed flux, as traced (W/m2; every surface);
		- 'band': the flux in band number band of the bands (W/m2);
		- 'wavelength': the spectral flux at wavelength (metres), in W/m2 per wavelength unit:
		  exact for polychromatic results (their piecewise-linear spectra), for one wavelength
		  per ray the flux in the band holding it over its width (NaN outside the bands);
		- 'weighted': the weighted average of the band values (W/m2/unit or W/m2 per band, as
		  the spectral quantity), weighting 'uniform', 'photopic' (V at the band centres) or
		  'custom' with weights: one per band, their text, or a CSV file of (wavelength in the
		  current unit, weight) (see spectral.band_weights());
		- 'mean_wavelength': the flux-weighted mean wavelength (current unit), exact (NaN, grey,
		  without flux).
		"""
		if kind not in self.FLUX_VIEWS:
			raise ValueError('flux view is one of %s, not %r' % (', '.join(self.FLUX_VIEWS), kind))
		return self._show_view(dict(kind=kind, band=band, wavelength=wavelength, weighting=weighting,
			weights=weights))

	def _filtered_flux(self, e):
		"""Flux (W/m2) on each mesh's drawn faces of the hits inside the direction filter ([None]s without directions)."""
		key = ('ftotal', id(e))
		got = self._spec_cells.get(key)
		if got is not None and got[0] is e:
			return got[2]
		out = [None]*len(e.meshes)
		a = self.entry_angles(e)
		g = e.surface.get_geometry_manager()
		if a is not None and hasattr(g, 'get_fluxmap'):
			res = self.resolution_of(e)
			if hasattr(g, 'normal_resolution'):
				res = g.normal_resolution(res)
			mask = self.direction_mask(e)
			flux = g.get_fluxmap(a['energy']*mask, e.surface.global_to_local(a['hits']['positions'])[:3], res)
			if not hasattr(flux[0], '__len__'):
				flux = [flux]
			for k, m in enumerate(e.meshes):
				f = N.ravel(flux[m.mesh_index]) if m.mesh_index < len(flux) else None
				if f is not None and len(f) > (m.cells.max() if len(m.cells) else -1):
					out[k] = f[m.cells]
		self._spec_cells[key] = (e, None, out)
		return out

	def _unit(self):
		return self.wl_unit or (self.bands.unit if self.bands is not None else 'nm')

	def _show_view(self, view, quiet=False):
		from tracer.CoIn_rendering import spectral
		kind = view['kind']
		bands = self.ensure_bands() if kind not in ('total', 'exported') else self.bands
		if kind not in ('total', 'exported') and bands is None:
			self.message = 'no spectral results'
			return self.update()
		unit = self._unit()
		ut = spectral.UNIT_TEXT[unit]
		try:
			if kind == 'band':
				if view['band'] is None or not 0 <= view['band'] < len(bands):
					raise ValueError('no band %s' % view['band'])
				label = 'Band %s (W/m\u00b2)' % bands.label(view['band'], unit)
			elif kind == 'wavelength':
				if view['wavelength'] is None:
					raise ValueError('no wavelength given')
				label = 'Spectral flux at %.6g %s (W/m\u00b2/%s)' % (view['wavelength']/spectral.WL_UNITS[unit], ut, ut)
			elif kind == 'weighted':
				view['w'] = spectral.band_weights(bands, view['weighting'], view.get('weights'), unit)
				if not N.any(view['w']):
					raise ValueError('the weights add up to 0')
				name = {'uniform': 'Mean', 'photopic': 'Photopic-weighted mean', 'custom': 'Weighted mean'}[view['weighting']]
				label = '%s of the bands (%s)' % (name, 'W/m\u00b2 per band' if self.spectral_quantity == 'band'
					else 'W/m\u00b2/%s' % ut)
			elif kind == 'mean_wavelength':
				label = 'Mean wavelength (%s)' % ut
			elif kind == 'exported':
				label = self.exported_view()
				if label is None:
					raise ValueError('no view exported')
			else:
				label = None
		except (ValueError, OSError) as err:
			self.message = 'fluxmap: %s' % err
			return self.update()
		self.flux_view = view
		self.band = view['band'] if kind == 'band' else None
		for e in self.registry:
			self._set_band_flux(e)
		if not hasattr(self, '_label_total'):
			self._label_total = self.label
		if label is None:
			label = self._label_total
			if self.flux_quantity == 'power':
				label = 'Power per cell (W)'
		elif self._per_power(kind): # per cell: W instead of W/m2
			label = label.replace('W/m\u00b2 per band', 'W per band').replace('(W/m\u00b2', '(W')
			label = label.replace('W/m\u00b2/', 'W/')
		if self.direction_filter is not None:
			from tracer.CoIn_rendering import directional
			label += ' [%s]' % directional.filter_text(self.direction_filter)
		self.label = label
		self._auto_limits = True
		group = self.group or (self.spectral_entries() if kind not in ('total', 'exported') else [])
		if kind != 'total' or self.direction_filter is not None:
			group = [e for e in group if e.has_flux()] or group
		self.show_group(group, reset=True)
		if not quiet:
			self.message = 'fluxmap: %s' % (label or 'total flux')
		self.update()

	def set_flux_quantity(self, quantity):
		"""
		What the fluxmaps show per cell: 'flux' (W/m2, the default) or 'power' (W: the flux
		times the cell area; band and wavelength views likewise per cell, the mean wavelength
		unchanged).
		"""
		if quantity not in ('flux', 'power'):
			raise ValueError("quantity is 'flux' or 'power', not %r" % quantity)
		self.flux_quantity = quantity
		self._show_view(dict(self.flux_view), quiet=True)
		self.message = 'fluxmap: %s per cell' % ('power' if quantity == 'power' else 'flux')
		self.update()

	def group_power(self, entries=None):
		"""Total power (W) intercepted by entries (default: the surfaces shown), from their absorbed flux and cell areas."""
		total = 0.
		for e in (self.group if entries is None else entries):
			for m in e.meshes:
				f = getattr(m, 'flux_total', m.flux)
				if f is not None:
					total += float(N.nansum(self._shown_flux(e, m, N.asarray(f, dtype=float)*self._face_areas(e, m))))
		return total

	def _per_power(self, kind):
		return self.flux_quantity == 'power' and kind not in ('mean_wavelength', 'exported')

	def _set_band_flux(self, e):
		"""Set entry's mesh flux to what the current flux view shows, per cell area or per cell (power)."""
		self._set_view_values(e)
		if self._per_power(self.flux_view['kind']):
			for m in e.meshes:
				if m.flux is not None:
					a = self._face_areas(e, m)
					m.flux = N.asarray(m.flux, dtype=float)*a if len(a) == len(m.flux) else m.flux

	def _set_view_values(self, e):
		"""Set entry's mesh flux to what the current flux view shows (None where it has no value)."""
		from tracer.CoIn_rendering import spectral
		for m in e.meshes:
			if not hasattr(m, 'flux_total'):
				m.flux_total = m.flux
		v = self.flux_view
		kind = v['kind']
		if kind == 'total' and self.direction_filter is None:
			for m in e.meshes:
				m.flux = m.flux_total
			return
		if kind == 'total': # the flux of the hits from the filter's directions
			for m, val in zip(e.meshes, self._filtered_flux(e)):
				m.flux = val
			return
		values = [None]*len(e.meshes)
		unit = self._unit()
		scale = spectral.WL_UNITS[unit]
		if kind == 'exported':
			for k, m in enumerate(e.meshes):
				v = m.stored.cell_data.get('shown') if self.is_stored(e) else None
				values[k] = None if v is None else N.asarray(v, dtype=float).ravel()
		elif kind == 'mean_wavelength':
			hits = self.spectral_hits(e)
			if hits is not None and hits.get('stored'): # exported exact spectra, per drawn face
				x = e.surface.stored_nodes()
				for k, m in enumerate(e.meshes):
					S = e.surface.stored_spectra(m.stored)
					if S is not None:
						values[k] = spectral.hit_mean_wavelengths(self._node_hits(x[0], S))/scale
			else:
				key = ('mean', id(e))
				got = self._spec_cells.get(key)
				if got is None or got[0] is not e:
					cm = spectral.cell_mean_wavelengths(e.surface, self.resolution_of(e), hits) if hits is not None else None
					got = (e, None, cm)
					self._spec_cells[key] = got
				cm = got[2]
				if cm is not None:
					for k, m in enumerate(e.meshes):
						if m.mesh_index < len(cm) and len(cm[m.mesh_index]) > (m.cells.max() if len(m.cells) else -1):
							values[k] = cm[m.mesh_index][m.cells]/scale
		elif kind == 'wavelength' and self.spectral_kind([e]) == 'polychromatic':
			got = self.entry_node_spectra(e)
			if got is not None:
				(x, sides), per = got
				for k, d in enumerate(per):
					if d is not None:
						values[k] = spectral.evaluate(x, sides, d[0], [v['wavelength']], [0])[:, 0]*scale
		else:
			data = self.entry_spectra(e)
			bands = self.bands
			for k, d in enumerate(data or []):
				if d is None:
					continue
				F = d[0] # (faces, bands), W/m2 per band
				if kind == 'band':
					values[k] = F[:, v['band']]
				elif kind == 'wavelength':
					inside = N.flatnonzero((bands.lo <= v['wavelength']) & (v['wavelength'] < bands.hi))
					values[k] = F[:, inside[0]]/(bands.widths[inside[0]]/scale) if len(inside) \
						else N.full(len(F), N.nan)
				elif kind == 'weighted':
					Q = spectral.to_quantity(F, bands, self.spectral_quantity, unit)
					values[k] = spectral.weighted_average(Q, v['w'])
		for m, val in zip(e.meshes, values):
			m.flux = val

	# Boxes: boundary boxes, acceleration tree cells

	def add_box_layer(self, name, label, builder):
		"""A layer of wireframe boxes, built by builder() (a node, or None if there is none) when first shown."""
		self.box_layers[name] = [label, builder, None]

	def set_boxes(self, name, on):
		label, builder, sw = self.box_layers[name]
		if sw is None:
			if not on:
				return
			node = builder()
			if node is None:
				self.message = 'no %s' % label.lower()
				self.update()
				return
			sw = coin.SoSwitch()
			sw.addChild(node)
			self.scene_root.addChild(sw)
			self.box_layers[name][2] = sw
		sw.whichChild = coin.SO_SWITCH_ALL if on else coin.SO_SWITCH_NONE
		self.update()

	def boxes_shown(self, name):
		sw = self.box_layers[name][2]
		return sw is not None and sw.whichChild.getValue() == coin.SO_SWITCH_ALL

	# Exploded view

	def set_explode(self, surfaces=None, objects=None, only=False):
		"""
		Space the surfaces out: each object moves away from the centre of its top assembly by
		objects times its offset from it, and each surface away from its object's centre by
		surfaces times its offset (0: in place). only: True to move the selection only (as it
		is now), False for all surfaces. Rays are not moved.
		"""
		if surfaces is not None:
			self.explode['surfaces'] = float(surfaces)
		if objects is not None:
			self.explode['objects'] = float(objects)
		if only is not None:
			self.explode['only'] = set(id(e.surface) for e in self.selection) if only else None
		self._apply_explode()
		self.update()

	def _scope(self):
		only = self.explode['only']
		return [e for e in self.registry if only is None or id(e.surface) in only]

	def _displacement(self, entry):
		t = self._explode_nodes.get(id(entry.surface))
		if t is None or not self._node_has(entry.node, t):
			return N.zeros(3)
		return self._explode_disp.get(id(entry.surface), N.zeros(3))

	def _apply_explode(self):
		fs, fo = self.explode['surfaces'], self.explode['objects']
		scope = self._scope() if (fs or fo) else []
		ids = set(id(e) for e in scope)
		groups = {}
		for e in scope:
			obj = e.parents[-1][0] if e.parents else None
			top = e.parents[0][0] if e.parents else None
			groups.setdefault(('obj', id(obj)), []).append(e)
			groups.setdefault(('top', id(top)), []).append(e)
		def center(es):
			c = N.array([self.center_of(e) for e in es])
			return (c.min(axis=0) + c.max(axis=0))/2.
		centers = {k: center(es) for k, es in groups.items()}
		for e in self.registry:
			d = N.zeros(3)
			if id(e) in ids:
				obj = e.parents[-1][0] if e.parents else None
				top = e.parents[0][0] if e.parents else None
				c_obj, c_top = centers[('obj', id(obj))], centers[('top', id(top))]
				d = fo*(c_obj - c_top) + fs*(self.center_of(e) - c_obj)
			self._set_displacement(e, d)

	def _set_displacement(self, entry, d):
		key = id(entry.surface)
		t = self._explode_nodes.get(key)
		if t is None or not self._node_has(entry.node, t):
			if not N.any(d):
				return
			t = coin.SoTranslation()
			entry.node.insertChild(t, 0)
			self._explode_nodes[key] = t
		# The translation is in the frame of the node's parent (the object): the global
		# displacement turned by the inverse of the object's global rotation.
		R = self.frame_of(entry, surface=False)[:3, :3]
		local = N.linalg.solve(R, N.asarray(d, dtype=float))
		t.translation = tuple(float(c) for c in local)
		self._explode_disp[key] = N.array(d, dtype=float)

	# Context menu

	def menu_items(self, entry):
		"""Lines of the context menu for a surface (entry) or for empty space (None): (text, action or None)."""
		items = []
		if entry is not None:
			s = entry.surface
			items.append(('Surface' + (" '%s'" % s.name if getattr(s, 'name', None) else '') +
				' (%s)' % type(s.get_geometry_manager()).__name__, None))
			items.append(('  Select surface', lambda: self.click(entry)))
			items.append(('  Add / remove from selection', lambda: self.click(entry, shift=True)))
			def pick(c, kind):
				def act():
					self.current = entry
					self.select_container(c, kind)
				return act
			for c, k in reversed(entry.parents):
				kind = 'object' if is_object(c) else 'assembly'
				items.append(('  Select ' + self._container_label(kind, c, k), pick(c, kind)))
			targets = self.selection if entry in self.selection else [entry]
		else:
			items.append(('Scene', None))
			items.append(('  Clear selection', lambda: self.click(None)))
			bg = [(name, lambda b=b, t=t: self.set_background(b, t)) for name, b, t in self.BACKGROUNDS]
			if 'pick_background' in self.hooks:
				bg.append(('Colour...', lambda: self.hooks['pick_background'](False)))
				bg.append(('Gradient...', lambda: self.hooks['pick_background'](True)))
			items.append(('  Background', bg))
			targets = list(self.registry)
		if self.selection:
			shown = self.group and set(map(id, self.group)) == set(map(id, self.selection))
			items.append(('  %s fluxmap of the selection' % ('Hide' if shown else 'Show'), self.toggle_flux))
		if any(self.is_stored(e) for e in targets):
			items.append(('  Resolution: as exported', None))
			items.append(('Close', self.close_menu))
			return items
		res = set(self.resolution_of(e) for e in targets)
		cur = res.pop() if len(res) == 1 else 'mixed'
		what = 'surface' if len(targets) == 1 else '%i surfaces' % len(targets)
		sub = [('%i%s' % (r, '   <' if r == cur else ''), lambda r=r, t=targets: self.set_counts(t, r))
			for r in self.RESOLUTIONS]
		sub.append(('default%s' % ('   <' if cur is None else ''), lambda t=targets: self.set_resolution(t, None)))
		axes = self.axes_of(targets)
		names = axes if axes else (None,)
		for k, name in enumerate(names):
			where = ' in %s' % name if name else ''
			ax = k if name else None
			sub.append(('finer%s (x2)' % where, lambda t=targets, ax=ax: self.refine(t, ax, 2.)))
			sub.append(('coarser%s (/2)' % where, lambda t=targets, ax=ax: self.refine(t, ax, .5)))
		items.append(('  Resolution of %s (now %s)' % (what, self.resolution_text(cur) if cur != 'mixed' else cur), sub))
		items.append(('Close', self.close_menu))
		return items

	@staticmethod
	def flat_menu(items):
		"""Menu lines with submenus expanded in place, for the overlay menu: (text, action or None)."""
		out = []
		for text, action in items:
			if isinstance(action, list):
				out.append((text, None))
				out.extend(('    ' + t, a) for t, a in action)
			else:
				out.append((text, action))
		return out

	def open_menu(self, entry, pos):
		"""Context menu for entry (None: empty space): native if hooks['menu'] is set, else in the overlay."""
		self.typing = None
		items = self.menu_items(entry)
		if 'menu' in self.hooks:
			self.update()
			self.hooks['menu'](items)
			return
		items = self.flat_menu(items)
		px, py = self._px()
		w = (max(len(t) for t, a in items) + 2)*self.CHAR_PX*px
		h = len(items)*self.LINE_PX*py
		x = min(max(pos[0], -1.), 1. - w)
		y = max(min(pos[1], 1.), -1. + h)
		self.menu = dict(items=items, origin=(x, y), width=w, hover=None, entry=entry)
		self._draw_menu()
		self.update()

	def close_menu(self):
		self.menu = None
		self._draw_menu()
		self.update()

	def menu_choose(self, i):
		items = self.menu['items']
		action = items[i][1] if 0 <= i < len(items) else None
		if action is None:
			return # a title line
		self.menu = None
		self._draw_menu()
		action()
		self.update()

	# Scene updates

	def update(self):
		"""Apply the state to the scene: fluxmap colours, highlights and overlays; tell the listeners."""
		self._apply_colors()
		self._apply_highlight()
		self._update_overlay()
		for f in list(getattr(self, 'listeners', [])):
			f()

	# Appearance

	def set_cmap(self, name):
		"""Colour map of the fluxmaps and colour bar (a matplotlib colour map name)."""
		import matplotlib
		cm = matplotlib.colormaps[name] # KeyError for an unknown name
		self.cmap = name
		n = self._bar_material.diffuseColor.getNum()
		rgb = cm(N.repeat(N.linspace(0., 1., n//2), 2))[:, :3]
		self._bar_material.diffuseColor.setValues(0, len(rgb), rgb.tolist())
		self.update()

	def set_lit(self, lit):
		"""Shade fluxmap faces with the scene lights (True) or draw their colours unlit (False)."""
		self.set_lighting('lights' if lit else 'flat')

	def set_lighting(self, lighting=None, shading=None):
		"""
		Lighting of the surfaces (see LIGHTINGS):
		- 'shaded' (default): every surface drawn with colour c*(1 - shading + shading*|cos|),
		  cos between the surface normal and the view direction (a GLSL shader): faces seen
		  face-on show their exact colour (the colour bar's), faces seen at grazing angles are
		  darker by the shading depth (0: flat colours, 1: black edge-on); smooth normals
		  across mesh edges up to CREASE_ANGLE. Independent of the scene lights.
		- 'flat': fluxmap faces unlit, exactly their colour bar colour (no shape cue); other
		  surfaces under the scene lights.
		- 'lights': everything under the six scene lights and the headlight, which add up: the
		  fluxmap colours are lighter than the colour bar's where lit face-on.
		"""
		if lighting is not None:
			if lighting not in self.LIGHTINGS:
				raise ValueError('lighting is one of %s, not %r' % (', '.join(self.LIGHTINGS), lighting))
			self.lighting = lighting
		if shading is not None:
			self.shading = float(N.clip(shading, 0., 1.))
		for e in self.registry:
			self._prepare(e)
		self.update()

	# GLSL of the 'shaded' lighting: the face colour (sent by Coin as the vertex colour) times
	# 1 - depth + depth*|cos|, cos between the (interpolated) normal and the view direction.
	SHADED_VERTEX = """
varying vec3 normal_eye; varying vec3 pos_eye; varying vec4 color;
void main() {
	normal_eye = gl_NormalMatrix*gl_Normal;
	pos_eye = (gl_ModelViewMatrix*gl_Vertex).xyz;
	color = gl_Color;
	gl_Position = ftransform();
}"""
	SHADED_FRAGMENT = """
uniform float depth; varying vec3 normal_eye; varying vec3 pos_eye; varying vec4 color;
void main() {
	float k = abs(dot(normalize(normal_eye), normalize(-pos_eye)));
	gl_FragColor = vec4(color.rgb*(1.0 - depth + depth*k), color.a);
}"""

	def _shaded(self, m):
		"""Switch, first in the mesh's separator, with the shared 'shaded' shader program (made on first use)."""
		if self._shader is None:
			sp = coin.SoShaderProgram()
			vs, fs = coin.SoVertexShader(), coin.SoFragmentShader()
			for obj, src in ((vs, self.SHADED_VERTEX), (fs, self.SHADED_FRAGMENT)):
				obj.sourceType = coin.SoShaderObject.GLSL_PROGRAM
				obj.sourceProgram = src
			depth = coin.SoShaderParameter1f()
			depth.name = 'depth'
			depth.value = self.shading
			fs.parameter.set1Value(0, depth)
			sp.shaderObject.set1Value(0, vs)
			sp.shaderObject.set1Value(1, fs)
			self._shader = (sp, depth)
		if id(m) not in self._shader_switches:
			sw = coin.SoSwitch() # does not isolate its state: the shader applies to the mesh
			sw.addChild(self._shader[0])
			sw.whichChild = coin.SO_SWITCH_NONE
			m.sep.insertChild(sw, 0)
			self._shader_switches[id(m)] = sw
		return self._shader_switches[id(m)]

	def _prepare(self, entry):
		"""Normals, shader and unlit switches of entry's meshes for the current lighting."""
		if self._shader is not None:
			self._shader[1].value = self.shading
		crease = self.CREASE_ANGLE if self.lighting != 'flat' else 0.
		for m in entry.meshes:
			for i in range(m.sep.getNumChildren()):
				c = m.sep.getChild(i)
				if c.isOfType(coin.SoShapeHints.getClassTypeId()):
					c.creaseAngle = crease
			if self.lighting == 'shaded':
				self._shaded(m).whichChild = coin.SO_SWITCH_ALL
			elif id(m) in self._shader_switches:
				self._shader_switches[id(m)].whichChild = coin.SO_SWITCH_NONE
			if id(m) in self._unlit_switches:
				self._unlit_switches[id(m)].whichChild = coin.SO_SWITCH_ALL \
					if self.lighting == 'flat' and id(entry) in self._colored else coin.SO_SWITCH_NONE

	@staticmethod
	def face_rgb(m):
		"""The colours mesh m shows where seen face-on: (faces, 3), or (1, 3) for one colour."""
		return N.array([c.getValue() for c in m.material.diffuseColor.getValues()])

	def transparency_of(self, entry):
		return self.transparency.get(id(entry.surface), entry.meshes[0].base.get('transparency', 0.))

	def set_cell_transparency(self, transparency, cells=None):
		"""Transparency of cells (default: the selected ones; see selected_cells()), with or without fluxmap."""
		t = float(N.clip(transparency, 0., 1.))
		for e, m, faces in (self.selected_cells() if cells is None else cells):
			d = self.cell_alpha.setdefault(self._cell_key(e, m), {})
			for f in faces:
				d[int(f)] = t
			if id(e) not in self._colored:
				self._restore(m, e)
		self.update()

	def set_cell_appearance(self, mode, rgb=None, cells=None):
		"""
		Colours of cells (default: the selected ones) without fluxmap: the fixed colour of mode
		(see set_appearance(): 'single' with rgb, or the colour of their object or surface);
		'optics': back to their surface's colours.
		"""
		for e, m, faces in (self.selected_cells() if cells is None else cells):
			key = self._cell_key(e, m)
			if mode == 'optics':
				d = self.cell_colors.get(key, {})
				for f in faces:
					d.pop(int(f), None)
			else:
				c = self._mode_color(e, mode, rgb if rgb is not None else self.appearance_of(e)[1])
				d = self.cell_colors.setdefault(key, {})
				for f in faces:
					d[int(f)] = tuple(float(x) for x in c)
			if id(e) not in self._colored:
				self._restore(m, e)
		self.update()

	def cell_appearance(self, e, m, face):
		"""(rgb, transparency) of a drawn face without fluxmap."""
		rgb, alpha = self._plain_arrays(e, m)
		return tuple(rgb[face]), float(alpha[face])

	def set_transparency(self, entries, transparency):
		"""Transparency of surfaces (in [0, 1]), with or without their fluxmap; kept when rebuilt."""
		t = float(N.clip(transparency, 0., 1.))
		for e in entries:
			self.transparency[id(e.surface)] = t
			self._apply_transparency(e)
		self.update()

	def _apply_transparency(self, entry):
		t = self.transparency.get(id(entry.surface))
		if t is None:
			return
		for m in entry.meshes:
			m.base['transparency'] = t
			if id(entry) not in self._colored:
				self._restore(m, entry)

	APPEARANCES = [ # value, name
		('optics', 'Optics colours'),
		('objects', 'One colour per object'),
		('surfaces', 'One colour per surface'),
		('single', 'One colour'),
	]
	PALETTE = [(.12, .47, .71), (1., .5, .05), (.17, .63, .17), (.84, .15, .16), (.58, .4, .74), (.55, .34, .29),
		(.89, .47, .76), (.5, .5, .5), (.74, .74, .13), (.09, .75, .81)] # tab10

	def set_appearance(self, mode, rgb=None, entries=None):
		"""
		Colours of surfaces without fluxmap: 'optics' (their optics' colours, as built),
		'objects' (a fixed colour per object), 'surfaces' (per surface) or 'single' (rgb, or the
		colour they had, for all of them). entries: the surfaces concerned (entries of the
		registry); None: all, and the default of surfaces drawn later.
		"""
		if mode not in [a for a, _ in self.APPEARANCES]:
			raise ValueError('appearance: one of %s' % ', '.join(a for a, _ in self.APPEARANCES))
		if entries is None:
			entries = self.registry
			self.appearances.clear()
			self.appearance = mode
			if rgb is not None:
				self.appearance_rgb = tuple(float(c) for c in rgb[:3])
		for e in entries:
			old = self.appearance_of(e)[1]
			self.appearances[id(e.surface)] = (mode, tuple(float(c) for c in rgb[:3]) if rgb is not None else old)
		for e in self.registry:
			if id(e) not in self._colored:
				for m in e.meshes:
					self._restore(m, e)
		self.update()

	def appearance_of(self, entry):
		"""(mode, rgb): how entry is coloured without fluxmap (see set_appearance())."""
		return self.appearances.get(id(entry.surface), (self.appearance, self.appearance_rgb))

	def fixed_color(self, entry):
		"""The fixed colour of entry in its appearance, or None (its optics' colours)."""
		mode, rgb = self.appearance_of(entry)
		return self._mode_color(entry, mode, rgb)

	def _mode_color(self, entry, mode, rgb):
		if mode == 'optics':
			return None
		if mode == 'single':
			return rgb
		def key(e):
			if mode == 'surfaces' or not e.parents:
				return id(e.surface)
			return id(e.parents[-1][0])
		order = []
		for e in self.registry:
			if key(e) not in order:
				order.append(key(e))
		return self.PALETTE[order.index(key(entry)) % len(self.PALETTE)]

	BACKGROUNDS = [ # name, bottom (or plain) colour, top colour of a gradient (None: plain)
		('Light', (.9, .9, .8), None),
		('White', (1., 1., 1.), None),
		('Grey', (.55, .55, .57), None),
		('Dark', (.13, .13, .15), None),
		('Black', (0., 0., 0.), None),
		('Sky gradient', (.96, .96, .97), (.52, .66, .86)), # the explorer's default
		('Dark gradient', (.04, .04, .06), (.30, .32, .38)),
	]

	def set_background(self, rgb, top=None):
		"""
		Background colour (RGB in [0, 1]); with top, a vertical gradient from rgb at the bottom
		to top. The overlay text turns black or white, and the selection-mode fade dark or
		light, to stay readable.
		"""
		self.background = tuple(float(c) for c in rgb[:3])
		self.background_top = None if top is None else tuple(float(c) for c in top[:3])
		lum = self._background_lum()
		self.text_rgb = (0., 0., 0.) if lum > .5 else (1., 1., 1.)
		self._text_material.diffuseColor = self.text_rgb
		if 'background' in self.hooks:
			self.hooks['background'](self.background)
		self._set_gradient()
		self._layout()
		self.update()

	def _background_lum(self):
		cols = [self.background] + ([self.background_top] if self.background_top else [])
		b = N.mean(cols, axis=0)
		return .2126*b[0] + .7152*b[1] + .0722*b[2]

	def _set_gradient(self):
		if self.background_top is None:
			self.gradient_switch.whichChild = coin.SO_SWITCH_NONE
			return
		lo, hi = self._rgba(self.background, 1.), self._rgba(self.background_top, 1.)
		self._set_quads(*self._gradient_nodes, [[(-1, -1), (1, -1), (1, 1), (-1, 1)]], [[lo, lo, hi, hi]])
		self.gradient_switch.whichChild = coin.SO_SWITCH_ALL

	def _build_background(self):
		"""
		Gradient background: a screen-filling quad drawn first, from a callback with its own
		render action (not part of the scene for bounding boxes or picking), without depth.
		self.background_node goes at the start of the scene graph.
		"""
		self.background_scene = coin.SoSeparator()
		cam = coin.SoOrthographicCamera()
		cam.viewportMapping = coin.SoCamera.LEAVE_ALONE
		cam.aspectRatio = 1.
		cam.height = 2.
		cam.position = (0., 0., 5.)
		cam.nearDistance, cam.farDistance = 1., 10.
		self.background_scene.addChild(cam)
		db = coin.SoDepthBuffer()
		db.test = False
		db.write = False
		self.background_scene.addChild(db)
		lm = coin.SoLightModel()
		lm.model = coin.SoLightModel.BASE_COLOR
		self.background_scene.addChild(lm)
		self.gradient_switch = coin.SoSwitch()
		quad = coin.SoSeparator()
		self._gradient_nodes = self._quads(quad)
		self.gradient_switch.addChild(quad)
		self.background_scene.addChild(self.gradient_switch)
		self.background_node = coin.SoCallback()
		self.background_node.setCallback(self._draw_background)
		self._background_action = None
		self._set_gradient()

	def _draw_background(self, userdata, action):
		if self.background_top is None or not action.isOfType(coin.SoGLRenderAction.getClassTypeId()):
			return
		if action.getCurPathCode() != coin.SoAction.NO_PATH:
			# Transparent surfaces are drawn last, along their paths, and the nodes before
			# them (this one too) are traversed again then: drawn on the first traversal only.
			return
		vp = coin.SoViewportRegionElement.get(action.getState())
		if self._background_action is None:
			self._background_action = coin.SoGLRenderAction(vp)
		self._background_action.setViewportRegion(vp)
		try:
			from tracer.CoIn_rendering.rendering import _libgl
			gl = _libgl()
		except OSError:
			gl = None
		if gl is not None:
			_gl_save(gl)
			gl.glDisable(0x0BE2) # GL_BLEND
			gl.glDisable(0x0B50) # GL_LIGHTING
			gl.glDisable(0x0B71) # GL_DEPTH_TEST
			gl.glDepthMask(0)
		try:
			self._background_action.apply(self.background_scene)
		finally:
			if gl is not None:
				# The scene is drawn over it: no depth may be left from the quad.
				gl.glDepthMask(1)
				gl.glClear(0x0100) # GL_DEPTH_BUFFER_BIT
				_gl_restore(gl)

	def fade_color(self):
		"""
		RGB and opacity at the frame of the selection-mode fade, contrasting with the
		background: dark on light backgrounds, white on dark ones.
		"""
		if self._background_lum() > .5:
			return (.1, .1, .15), .55
		return (1., 1., 1.), .75

	def set_font_size(self, size):
		"""Size in points of the overlay text (colour bar labels, menu, info and status)."""
		self.font_size = float(size)
		self.font.size = self.font_size
		if self.menu is not None:
			self._draw_menu()
		self.update()

	def clear_selection(self):
		self.selection, self.current, self.message = [], None, ''
		self.clear_cells(quiet=True)
		self.update()

	def set_rays(self, show=None, **settings):
		"""
		Show or hide the rays and change how they are drawn: settings of Renderer.rays()
		(max_rays, color ('level', 'energy' or an RGB tuple), line_width, fade, transparency,
		style ('lines' or 'points'), cmap, seed). The rays are rebuilt.
		"""
		if self._rays_builder is None:
			self.message = 'no rays: trace with tree=True'
			return self.update()
		unknown = set(settings) - set(self.ray_settings)
		if unknown:
			raise TypeError('unknown ray settings: %s' % ', '.join(sorted(unknown)))
		self.ray_settings.update(settings)
		if show is not None:
			self.rays_shown = bool(show)
		self._rays_builder(self.rays_shown, dict(self.ray_settings))
		self.update()

	def _apply_colors(self):
		shown = set(id(e) for e in self.group if e.has_flux())
		for e in self.registry:
			if id(e) in shown:
				for m in e.meshes:
					if m.flux is None:
						continue
					rgb, alpha = face_colors(m.flux, self.vmin, self.vmax, self.trans, self.cmap)
					k = self.flux_faces(e, m)
					colors, alphas = self._cell_overrides(e, m)
					if k is not None or alphas: # only the selected cells coloured, or cells' transparency
						prgb, palpha = self._plain_arrays(e, m)
						if k is None:
							k = N.arange(len(rgb))
						prgb[k] = rgb[k]
						if alpha is not None:
							palpha[k] = N.asarray(alpha)[k]
						for f, t in alphas.items():
							if f < len(palpha):
								palpha[f] = t
						rgb, alpha = prgb, palpha
					n = len(rgb)
					m.material.diffuseColor.setValues(0, n, rgb.tolist())
					m.material.diffuseColor.setNum(n)
					a = alpha if alpha is not None else m.plain_alpha
					if a is not None:
						m.material.transparency.setValues(0, n, N.asarray(a, dtype=float).tolist())
						m.material.transparency.setNum(n)
					else:
						m.material.transparency.setValue(m.base.get('transparency', 0.))
					m.set_binding(coin.SoMaterialBinding.PER_FACE)
					if self.lighting == 'flat':
						self._unlit(m).whichChild = coin.SO_SWITCH_ALL
			elif id(e) in self._colored:
				for m in e.meshes:
					self._restore(m, e)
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
	def n_faces(m):
		return len(m.coord_index)//5

	def _cell_overrides(self, e, m):
		if e is None:
			return {}, {}
		key = self._cell_key(e, m)
		return self.cell_colors.get(key) or {}, self.cell_alpha.get(key) or {}

	def _plain_arrays(self, e, m):
		"""(rgb (faces, 3), transparency (faces,)) of mesh m without fluxmap, cell colours and transparency included."""
		n = self.n_faces(m)
		fixed = self.fixed_color(e) if e is not None else None
		if fixed is not None:
			rgb = N.tile(N.asarray(fixed, dtype=float), (n, 1))
		elif m.plain_rgb is not None and len(m.plain_rgb) == n:
			rgb = N.array(m.plain_rgb, dtype=float)
		else:
			rgb = N.tile(N.asarray(m.base['diffuseColor'], dtype=float)[:3], (n, 1))
		if fixed is None and m.plain_alpha is not None and len(m.plain_alpha) == n:
			alpha = N.array(m.plain_alpha, dtype=float)
		else:
			alpha = N.full(n, float(m.base.get('transparency', 0.)))
		colors, alphas = self._cell_overrides(e, m)
		for f, c in colors.items():
			if f < n:
				rgb[f] = c
		for f, t in alphas.items():
			if f < n:
				alpha[f] = t
		return rgb, alpha

	def _restore(self, m, entry=None):
		"""Mesh m without fluxmap: its optics' material, or the fixed colour of entry's appearance (and its cells')."""
		colors, alphas = self._cell_overrides(entry, m)
		if colors or alphas:
			rgb, alpha = self._plain_arrays(entry, m)
			mat = m.material
			mat.diffuseColor.setValues(0, len(rgb), rgb.tolist())
			mat.diffuseColor.setNum(len(rgb))
			mat.transparency.setValues(0, len(alpha), alpha.tolist())
			mat.transparency.setNum(len(alpha))
			m.set_binding(coin.SoMaterialBinding.PER_FACE)
			return
		mat = m.material
		fixed = self.fixed_color(entry) if entry is not None else None
		mat.diffuseColor.setValue(*(fixed if fixed is not None else m.base['diffuseColor']))
		mat.transparency.setValue(m.base.get('transparency', 0.))
		if fixed is not None:
			mat.diffuseColor.setNum(1)
			mat.transparency.setNum(1)
			m.set_binding(coin.SoMaterialBinding.OVERALL)
		elif m.plain_rgb is not None:
			n = len(m.plain_rgb)
			mat.diffuseColor.setValues(0, n, N.asarray(m.plain_rgb, dtype=float).tolist())
			if m.plain_alpha is not None:
				mat.transparency.setValues(0, n, N.asarray(m.plain_alpha, dtype=float).tolist())
			m.set_binding(coin.SoMaterialBinding.PER_FACE)
		else:
			m.set_binding(coin.SoMaterialBinding.OVERALL)

	@staticmethod
	def _border_edges(m):
		"""(n, 2) point indices of the edges of mesh m's drawn faces that only one drawn face uses."""
		if m.shape is not None and m.cells is not None and len(m.cells) == len(m.coord_index)//5:
			# a grid of points: straight from the grid of drawn faces, without sorting
			nr, nc = m.shape
			# drawn faces, framed by a row (column) of undrawn ones
			Fr = N.zeros((nr + 1, nc - 1), dtype=bool)
			Fr[1:-1].flat[m.cells] = True
			Fc = N.zeros((nr - 1, nc + 1), dtype=bool)
			Fc[:, 1:-1] = Fr[1:-1]
			i, j = N.nonzero(Fr[:-1] ^ Fr[1:]) # along the rows: points (i, j)-(i, j+1)
			a = i*nc + j
			k, l = N.nonzero(Fc[:, :-1] ^ Fc[:, 1:]) # along the columns: points (k, l)-(k+1, l)
			b = k*nc + l
			return N.stack([N.concatenate([a, b]), N.concatenate([a + 1, b + nc])], axis=1)
		idx = N.reshape(N.asarray(m.coord_index, dtype=N.int64), (-1, 5))[:, :4]
		edges = N.stack([idx, N.roll(idx, -1, axis=1)], axis=-1).reshape(-1, 2)
		lo, hi = edges.min(axis=1), edges.max(axis=1)
		key = lo*(int(hi.max()) + 1 if len(hi) else 1) + hi # each edge as one integer: 1D unique
		uniq, inv, cnt = N.unique(key, return_inverse=True, return_counts=True)
		return edges[cnt[N.ravel(inv)] == 1]

	def _outline_style(self):
		"""The nodes drawing outlines (unpickable, unlit, thick orange lines), shared by all of them."""
		if getattr(self, '_outline_style_node', None) is None:
			g = coin.SoGroup()
			ps = coin.SoPickStyle()
			ps.style = coin.SoPickStyle.UNPICKABLE
			g.addChild(ps)
			lm = coin.SoLightModel()
			lm.model = coin.SoLightModel.BASE_COLOR
			g.addChild(lm)
			ds = coin.SoDrawStyle()
			ds.lineWidth = 3.
			g.addChild(ds)
			mat = coin.SoMaterial()
			mat.diffuseColor = (1., .45, 0.)
			g.addChild(mat)
			b = coin.SoMaterialBinding()
			b.value = coin.SoMaterialBinding.OVERALL
			g.addChild(b)
			self._outline_style_node = g
		return self._outline_style_node

	def _outline(self, entry):
		"""Switches holding the border lines of each mesh of entry, made on first use (hidden)."""
		if id(entry) in self._outlines:
			return self._outlines[id(entry)]
		style = self._outline_style()
		switches = []
		for m in entry.meshes:
			border = self._border_edges(m)
			sw = coin.SoSwitch()
			sep = coin.SoSeparator()
			sep.addChild(style)
			ils = coin.SoIndexedLineSet()
			lines = N.c_[border, N.full(len(border), -1)].ravel().tolist()
			ils.coordIndex.setValues(0, len(lines), lines)
			sep.addChild(ils)
			sw.addChild(sep)
			m.sep.addChild(sw)
			switches.append(sw)
		self._outlines[id(entry)] = switches
		self.__dict__.setdefault('_outline_shown', {})[id(entry)] = False
		return switches

	def _apply_highlight(self):
		sel = set(id(e) for e in self.selection)
		shown = self.__dict__.setdefault('_outline_shown', {})
		for e in self.registry:
			if id(e) in sel or id(e) in self._outlines:
				on = id(e) in sel
				switches = self._outline(e)
				if shown.get(id(e)) is on:
					continue # unchanged: pivy field access is slow on thousands of surfaces
				value = coin.SO_SWITCH_ALL if on else coin.SO_SWITCH_NONE
				for sw in switches:
					sw.whichChild.setValue(value)
				shown[id(e)] = on

	# Overlays

	BAR = (.86, .90, -.55, .55) # colour bar x0, x1, y0, y1 before its offset
	HIGHLIGHT = (1., .45, 0.)

	def _text(self, x, y, justification=coin.SoText2.LEFT, parent=None, material=False):
		sep = coin.SoSeparator()
		tr = coin.SoTranslation()
		tr.translation = (x, y, 0.)
		sep.addChild(tr)
		if material:
			mat = coin.SoMaterial()
			mat.diffuseColor = self.text_rgb
			sep.addChild(mat)
		t = coin.SoText2()
		t.justification = justification
		sep.addChild(t)
		(self.overlay if parent is None else parent).addChild(sep)
		return (t, mat) if material else t

	@staticmethod
	def _rgba(rgb, alpha):
		r, g, b = (int(round(255*c)) for c in rgb)
		return (r << 24) | (g << 16) | (b << 8) | int(round(255*alpha))

	def _quads(self, parent):
		"""A node set for quads with per-vertex RGBA: returns its SoVertexProperty and SoFaceSet."""
		vp = coin.SoVertexProperty()
		vp.materialBinding = coin.SoVertexProperty.PER_VERTEX
		fs = coin.SoFaceSet()
		fs.vertexProperty = vp
		parent.addChild(fs)
		return vp, fs

	@staticmethod
	def _set_quads(vp, fs, quads, colors):
		"""quads: (n, 4, 2) corners; colors: (n, 4) packed RGBA."""
		quads = N.asarray(quads, dtype=float).reshape(-1, 2)
		pts = N.c_[quads, N.zeros(len(quads))]
		vp.vertex.setValues(0, len(pts), pts.tolist())
		vp.vertex.setNum(len(pts))
		cols = [int(c) for c in N.ravel(colors)]
		vp.orderedRGBA.setValues(0, len(cols), cols)
		vp.orderedRGBA.setNum(len(cols))
		fs.numVertices.setValues(0, len(pts)//4, [4]*(len(pts)//4))
		fs.numVertices.setNum(len(pts)//4)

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
		db = coin.SoDepthBuffer() # drawn in order, each over the previous
		db.test = False
		db.write = False
		self.overlay.addChild(db)
		lm = coin.SoLightModel()
		lm.model = coin.SoLightModel.BASE_COLOR
		self.overlay.addChild(lm)
		self.font = coin.SoFont()
		self.font.name = self.FONT
		self.font.size = self.font_size
		self.overlay.addChild(self.font)

		# Selection-mode fade: white bands along the window frame, from translucent to transparent.
		self.fade_switch = coin.SoSwitch()
		fade = coin.SoSeparator()
		self._fade_nodes = self._quads(fade)
		self.fade_switch.addChild(fade)
		self.overlay.addChild(self.fade_switch)

		mat = coin.SoMaterial()
		mat.diffuseColor = self.text_rgb
		self.overlay.addChild(mat)
		self._text_material = mat
		self.info_text = self._text(-.98, .95)
		self.status_text = self._text(-.98, -.95)
		self.help_text = self._text(.98, -.70, coin.SoText2.RIGHT)

		# Colour bar: a quad strip with per-vertex colours, and its labels, moved together.
		self.bar_switch = coin.SoSwitch()
		group = coin.SoSeparator()
		self.bar_translation = coin.SoTranslation()
		group.addChild(self.bar_translation)
		bar = coin.SoSeparator()
		x0, x1, y0, y1 = self.BAR
		nseg = 32
		ys = N.linspace(y0, y1, nseg + 1)
		pts = N.c_[N.tile([x0, x1], nseg + 1), N.repeat(ys, 2), N.zeros(2*(nseg + 1))]
		co = coin.SoCoordinate3()
		co.point.setValues(0, len(pts), pts.tolist())
		bar.addChild(co)
		import matplotlib
		rgb = matplotlib.colormaps[self.cmap](N.repeat(N.linspace(0., 1., nseg + 1), 2))[:, :3]
		bmat = coin.SoMaterial()
		bmat.diffuseColor.setValues(0, len(rgb), rgb.tolist())
		bar.addChild(bmat)
		self._bar_material = bmat
		bb = coin.SoMaterialBinding()
		bb.value = coin.SoMaterialBinding.PER_VERTEX
		bar.addChild(bb)
		qm = coin.SoQuadMesh()
		qm.verticesPerRow = 2
		qm.verticesPerColumn = nseg + 1
		bar.addChild(qm)
		group.addChild(bar)
		self._label_pos = [(x0 - .02, y) for y in (y0, .5*(y0 + y1), y1)]
		labels = [self._text(x, y, coin.SoText2.RIGHT, group, material=True) for x, y in self._label_pos]
		self.bar_labels = [t for t, m in labels]
		self.bar_label_materials = [m for t, m in labels]
		self.bar_title = self._text(.5*(x0 + x1), y1 + .06, coin.SoText2.CENTER, group)
		self.bar_range = self._text(x1 + .08, y0 - .08, coin.SoText2.RIGHT, group)
		self.bar_switch.addChild(group)
		self.overlay.addChild(self.bar_switch)

		# Context menu, rebuilt when opened.
		self.menu_root = coin.SoSeparator()
		self.overlay.addChild(self.menu_root)
		self._menu_hover_nodes = None

		# Drawn with its own render action, from a callback under an annotation (after the
		# scene, transparent objects included): the overlay is not part of the scene for
		# bounding boxes (view all) or picking.
		self.overlay_node = coin.SoAnnotation()
		cb = coin.SoCallback()
		cb.setCallback(self._draw_overlay)
		self.overlay_node.addChild(cb)
		self._overlay_action = None
		self._layout()

	def _layout(self, size=None):
		"""Geometry that depends on the viewport size in pixels: the selection-mode fade."""
		if size is not None:
			self.size = tuple(int(s) for s in size)
		px, py = self._px()
		wx, wy = self.FADE_PX*px, self.FADE_PX*py
		rgb, alpha = self.fade_color()
		edge, inner = self._rgba(rgb, alpha), self._rgba(rgb, 0.)
		quads = [
			[(-1, -1), (1, -1), (1 - wx, -1 + wy), (-1 + wx, -1 + wy)],  # bottom
			[(1, -1), (1, 1), (1 - wx, 1 - wy), (1 - wx, -1 + wy)],      # right
			[(1, 1), (-1, 1), (-1 + wx, 1 - wy), (1 - wx, 1 - wy)],      # top
			[(-1, 1), (-1, -1), (-1 + wx, -1 + wy), (-1 + wx, 1 - wy)],  # left
		]
		self._set_quads(*self._fade_nodes, quads, [[edge, edge, inner, inner]]*4)

	def _place_bar(self):
		self.bar_translation.translation = (float(self.bar_offset[0]), float(self.bar_offset[1]), 0.)

	def _draw_menu(self):
		self.menu_root.removeAllChildren()
		self._menu_hover_nodes = None
		if self.menu is None:
			return
		px, py = self._px()
		x0, y0 = self.menu['origin']
		w, lh = self.menu['width'], self.LINE_PX*py
		items = self.menu['items']
		h = len(items)*lh
		bg = self._quads(self.menu_root)
		frame = self._rgba((.55, .55, .55), 1.)
		fill = self._rgba((.98, .98, .96), .94)
		self._set_quads(*bg, [
			[(x0 - px, y0 - h - py), (x0 + w + px, y0 - h - py), (x0 + w + px, y0 + py), (x0 - px, y0 + py)],
			[(x0, y0 - h), (x0 + w, y0 - h), (x0 + w, y0), (x0, y0)]], [[frame]*4, [fill]*4])
		self._menu_hover_nodes = self._quads(self.menu_root)
		self._draw_menu_hover()
		for i, (text, action) in enumerate(items):
			t, mat = self._text(x0 + 6*px, y0 - (i + 1)*lh + 4*py, coin.SoText2.LEFT, self.menu_root, material=True)
			mat.diffuseColor = (0., 0., 0.) if action is not None else (.35, .35, .35)
			self._set_lines(t, [text])

	def _draw_menu_hover(self):
		if self._menu_hover_nodes is None:
			return
		i = self.menu.get('hover') if self.menu else None
		if i is None or self.menu['items'][i][1] is None:
			self._set_quads(*self._menu_hover_nodes, N.zeros((0, 4, 2)), [])
			return
		px, py = self._px()
		x0, y0 = self.menu['origin']
		w, lh = self.menu['width'], self.LINE_PX*py
		c = self._rgba(self.HIGHLIGHT, .35)
		self._set_quads(*self._menu_hover_nodes, [[(x0, y0 - (i + 1)*lh), (x0 + w, y0 - (i + 1)*lh),
			(x0 + w, y0 - i*lh), (x0, y0 - i*lh)]], [[c]*4])

	def _draw_overlay(self, userdata, action):
		if not action.isOfType(coin.SoGLRenderAction.getClassTypeId()):
			return
		vp = coin.SoViewportRegionElement.get(action.getState())
		size = tuple(vp.getViewportSizePixels())
		if size != self.size:
			self._layout(size)
			if self.menu is not None:
				self._draw_menu()
		if self.viewer is not None and (self.fade_switch.whichChild.getValue() == coin.SO_SWITCH_ALL) != self.viewing:
			self._update_overlay() # mode switched from the viewer's own controls
		if self._overlay_action is None:
			self._overlay_action = coin.SoGLRenderAction(vp)
			self._overlay_action.setTransparencyType(coin.SoGLRenderAction.BLEND)
		self._overlay_action.setViewportRegion(vp)
		try:
			from tracer.CoIn_rendering.rendering import _libgl
			gl = _libgl()
		except OSError:
			gl = None
		if gl is not None:
			# The viewer's GL state (e.g. blending of transparent objects) must not leak into
			# the overlay's action, nor the overlay's into the viewer's.
			_gl_save(gl)
			# A fresh action assumes default GL state, so it would not switch these off itself.
			gl.glDisable(0x0BE2) # GL_BLEND
			gl.glDisable(0x0B50) # GL_LIGHTING
			gl.glClear(0x0100) # depth buffer: the overlay is drawn over the scene
		try:
			self._overlay_action.apply(self.overlay)
		finally:
			if gl is not None:
				_gl_restore(gl)

	@staticmethod
	def _set_lines(text_node, lines):
		text_node.string.setValues(0, len(lines), [str(l) for l in lines])
		text_node.string.setNum(len(lines))

	def cells_summary(self):
		"""Lines on the selected cells: count, area, values shown (flux or power), power; [] if none."""
		sel = self.selected_cells()
		if not sel:
			return []
		n = sum(len(f) for e, m, f in sel)
		ns = len(set(id(e) for e, m, f in sel))
		area, power, vals = 0., 0., []
		for e, m, faces in sel:
			a = N.asarray(self._face_areas(e, m), dtype=float)[faces]
			area += float(a.sum())
			ft = getattr(m, 'flux_total', m.flux)
			if ft is not None:
				power += float(N.nansum(N.asarray(ft, dtype=float)[faces]*a))
			if m.flux is not None:
				vals.append(N.asarray(m.flux, dtype=float)[faces])
		lines = ['%i cell%s selected on %i surface%s' % (n, 's' if n != 1 else '', ns, 's' if ns != 1 else ''),
			'  area: %s m2' % _fmt(area)]
		v = N.concatenate(vals) if vals else N.array([])
		v = v[N.isfinite(v)]
		if len(v):
			unit = 'W per cell' if self.flux_quantity == 'power' else 'W/m2'
			lines.append('  values: %s to %s, mean %s (%s)' % (_fmt(v.min()), _fmt(v.max()), _fmt(v.mean()), unit))
			lines.append('  power: %s W' % _fmt(power))
		else:
			lines.append('  no fluxmap on these cells')
		return lines

	def info_lines(self):
		cells = self.cells_summary()
		lines = self._surface_lines()
		return cells + ([''] if cells and lines else []) + lines

	def _surface_lines(self):
		if self.current is None:
			if self.selection:
				return ['%i surfaces selected' % len(self.selection)]
			return []
		lines = surface_info(self.current)
		if self.is_stored(self.current):
			lines.insert(1, '  cells: %s (as exported)' % ', '.join(str(len(m.cells)) for m in self.current.meshes))
			if len(self.selection) > 1:
				lines = ['%i surfaces selected; last clicked:' % len(self.selection)] + lines
			return lines
		res = self.resolution_of(self.current)
		cells = ', '.join('%i x %i' % (m.shape[0] - 1, m.shape[1] - 1) for m in self.current.meshes
			if getattr(m, 'shape', None))
		axes = getattr(self.current.surface.get_geometry_manager(), 'resolution_axes', None)
		lines.insert(1, '  resolution: %s; cells %s%s' % (self.resolution_text(res), cells,
			' (%s x %s)' % axes if axes else ''))
		if len(self.selection) > 1:
			lines = ['%i surfaces selected; last clicked:' % len(self.selection)] + lines
		return lines

	def status_line(self):
		mode = 'VIEW (Tab: select)' if self.viewing else 'SELECT (Tab: view)'
		if self.typing is not None:
			return '%s | %s = %s_   (Enter: apply, Esc or other key: cancel)' % ((mode,) + tuple(self.typing))
		parts = [mode]
		if self.group:
			parts.append('fluxmap: %i surface%s, vmin %s, vmax %s' % (len(self.group),
				's' if len(self.group) > 1 else '', _fmt(self.vmin), _fmt(self.vmax)))
		if self.message:
			parts.append(self.message)
		parts.append('h: help')
		return ' | '.join(parts)

	def _bar_on(self):
		return bool(self.group) and any(e.has_flux() for e in self.group)

	def _update_overlay(self):
		# The fade tells a live viewer is in selection mode: not drawn without one (screenshots).
		fade = not self.viewing and (self.viewer is not None or self.fade_without_viewer)
		self.fade_switch.whichChild = coin.SO_SWITCH_ALL if fade else coin.SO_SWITCH_NONE
		self._set_lines(self.info_text, self.info_lines() if self.overlay_info else [''])
		self._set_lines(self.status_text, [self.status_line()] if self.overlay_status else [''])
		self._set_lines(self.help_text, HELP if self.show_help else [''])
		on = self._bar_on()
		self.bar_switch.whichChild = coin.SO_SWITCH_ALL if on else coin.SO_SWITCH_NONE
		self._place_bar()
		if on:
			vals = (self.vmin, .5*(self.vmin + self.vmax), self.vmax)
			for i, (t, m, v) in enumerate(zip(self.bar_labels, self.bar_label_materials, vals)):
				which = ('vmin', None, 'vmax')[i]
				if self.typing is not None and self.typing[0] == which:
					self._set_lines(t, [self.typing[1] + '_'])
					m.diffuseColor = self.HIGHLIGHT
				else:
					self._set_lines(t, [_fmt(float('%.4g' % v))])
					m.diffuseColor = self.text_rgb
			self._set_lines(self.bar_title, [self.label])
			dr = self.data_range()
			self._set_lines(self.bar_range, ['data %s to %s' % (_fmt(float('%.4g' % dr[0])), _fmt(float('%.4g' % dr[1])))] if dr else [''])
		else:
			for t in self.bar_labels + [self.bar_title, self.bar_range]:
				self._set_lines(t, [''])

	# Coin events (scene graph: select mode, without attach())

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
		if ev.wasCtrlDown():
			cell = self.cell_at(entry, pp) if entry is not None else None
			if cell is None:
				if not ev.wasShiftDown():
					self.clear_cells()
			else:
				self.click_cell(entry, cell[0], cell[1], add=ev.wasShiftDown())
		else:
			self.click(entry, shift=ev.wasShiftDown())
		node.setHandled()

	_SPECIAL = None

	@classmethod
	def _key_name(cls, ev):
		if cls._SPECIAL is None:
			K = coin.SoKeyboardEvent
			cls._SPECIAL = {K.RETURN: 'Enter', K.PAD_ENTER: 'Enter', K.BACKSPACE: 'Backspace',
				K.ESCAPE: 'Escape', K.TAB: 'Tab'}
		ch = cls._SPECIAL.get(ev.getKey())
		if ch is None:
			ch = ev.getPrintableCharacter()
			if not ch or ch == '\x00':
				return None
		return ch

	def _on_key(self, userdata, node):
		ev = node.getEvent()
		if ev.getState() != coin.SoButtonEvent.DOWN:
			return
		ch = self._key_name(ev)
		if ch is not None and self.key(ch):
			node.setHandled()

	# Viewer events (raw, before the viewer: both modes)

	def attach(self, viewer, window=None):
		"""
		Take the viewer's events before it does: Tab switches viewing and selection (Esc no
		longer does), right-click opens the context menu, the colour bar can be dragged and
		its vmin and vmax labels clicked to type a value, and keys work in both modes.

		With PySide2, Qt event filters do this: one on the viewer's GL widget, and one on the
		application for Tab, which then switches modes wherever the focus is in window (the
		viewer's top-level window by default), except in text fields. (pivy's own event
		callback crashes on key events once shiboken2 is importable.) Without PySide2, the
		viewer's event callback is used.
		"""
		self.viewer = viewer
		viewer.setPopupMenuEnabled(False)
		try:
			import shiboken2
			from PySide2 import QtCore, QtWidgets
		except ImportError:
			from pivy.gui import soqt
			self._devices = (soqt.SoQtKeyboard(), soqt.SoQtMouse())
			self._wrap_event = None
			viewer.setEventCallback(self._on_raw_event, None)
		else:
			self._qt = (QtCore, QtWidgets)
			self._gl_widget = shiboken2.wrapInstance(int(viewer.getGLWidget().this), QtWidgets.QWidget)
			self._window = window if window is not None else self._gl_widget.window()
			cls = _qt_filter_class()
			self._gl_filter = cls(self._on_qt_event)
			self._gl_widget.installEventFilter(self._gl_filter)
			self._tab_filter = cls(self._on_app_event)
			QtWidgets.QApplication.instance().installEventFilter(self._tab_filter)
			self._gl_widget.setMouseTracking(True) # hover: pointer shape over the colour bar
			self._setup_qt_feedback()
		self.update()

	# Qt events (with PySide2)

	def _setup_qt_feedback(self):
		"""
		Light feedback drawn by Qt over the GL widget, without redrawing the scene: an outline
		where a dragged colour bar goes, and the pointer shape over the bar and its labels.
		"""
		QtCore, QtWidgets = self._qt
		w = self._gl_widget
		frame = QtWidgets.QFrame(w)
		frame.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
		r, g, b = (int(round(255*c)) for c in self.HIGHLIGHT)
		frame.setStyleSheet('QFrame { border: 2px dashed rgb(%i, %i, %i); background: rgba(%i, %i, %i, 40); '
			'border-radius: 4px; }' % (r, g, b, r, g, b))
		frame.hide()
		self._drag_frame = frame

		def outline(rect):
			if rect is None:
				frame.hide()
				return
			x0, y0, x1, y1 = rect
			W, H = w.width(), w.height()
			left, right = (x0 + 1.)/2.*W, (x1 + 1.)/2.*W
			top, bottom = (1. - y1)/2.*H, (1. - y0)/2.*H
			frame.setGeometry(int(left), int(top), max(int(right - left), 4), max(int(bottom - top), 4))
			frame.show()
			frame.raise_()
		self.hooks.setdefault('drag_outline', outline)

		shapes = {'move': QtCore.Qt.OpenHandCursor, 'grab': QtCore.Qt.ClosedHandCursor,
			'text': QtCore.Qt.IBeamCursor}
		saved = []
		def cursor(shape):
			if shape is None:
				if saved:
					w.setCursor(saved.pop())
				return
			if not saved:
				saved.append(w.cursor()) # the viewer's own, restored when leaving the bar
			w.setCursor(shapes[shape])
		self.hooks.setdefault('cursor', cursor)

		box = QtWidgets.QFrame(w)
		box.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
		box.setStyleSheet('QFrame { border: 1px solid rgb(%i, %i, %i); background: rgba(%i, %i, %i, 30); }'
			% (r, g, b, r, g, b))
		box.hide()
		self._box_frame = box
		def box_outline(rect):
			if rect is None:
				box.hide()
				return
			x0, y0, x1, y1 = rect
			W, H = w.width(), w.height()
			left, right = (x0 + 1.)/2.*W, (x1 + 1.)/2.*W
			top, bottom = (1. - y1)/2.*H, (1. - y0)/2.*H
			box.setGeometry(int(left), int(top), max(int(right - left), 1), max(int(bottom - top), 1))
			box.show()
			box.raise_()
		self.hooks.setdefault('box_outline', box_outline)

		def pick_background(gradient):
			from PySide2 import QtGui
			parent = w.window()
			c = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*self.background), parent,
				'Background, bottom' if gradient else 'Background')
			if not c.isValid():
				return
			bottom = (c.redF(), c.greenF(), c.blueF())
			top = None
			if gradient:
				c = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*(self.background_top or bottom)),
					parent, 'Background, top')
				if not c.isValid():
					return
				top = (c.redF(), c.greenF(), c.blueF())
			self.set_background(bottom, top)
		self.hooks.setdefault('pick_background', pick_background)

		# Seek mode: a cross pointer until the click; the viewer's own seek key sent to it.
		def seek(on):
			if on:
				w.setCursor(QtCore.Qt.CrossCursor)
			else:
				w.unsetCursor()
		self.hooks.setdefault('seek', seek)
		def timer(tick, ms):
			t = QtCore.QTimer(w)
			def step():
				if not tick():
					t.stop()
					t.deleteLater()
			t.timeout.connect(step)
			t.start(ms)
		self.hooks.setdefault('timer', timer)

	def _qt_key_name(self, ev):
		Qt = self._qt[0].Qt
		special = {Qt.Key_Tab: 'Tab', Qt.Key_Backtab: 'Tab', Qt.Key_Return: 'Enter', Qt.Key_Enter: 'Enter',
			Qt.Key_Backspace: 'Backspace', Qt.Key_Escape: 'Escape'}
		ch = special.get(ev.key())
		if ch is None:
			text = ev.text()
			ch = text if text and text.isprintable() else None
		return ch

	def _qt_size(self):
		"""Viewport size in pixels and the ratio of viewport pixels to the widget's Qt units."""
		size = tuple(self.viewer.getViewportRegion().getViewportSizePixels())
		ratio = size[0]/max(self._gl_widget.width(), 1)
		return size, ratio

	def _on_app_event(self, obj, ev):
		"""Tab anywhere in the window, but not in text fields: switch modes."""
		QtCore, QtWidgets = self._qt
		t = ev.type()
		if t not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease, QtCore.QEvent.ShortcutOverride):
			return False
		if ev.key() not in (QtCore.Qt.Key_Tab, QtCore.Qt.Key_Backtab):
			return False
		if QtWidgets.QApplication.activeWindow() is not self._window:
			return False
		focus = QtWidgets.QApplication.focusWidget()
		if isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QTextEdit)) \
				and not (isinstance(focus, QtWidgets.QTextEdit) and focus.isReadOnly()):
			return False
		if t == QtCore.QEvent.ShortcutOverride:
			ev.accept() # a key event, not a shortcut or focus move
			return True
		if t == QtCore.QEvent.KeyPress and not ev.isAutoRepeat():
			self.toggle_viewing()
		return True

	def _on_qt_event(self, obj, ev):
		"""Events of the viewer's GL widget, before the viewer: True if used."""
		QtCore, QtWidgets = self._qt
		E = QtCore.QEvent
		try:
			t = ev.type()
			if t == E.KeyPress:
				ch = self._qt_key_name(ev)
				return bool(ch) and self.key(ch)
			if t == E.KeyRelease:
				return self._qt_key_name(ev) in ('Tab', 'Escape')
			if t not in (E.MouseButtonPress, E.MouseButtonRelease, E.MouseMove, E.MouseButtonDblClick):
				return False
			size, ratio = self._qt_size()
			if size != self.size:
				self._layout(size)
			p = ev.pos()
			pixel = (p.x()*ratio, size[1] - 1 - p.y()*ratio)
			pos = (2.*pixel[0]/max(size[0], 1) - 1., 2.*pixel[1]/max(size[1], 1) - 1.)
			if t == E.MouseMove:
				return self.mouse_move(pos)
			button = {QtCore.Qt.LeftButton: 1, QtCore.Qt.RightButton: 2}.get(ev.button())
			if button is None:
				return False
			if t == E.MouseButtonRelease:
				return self.mouse_release(pos, button)
			if t == E.MouseButtonDblClick and button == 1:
				return self.overlay_hit(pos) is not None
			entry = self._pick(pixel) if button == 2 else None
			shift = bool(ev.modifiers() & QtCore.Qt.ShiftModifier)
			ctrl = bool(ev.modifiers() & QtCore.Qt.ControlModifier)
			return self.mouse_press(pos, button, entry, shift, ctrl)
		except Exception as e: # never let an error escape into the Qt event loop
			import traceback
			traceback.print_exc()
			self.message = 'error: %s' % e
			self.update()
		return False

	def _pick(self, pixel):
		"""Registry entry of the surface at a viewport pixel, picked in the viewer's scene."""
		pa = coin.SoRayPickAction(self.viewer.getViewportRegion())
		pa.setPoint(coin.SbVec2s(int(pixel[0]), int(pixel[1])))
		pa.apply(self.viewer.getSceneManager().getSceneGraph())
		pp = pa.getPickedPoint()
		return entry_for_path(self.registry, pp.getPath()) if pp is not None else None

	def _on_raw_event(self, userdata, qevent):
		try:
			vp = self.viewer.getViewportRegion()
			size = tuple(vp.getViewportSizePixels())
			if size != self.size:
				self._layout(size)
			if self._wrap_event is not None:
				qevent = self._wrap_event(qevent)
			ev = None
			for dev in self._devices:
				# Unattached devices do not know the window: without its size, the y of mouse
				# positions (flipped from Qt's top-down pixels) is wrong.
				dev.setWindowSize(coin.SbVec2s(int(size[0]), int(size[1])))
				ev = dev.translateEvent(qevent)
				if ev is not None:
					break
			if ev is None:
				return False
			if ev.isOfType(coin.SoKeyboardEvent.getClassTypeId()):
				ch = self._key_name(ev)
				if ch is None:
					return False
				if ev.getState() != coin.SoButtonEvent.DOWN:
					return ch in ('Tab', 'Escape') # their releases too, or the viewer acts on them
				return self.key(ch)
			p = ev.getPosition()
			pixel = (p[0], p[1])
			pos = (2.*pixel[0]/max(size[0], 1) - 1., 2.*pixel[1]/max(size[1], 1) - 1.)
			if ev.isOfType(coin.SoMouseButtonEvent.getClassTypeId()):
				button = {coin.SoMouseButtonEvent.BUTTON1: 1, coin.SoMouseButtonEvent.BUTTON2: 2}.get(ev.getButton())
				if button is None:
					return False
				if ev.getState() == coin.SoButtonEvent.DOWN:
					entry = self._pick(pixel) if button == 2 else None
					return self.mouse_press(pos, button, entry, ev.wasShiftDown(), ev.wasCtrlDown())
				return self.mouse_release(pos, button)
			if ev.isOfType(coin.SoLocation2Event.getClassTypeId()):
				return self.mouse_move(pos)
		except Exception as e: # never let an error escape into the Qt event loop
			import traceback
			traceback.print_exc()
			self.message = 'error: %s' % e
			self.update()
		return False
