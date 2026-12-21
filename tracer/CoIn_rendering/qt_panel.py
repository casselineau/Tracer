"""
Qt side panel and native context menu for Renderer.explore(), with PySide2 (the Qt5 binding
that matches SoQt).

The viewer is placed in a QMainWindow with a dock on the left (View > Explorer panel, or p in
the viewer, shows and hides it; it can also float). The panel holds the surface information,
the fluxmap controls (show, colour map, lighting, vmin and vmax as sliders and fields), the
transparency and resolution of the selected surfaces, the background colour and text size,
and how rays are drawn. A View section on top holds the examiner viewer's own controls (its
side and bottom bars are hidden) and standard views. Each section folds to its title. Every control calls the Explorer, and the panel follows the Explorer's state (keys,
mouse and menu included) through Explorer.listeners.
"""
import html

import numpy as N
from PySide2 import QtCore, QtGui, QtWidgets

from tracer.CoIn_rendering.interactive import HELP

__all__ = ['ExplorerPanel', 'ExplorerWindow', 'info_html']

COLORMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'turbo', 'jet', 'hot', 'gray']

def info_html(lines):
	"""Surface information lines as HTML: unindented lines as headings, the rest indented."""
	out = []
	for line in lines:
		stripped = line.lstrip(' ')
		depth = (len(line) - len(stripped))//2
		text = html.escape(stripped)
		if depth == 0:
			out.append('<div style="margin-top:6px"><b>%s</b></div>' % text)
		else:
			out.append('<div style="margin-left:%ipx">%s</div>' % (12*depth, text))
	return ''.join(out)

def _fmt(v):
	return '%.5g' % v

class ColorButton(QtWidgets.QPushButton):
	"""A button showing a colour swatch; a click opens a colour dialog. Emits changed((r, g, b))."""
	changed = QtCore.Signal(tuple)

	def __init__(self, rgb=(1., 1., 1.), title='Colour', parent=None):
		QtWidgets.QPushButton.__init__(self, parent)
		self.title = title
		self.setFixedWidth(56)
		self.set_color(rgb)
		self.clicked.connect(self._pick)

	def set_color(self, rgb):
		self.rgb = tuple(float(c) for c in rgb[:3])
		r, g, b = (int(round(255*c)) for c in self.rgb)
		self.setStyleSheet('QPushButton { background-color: rgb(%i, %i, %i); border: 1px solid #888; '
			'border-radius: 3px; min-height: 18px; } QPushButton:disabled { background-color: '
			'rgba(%i, %i, %i, 60); border: 1px solid #ccc; }' % (r, g, b, r, g, b))

	def _pick(self):
		c = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*self.rgb), self, self.title)
		if c.isValid():
			self.set_color((c.redF(), c.greenF(), c.blueF()))
			self.changed.emit(self.rgb)

class LimitControl(QtWidgets.QWidget):
	"""A slider over a value range with a number field. Emits changed(value)."""
	changed = QtCore.Signal(float)
	STEPS = 1000

	def __init__(self, label, parent=None):
		QtWidgets.QWidget.__init__(self, parent)
		lay = QtWidgets.QHBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		self.label = QtWidgets.QLabel(label)
		self.label.setMinimumWidth(self.label.fontMetrics().horizontalAdvance('vmax') + 6)
		self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
		self.slider.setRange(0, self.STEPS)
		self.field = QtWidgets.QLineEdit()
		self.field.setFixedWidth(self.field.fontMetrics().horizontalAdvance('-0.000000') + 12)
		self.field.setValidator(QtGui.QDoubleValidator())
		lay.addWidget(self.label)
		lay.addWidget(self.slider, 1)
		lay.addWidget(self.field)
		self.lo, self.hi = 0., 1.
		self.slider.valueChanged.connect(self._slid)
		self.field.editingFinished.connect(self._typed)

	def set_range(self, lo, hi):
		self.lo, self.hi = float(lo), float(hi) if hi > lo else float(lo) + 1.

	def set_value(self, v):
		self.slider.blockSignals(True)
		self.slider.setValue(int(round(self.STEPS*N.clip((v - self.lo)/(self.hi - self.lo), 0., 1.))))
		self.slider.blockSignals(False)
		if not self.field.hasFocus():
			self.field.setText(_fmt(v))

	def _slid(self, i):
		v = self.lo + (self.hi - self.lo)*i/self.STEPS
		self.field.setText(_fmt(v))
		self.changed.emit(v)

	def _typed(self):
		try:
			v = float(self.field.text())
		except ValueError:
			return
		self.changed.emit(v)

def _row(*widgets, stretch_last=False):
	w = QtWidgets.QWidget()
	lay = QtWidgets.QHBoxLayout(w)
	lay.setContentsMargins(0, 0, 0, 0)
	for x in widgets:
		if isinstance(x, str):
			x = QtWidgets.QLabel(x)
		lay.addWidget(x)
	if not stretch_last:
		lay.addStretch(1)
	return w

class Section(QtWidgets.QWidget):
	"""
	A panel section that folds to its title (click the title). The folded state is kept
	between sessions (QSettings 'Tracer', 'Explorer'). Add widgets to self.body (a layout).
	"""
	def __init__(self, title, collapsed=False, parent=None):
		QtWidgets.QWidget.__init__(self, parent)
		self.key = 'panel/collapsed/' + title
		settings = QtCore.QSettings('Tracer', 'Explorer')
		collapsed = settings.value(self.key, collapsed) in (True, 'true')
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(2)
		self.header = QtWidgets.QToolButton()
		self.header.setText(title)
		self.header.setCheckable(True)
		self.header.setChecked(not collapsed)
		self.header.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
		self.header.setAutoRaise(True)
		self.header.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		f = self.header.font()
		f.setBold(True)
		self.header.setFont(f)
		self.header.toggled.connect(self.set_open)
		lay.addWidget(self.header)
		self.content = QtWidgets.QFrame()
		self.content.setFrameShape(QtWidgets.QFrame.StyledPanel)
		self.body = QtWidgets.QVBoxLayout(self.content)
		self.body.setContentsMargins(8, 6, 8, 8)
		lay.addWidget(self.content)
		self.set_open(not collapsed)

	def set_open(self, on):
		self.header.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
		self.content.setVisible(on)
		if self.header.isChecked() != on:
			self.header.setChecked(on)
		QtCore.QSettings('Tracer', 'Explorer').setValue(self.key, not on)

	def is_open(self):
		return self.header.isChecked()

VIEWS = [('+X', (-1., 0., 0.), (0., 0., 1.)), ('-X', (1., 0., 0.), (0., 0., 1.)),
	('+Y', (0., -1., 0.), (0., 0., 1.)), ('-Y', (0., 1., 0.), (0., 0., 1.)),
	('+Z', (0., 0., -1.), (0., 1., 0.)), ('-Z', (0., 0., 1.), (0., 1., 0.)),
	('Iso', (-1., 1., -1.), (0., 0., 1.))] # name (seen from), view direction, up

def look(viewer, direction, up=(0., 0., 1.)):
	"""Turn the viewer's camera to look along direction with up upwards, and fit the scene."""
	from pivy import coin
	d = N.asarray(direction, dtype=float)
	d /= N.linalg.norm(d)
	u = N.asarray(up, dtype=float)
	u = u - N.dot(u, d)*d
	u /= N.linalg.norm(u)
	z = -d # the camera looks along its -z, up its +y
	x = N.cross(u, z)
	m = N.eye(4)
	m[0, :3], m[1, :3], m[2, :3] = x, u, z # rows: images of the camera axes (Coin: row vectors)
	cam = viewer.getCamera()
	cam.orientation = coin.SbRotation(coin.SbMatrix(*m.ravel().tolist()))
	viewer.viewAll()

class ExplorerPanel(QtWidgets.QWidget):
	"""Controls of an Explorer (see the module docstring); follows its state."""
	def __init__(self, explorer, parent=None):
		QtWidgets.QWidget.__init__(self, parent)
		self.ex = ex = explorer
		self._syncing = False
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(8, 8, 8, 8)
		lay.setSpacing(6)

		# View: the examiner viewer's own controls (its side and bottom bars are hidden) and
		# standard views.
		self.view_box = None
		v = ex.viewer
		if v is not None and hasattr(v, 'viewAll'):
			box = Section('Navigation')
			bl = box.body
			self.mode_button = QtWidgets.QPushButton('Select mode')
			self.mode_button.setCheckable(True)
			self.mode_button.setToolTip('Selection mode (Tab): clicks select surfaces; off: the mouse moves the camera')
			self.mode_button.toggled.connect(lambda on: self._guard(self._set_select_mode, on))
			self.seek_button = QtWidgets.QPushButton('Seek mode')
			self.seek_button.setCheckable(True)
			self.seek_button.setToolTip('Seek mode (s): click a point of the scene to fly the camera towards it '
				'(the pointer is a cross until then)')
			self.seek_button.toggled.connect(lambda on: self._guard(ex.set_seek, on))
			self.persp_check = QtWidgets.QCheckBox('Perspective')
			self.persp_check.toggled.connect(lambda on: self._guard(self._set_perspective, on))
			bl.addWidget(_row(self.mode_button, self.seek_button, self.persp_check))
			b_all = QtWidgets.QPushButton('View all')
			b_all.setToolTip('Frame the whole scene (Z)')
			b_all.clicked.connect(ex.view_all)
			b_sel = QtWidgets.QPushButton('View selection')
			b_sel.setToolTip('Frame the selected surfaces (z)')
			b_sel.clicked.connect(ex.view_selection)
			bl.addWidget(_row(b_all, b_sel))
			b_home = QtWidgets.QPushButton('Home')
			b_home.clicked.connect(v.resetToHomePosition)
			b_sethome = QtWidgets.QPushButton('Set home')
			b_sethome.clicked.connect(v.saveHomePosition)
			bl.addWidget(_row(b_home, b_sethome))
			views = []
			for name, d, up in VIEWS:
				b = QtWidgets.QPushButton(name)
				b.setToolTip('Seen from %s' % name if name != 'Iso' else 'Isometric view')
				b.setMaximumWidth(b.fontMetrics().horizontalAdvance('Iso') + 22)
				b.clicked.connect(lambda checked=False, d=d, up=up: look(v, d, up))
				views.append(b)
			bl.addWidget(_row('From', *views))
			if hasattr(v, 'setFeedbackVisibility'):
				axes = QtWidgets.QCheckBox('Rotation axes')
				axes.setToolTip("The examiner viewer's axis cross, drawn while orbiting")
				axes.toggled.connect(v.setFeedbackVisibility)
				bl.addWidget(axes)
			lay.addWidget(box)
			self.view_box = box

		# Information: the selection and the last clicked surface
		box = Section('Information')
		bl = box.body
		self.sel_label = QtWidgets.QLabel()
		bl.addWidget(self.sel_label)
		b_obj = QtWidgets.QPushButton('Object')
		b_obj.setToolTip('Select every surface of the object of the last clicked surface (o)')
		b_obj.clicked.connect(lambda: ex.widen('object'))
		b_asm = QtWidgets.QPushButton('Assembly')
		b_asm.setToolTip('Select every surface of its assembly; again: one assembly up (a)')
		b_asm.clicked.connect(lambda: ex.widen('assembly'))
		b_clear = QtWidgets.QPushButton('Clear')
		b_clear.clicked.connect(lambda: ex.click(None))
		bl.addWidget(_row(b_obj, b_asm, b_clear))
		if ex.groups:
			self.group_combo = QtWidgets.QComboBox()
			for k, (name, entries) in enumerate(ex.groups):
				self.group_combo.addItem('%i: %s (%i)' % (k + 1, name, len(entries)))
			b_group = QtWidgets.QPushButton('Show')
			b_group.clicked.connect(lambda: ex.select_group(self.group_combo.currentIndex()))
			bl.addWidget(_row('Group', self.group_combo, b_group))
		self.info = QtWidgets.QTextBrowser()
		self.info.setMinimumHeight(180)
		self.info.setOpenLinks(False)
		bl.addWidget(self.info)
		lay.addWidget(box)
		self.sel_box = box

		# Surfaces: their fluxmaps
		box = Section('Surfaces')
		bl = box.body
		self.flux_check = QtWidgets.QCheckBox('Show the flux map of the selection')
		self.flux_check.toggled.connect(self._flux_toggled)
		bl.addWidget(self.flux_check)
		self.quantity_combo = QtWidgets.QComboBox()
		self.quantity_combo.addItem('Flux (W/m\u00b2)', 'flux')
		self.quantity_combo.addItem('Power per cell (W)', 'power')
		self.quantity_combo.setToolTip('Per unit area, or intercepted by each cell (the flux times the cell area; '
			'spectral views likewise per cell)')
		self.quantity_combo.currentIndexChanged.connect(
			lambda i: self._guard(ex.set_flux_quantity, self.quantity_combo.itemData(i)))
		bl.addWidget(_row('Values', self.quantity_combo, stretch_last=True))
		self.cmap_combo = QtWidgets.QComboBox()
		self.cmap_combo.addItems(COLORMAPS)
		self.cmap_combo.currentTextChanged.connect(lambda name: self._guard(ex.set_cmap, name))
		bl.addWidget(_row('Colour map', self.cmap_combo))
		self.light_combo = QtWidgets.QComboBox()
		for key, text in (('shaded', 'Shaded'), ('flat', 'Flat'), ('lights', 'Scene lights')):
			self.light_combo.addItem(text, key)
		self.light_combo.setToolTip('Shaded: faces seen face-on show their exact colour-bar colour, darker at '
			'grazing angles; smooth normals on curved surfaces.\nFlat: fluxmap colours unlit (exact, '
			'but no shape cue).\nScene lights: six fixed lights and the headlight (fluxmap colours lighter than '
			'the colour bar where lit face-on).')
		self.light_combo.currentIndexChanged.connect(
			lambda i: self._guard(ex.set_lighting, self.light_combo.itemData(i)))
		self.shading_spin = QtWidgets.QSpinBox()
		self.shading_spin.setRange(0, 100)
		self.shading_spin.setSuffix(' %')
		self.shading_spin.setToolTip('Shading depth (Shaded lighting): how much darker faces seen edge-on are '
			'than faces seen face-on (0: flat colours)')
		self.shading_spin.valueChanged.connect(lambda v: self._guard(ex.set_lighting, shading=v/100.))
		bl.addWidget(_row('Lighting', self.light_combo, self.shading_spin))
		self.vmin_ctl = LimitControl('vmin')
		self.vmax_ctl = LimitControl('vmax')
		self.vmin_ctl.changed.connect(lambda v: self._guard(ex.set_limits, vmin=v))
		self.vmax_ctl.changed.connect(lambda v: self._guard(ex.set_limits, vmax=v))
		bl.addWidget(self.vmin_ctl)
		bl.addWidget(self.vmax_ctl)
		self.range_label = QtWidgets.QLabel()
		self.range_label.setWordWrap(True)
		b_reset = QtWidgets.QPushButton('Reset to data range')
		b_reset.clicked.connect(ex.reset_limits)
		bl.addWidget(self.range_label)
		bl.addWidget(_row(b_reset))
		lay.addWidget(box)
		self.flux_box = box

		# Geometry (Exploration): how the surfaces look: colours, transparency
		box = Section('Geometry')
		bl = box.body
		self.appearance_combo = QtWidgets.QComboBox()
		for key, name in ex.APPEARANCES:
			self.appearance_combo.addItem(name, key)
		self.appearance_combo.setToolTip('Colours of the selected surfaces (of all if none is selected) without '
			'fluxmap: their optics\' colours, or fixed colours (per object, per surface, or the colour picked)')
		self.appearance_color = ColorButton(ex.appearance_rgb, 'Colour of the surfaces')
		self.appearance_color.setToolTip('Pick a colour for the selected surfaces (all if none is selected)')
		self.appearance_combo.activated.connect(lambda i: self._set_colors(self.appearance_combo.itemData(i)))
		self.appearance_color.changed.connect(lambda rgb: self._set_colors('single', rgb))
		bl.addWidget(_row('Colours', self.appearance_combo, self.appearance_color))
		self.trans_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
		self.trans_slider.setRange(0, 100)
		self.trans_slider.setToolTip('Transparency of the selected surfaces (of all if none is selected)')
		self.trans_label = QtWidgets.QLabel()
		self.trans_label.setMinimumWidth(self.trans_label.fontMetrics().horizontalAdvance('100 %') + 4)
		self.trans_slider.valueChanged.connect(lambda i: self._guard(self._set_transparency, i/100.))
		self.trans_what = QtWidgets.QLabel() # which surfaces the section changes
		self.trans_what.setWordWrap(True)
		bl.insertWidget(0, self.trans_what)
		bl.addWidget(_row('Transparency', self.trans_slider, self.trans_label, stretch_last=True))
		lay.addWidget(box)
		self.geom_box = box

		# Mesh (Analysis): the selected surfaces' resolution
		box = Section('Mesh')
		bl = box.body
		# Resolution: one spin box per direction of the geometry (resolution_axes), x2 and /2
		# buttons applied at once, Apply for typed values, Default for the surfaces' own.
		self.res_cells = QtWidgets.QLabel()
		self.res_cells.setWordWrap(True)
		bl.addWidget(_row('Resolution', self.res_cells, stretch_last=True))
		self.res_spins, self.res_labels, self.res_rows = [], [], []
		self.law_boxes, self.law_ratios, self.law_fractions, self.law_rows = [], [], [], []
		for k in (0, 1):
			spin = QtWidgets.QSpinBox()
			spin.setRange(0, 2000)
			spin.setSpecialValueText('default')
			label = QtWidgets.QLabel()
			label.setMinimumWidth(label.fontMetrics().horizontalAdvance('strips') + 8)
			finer = QtWidgets.QPushButton('\u00d72')
			coarser = QtWidgets.QPushButton('\u00f72')
			for b, f, tip in ((finer, 2., 'Twice as many bins'), (coarser, .5, 'Half as many bins')):
				b.setMaximumWidth(b.fontMetrics().horizontalAdvance('\u00d72') + 24)
				b.setToolTip(tip + ' along this direction, applied now')
				b.clicked.connect(lambda checked=False, k=k, f=f: self._refine(k, f))
			row = _row(label, spin, finer, coarser)
			bl.addWidget(row)
			self.res_spins.append(spin)
			self.res_labels.append(label)
			self.res_rows.append(row)
			# How the nodes are spaced along this direction (applied at once).
			law = QtWidgets.QComboBox()
			for text, key in (('uniform', 'uniform'), ('cosine (finer at both ends)', 'cosine'),
					('finer at start', 'start'), ('finer at end', 'end'), ('custom...', 'custom')):
				law.addItem(text, key)
			law.setToolTip('Spacing of the mesh nodes along this direction')
			ratio = QtWidgets.QDoubleSpinBox()
			ratio.setRange(1.01, 1000.)
			ratio.setDecimals(2)
			ratio.setValue(4.)
			ratio.setPrefix('\u00d7')
			ratio.setToolTip('Largest bin over the smallest')
			fr = QtWidgets.QLineEdit()
			fr.setPlaceholderText('0, 0.1, 0.3, 0.6, 1')
			fr.setToolTip('Node positions from 0 to 1 along the direction, increasing (Enter applies); '
				'their number minus one is the number of bins')
			law.currentIndexChanged.connect(lambda i, k=k: self._law_changed(k))
			ratio.editingFinished.connect(lambda k=k: self._apply_law(k))
			fr.returnPressed.connect(lambda k=k: self._apply_law(k))
			srow = _row('  spacing', law, ratio, stretch_last=True)
			bl.addWidget(srow)
			frow = _row('  nodes', fr, stretch_last=True)
			bl.addWidget(frow)
			self.law_boxes.append(law)
			self.law_ratios.append(ratio)
			self.law_fractions.append(fr)
			self.law_rows.append((srow, frow))
		self.res_spins[0].valueChanged.connect(self._res_linked_value)
		self.res_link = QtWidgets.QCheckBox('Linked')
		self.res_link.setToolTip('One number for both directions (a sphere then has n x 2n bins)')
		self.res_link.toggled.connect(self._res_link_toggled)
		b_default = QtWidgets.QPushButton('Default')
		b_default.setToolTip("Back to each surface's own resolution, or the scene's")
		b_default.clicked.connect(lambda: self.ex.set_resolution(self.ex.selection, None))
		b_res = QtWidgets.QPushButton('Apply')
		b_res.clicked.connect(self._apply_resolution)
		link_row = _row(self.res_link, b_default, b_res)
		bl.addWidget(link_row)
		self.res_spin = self.res_spins[0] # the first (or only) direction
		if ex.results_only: # the exported cells: no other resolution
			for w in self.res_rows + [r for pair in self.law_rows for r in pair] + [link_row]:
				w.setEnabled(False)
				w.setToolTip(RESULTS_TIP)
		lay.addWidget(box)
		self.surf_box = box

		# Scene
		box = Section('Scene')
		self.scene_box = box
		bl = box.body
		self.bg_button = ColorButton(ex.background, 'Background colour')
		self.bg_button.changed.connect(ex.set_background)
		bl.addWidget(_row('Background', self.bg_button))
		self.font_spin = QtWidgets.QSpinBox()
		self.font_spin.setRange(8, 32)
		self.font_spin.setSuffix(' pt')
		self.font_spin.setToolTip('Size of the text drawn in the 3D view (colour bar labels)')
		self.font_spin.valueChanged.connect(lambda v: self._guard(ex.set_font_size, v))
		bl.addWidget(_row('Text size', self.font_spin))
		b_bg = QtWidgets.QPushButton('Presets...')
		b_bg.setToolTip('Background presets and gradients (also: right-click on empty space)')
		b_bg.clicked.connect(self._background_menu)
		self.bg_row_button = b_bg
		bl.itemAt(0).widget().layout().insertWidget(2, b_bg)
		self.box_checks = {}
		for name, (label, builder, sw) in ex.box_layers.items():
			c = QtWidgets.QCheckBox(label)
			c.toggled.connect(lambda on, name=name: self._guard(ex.set_boxes, name, on))
			if name == 'kd':
				c.setToolTip('Leaf cells of the acceleration tree used by the trace, coloured by depth')
			self.box_checks[name] = c
			bl.addWidget(c)
		if 'kd' not in ex.box_layers:
			c = QtWidgets.QCheckBox('Kd-tree cells' if ex.results_only else 'Kd-tree cells (trace with accel=True)')
			c.setEnabled(False)
			c.setToolTip(RESULTS_TIP if ex.results_only else
				'The trace did not use the acceleration tree: ray_tracer(..., accel=True) builds it')
			bl.addWidget(c)
		b_exp = QtWidgets.QPushButton('Export 3D...')
		b_exp.setToolTip('Write the scene with its results to a 3D file: ParaView (.vtm, all data), glTF (.glb), '
			'PLY, OBJ or STL. Faces are the fluxmap cells, coloured as shown, with their flux, area, power and spectra. '
			'Not yet checked with other programs (ParaView, Blender): check the files there before relying on them.')
		b_exp.clicked.connect(self.export_3d)
		self.export_only = QtWidgets.QCheckBox('Only the selection')
		self.export_only.setToolTip('Export only the surfaces selected now')
		bl.addWidget(_row(b_exp, self.export_only))
		lay.addWidget(box)

		# Exploded view
		box = Section('Exploded view')
		bl = box.body
		self.explode_sliders = {}
		for key, label, tip in (('objects', 'Objects apart', 'Move each object away from the centre of the scene'),
				('surfaces', 'Surfaces apart', "Move each surface away from its object's centre")):
			sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
			sl.setRange(0, 200) # factor x 100
			sl.setTracking(False) # applied on release: many surfaces take a moment to move
			sl.setToolTip(tip + ' (0 to 2 times its offset)')
			sl.valueChanged.connect(lambda i, key=key: self._guard(ex.set_explode, **{key: i/100., 'only': None}))
			self.explode_sliders[key] = sl
			bl.addWidget(_row(label, sl, stretch_last=True))
		self.explode_only = QtWidgets.QCheckBox('Only the selection')
		self.explode_only.setToolTip('Move only the surfaces selected now (the others go back in place)')
		self.explode_only.toggled.connect(lambda on: self._guard(ex.set_explode, only=on))
		b_reset = QtWidgets.QPushButton('Reset')
		b_reset.clicked.connect(lambda: ex.set_explode(surfaces=0., objects=0., only=False))
		bl.addWidget(_row(self.explode_only, b_reset))
		lay.addWidget(box)
		self.explode_box = box

		# Rays
		box = Section('Rays')
		bl = box.body
		rs = ex.ray_settings
		self.rays_check = QtWidgets.QCheckBox('Show rays')
		self.rays_check.toggled.connect(lambda on: self._guard(ex.set_rays, show=on))
		bl.addWidget(self.rays_check)
		self.ray_color_combo = QtWidgets.QComboBox()
		self.ray_color_combo.addItems(['Tree level', 'Energy', 'One colour'])
		self.ray_color_combo.currentIndexChanged.connect(self._ray_color_mode)
		self.ray_color_button = ColorButton((1., 0., 0.), 'Ray colour')
		self.ray_color_button.changed.connect(lambda rgb: self._guard(ex.set_rays, color=rgb))
		bl.addWidget(_row('Colour', self.ray_color_combo, self.ray_color_button))
		self.ray_style_combo = QtWidgets.QComboBox()
		self.ray_style_combo.addItems(['Lines', 'Points'])
		self.ray_style_combo.currentIndexChanged.connect(
			lambda i: self._guard(ex.set_rays, style=('lines', 'points')[i]))
		self.ray_width = QtWidgets.QDoubleSpinBox()
		self.ray_width.setRange(.5, 12.)
		self.ray_width.setSingleStep(.5)
		self.ray_width.setKeyboardTracking(False)
		self.ray_width.valueChanged.connect(lambda v: self._guard(ex.set_rays, line_width=v, point_size=2.*v))
		bl.addWidget(_row('Style', self.ray_style_combo, 'width', self.ray_width))
		self.ray_trans = QtWidgets.QSlider(QtCore.Qt.Horizontal)
		self.ray_trans.setRange(0, 95)
		self.ray_trans.setTracking(False)
		self.ray_trans.valueChanged.connect(lambda i: self._guard(ex.set_rays, transparency=i/100.))
		bl.addWidget(_row('Transparency', self.ray_trans, stretch_last=True))
		self.ray_count = QtWidgets.QSpinBox()
		self.ray_count.setRange(1, max(int(getattr(ex, 'n_source_rays', 0) or 1), 1))
		self.ray_count.setKeyboardTracking(False)
		self.ray_count.setToolTip('Number of source rays drawn (a fixed random subset), with their descendants')
		self.ray_count.valueChanged.connect(lambda n: self._guard(ex.set_rays, max_rays=n))
		self.ray_fade = QtWidgets.QCheckBox('Fade with energy')
		self.ray_fade.toggled.connect(lambda on: self._guard(ex.set_rays, fade=on))
		bl.addWidget(_row('Source rays', self.ray_count, self.ray_fade))
		lay.addWidget(box)
		self.rays_box = box
		box.setEnabled(ex._rays_builder is not None)
		if ex.results_only:
			box.setToolTip(RESULTS_TIP)

		# Keys
		keys = Section('Keys (in the 3D view)', collapsed=True)
		keys.body.addWidget(QtWidgets.QLabel('\n'.join(HELP)))
		lay.addWidget(keys)
		self.keys_box = keys
		# Order: Navigation, Information, Exploded view, Geometry, Scene, Rays, Keys; Mesh and
		# Surfaces after them (the window moves these two to the Analysis tab).
		order = [self.view_box, self.sel_box, self.explode_box, self.geom_box, self.scene_box, self.rays_box, keys,
			self.surf_box, self.flux_box]
		for w in order:
			if w is not None:
				lay.removeWidget(w)
		for w in order:
			if w is not None:
				lay.addWidget(w)
		self.sections = [w for w in self.findChildren(Section)]
		lay.addStretch(1)

		ex.listeners.append(self.sync)
		self.sync()

	def export_3d(self):
		"""Ask for a file and export the scene (or the selection) there, in the format of the filter chosen."""
		import os
		from ray_trace_utils.mesh_io import FORMATS
		path, chosen = QtWidgets.QFileDialog.getSaveFileName(self, 'Export the 3D scene', 'scene.vtm', export_filters())
		if not path:
			return
		if os.path.splitext(path)[1].lower() not in FORMATS: # the extension of the filter chosen
			path += next((ext for ext in FORMATS if ext in chosen), '.vtm')
		QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
		try:
			self.ex.export_scene(path, selection=self.export_only.isChecked())
		except Exception as err:
			self.ex.message = 'export failed: %s' % err
			self.ex.update()
		finally:
			QtWidgets.QApplication.restoreOverrideCursor()

	def _background_menu(self):
		ex = self.ex
		menu = QtWidgets.QMenu(self)
		for name, bottom, top in ex.BACKGROUNDS:
			menu.addAction(name).triggered.connect(lambda checked=False, b=bottom, t=top: ex.set_background(b, t))
		if 'pick_background' in ex.hooks:
			menu.addSeparator()
			menu.addAction('Colour...').triggered.connect(lambda: ex.hooks['pick_background'](False))
			menu.addAction('Gradient...').triggered.connect(lambda: ex.hooks['pick_background'](True))
		menu.exec_(QtGui.QCursor.pos())

	def _set_select_mode(self, on):
		if self.ex.viewing == on: # viewing is the opposite of selection
			self.ex.toggle_viewing()

	def _set_perspective(self, on):
		from pivy import coin
		v = self.ex.viewer
		persp = v.getCamera().isOfType(coin.SoPerspectiveCamera.getClassTypeId())
		if persp != on:
			v.toggleCameraType()

	def _guard(self, f, *args, **kw):
		"""Call an Explorer method from a control, unless the control is being synced."""
		if not self._syncing:
			f(*args, **kw)

	def _flux_toggled(self, on):
		if self._syncing:
			return
		ex = self.ex
		if on:
			if not ex.selection:
				ex.message = 'select surfaces first'
				ex.update()
				return
			ex.message = ''
			ex.show_group(ex.selection, reset=True)
		else:
			ex.group = []
			ex.update()

	def _res_axes(self):
		return self.ex.axes_of(self.ex.selection) if self.ex.selection else None

	def _res_link_toggled(self, on):
		self.res_spins[1].setEnabled(not on)
		if on:
			self.res_spins[1].setValue(self.res_spins[0].value())

	def _res_linked_value(self, v):
		if self.res_link.isChecked():
			self.res_spins[1].setValue(v)

	def _refine(self, k, factor):
		ex = self.ex
		targets = ex.selection or list(ex.registry)
		axes = self._res_axes()
		ex.refine(targets, None if (axes is None or self.res_link.isChecked()) else k, factor)

	def _apply_resolution(self):
		ex = self.ex
		targets = ex.selection or list(ex.registry)
		r = self.res_spins[0].value()
		if self._res_axes() is not None and not self.res_link.isChecked():
			r2 = self.res_spins[1].value()
			if r and r2:
				ex.set_counts(targets, (r, r2))
				return
		if r == 0:
			ex.set_resolution(targets, None)
		else:
			ex.set_counts(targets, r)

	def _law_changed(self, k):
		if self._syncing:
			return
		law = self.law_boxes[k].currentData()
		self.law_ratios[k].setVisible(law in ('start', 'end'))
		self.law_rows[k][1].setVisible(law == 'custom')
		if law == 'custom':
			self.law_fractions[k].setFocus()
			return # applied with Enter in the nodes field
		self._apply_law(k)

	def _apply_law(self, k):
		if self._syncing:
			return
		ex = self.ex
		law = self.law_boxes[k].currentData()
		fractions = None
		if law == 'custom':
			from tracer.CoIn_rendering.spectral import parse_numbers
			from tracer.geometry_manager import Nodes
			try:
				fractions = parse_numbers(self.law_fractions[k].text())
				Nodes(law='custom', fractions=fractions)
			except ValueError as e:
				ex.message = 'nodes: %s' % e
				ex.update()
				return
		targets = ex.selection or list(ex.registry)
		axis = None if self.res_link.isChecked() else k
		ex.set_nodes(targets, axis, law, ratio=self.law_ratios[k].value(), fractions=fractions)

	def _sync_resolution(self):
		"""Direction names, bins drawn and the resolution of the last selected surface."""
		ex = self.ex
		e = ex.selection[-1]
		if ex.is_stored(e):
			self.res_cells.setText('%s cells (as exported)' % ', '.join(str(len(m.cells)) for m in e.meshes))
			self.res_rows[1].setVisible(False)
			for srow, frow in self.law_rows:
				srow.setVisible(False)
				frow.setVisible(False)
			return
		axes = self._res_axes()
		r = ex.resolution_of(e)
		shape = e.meshes[0].shape if e.meshes and e.meshes[0].shape else None
		cells = ', '.join('%i x %i' % (m.shape[0] - 1, m.shape[1] - 1) for m in e.meshes if m.shape)
		two = axes is not None
		self.res_rows[1].setVisible(two)
		self.res_link.setVisible(two)
		if two:
			for label, name in zip(self.res_labels, axes):
				label.setText(name)
			self.res_cells.setText('%s cells (%s x %s)' % (cells, axes[0], axes[1]))
			from tracer.geometry_manager import Nodes
			linked = r is None or isinstance(r, Nodes) or not N.ndim(r)
			self.res_link.setChecked(linked)
			self.res_spins[1].setEnabled(not linked)
			if linked:
				self.res_spins[0].setValue(0 if r is None else int(r))
				self.res_spins[1].setValue(self.res_spins[0].value())
			else:
				self.res_spins[0].setValue(int(r[0]))
				self.res_spins[1].setValue(int(r[1]))
			nodes = ex.nodes_of(e)
			for k in (0, 1):
				nd = nodes[k] if nodes is not None else None
				law = nd.law if nd is not None else 'uniform'
				self.law_boxes[k].setCurrentIndex(self.law_boxes[k].findData(law))
				if nd is not None and law in ('start', 'end'):
					self.law_ratios[k].setValue(nd.ratio)
				if nd is not None and law == 'custom':
					self.law_fractions[k].setText(', '.join('%g' % v for v in nd.fractions()))
				self.law_ratios[k].setVisible(law in ('start', 'end'))
				self.law_rows[k][0].setVisible(True)
				self.law_rows[k][1].setVisible(law == 'custom')
		else:
			self.res_labels[0].setText('number')
			self.res_cells.setText('%s cells' % cells if cells else '')
			self.res_link.setChecked(True)
			self.res_spins[0].setValue(0 if r is None else int(max(int(v) for v in r) if N.ndim(r) else r))
			for srow, frow in self.law_rows:
				srow.setVisible(False)
				frow.setVisible(False)
		tip = 'Mesh and fluxmap resolution passed to the geometry managers (default: their own)'
		if len(set(ex.axes_of([x]) for x in ex.selection)) > 1:
			tip += '; the selected surfaces have different directions: one number for all'
		for spin in self.res_spins:
			spin.setToolTip(tip)

	def _ray_color_mode(self, i):
		if self._syncing:
			return
		self.ray_color_button.setEnabled(i == 2)
		self.ex.set_rays(color=('level', 'energy', self.ray_color_button.rgb)[i])

	def _set_colors(self, mode, rgb=None):
		"""Geometry > Colours: for the selected cells if any, else the selected surfaces, else all."""
		ex = self.ex
		if ex.selected_cells():
			self._guard(ex.set_cell_appearance, mode, rgb)
		else:
			self._guard(ex.set_appearance, mode, rgb, ex.selection or None)

	def _set_transparency(self, t):
		ex = self.ex
		if ex.selected_cells():
			ex.set_cell_transparency(t)
		else:
			ex.set_transparency(ex.selection or ex.registry, t)

	def sync(self):
		"""Show the Explorer's state in the controls (signals ignored meanwhile)."""
		ex = self.ex
		self._syncing = True
		try:
			n = len(ex.selection)
			self.sel_label.setText('No surface selected' if not n else '%i surface%s selected' % (n, 's' if n > 1 else ''))
			self.info.setHtml(info_html(ex.info_lines()) if ex.current is not None or ex.cells_summary() else
				'<i>Click a surface in selection mode (Tab), or right-click it.</i>')

			shown = bool(ex.group)
			self.flux_check.setChecked(shown)
			self.quantity_combo.setCurrentIndex(self.quantity_combo.findData(ex.flux_quantity))
			if self.cmap_combo.findText(ex.cmap) < 0:
				self.cmap_combo.addItem(ex.cmap)
			self.cmap_combo.setCurrentText(ex.cmap)
			self.light_combo.setCurrentIndex(self.light_combo.findData(ex.lighting))
			self.shading_spin.setValue(int(round(100*ex.shading)))
			self.shading_spin.setEnabled(ex.lighting == 'shaded')
			dr = ex.data_range() if shown else None
			for ctl in (self.vmin_ctl, self.vmax_ctl):
				ctl.setEnabled(dr is not None)
			if dr is not None:
				lo, hi = min(dr[0], ex.vmin), max(dr[1], ex.vmax)
				for ctl, v in ((self.vmin_ctl, ex.vmin), (self.vmax_ctl, ex.vmax)):
					ctl.set_range(lo, hi)
					ctl.set_value(v)
				self.range_label.setText('Data range: %s to %s  (%i surface%s); total intercepted power %s W'
					% (_fmt(dr[0]), _fmt(dr[1]), len(ex.group), 's' if len(ex.group) > 1 else '', _fmt(ex.group_power())))
			else:
				self.range_label.setText('No flux map shown' if not shown else 'No flux on these surfaces')

			self.surf_box.setEnabled(bool(ex.selection))
			if ex.selection:
				self._sync_resolution()
			on = ex.selection or ex.registry
			if on:
				t = ex.transparency_of(on[-1])
				self.trans_slider.setValue(int(round(100*t)))
				self.trans_label.setText('%i %%' % round(100*t))
			n = len(ex.selection)
			cells = ex.selected_cells()
			nc = sum(len(f) for e, m, f in cells)
			if nc: # the cells selected: the section changes them
				self.trans_what.setText('For the %i selected cell%s (colours: \'Optics colours\' gives them back '
					'their surface\'s):' % (nc, 's' if nc != 1 else ''))
				e, m, faces = cells[-1]
				rgb, t = ex.cell_appearance(e, m, int(faces[-1]))
				own = int(faces[-1]) in (ex.cell_colors.get(ex._cell_key(e, m)) or {})
				mode = 'single' if own else ex.appearance_of(e)[0]
				self.trans_slider.setValue(int(round(100*t)))
				self.trans_label.setText('%i %%' % round(100*t))
			else:
				self.trans_what.setText('For the %i selected surface%s:' % (n, 's' if n != 1 else '') if n
					else 'For all the surfaces (none selected):')
				mode, rgb = ex.appearance_of(ex.selection[-1]) if n else (ex.appearance, ex.appearance_rgb)
			self.appearance_combo.setCurrentIndex(self.appearance_combo.findData(mode))
			self.appearance_color.set_color(rgb) # (a colour picked: 'One colour')

			self.bg_button.set_color(ex.background)
			self.font_spin.setValue(int(round(ex.font_size)))
			for name, c in self.box_checks.items():
				c.setChecked(ex.boxes_shown(name))
			for key, sl in self.explode_sliders.items():
				sl.setValue(int(round(100*ex.explode[key])))
			self.explode_only.setChecked(ex.explode['only'] is not None)
			if self.view_box is not None:
				self.mode_button.setChecked(not ex.viewing)
				self.seek_button.setChecked(ex.seeking)
				from pivy import coin
				cam = ex.viewer.getCamera()
				if cam is not None:
					self.persp_check.setChecked(cam.isOfType(coin.SoPerspectiveCamera.getClassTypeId()))

			rs = ex.ray_settings
			self.rays_check.setChecked(ex.rays_shown)
			color = rs['color']
			mode = 0 if color == 'level' else 1 if color == 'energy' else 2
			self.ray_color_combo.setCurrentIndex(mode)
			self.ray_color_button.setEnabled(mode == 2)
			if mode == 2:
				self.ray_color_button.set_color(color)
			self.ray_style_combo.setCurrentIndex(0 if rs['style'] == 'lines' else 1)
			self.ray_width.setValue(rs['line_width'])
			self.ray_trans.setValue(int(round(100*rs['transparency'])))
			if rs['max_rays'] is not None:
				self.ray_count.setValue(int(rs['max_rays']))
			self.ray_fade.setChecked(bool(rs['fade']))
		finally:
			self._syncing = False

class SceneTree(QtWidgets.QWidget):
	"""
	The scene's hierarchy (assemblies, objects, surfaces) with the mesh bins of each surface.
	Selecting rows selects their surfaces in the viewer (a container: all its surfaces), and
	the viewer's selection is shown here. Bins 1 and 2 are editable (Enter applies): the bins
	along the geometry's two directions (Directions column), or its one number in Bins 1 for
	geometries without directions; on a container row, for all its surfaces; empty: default.
	"""
	COLUMNS = ['Name', 'Bins 1', 'Bins 2', 'Directions', 'Nodes', 'Geometry', 'Optics']
	ROLE = QtCore.Qt.UserRole

	def __init__(self, explorer, parent=None):
		QtWidgets.QWidget.__init__(self, parent)
		self.ex = ex = explorer
		self._syncing = False
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(4, 4, 4, 4)
		self.filter = QtWidgets.QLineEdit()
		self.filter.setPlaceholderText('Filter by name or type')
		self.filter.textChanged.connect(self._filter)
		lay.addWidget(self.filter)
		self.tree = QtWidgets.QTreeWidget()
		self.tree.setColumnCount(len(self.COLUMNS))
		self.tree.setHeaderLabels(self.COLUMNS)
		self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
		self.tree.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked |
			QtWidgets.QAbstractItemView.EditKeyPressed | QtWidgets.QAbstractItemView.SelectedClicked)
		self.tree.setUniformRowHeights(True)
		# Columns: widths dragged on the header's separators (double-click: fit the contents),
		# a horizontal scroll bar when they are wider than the tab.
		header = self.tree.header()
		header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
		header.setStretchLastSection(False)
		header.setMinimumSectionSize(24)
		header.setSectionsMovable(True)
		header.setToolTip('Drag a column edge to resize it, double-click it to fit; drag a title to move the column')
		header.setStyleSheet('QHeaderView::section { border-right: 2px solid palette(mid); padding: 2px 6px; }')
		self.tree.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
		self.tree.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
		self.tree.itemSelectionChanged.connect(self._selected)
		self.tree.itemChanged.connect(self._edited)
		lay.addWidget(self.tree, 1)
		note = QtWidgets.QLabel('\u2194 Drag the column edges in the header to resize the columns '
			'(double-click an edge: fit).\nDouble-click Bins 1 or 2 to type the number of bins (Enter applies; '
			'empty: default). On an assembly or object row, for all its surfaces.')
		note.setWordWrap(True)
		note.setStyleSheet('color: gray')
		lay.addWidget(note)
		self._build()
		ex.listeners.append(self.sync)
		self.sync()

	def _build(self):
		self._shown_selection = None
		ex = self.ex
		self._syncing = True
		self.tree.clear()
		self.items = {}      # id(surface): item
		self.containers = {} # id(container): item
		self.below = {}      # id(item): ids of the surfaces under it
		for e in ex.registry:
			parent = None
			chain = []
			for depth, (c, k) in enumerate(e.parents):
				key = id(c)
				if key not in self.containers:
					kind = 'object' if _is_object(c) else 'assembly'
					item = QtWidgets.QTreeWidgetItem([ex._container_label(kind, c, k)[len(kind) + 1:], '', '', '', '',
						kind, ''])
					item.setData(0, self.ROLE, ('container', key))
					item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
					if parent is None:
						self.tree.addTopLevelItem(item)
					else:
						parent.addChild(item)
					self.containers[key] = item
				parent = self.containers[key]
				chain.append(parent)
			s = e.surface
			name = getattr(s, 'name', None) or 'surface %s' % e.index
			o = s.get_optics_manager()
			item = QtWidgets.QTreeWidgetItem([name, '', '', '', '', type(s.get_geometry_manager()).__name__,
				type(o).__name__ if not isinstance(o, type) else o.__name__])
			item.setData(0, self.ROLE, ('surface', id(s)))
			item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
			(parent.addChild(item) if parent is not None else self.tree.addTopLevelItem(item))
			self.items[id(s)] = item
			for c in chain:
				self.below.setdefault(id(c), []).append(id(s))
		for item in self.containers.values():
			item.setExpanded(len(self.below.get(id(item), [])) <= 50) # big objects (meshes) folded
			f = item.font(0)
			f.setBold(True)
			item.setFont(0, f)
		self._registry_ids = None
		self._syncing = False
		self._refresh_values()
		for k in range(len(self.COLUMNS)):
			self.tree.resizeColumnToContents(k)
			if k: # a long name does not push the other columns out of sight
				self.tree.setColumnWidth(k, min(self.tree.columnWidth(k), 160))
		self.tree.setColumnWidth(0, min(self.tree.columnWidth(0), 220))

	def _entries(self):
		return {id(e.surface): e for e in self.ex.registry}

	def _values(self, e):
		"""Bins 1, Bins 2, Directions and Nodes texts of a surface entry."""
		ex = self.ex
		axes = ex.axes_of([e])
		if axes and e.meshes and e.meshes[0].shape:
			n1, n2 = e.meshes[0].shape[0] - 1, e.meshes[0].shape[1] - 1
			nodes = ex.nodes_of(e)
			return str(n1), str(n2), '%s x %s' % axes, '%s x %s' % tuple(v.text() for v in nodes)
		r = ex.resolution_of(e)
		return ('' if r is None else str(max(int(v) for v in r) if N.ndim(r) else int(r))), '', 'one number', ''

	def _refresh_values(self):
		ids = tuple(id(e) for e in self.ex.registry)
		if ids == self._registry_ids:
			return
		self._registry_ids = ids
		self._syncing = True
		self.tree.blockSignals(True)
		try:
			entries = self._entries()
			values = {}
			for key, item in self.items.items():
				e = entries.get(key)
				if e is None:
					continue
				v = self._values(e)
				values[key] = v
				for col, text in zip((1, 2, 3, 4), v):
					item.setText(col, text)
			for ckey, item in self.containers.items():
				vs = [values[k] for k in self.below.get(id(item), []) if k in values]
				for col in (1, 2, 3, 4):
					texts = set(v[col - 1] for v in vs)
					item.setText(col, texts.pop() if len(texts) == 1 else ('mixed' if col in (3, 4) else ''))
		finally:
			self.tree.blockSignals(False)
			self._syncing = False

	def sync(self):
		"""Show the viewer's selection and the current bins."""
		self._refresh_values()
		self._syncing = True
		self.tree.blockSignals(True)
		try:
			sel = frozenset(id(e.surface) for e in self.ex.selection)
			if sel != getattr(self, '_shown_selection', None):
				# one selection for all the items: per-item setSelected() takes seconds on thousands of surfaces
				qsel = QtCore.QItemSelection()
				for key in sel:
					item = self.items.get(key)
					if item is not None:
						idx = self.tree.indexFromItem(item)
						qsel.select(idx, idx)
				self.tree.selectionModel().select(qsel, QtCore.QItemSelectionModel.ClearAndSelect
					| QtCore.QItemSelectionModel.Rows)
				self._shown_selection = sel
			cur = self.ex.current
			if cur is not None and id(cur.surface) in self.items:
				self.tree.scrollToItem(self.items[id(cur.surface)])
		finally:
			self.tree.blockSignals(False)
			self._syncing = False

	def _surfaces_of(self, item):
		kind, key = item.data(0, self.ROLE)
		return [key] if kind == 'surface' else list(self.below.get(id(item), []))

	def _selected(self):
		if self._syncing:
			return
		self._shown_selection = None # the tree's selection is now the user's: shown again at the next sync
		entries = self._entries()
		keys, seen = [], set()
		for item in self.tree.selectedItems():
			for k in self._surfaces_of(item):
				if k not in seen and k in entries:
					seen.add(k)
					keys.append(k)
		ex = self.ex
		ex.selection = [entries[k] for k in keys]
		cur = self.tree.currentItem()
		cur_keys = self._surfaces_of(cur) if cur is not None else []
		ex.current = entries[cur_keys[0]] if len(cur_keys) == 1 and cur_keys[0] in entries else \
			(ex.selection[-1] if ex.selection else None)
		ex.message = '%i surface%s selected' % (len(keys), 's' if len(keys) != 1 else '')
		ex.update()

	def _edited(self, item, column):
		if self._syncing or column not in (1, 2):
			return
		text = item.text(column).strip()
		try:
			value = None if text in ('', 'default') else int(float(text))
		except ValueError:
			self.ex.message = 'not a number of bins: %r' % text
			self._registry_ids = None
			self.ex.update()
			return
		if value is not None and value < 1:
			value = 1
		self.apply_bins(self._surfaces_of(item), column - 1, value)

	def apply_bins(self, keys, axis, value):
		"""Set the bins along direction axis (0 or 1) of the surfaces keys (ids); None: default."""
		ex = self.ex
		entries = self._entries()
		targets = {}
		for k in keys:
			e = entries.get(k)
			if e is None:
				continue
			if value is None:
				r = None
			elif ex.axes_of([e]) and e.meshes and e.meshes[0].shape:
				r = (value, None) if axis == 0 else (None, value) # the node spacing is kept
			elif axis == 0:
				r = value
			else:
				continue # no second direction
			targets.setdefault(r, []).append(e)
		n = 0
		for r, es in targets.items():
			if r is None:
				n += len(ex.set_resolution(es, None, quiet=True))
			else:
				n += len(ex.set_counts(es, r, quiet=True))
		self._registry_ids = None
		ex.message = 'bins changed on %i surface%s' % (n, 's' if n != 1 else '') if n else ex.message
		ex.update()

	def _filter(self, text):
		text = text.strip().lower()
		def visit(item, parent_match=False):
			match = parent_match or not text or any(text in item.text(c).lower() for c in (0, 5, 6))
			child_shown = False
			for i in range(item.childCount()):
				child_shown = visit(item.child(i), match) or child_shown
			item.setHidden(not (match or child_shown))
			return match or child_shown
		for i in range(self.tree.topLevelItemCount()):
			visit(self.tree.topLevelItem(i))

class BusyOverlay(QtWidgets.QWidget):
	"""A progress bar over a plot (its parent), following its size; hidden until show_progress()."""
	def __init__(self, target):
		QtWidgets.QWidget.__init__(self, target)
		self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
		self.setStyleSheet('BusyOverlay { background: rgba(255, 255, 255, 200); }')
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(24, 0, 24, 0)
		lay.addStretch(1)
		self.label = QtWidgets.QLabel()
		self.label.setAlignment(QtCore.Qt.AlignCenter)
		lay.addWidget(self.label)
		self.bar = QtWidgets.QProgressBar()
		self.bar.setFormat('%v / %m')
		lay.addWidget(self.bar)
		lay.addStretch(1)
		target.installEventFilter(self)
		self.hide()

	def eventFilter(self, obj, ev):
		if obj is self.parent() and ev.type() == QtCore.QEvent.Resize:
			self.setGeometry(obj.rect())
		return False

	def show_progress(self, done, total, text):
		self.setGeometry(self.parent().rect())
		self.bar.setRange(0, max(int(total), 1))
		self.bar.setValue(int(done))
		self.label.setText(text)
		self.show()
		self.raise_()

class SlicedWork(object):
	"""
	Runs a generator of (done, total) steps a time slice (SLICE seconds) at a time from the Qt
	event loop, so that the window stays responsive, with a progress bar over the given
	plots meanwhile; then calls done(). Work that ends within its first slice shows no
	progress bar. start() again replaces the running work, cancel() drops it.
	"""
	SLICE = .04

	def __init__(self, overlays, text='Computing...'):
		self.overlays, self.text = overlays, text
		self.gen = self.done = None

	@property
	def running(self):
		return self.gen is not None

	def start(self, gen, done):
		self.gen, self.done = gen, done
		self._run(gen)

	def cancel(self):
		self.gen = self.done = None
		self._hide()

	def _hide(self):
		for o in self.overlays:
			o.hide()

	def _run(self, gen):
		import time
		if gen is not self.gen:
			return # replaced or cancelled
		t0 = time.time()
		progress = None
		try:
			while True: # at least one step per slice
				progress = next(gen)
				if time.time() - t0 >= self.SLICE:
					break
		except StopIteration:
			done, self.gen, self.done = self.done, None, None
			self._hide()
			done()
			return
		except Exception:
			self.cancel()
			raise
		if progress is not None:
			for o in self.overlays:
				if o.parent().isVisible():
					o.show_progress(progress[0], progress[1], '%s %i of %i surfaces' % (self.text, progress[0], progress[1]))
		QtCore.QTimer.singleShot(0, lambda: self._run(gen))

class SpectrumPanel(QtWidgets.QWidget):
	"""
	Spectrum of the selected cells (Ctrl+click, Ctrl+drag in selection mode), or of all the
	cells of the selected surfaces: the area-weighted average, and one curve per surface.
	Bands are typed as edges or as wavelengths with a width; values in W/m2 per unit of
	wavelength or W/m2 per band. A band can colour the fluxmaps.
	"""
	MAX_CURVES = 12

	def __init__(self, explorer, parent=None, hint=True):
		QtWidgets.QWidget.__init__(self, parent)
		from tracer.CoIn_rendering import spectral
		self.ex = ex = explorer
		self.spectral = spectral
		self._signature = None
		self.spectrum = None
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(4, 4, 4, 4)
		if hint:
			hint = QtWidgets.QLabel(AnalysisPanel.HINT)
			hint.setWordWrap(True)
			hint.setStyleSheet('color: gray')
			lay.addWidget(hint)

		ex.ensure_bands()
		form = QtWidgets.QGridLayout()
		self.mode = QtWidgets.QComboBox()
		self.mode.addItem('Band edges', 'bands')
		self.mode.addItem('Wavelengths \u00b1 width/2', 'values')
		self.mode.setToolTip('Band edges: contiguous bands between the values. Wavelengths: one band of the '
			'given width around each value.')
		self.unit = QtWidgets.QComboBox()
		self.unit.addItem('nm', 'nm')
		self.unit.addItem('\u00b5m', 'um')
		self.text = QtWidgets.QLineEdit()
		self.text.setToolTip('Numbers separated by commas or spaces; start:stop:step for a range, e.g. '
			'300:2500:100 or 280, 400, 700, 1100, 2500')
		self.width = QtWidgets.QDoubleSpinBox()
		self.width.setDecimals(4)
		self.width.setRange(1e-4, 1e6)
		self.width.setValue(10.)
		self.width.setToolTip('Width of the band around each wavelength')
		apply = QtWidgets.QPushButton('Apply')
		apply.clicked.connect(self.apply_bands)
		self.text.returnPressed.connect(self.apply_bands)
		form.addWidget(QtWidgets.QLabel('Bands'), 0, 0)
		form.addWidget(self.mode, 0, 1)
		form.addWidget(self.unit, 0, 2)
		form.addWidget(self.text, 1, 0, 1, 3)
		form.addWidget(QtWidgets.QLabel('Width'), 2, 0)
		form.addWidget(self.width, 2, 1)
		form.addWidget(apply, 2, 2)
		lay.addLayout(form)
		self.mode.currentIndexChanged.connect(lambda i: self.width.setEnabled(self.mode.currentData() == 'values'))
		if ex.bands_fixed(): # exported band values only: their bands
			for w in (self.mode, self.text, self.width, apply):
				w.setEnabled(False)
				w.setToolTip('Exported band values: the bands are those of the export (export the exact spectra of '
					'polychromatic results, or open the saved simulation, for other bands)')

		row = QtWidgets.QHBoxLayout()
		self.q_density = QtWidgets.QRadioButton('W/m\u00b2/nm')
		self.q_band = QtWidgets.QRadioButton('W/m\u00b2 per band')
		self.q_density.setToolTip('Spectral flux: the flux in each band divided by its width')
		self.q_band.setToolTip('The flux in each band')
		grp = QtWidgets.QButtonGroup(self)
		grp.addButton(self.q_density)
		grp.addButton(self.q_band)
		row.addWidget(QtWidgets.QLabel('Values'))
		row.addWidget(self.q_density)
		row.addWidget(self.q_band)
		row.addStretch(1)
		lay.addLayout(row)
		self.q_density.toggled.connect(lambda on: on and self._guard(ex.set_spectral_quantity, 'density'))
		self.q_band.toggled.connect(lambda on: on and self._guard(ex.set_spectral_quantity, 'band'))
		self.unit.currentIndexChanged.connect(lambda i: self._unit_changed())

		row = QtWidgets.QHBoxLayout()
		row.addWidget(QtWidgets.QLabel('Fluxmap'))
		self.view_box = QtWidgets.QComboBox()
		for key, text in ex.FLUX_VIEWS.items():
			if key == 'exported' and not ex.results_only:
				continue
			self.view_box.addItem(text if key != 'exported' or not ex.exported_view() else '%s: %s'
				% (text, ex.exported_view()), key)
			if not ex.flux_view_available(key): # greyed: not in the exported values
				item = self.view_box.model().item(self.view_box.count() - 1)
				item.setEnabled(False)
				item.setToolTip(RESULTS_TIP)
		self.view_box.setToolTip('What the fluxmaps of the surfaces with spectral results show:\n'
			'Total flux: as traced (every surface).\nOne band: the flux in a band (W/m\u00b2).\n'
			'At a wavelength: the spectral flux there, exact for polychromatic results (one wavelength per '
			'ray: its band\'s flux over the band width).\nWeighted average of the bands: of the band values '
			'(W/m\u00b2/nm or per band, as Values), weights uniform, photopic or custom.\n'
			'Mean wavelength: flux-weighted, exact (grey: no flux).')
		self.view_box.currentIndexChanged.connect(self._view_chosen)
		row.addWidget(self.view_box, 1)
		lay.addLayout(row)
		# The parameters of the view: a band, a wavelength, a weighting.
		self.view_params = QtWidgets.QStackedWidget()
		self.view_params.addWidget(QtWidgets.QWidget()) # none
		self.band_box = QtWidgets.QComboBox()
		self.band_box.setToolTip('The band shown')
		self.band_box.currentIndexChanged.connect(self._band_chosen)
		self.view_params.addWidget(self.band_box)
		self.wl_edit = QtWidgets.QLineEdit()
		self.wl_edit.setPlaceholderText('wavelength, Enter to show')
		self.wl_edit.setToolTip('Wavelength (in the unit above) of the spectral flux shown')
		self.wl_edit.returnPressed.connect(self._view_chosen)
		self.view_params.addWidget(self.wl_edit)
		w = QtWidgets.QWidget()
		wl = QtWidgets.QHBoxLayout(w)
		wl.setContentsMargins(0, 0, 0, 0)
		self.weight_box = QtWidgets.QComboBox()
		for key, text in self.spectral.WEIGHTINGS.items():
			self.weight_box.addItem(text, key)
		self.weight_box.setToolTip('Weights of the bands: uniform (their mean), photopic V(\u03bb) at the band '
			'centres, or custom')
		self.weight_box.currentIndexChanged.connect(self._weighting_chosen)
		self.weight_text = QtWidgets.QLineEdit()
		self.weight_text.setPlaceholderText('one weight per band, Enter')
		self.weight_text.setToolTip('Custom weights: one per band (1, 0.5, ...), or a CSV file of wavelength '
			'(in the unit above) and weight, interpolated at the band centres')
		self.weight_text.returnPressed.connect(self._view_chosen)
		self.weight_file = QtWidgets.QPushButton('CSV...')
		self.weight_file.setToolTip('A CSV file of wavelength and weight')
		self.weight_file.clicked.connect(self._weights_file)
		wl.addWidget(self.weight_box)
		wl.addWidget(self.weight_text, 1)
		wl.addWidget(self.weight_file)
		self.view_params.addWidget(w)
		self.view_params.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
		lay.addWidget(self.view_params)

		row = QtWidgets.QHBoxLayout()
		row.addWidget(QtWidgets.QLabel('Curves'))
		self.curve_mode = QtWidgets.QComboBox()
		self.curve_mode.addItem('Average only', 'none')
		self.curve_mode.addItem('One per surface (up to %i)' % self.MAX_CURVES, 'surfaces')
		if ex.has_directions() or ex.results_only:
			self.curve_mode.addItem('One per direction range', 'directions')
			if not ex.has_directions():
				self.curve_mode.model().item(self.curve_mode.count() - 1).setEnabled(False)
		self.curve_mode.setCurrentIndex(1)
		self.curve_mode.setToolTip('Curves drawn with the average of the selection: one per selected surface, or '
			'the light from each direction range (its flux over the whole selection area: ranges sharing out the '
			'hemisphere add up to the average of all directions)')
		self.curve_mode.currentIndexChanged.connect(self._curve_mode_changed)
		row.addWidget(self.curve_mode, 1)
		lay.addLayout(row)
		self.dir_ranges = QtWidgets.QLineEdit('0-30; 30-60; 60-90')
		self.dir_ranges.setToolTip('Direction ranges, separated by ;: \u03b8 from-to in degrees from the normal, '
			'optionally / \u03c6 from-to (e.g. 0-30; 30-90 / -90-90). Ctrl+click a bin of the directions map to '
			'add it.')
		self.dir_ranges.returnPressed.connect(lambda: self.refresh(force=True))
		self.dir_ranges.setVisible(False)
		lay.addWidget(self.dir_ranges)

		self.info = QtWidgets.QLabel()
		self.info.setWordWrap(True)
		lay.addWidget(self.info)
		from matplotlib.figure import Figure
		from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
		self.figure = Figure(figsize=(4., 3.), tight_layout=True)
		self.canvas = FigureCanvasQTAgg(self.figure)
		self.canvas.setMinimumHeight(220)
		lay.addWidget(self.canvas, 1)
		self.work = SlicedWork([BusyOverlay(self.canvas)], 'Spectra:')
		self._pending = None
		self.export = QtWidgets.QPushButton('Export CSV...')
		self.export.clicked.connect(self.export_csv)
		lay.addWidget(self.export)
		self._guarding = False
		self._fill_controls()
		ex.listeners.append(self.sync)

	def _guard(self, f, *args, **kw):
		if not self._guarding:
			f(*args, **kw)

	def _fill_controls(self):
		ex, sp = self.ex, self.spectral
		self._guarding = True
		try:
			b = ex.bands
			unit = ex.wl_unit or 'nm'
			self.unit.setCurrentIndex(self.unit.findData(unit))
			if b is not None:
				self.mode.setCurrentIndex(self.mode.findData(b.mode))
				s = sp.WL_UNITS[unit]
				if b.unit == unit and b.text:
					self.text.setText(b.text)
				elif b.mode == 'values':
					self.text.setText(', '.join('%g' % v for v in b.centers/s))
				else:
					self.text.setText(', '.join('%g' % v for v in N.r_[b.lo[0], b.hi]/s))
				if b.width:
					self.width.setValue(b.width if b.unit == unit else b.width*sp.WL_UNITS[b.unit]/s)
			self.width.setEnabled(self.mode.currentData() == 'values')
			self.q_density.setText('W/m\u00b2/%s' % sp.UNIT_TEXT[unit])
			(self.q_density if ex.spectral_quantity == 'density' else self.q_band).setChecked(True)
			self.band_box.clear()
			if b is not None:
				for k in range(len(b)):
					self.band_box.addItem('Band ' + b.label(k, unit), k)
			self._sync_view()
		finally:
			self._guarding = False

	PARAM_PAGES = {'band': 1, 'wavelength': 2, 'weighted': 3}

	def _sync_view(self):
		"""The view controls from the explorer's flux view (while guarding)."""
		ex, sp = self.ex, self.spectral
		v = ex.flux_view
		self.view_box.setCurrentIndex(self.view_box.findData(v['kind']))
		self.view_params.setCurrentIndex(self.PARAM_PAGES.get(v['kind'], 0))
		if v['kind'] == 'band' and v.get('band') is not None:
			self.band_box.setCurrentIndex(v['band'])
		if v.get('wavelength') is not None:
			self.wl_edit.setText('%.6g' % (v['wavelength']/sp.WL_UNITS[ex.wl_unit or 'nm']))
		if v['kind'] == 'weighted':
			self.weight_box.setCurrentIndex(self.weight_box.findData(v.get('weighting', 'uniform')))
		custom = self.weight_box.currentData() == 'custom'
		self.weight_text.setVisible(custom)
		self.weight_file.setVisible(custom)

	def _view_chosen(self, *args):
		"""Show the view and parameters set in the controls."""
		if self._guarding:
			return
		ex, sp = self.ex, self.spectral
		kind = self.view_box.currentData()
		self.view_params.setCurrentIndex(self.PARAM_PAGES.get(kind, 0))
		kw = {}
		if kind == 'band':
			kw['band'] = max(self.band_box.currentIndex(), 0)
		elif kind == 'wavelength':
			try:
				kw['wavelength'] = float(self.wl_edit.text())*sp.WL_UNITS[ex.wl_unit or 'nm']
			except ValueError:
				if self.wl_edit.text().strip():
					ex.message = 'wavelength: a number in %s' % sp.UNIT_TEXT[ex.wl_unit or 'nm']
					ex.update()
				self.wl_edit.setFocus()
				return
		elif kind == 'weighted':
			kw['weighting'] = self.weight_box.currentData()
			if kw['weighting'] == 'custom':
				if not self.weight_text.text().strip():
					self.weight_text.setFocus()
					return
				kw['weights'] = self.weight_text.text()
		ex.show_flux_view(kind, **kw)
		self._guarding = True
		try:
			self._sync_view()
		finally:
			self._guarding = False

	def _weighting_chosen(self, i):
		custom = self.weight_box.currentData() == 'custom'
		self.weight_text.setVisible(custom)
		self.weight_file.setVisible(custom)
		self._view_chosen()

	def _weights_file(self):
		path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Weights: wavelength, weight', '', 'CSV (*.csv *.txt);;All (*)')
		if path:
			self.weight_text.setText(path)
			self._view_chosen()

	def _unit_changed(self):
		if self._guarding:
			return
		ex, sp = self.ex, self.spectral
		old = ex.wl_unit or 'nm'
		new = self.unit.currentData()
		ex.wl_unit = new
		# The typed values follow the unit.
		if ex.bands is not None:
			ex.bands.text = ''
			if ex.bands.width:
				ex.bands.width = ex.bands.width*sp.WL_UNITS[ex.bands.unit]/sp.WL_UNITS[new]
				ex.bands.unit = new
		self._fill_controls()
		ex.set_spectral_quantity(unit=new)

	def apply_bands(self):
		ex, sp = self.ex, self.spectral
		try:
			b = sp.Bands.parse(self.text.text(), self.mode.currentData(), self.unit.currentData(), self.width.value())
		except ValueError as e:
			ex.message = 'bands: %s' % e
			ex.update()
			return
		ex.wl_unit = self.unit.currentData()
		ex.set_bands(b)
		self._fill_controls()

	def _band_chosen(self, i):
		if self._guarding or i < 0:
			return
		if self.view_box.currentData() == 'band' and i != self.ex.band:
			self.ex.show_band(i)

	def _signature_now(self):
		ex = self.ex
		b = ex.bands
		return (tuple(id(e) for e in ex.selection), tuple(sorted((k, tuple(sorted(v))) for k, v in ex.cells.items())),
			None if b is None else b.key(), ex.spectral_quantity, ex.wl_unit, tuple(id(e) for e in ex.registry),
			self.curve_mode.currentData(), self.dir_ranges.text() if self.curve_mode.currentData() == 'directions'
			else None, str(ex.direction_filter))

	def sync(self):
		if not self._guarding:
			self._guarding = True
			try:
				unit = self.unit.findData(self.ex.wl_unit or 'nm')
				if unit != self.unit.currentIndex():
					self.unit.setCurrentIndex(unit)
				self._sync_view()
			finally:
				self._guarding = False
		if self.isVisible():
			self.refresh()

	def showEvent(self, ev):
		QtWidgets.QWidget.showEvent(self, ev)
		self.refresh()

	def _curve_mode_changed(self, i):
		self.dir_ranges.setVisible(self.curve_mode.currentData() == 'directions')
		self.refresh(force=True)

	def add_direction_range(self, theta, phi=None):
		"""Add a direction range (degrees) to the direction curves, and show them."""
		text = '%.4g-%.4g' % tuple(theta) + ('' if phi is None else ' / %.4g-%.4g' % tuple(phi))
		old = self.dir_ranges.text().strip()
		if self.curve_mode.currentData() != 'directions' or not old:
			self.dir_ranges.setText(text)
		else:
			self.dir_ranges.setText(old + '; ' + text)
		k = self.curve_mode.findData('directions')
		if k >= 0:
			self.curve_mode.setCurrentIndex(k)
		self.refresh(force=True)

	def direction_filters(self):
		"""The typed direction ranges, as direction filters (radians)."""
		from tracer.CoIn_rendering.qt_panel import DirectionPanel
		out = []
		for part in self.dir_ranges.text().split(';'):
			if not part.strip():
				continue
			t, _, p = part.partition('/')
			t = DirectionPanel._range(t) or (0., 90.)
			p = DirectionPanel._range(p) if p.strip() else None
			if not 0. <= t[0] <= t[1] <= 90.:
				raise ValueError('%r: theta from 0 to 90 deg, low <= high' % part.strip())
			out.append(dict(theta=tuple(N.radians(t)), phi=None if p is None else tuple(N.radians(p))))
		return out

	def _curves(self, s):
		"""[(label, values)] drawn with the average (the spectrum's grid or bands), and their title."""
		mode = self.curve_mode.currentData()
		if mode == 'surfaces':
			return (s['curves'] if 1 < len(s['curves']) <= self.MAX_CURVES else []), 'surface'
		if mode != 'directions':
			return [], None
		try:
			filters = self.direction_filters()
		except ValueError as err:
			self.ex.message = 'direction ranges: %s' % err
			return [], None
		curves = []
		for label, d in self.ex.spectra_by_directions(filters[:self.MAX_CURVES], native=s['native']):
			if d is None or d['average'] is None:
				curves.append((label, N.zeros_like(s['average'])))
			elif s['native'] and not (len(d['grid']) == len(s['grid']) and N.array_equal(d['grid'], s['grid'])):
				v = self.spectral.evaluate(d['grid'], d.get('sides', N.zeros(len(d['grid']), int)), d['average'],
					s['grid'], s.get('sides', N.zeros(len(s['grid']), int)))[0]
				curves.append((label, v*d['area']/s['area'] if s['area'] else v))
			else: # over the whole selection's area
				curves.append((label, d['average']*d['area']/s['area'] if s['area'] else d['average']))
		return curves, 'direction'

	def refresh(self, force=False):
		sig = self._signature_now()
		if not force and (sig == self._signature or (self.work.running and sig == self._pending)):
			return
		# The per-surface spectra first, a slice at a time (progress bar over the plot), then the plot.
		self._pending = sig
		filters = []
		if self.curve_mode.currentData() == 'directions':
			try:
				filters = self.direction_filters()[:self.MAX_CURVES]
			except ValueError:
				pass
		def done():
			self._signature = sig
			self._draw()
		self.work.start(self.ex.spectrum_work(filters=filters), done)

	def _draw(self):
		ex, sp = self.ex, self.spectral
		self.spectrum = s = ex.selection_spectrum()
		self.figure.clear()
		ax = self.figure.add_subplot(111)
		unit = ex.wl_unit or 'nm'
		q = ex.spectral_quantity
		self.export.setEnabled(bool(s and s['average'] is not None))
		if s is None:
			self.info.setText('No spectral results: trace with optics that record wavelengths '
				'(e.g. ...SpectralReceiver) or spectra (...HyperspectralAbsorberReceiver).')
		elif s['average'] is None:
			self.info.setText('Select surfaces, or cells (Ctrl+click), with spectral results.'
				+ (' %i selected surface(s) without them.' % s['skipped'] if s['skipped'] else ''))
		elif s['native']:
			# Polychromatic: exact, piecewise linear between the wavelength nodes of the spectra.
			scale = sp.WL_UNITS[unit]
			x = s['grid']/scale
			curves, what = self._curves(s)
			many = bool(curves)
			s = self.spectrum = dict(s, curves=curves) if what == 'direction' else s
			for name, c in curves:
				ax.plot(x, c*scale, '-', linewidth=1., label=name)
			ax.plot(x, s['average']*scale, '-', color='black', linewidth=2.2, label='average',
				marker='.' if len(x) <= 200 else None, markersize=4)
			ax.set_xlabel('Wavelength (%s)' % sp.UNIT_TEXT[unit])
			ax.set_ylabel(sp.quantity_label('density', unit))
			ax.grid(True, alpha=.3)
			if many:
				ax.legend(fontsize='small')
			self.info.setText('%s: %i cell%s on %i surface%s, area %.4g m\u00b2, absorbed %.4g W. Exact polychromatic '
				'spectra: piecewise linear between their %i wavelength nodes (dots), no binning; the bands serve the '
				'W/m\u00b2 per band values and the band fluxmaps.'
				% ('Selected cells' if s['what'] == 'cells' else 'Selected surfaces', s['cells'],
				's' if s['cells'] != 1 else '', s['surfaces'], 's' if s['surfaces'] != 1 else '', s['area'], s['total'],
				len(x)) + (' (%i selected surface(s) without spectral results)' % s['skipped'] if s['skipped'] else ''))
		else:
			b = s['bands']
			scale = sp.WL_UNITS[unit]
			lo, hi = b.lo/scale, b.hi/scale
			contiguous = len(b) > 1 and N.allclose(lo[1:], hi[:-1])
			def draw(values, **kw):
				v = sp.to_quantity(values, b, q, unit)
				if contiguous:
					return ax.stairs(v, N.r_[lo, hi[-1]], **kw)
				ax.hlines(v, lo, hi, **{k: x for k, x in kw.items() if k in ('color', 'linewidth', 'label')})
				return ax.plot((lo + hi)/2., v, 'o', color=kw.get('color'), markersize=3)
			curves, what = self._curves(s)
			s = self.spectrum = dict(s, curves=curves) if what == 'direction' else s
			for name, c in curves:
				draw(c, linewidth=1., label=name)
			draw(s['average'], color='black', linewidth=2.2, label='average')
			ax.set_xlabel('Wavelength (%s)' % sp.UNIT_TEXT[unit])
			ax.set_ylabel(sp.quantity_label(q, unit))
			ax.grid(True, alpha=.3)
			if curves:
				ax.legend(fontsize='small')
			how = {'spectral': ' Histogram of the ray wavelengths (one per ray) in the bands.',
				'polychromatic': ' Exact integrals of the piecewise-linear spectra over the bands.',
				'mixed': ' Bands: histograms of the ray wavelengths and exact integrals of the polychromatic '
				'spectra.'}.get(s['kind'], '')
			self.info.setText('%s: %i cell%s on %i surface%s, area %.4g m\u00b2, absorbed %.4g W in the bands.%s'
				% ('Selected cells' if s['what'] == 'cells' else 'Selected surfaces', s['cells'],
				's' if s['cells'] != 1 else '', s['surfaces'], 's' if s['surfaces'] != 1 else '', s['area'], s['total'],
				how) + (' (%i selected surface(s) without spectral results)' % s['skipped'] if s['skipped'] else ''))
		if s and s.get('average') is not None and self.curve_mode.currentData() == 'directions':
			self.info.setText(self.info.text() + ' Curves: the flux from each direction range over the whole '
				'selection area (surfaces whose optics do not record directions are left out of them).')
		if ex.direction_filter is not None and s and s.get('average') is not None:
			self.info.setText(self.info.text() + ' Average: only %s (direction filter).'
				% self.directional_text(ex.direction_filter))
		self.canvas.draw_idle()

	@staticmethod
	def directional_text(filt):
		from tracer.CoIn_rendering import directional
		return directional.filter_text(filt)

	def export_csv(self):
		if not self.spectrum or self.spectrum['average'] is None:
			return
		path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export the spectrum', 'spectrum.csv', 'CSV (*.csv)')
		if path:
			self.spectral.write_csv(path, self.spectrum, self.ex.spectral_quantity, self.ex.wl_unit or 'nm')
			self.ex.message = 'spectrum written to %s' % path
			self.ex.update()

class Hemisphere3D(QtWidgets.QWidget):
	"""
	The directions plot in 3D, drawn by Coin3D in an examiner viewer of its own (drag:
	rotate, wheel: zoom, both about the origin, which stays in place: no panning), with a
	colour bar below. A click without drag on
	the surface calls on_pick((i, j), key) with the bin and the modifier ('shift', 'control'
	or None).
	"""
	def __init__(self, explorer, on_pick=None, parent=None):
		QtWidgets.QWidget.__init__(self, parent)
		from pivy import coin
		from pivy.sogui import SoGuiExaminerViewer
		from matplotlib.figure import Figure
		from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
		self.ex, self.on_pick = explorer, on_pick
		self.setFixedHeight(380)
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(2)
		holder = QtWidgets.QWidget()
		hl = QtWidgets.QVBoxLayout(holder)
		hl.setContentsMargins(0, 0, 0, 0)
		self.viewer = v = SoGuiExaminerViewer(holder)
		v.setDecoration(False)
		v.setAnimationEnabled(False) # no spinning on after a drag
		v.setBackgroundColor(coin.SbColor(.97, .97, .98))
		v.setTransparencyType(coin.SoGLRenderAction.SORTED_OBJECT_BLEND)
		self.gl = wrap_widget(v.getWidget())
		hl.addWidget(self.gl)
		# The wheel zooms the view; it must not then also scroll the panel. Qt hands a wheel
		# event that a widget leaves ignored on to its parent: here none goes past the view.
		holder.installEventFilter(self._wheel_filter())
		for w in (holder, self.gl, self):
			w.setAttribute(QtCore.Qt.WA_NoMousePropagation)
		self.holder = holder
		lay.addWidget(holder, 1)
		self.bar_figure = Figure(figsize=(4., .7))
		self.bar_canvas = FigureCanvasQTAgg(self.bar_figure)
		self.bar_canvas.setFixedHeight(66)
		lay.addWidget(self.bar_canvas)
		self.root = coin.SoSeparator()
		self.camera = coin.SoPerspectiveCamera()
		self.root.addChild(self.camera)
		self.content = coin.SoSeparator()
		self.root.addChild(self.content)
		v.setSceneGraph(self.root)
		# The origin stays where it is: the camera turns and zooms about it, and any other move
		# (pan with a modifier, seek) is undone at once.
		self._centring = coin.SoNodeSensor(self._recentre, None)
		self._centring.setPriority(0) # immediate
		self._centring.attach(self.camera)
		self.bins = None
		self._shape = None
		self._down = None
		self._filter = _qt_filter()(self._event)
		self.glarea = wrap_widget(v.getGLWidget())
		self.glarea.installEventFilter(self._filter)
		self.glarea.setAttribute(QtCore.Qt.WA_NoMousePropagation)

	def _wheel_filter(self):
		def stop(obj, ev):
			if ev.type() == QtCore.QEvent.Wheel:
				ev.accept() # (ignored, it would go on to the parents)
				return True
			return False
		self._wheel = _qt_filter()(stop)
		return self._wheel

	def show_values(self, te, pe, Q, inside=None, label=''):
		from matplotlib import colors
		import matplotlib
		from tracer.CoIn_rendering import hemisphere3d as h3
		V = N.nan_to_num(N.asarray(Q, dtype=float))
		lo, hi = float(V.min()), float(V.max())
		norm = colors.Normalize(lo, hi if hi > lo else lo + 1.)
		cmap = matplotlib.colormaps[self.ex.cmap]
		shader = h3.shaded_program(self.ex.shading) if self.ex.lighting == 'shaded' else None
		node, self.bins = h3.hemisphere_scene(te, pe, Q, cmap, norm, inside, shader)
		self.content.removeAllChildren()
		self.content.addChild(node)
		shape = (len(te), len(pe), round(hi, 12))
		if shape != self._shape: # a new grid or scale: frame it, seen from above at an angle
			self._shape = shape
			self.frame(max(hi, 1e-300))
		self.bar_figure.clear()
		ax = self.bar_figure.add_axes([.06, .42, .88, .26])
		from matplotlib import cm
		self.bar_figure.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation='horizontal')
		ax.tick_params(labelsize=7)
		ax.set_title(label, fontsize=8, pad=2)
		self.bar_canvas.draw_idle()

	VIEW_FROM = (2.2, -2.6, 2.4) # direction of the camera from the origin, at first

	def frame(self, r):
		"""The camera at a distance fitting a hemisphere of radius r, looking at the origin (its pivot)."""
		d = N.asarray(self.VIEW_FROM)/N.linalg.norm(self.VIEW_FROM)
		dist = 3.4*r
		self._radius = r
		cam = self.camera
		self._centring.detach() # (it would move the camera between the steps)
		cam.position = coin_vec(d*dist)
		cam.pointAt(coin_vec((0., 0., 0.)), coin_vec((0., 0., 1.)))
		cam.focalDistance = dist
		self._centring.attach(cam)
		self.viewer.saveHomePosition()

	def origin_offset(self):
		"""Where the camera turns about (its focal point), relative to the hemisphere's radius: 0 when fixed."""
		cam = self.camera
		p = N.array(cam.position.getValue())
		d = N.array(cam.orientation.getValue().multVec(coin_vec((0., 0., -1.))))
		return N.linalg.norm(p + d*cam.focalDistance.getValue())

	def _recentre(self, data=None, sensor=None):
		"""Keep the focal point (the pivot of rotation and zoom) on the origin."""
		cam = self.camera
		f = cam.focalDistance.getValue()
		d = N.array(cam.orientation.getValue().multVec(coin_vec((0., 0., -1.))))
		p = N.array(cam.position.getValue())
		if N.linalg.norm(p + d*f) > 1e-6*max(f, 1e-300):
			cam.position = coin_vec(-d*f)

	def pick(self, x, y):
		"""The bin at a pixel of the view (Qt coordinates, from its top left), or None."""
		from pivy import coin
		from tracer.CoIn_rendering import hemisphere3d as h3
		vp = self.viewer.getViewportRegion()
		size = tuple(vp.getViewportSizePixels())
		# Clipping planes around the plot: the viewer's auto-clipping sets them only for drawing,
		# and a pick ray ends at the far plane.
		cam = self.camera
		dist, R = N.linalg.norm(cam.position.getValue().getValue()), 2.*getattr(self, '_radius', 1.)
		cam.nearDistance = max(dist - R, 1e-3*dist)
		cam.farDistance = dist + R
		ratio = size[0]/max(self.glarea.width(), 1)
		pa = coin.SoRayPickAction(vp)
		pa.setPoint(coin.SbVec2s(int(x*ratio), int(size[1] - 1 - y*ratio)))
		pa.apply(self.root)
		return h3.picked_bin(pa.getPickedPoint(), self.bins) if self.bins is not None else None

	def _event(self, obj, ev):
		"""A left click without drag picks a bin; everything goes on to the viewer (rotation...)."""
		E = QtCore.QEvent
		t = ev.type()
		if t in (E.MouseButtonPress, E.MouseButtonRelease, E.MouseButtonDblClick) and ev.button() == QtCore.Qt.MiddleButton:
			return True # no panning: the origin stays put
		if t == E.MouseButtonPress and ev.button() == QtCore.Qt.LeftButton:
			self._down = ev.pos()
		elif t == E.MouseButtonRelease and ev.button() == QtCore.Qt.LeftButton and self._down is not None:
			moved = (ev.pos() - self._down).manhattanLength()
			self._down = None
			if moved <= 3 and self.on_pick is not None:
				b = self.pick(ev.pos().x(), ev.pos().y())
				if b is not None:
					m = ev.modifiers()
					key = 'control' if m & QtCore.Qt.ControlModifier else 'shift' if m & QtCore.Qt.ShiftModifier else None
					QtCore.QTimer.singleShot(0, lambda: self.on_pick(b, key))
		return False

def coin_vec(v):
	from pivy import coin
	return coin.SbVec3f(*[float(x) for x in v])

def _qt_filter():
	from tracer.CoIn_rendering.interactive import _qt_filter_class
	return _qt_filter_class()

class HeightGrip(QtWidgets.QWidget):
	"""
	A handle along the bottom of a plot, drawn as the splitter handle between the panel and
	the 3D view (lit under the pointer): drag it up or down to make the plot shorter or taller.
	"""
	def __init__(self, target, minimum=120, maximum=2000, parent=None):
		QtWidgets.QWidget.__init__(self, parent)
		self.target, self.minimum, self.maximum = target, minimum, maximum
		self.setFixedHeight(6)
		self.setCursor(QtCore.Qt.SizeVerCursor)
		self.setToolTip('Drag up or down to resize the plot above')
		self._start = None
		self._hover = False

	def enterEvent(self, ev):
		self._hover = True
		self.update()

	def leaveEvent(self, ev):
		self._hover = False
		self.update()

	def paintEvent(self, ev):
		p = QtGui.QPainter(self)
		lit = self._hover or self._start is not None
		p.fillRect(self.rect(), self.palette().color(QtGui.QPalette.Highlight if lit else QtGui.QPalette.Mid))
		p.end()

	def mousePressEvent(self, ev):
		self._start = (ev.globalPos().y(), self.target.height())
		self.update()

	def mouseMoveEvent(self, ev):
		if self._start is not None:
			y0, h0 = self._start
			self.target.setFixedHeight(int(N.clip(h0 + ev.globalPos().y() - y0, self.minimum, self.maximum)))

	def mouseReleaseEvent(self, ev):
		self._start = None
		self.update()

class DirectionPanel(QtWidgets.QWidget):
	"""
	Where the light absorbed on the selected cells (or on all the cells of the selected
	surfaces) came from: a map of the hemisphere above the surface (equal-area: the area of a
	bin on the map is its solid angle; theta from the normal, phi about it) and its theta
	profile, in W/m2/sr or per projected sr (radiance). A direction filter keeps only some
	directions in the spectra and fluxmaps: typed, or a click on a bin of the map.
	"""
	def __init__(self, explorer, parent=None, hint=True):
		QtWidgets.QWidget.__init__(self, parent)
		from tracer.CoIn_rendering import directional
		self.ex = ex = explorer
		self.directional = directional
		self._signature = None
		self.grid = None
		self._guarding = False
		self.on_add_range = None # f(theta (lo, hi), phi (lo, hi) or None) in degrees: Ctrl+click on a bin
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(4, 4, 4, 4)
		text = ('\u03b8: from the surface normal; \u03c6: about it, from the first mesh direction. Click a bin of the '
			'map (or a ring of the \u03b8 profile) to keep only its directions in the spectra and fluxmaps; Shift+click '
			'adds or removes bins, a drag selects the bins between the press and the release (Shift+drag: adds them); '
			'Ctrl+click adds a bin to the spectrum curves.')
		hint = QtWidgets.QLabel(('Light absorbed on the selected cells (Ctrl+click, Ctrl+drag in selection mode) or '
			'surfaces, by the direction it came from. ' if hint else '') + text)
		hint.setWordWrap(True)
		hint.setStyleSheet('color: gray')
		lay.addWidget(hint)
		form = QtWidgets.QGridLayout()
		form.addWidget(QtWidgets.QLabel('Bins'), 0, 0)
		self.n_theta = QtWidgets.QSpinBox()
		self.n_theta.setRange(1, 180)
		self.n_theta.setValue(9)
		self.n_theta.setPrefix('\u03b8 ')
		self.n_theta.setToolTip('Rings of equal solid angle from the normal to grazing')
		self.n_phi = QtWidgets.QSpinBox()
		self.n_phi.setRange(1, 360)
		self.n_phi.setValue(12)
		self.n_phi.setPrefix('\u03c6 ')
		self.n_phi.setToolTip('Sectors about the normal')
		for w in (self.n_theta, self.n_phi):
			w.valueChanged.connect(lambda v: self.refresh())
		form.addWidget(self.n_theta, 0, 1)
		form.addWidget(self.n_phi, 0, 2)
		form.addWidget(QtWidgets.QLabel('Values'), 1, 0)
		self.q_sr = QtWidgets.QRadioButton('W/m\u00b2/sr')
		self.q_sr.setToolTip('Absorbed flux per unit area and solid angle of the directions')
		self.q_rad = QtWidgets.QRadioButton('Radiance')
		self.q_rad.setToolTip('Per projected solid angle (cos \u03b8 d\u03a9): the radiance of the light as it was '
			'absorbed, W/m\u00b2/sr')
		self.q_sr.setChecked(True)
		grp = QtWidgets.QButtonGroup(self)
		grp.addButton(self.q_sr)
		grp.addButton(self.q_rad)
		self.q_sr.toggled.connect(lambda on: self.refresh())
		form.addWidget(self.q_sr, 1, 1)
		form.addWidget(self.q_rad, 1, 2)
		form.addWidget(QtWidgets.QLabel('Keep'), 2, 0)
		self.f_theta = QtWidgets.QLineEdit()
		self.f_theta.setPlaceholderText('\u03b8 from-to (deg)')
		self.f_theta.setToolTip('Incidence angles kept, e.g. 0-30 (degrees from the normal)')
		self.f_phi = QtWidgets.QLineEdit()
		self.f_phi.setPlaceholderText('\u03c6 from-to (all)')
		self.f_phi.setToolTip('Azimuths kept, e.g. -45-45 or 150--150 (across 180), counter-clockwise from the '
			'first; empty: all')
		for w in (self.f_theta, self.f_phi):
			w.returnPressed.connect(self.apply_filter)
		form.addWidget(self.f_theta, 2, 1)
		form.addWidget(self.f_phi, 2, 2)
		b_apply = QtWidgets.QPushButton('Apply')
		b_apply.setToolTip('Keep only these directions in the spectra and fluxmaps')
		b_apply.clicked.connect(self.apply_filter)
		b_clear = QtWidgets.QPushButton('All directions')
		b_clear.clicked.connect(self.clear_filter)
		form.addWidget(b_apply, 3, 1)
		form.addWidget(b_clear, 3, 2)
		lay.addLayout(form)
		self.info = QtWidgets.QLabel()
		self.info.setWordWrap(True)
		lay.addWidget(self.info)
		from matplotlib.figure import Figure
		from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
		row = QtWidgets.QHBoxLayout()
		row.addWidget(QtWidgets.QLabel('Plot'))
		self.plot_mode = QtWidgets.QComboBox()
		self.plot_mode.addItem('Hemisphere map', 'map')
		self.plot_mode.addItem('3D (radius: value)', '3d')
		self.plot_mode.setToolTip('Map: equal-area projection of the hemisphere (drag a bin or a box of bins to '
			'select them). 3D (Coin3D): each direction at a distance from the centre equal to its value, coloured '
			'by it; drag to rotate, wheel to zoom (about the origin, which stays in place), click a bin to select it (Shift: add or remove, Ctrl: spectrum '
			'curve)')
		self.plot_mode.currentIndexChanged.connect(lambda i: self.refresh(force=True))
		row.addWidget(self.plot_mode, 1)
		lay.addLayout(row)
		# The map and the theta profile, each resized by the handle below it.
		self.figure = Figure(figsize=(4., 3.6), tight_layout=True)
		self.canvas = FigureCanvasQTAgg(self.figure)
		self.canvas.setFixedHeight(340)
		self.profile_figure = Figure(figsize=(4., 2.), tight_layout=True)
		self.profile_canvas = FigureCanvasQTAgg(self.profile_figure)
		self.profile_canvas.setFixedHeight(180)
		self._grips = {}
		for c in (self.canvas, self.profile_canvas):
			c.mpl_connect('button_press_event', self._pressed)
			c.mpl_connect('button_release_event', self._released)
			lay.addWidget(c)
			self._grips[id(c)] = g = HeightGrip(c)
			lay.addWidget(g)
			if c is self.canvas: # the 3D view goes here (made when first shown)
				self._view_index = lay.indexOf(g) + 1
		self._layout = lay
		self.view3d = None
		self._press = None
		self.work = SlicedWork([BusyOverlay(self.canvas), BusyOverlay(self.profile_canvas)], 'Directions:')
		self._pending = None
		self.export = QtWidgets.QPushButton('Export CSV...')
		self.export.clicked.connect(self.export_csv)
		lay.addWidget(self.export)
		ex.listeners.append(self.sync)

	def quantity(self):
		return 'radiance' if self.q_rad.isChecked() else 'sr'

	@staticmethod
	def _range(text):
		"""(lo, hi) of 'lo-hi' (signed numbers), or None if empty."""
		import re
		text = text.strip()
		if not text:
			return None
		m = re.fullmatch(r'\s*(-?[\d.]+(?:e-?\d+)?)\s*(?:-|to|,|\s)\s*(-?[\d.]+(?:e-?\d+)?)\s*', text)
		if not m:
			raise ValueError('%r: from-to, e.g. 0-30' % text)
		return float(m.group(1)), float(m.group(2))

	def apply_filter(self):
		try:
			t, p = self._range(self.f_theta.text()), self._range(self.f_phi.text())
		except ValueError as err:
			self.ex.message = 'directions: %s' % err
			self.ex.update()
			return
		if t is None and p is None:
			return self.clear_filter()
		self.ex.set_direction_filter(theta=t if t is not None else (0., 90.), phi=p)

	def clear_filter(self):
		self.f_theta.clear()
		self.f_phi.clear()
		self.ex.set_direction_filter()

	# Bins of the plots, selected with the mouse: a click keeps a bin's directions, Shift+click
	# adds or removes a bin, a drag selects the bins between the press and the release (Shift:
	# adds them), Ctrl+click adds the bin to the spectrum curves. On the theta profile: rings.

	def _bin_at(self, ev):
		"""('map', i, j) or ('ring', i, None) of the bin under a mouse event, or None."""
		g = self.grid
		if g is None or g['values'] is None or ev.inaxes is None or ev.xdata is None:
			return None
		te, pe = g['theta_edges'], g['phi_edges']
		if ev.inaxes.name == 'polar':
			phi = (ev.xdata + N.pi) % (2.*N.pi) - N.pi
			theta = 2.*N.arcsin(min(ev.ydata/N.sqrt(2.), 1.))
			i = int(min(N.searchsorted(te, theta, side='right') - 1, len(te) - 2))
			j = int(min(N.searchsorted(pe, phi, side='right') - 1, len(pe) - 2))
			return ('map', i, j)
		if ev.inaxes is getattr(self, 'profile_ax', None):
			theta = N.radians(N.clip(ev.xdata, 0., 90.))
			i = int(min(N.searchsorted(te, theta, side='right') - 1, len(te) - 2))
			return ('ring', i, None)
		return None

	def _pressed(self, ev):
		self._press = (self._bin_at(ev), getattr(ev, 'key', None))

	def _released(self, ev):
		start, key = self._press if self._press is not None else (None, None)
		self._press = None
		self.select(start, self._bin_at(ev), key)

	def select(self, start, end, key=None):
		"""
		Bins chosen with the mouse, from start to end (('map', i, j) or ('ring', i, None)); key:
		None (keep them), 'shift' (add, or toggle one), 'control' (add one to the spectrum curves).
		"""
		if start is None or end is None or start[0] != end[0] or self.grid is None or self.grid['values'] is None:
			return
		key = key or ''
		g = self.grid
		te, pe = N.degrees(g['theta_edges']), N.degrees(g['phi_edges'])
		def box(a, b):
			i0, i1 = sorted((a[1], b[1]))
			if a[0] == 'ring':
				return [(te[i], te[i + 1], -180., 180.) for i in range(i0, i1 + 1)]
			n = len(pe) - 1
			ccw = (b[2] - a[2]) % n # the shorter way round from the press to the release
			js = [(a[2] + k) % n for k in range(ccw + 1)] if ccw <= n - ccw else \
				[(b[2] + k) % n for k in range(n - ccw + 1)]
			return [(te[i], te[i + 1], pe[j], pe[j + 1]) for i in range(i0, i1 + 1) for j in js]
		bins = [self._key(b) for b in box(start, end)]
		if 'control' in key or 'ctrl' in key:
			if self.on_add_range is not None and start == end:
				t0, t1, p0, p1 = bins[0]
				self.on_add_range((t0, t1), None if start[0] == 'ring' else (p0, p1))
			return
		current = set(self.selected_bins())
		if 'shift' in key:
			if start == end: # toggle
				b0 = bins[0]
				current = current - {b0} if b0 in current else current | {b0}
			else:
				current |= set(bins)
		else:
			current = set(bins)
		self.f_theta.clear()
		self.f_phi.clear()
		if current:
			self.ex.set_direction_filter(bins=sorted(current))
		else:
			self.ex.set_direction_filter()

	def selected_bins(self):
		"""The bins of the direction filter, in degrees (none if it is not made of bins)."""
		f = self.ex.direction_filter
		if f is None or 'bins' not in f:
			return []
		return [self._key(N.degrees(b)) for b in f['bins']]

	@staticmethod
	def _key(b):
		"""A bin (degrees) rounded, so that the same bin compares equal however it was computed."""
		return tuple(round(float(x), 6) for x in b)

	def _clicked(self, ev):
		"""A click (press and release) at a mouse event's position (tests, scripts)."""
		self._pressed(ev)
		self._released(ev)

	def _signature_now(self):
		ex = self.ex
		return (tuple(id(e) for e in ex.selection), tuple(sorted((k, tuple(sorted(v))) for k, v in ex.cells.items())),
			self.n_theta.value(), self.n_phi.value(), self.quantity(), str(ex.direction_filter), self.plot_mode.currentData(),
			tuple(id(e) for e in ex.registry))

	def sync(self):
		if self.isVisible():
			self.refresh()

	def showEvent(self, ev):
		QtWidgets.QWidget.showEvent(self, ev)
		self.refresh()

	def refresh(self, force=False):
		sig = self._signature_now()
		if not force and (sig == self._signature or (self.work.running and sig == self._pending)):
			return
		# The hit directions of each surface first, a slice at a time (progress bars over the plots).
		self._pending = sig
		def done():
			self._signature = sig
			self._draw()
		self.work.start(self.ex.directions_work(), done)

	def _draw(self):
		d = self.directional
		self.grid = g = self.ex.selection_directions(self.n_theta.value(), self.n_phi.value(), self.quantity())
		self.figure.clear()
		self.profile_figure.clear()
		self.profile_ax = None
		self.export.setEnabled(g['values'] is not None)
		if g['values'] is None:
			self.info.setText('Select surfaces whose optics record directions (e.g. LambertianDirectionalReceiver, '
				'..._spectralDirectionalHyperspectralAbsorberReceiver).' + (' (%i selected surface(s) without directions)'
				% g['skipped'] if g['skipped'] else ''))
			self.canvas.draw_idle()
			self.profile_canvas.draw_idle()
			return
		te, pe, Q = g['theta_edges'], g['phi_edges'], g['values']
		label = d.QUANTITIES[g['quantity']]
		three = self.plot_mode.currentData() == '3d'
		self._show_3d(three)
		if three:
			self._draw_3d(te, pe, Q, g, label)
		else:
			self._draw_map(te, pe, Q, g, label)
		ax2 = self.profile_ax = self.profile_figure.add_subplot(1, 1, 1)
		ax2.stairs(g['profile'], N.degrees(te), color='k', linewidth=1.5)
		for t0, t1, p0, p1 in self.selected_bins(): # the rings (and parts of rings) kept
			ax2.axvspan(t0, t1, color='tab:orange', alpha=.25 if p1 - p0 >= 360. - 1e-6 else .12, linewidth=0)
		ax2.set_xlabel('\u03b8 from the normal (\u00b0)')
		ax2.set_ylabel(label.split(' (')[0], fontsize=8)
		ax2.set_xlim(0., 90.)
		ax2.grid(alpha=.3)
		self.profile_canvas.draw_idle()
		mean = N.degrees(N.sum(g['energy'].sum(axis=1)*.5*(te[:-1] + te[1:]))/max(g['total'], 1e-300))
		self.info.setText('%s: %i cell%s on %i surface%s, area %.4g m\u00b2, absorbed %.4g W; mean \u03b8 %.3g\u00b0 '
			'(bin centres). Spectra and fluxmaps: %s.%s' % ('Selected cells' if g['what'] == 'cells' else
			'Selected surfaces', g['cells'], 's' if g['cells'] != 1 else '', g['surfaces'], 's' if g['surfaces'] != 1
			else '', g['area'], g['total'], mean, d.filter_text(g['filter']), ' (%i selected surface(s) without '
			'directions)' % g['skipped'] if g['skipped'] else ''))
		self.canvas.draw_idle()

	SUBDIVIDE = 96 # points along phi of the map's rings (curved bins)

	def _draw_map(self, te, pe, Q, g, label):
		"""Equal-area map of the hemisphere: bins as curved patches; selected bins outlined."""
		ax = self.figure.add_subplot(1, 1, 1, projection='polar')
		k = max(1, int(N.ceil(self.SUBDIVIDE/float(len(pe) - 1)))) # points per sector
		fine = N.concatenate([N.linspace(pe[j], pe[j + 1], k + 1)[:-1] for j in range(len(pe) - 1)] + [pe[-1:]])
		r = N.sqrt(2.)*N.sin(te/2.) # equal-area radius
		from matplotlib import cm
		V = N.repeat(Q, k, axis=1)
		mesh = ax.pcolormesh(fine, r, V, cmap=self.ex.cmap, shading='flat', edgecolors='face', linewidth=.2)
		sm = cm.ScalarMappable(norm=mesh.norm, cmap=mesh.cmap)
		if g['filter'] is not None: # one mesh, its colours: the bins left out dimmed, those kept tinted
			rgba = mesh.to_rgba(V)
			inside = N.repeat(N.asarray(g['inside']), k, axis=1)
			rgba[~inside, :3] = .45*rgba[~inside, :3] + .55*.8
			rgba[inside, :3] = .75*rgba[inside, :3] + .25*N.r_[1., .55, .1]
			mesh.set_array(None)
			mesh.set_facecolor(rgba.reshape(-1, 4))
			mesh.set_edgecolor(rgba.reshape(-1, 4))
		ax.set_ylim(0., 1.)
		# theta every 15 deg (rings), phi every 30 deg (signed, as in the filters: -180 to 180)
		ticks = N.arange(15., 91., 15.)
		ax.set_yticks(N.sqrt(2.)*N.sin(N.radians(ticks)/2.))
		ax.set_yticklabels(['%i\u00b0' % t for t in ticks], fontsize=6, color='0.25')
		ax.set_rlabel_position(-67.5) # between two phi lines
		phis = N.arange(0., 360., 30.) # (ticks in 0-360: negative ones would shrink the polar axes)
		signed = N.where(phis > 180., phis - 360., phis)
		ax.set_xticks(N.radians(phis))
		ax.set_xticklabels(['\u03c6 %i\u00b0' % p if p in (0., 90.) else '%i\u00b0' % p for p in signed], fontsize=7)
		ax.grid(alpha=.35, linewidth=.6)
		self.figure.colorbar(sm, ax=ax, shrink=.8, pad=.1).set_label(label, fontsize=8)

	VIEW_3D = None # the class of the 3D view (Hemisphere3D; replaced in tests)

	def _show_3d(self, on):
		"""The Coin3D view in place of the map (made when first needed), or the map."""
		if on and self.view3d is None:
			cls = self.VIEW_3D or Hemisphere3D
			self.view3d = cls(self.ex, on_pick=lambda b, key: self.select(('map',) + b, ('map',) + b, key))
			self._layout.insertWidget(self._view_index, self.view3d)
			self._grip3d = HeightGrip(self.view3d, minimum=200)
			self._layout.insertWidget(self._view_index + 1, self._grip3d)
		self.canvas.setVisible(not on)
		self._grips[id(self.canvas)].setVisible(not on)
		if self.view3d is not None:
			self.view3d.setVisible(on)
			self._grip3d.setVisible(on)

	def _draw_3d(self, te, pe, Q, g, label):
		"""The values in 3D, with Coin3D (Hemisphere3D): bins left out by the filter dimmed, those kept tinted."""
		inside = g['inside'] if g['filter'] is not None else None
		self.view3d.show_values(te, pe, Q, inside, label)

	def export_csv(self):
		if not self.grid or self.grid['values'] is None:
			return
		path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export the directions', 'directions.csv', 'CSV (*.csv)')
		if path:
			self.directional.write_csv(path, self.grid)
			self.ex.message = 'directions written to %s' % path
			self.ex.update()


class AnalysisPanel(QtWidgets.QScrollArea):
	"""
	The Analysis tab: what was absorbed on the selected cells or surfaces, by direction (the
	Directions section, with optics that record directions) and by wavelength (the Spectrum
	section, with spectral results), with one selection hint; the spectrum can be split by
	direction ranges, and a direction filter applies to both and to the fluxmaps.
	"""
	HINT = ('Selection mode (Tab): Ctrl+click a cell, Ctrl+Shift+click to add or remove cells, Ctrl+drag for the '
		'cells in a box. Without cells: all the cells of the selected surfaces.')

	def __init__(self, explorer, parent=None, top=()):
		"""top: sections put first (the window's Selection and Surfaces sections)."""
		QtWidgets.QScrollArea.__init__(self, parent)
		self.setWidgetResizable(True)
		self.setFrameShape(QtWidgets.QFrame.NoFrame)
		inner = QtWidgets.QWidget()
		lay = QtWidgets.QVBoxLayout(inner)
		lay.setContentsMargins(4, 4, 4, 4)
		for w in top:
			lay.addWidget(w)
		hint = QtWidgets.QLabel(self.HINT)
		hint.setWordWrap(True)
		hint.setStyleSheet('color: gray')
		lay.addWidget(hint)
		self.directions = self.spectrum = None
		self.sections = {}
		def unavailable(title, text):
			box = Section(title)
			label = QtWidgets.QLabel(text)
			label.setWordWrap(True)
			box.body.addWidget(label)
			box.content.setEnabled(False)
			box.header.setStyleSheet('color: gray')
			box.setToolTip(text)
			lay.addWidget(box)
			return box
		if explorer.has_directions():
			self.directions = DirectionPanel(explorer, hint=False)
			box = Section('Directions')
			box.body.addWidget(self.directions)
			lay.addWidget(box)
			self.sections['directions'] = box
		elif explorer.results_only:
			self.sections['directions'] = unavailable('Directions', 'Not available for exported results: the '
				'directions of the light need the hits. Open the saved simulation instead.')
		if explorer.has_spectra():
			self.spectrum = SpectrumPanel(explorer, hint=False)
			box = Section('Spectrum')
			box.body.addWidget(self.spectrum)
			lay.addWidget(box)
			self.sections['spectrum'] = box
		elif explorer.results_only:
			self.sections['spectrum'] = unavailable('Spectrum', 'No spectral values in this file: export with bands '
				'(.vtm keeps them all), or open the saved simulation.')
		if self.directions is not None and self.spectrum is not None:
			self.directions.on_add_range = self.spectrum.add_direction_range
		lay.addStretch(1)
		self.setWidget(inner)

RESULTS_TIP = ('Not available for exported results: this needs the simulation (its hits and rays). Open the saved '
	'simulation (File > Save simulation... in the explorer of the traced scene) instead.')

def export_filters():
	"""File dialog filters of the 3D formats (mesh_io.FORMATS), the most complete first."""
	from ray_trace_utils.mesh_io import FORMATS
	return ';;'.join('%s (*%s)' % (text, ext) for ext, text in FORMATS.items())

def _AssembledObject():
	from tracer.object import AssembledObject
	return AssembledObject

def _is_object(c):
	from tracer.CoIn_rendering.results import is_object
	return is_object(c)

def wrap_widget(swig_widget):
	"""PySide2 QWidget of a pivy (SWIG) QWidget, such as viewer.getWidget()."""
	import shiboken2
	return shiboken2.wrapInstance(int(swig_widget.this), QtWidgets.QWidget)

class MotionQuality(object):
	"""
	Faster drawing while the camera moves: transparent surfaces are then drawn unsorted
	(DELAYED_BLEND), and sorted again (SORTED_OBJECT_BLEND, correct overlaps) once the camera
	has been still for STILL_MS. Sorting costs a bounding box per transparent shape and frame,
	which dominates in scenes of thousands of transparent surfaces (Fresnel lenses).
	Also keeps the level of detail (CoIn_rendering.lod) off in orthographic views, where the
	camera distance does not follow the zoom.
	"""
	STILL_MS = 300

	def __init__(self, viewer):
		from pivy import coin
		self.viewer, self.camera, self.moving = viewer, None, False
		self.sensor = coin.SoNodeSensor(self._moved, None)
		self.still = QtCore.QTimer()
		self.still.setSingleShot(True)
		self.still.timeout.connect(self._stopped)
		self.poll = QtCore.QTimer() # the camera is replaced when switching perspective
		self.poll.timeout.connect(self.bind)
		self.poll.start(500)
		self.bind()

	def bind(self):
		from pivy import coin
		from tracer.CoIn_rendering import lod
		try:
			cam = self.viewer.getCamera()
		except RuntimeError: # closed
			self.poll.stop()
			return
		if cam is None:
			return
		persp = cam.isOfType(coin.SoPerspectiveCamera.getClassTypeId())
		if lod.lod_enabled() != persp:
			lod.set_lod_enabled(persp)
			self.viewer.scheduleRedraw()
		if self.camera is None or cam != self.camera:
			self.sensor.detach()
			self.sensor.attach(cam)
			self.camera = cam

	def _moved(self, userdata, sensor):
		from pivy import coin
		if not self.moving:
			self.moving = True
			self.viewer.setTransparencyType(coin.SoGLRenderAction.DELAYED_BLEND)
		self.still.start(self.STILL_MS)

	def _stopped(self):
		from pivy import coin
		self.moving = False
		try:
			self.viewer.setTransparencyType(coin.SoGLRenderAction.SORTED_OBJECT_BLEND)
			self.viewer.scheduleRedraw()
		except RuntimeError: # closed
			pass

class ExplorerWindow(object):
	"""
	Main window of Renderer.explore(): the examiner viewer, with the panel docked on the left
	and a status bar. show() runs the event loop until the window is closed.
	"""
	def __init__(self, renderer, explorer, title='Tracer', size=None, panel=True):
		from pivy import coin
		from pivy.sogui import SoGui, SoGuiExaminerViewer
		from tracer.CoIn_rendering.rendering import _gui_window
		_gui_window() # SoQt and the QApplication
		self.renderer, self.ex = renderer, explorer
		ex = explorer
		self.mw = mw = QtWidgets.QMainWindow()
		mw.setWindowTitle(title)
		# Panel on the left, viewer on the right, in a splitter: drag the handle between them
		# to resize the panel.
		self.splitter = splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
		splitter.setChildrenCollapsible(False)
		splitter.setHandleWidth(6)
		splitter.setStyleSheet('QSplitter::handle { background: palette(mid); }'
			' QSplitter::handle:hover { background: palette(highlight); }')
		holder = QtWidgets.QWidget()
		hl = QtWidgets.QVBoxLayout(holder)
		hl.setContentsMargins(0, 0, 0, 0)
		self.viewer = viewer = SoGuiExaminerViewer(holder)
		hl.addWidget(wrap_widget(viewer.getWidget()))
		self.view_holder = holder
		mw.setCentralWidget(splitter)
		viewer.setBackgroundColor(coin.SbColor(*renderer.background))
		viewer.setTransparencyType(coin.SoGLRenderAction.SORTED_OBJECT_BLEND)
		root = coin.SoSeparator()
		if renderer.camera is not None:
			root.addChild(renderer.camera)
		root.addChild(renderer.r)
		viewer.setSceneGraph(root)
		ex.attach(viewer, window=mw)
		self.motion = MotionQuality(viewer)
		# The viewer's side and bottom bars (thumbwheels, buttons): their actions are in the
		# panel's View section, so that every control is on the left.
		viewer.setDecoration(False)

		self.panel = ExplorerPanel(ex)
		self.scroll = scroll = QtWidgets.QScrollArea()
		scroll.setWidgetResizable(True)
		scroll.setWidget(self.panel)
		scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
		# The panel stays on the left; a strip along its right edge folds it to a narrow bar and
		# unfolds it (also p in the viewer, View menu); the splitter handle resizes it.
		holder = QtWidgets.QWidget()
		hl = QtWidgets.QHBoxLayout(holder)
		hl.setContentsMargins(0, 0, 0, 0)
		hl.setSpacing(0)
		self.tabs = QtWidgets.QTabWidget()
		self.tabs.addTab(scroll, 'Exploration')
		# Analysis: the selection's resolution and transparency, the fluxmaps, directions, spectra.
		self.analysis = AnalysisPanel(ex, top=(self.panel.surf_box, self.panel.flux_box))
		self.spectrum, self.directions = self.analysis.spectrum, self.analysis.directions
		self.tabs.addTab(self.analysis, 'Analysis')
		self.scene_tree = SceneTree(ex)
		self.tabs.addTab(self.scene_tree, 'Scene tree')
		self.tabs.setMinimumWidth(240)
		hl.addWidget(self.tabs)
		self.fold_button = QtWidgets.QToolButton()
		self.fold_button.setAutoRaise(True)
		self.fold_button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding)
		self.fold_button.setFixedWidth(16)
		self.fold_button.clicked.connect(lambda: self.set_panel_open(not self.panel_open))
		hl.addWidget(self.fold_button)
		self.side = holder
		splitter.addWidget(holder)
		splitter.addWidget(self.view_holder)
		splitter.setStretchFactor(0, 0)
		splitter.setStretchFactor(1, 1)
		settings = QtCore.QSettings('Tracer', 'Explorer')
		try:
			self.panel_width = int(settings.value('panel_width', self.PANEL_WIDTH))
		except (TypeError, ValueError):
			self.panel_width = self.PANEL_WIDTH
		splitter.splitterMoved.connect(self._splitter_moved)
		file_menu = mw.menuBar().addMenu('&File')
		act = file_menu.addAction('Save simulation...')
		act.setShortcut('Ctrl+S')
		act.setToolTip('Save the traced simulation (scene, hits, rays) to open it again without tracing')
		act.triggered.connect(self.save_simulation)
		if ex.results_only: # no simulation here
			act.setEnabled(False)
			act.setToolTip(RESULTS_TIP)
		file_menu.setToolTipsVisible(True)
		file_menu.addAction('Export 3D...').triggered.connect(self.panel.export_3d)
		view = mw.menuBar().addMenu('&View')
		self.seek_action = act = view.addAction('Seek mode')
		act.setCheckable(True)
		act.setShortcut('S')
		act.setToolTip('Click a point of the scene to fly the camera towards it')
		act.toggled.connect(lambda on: on != ex.seeking and ex.set_seek(on))
		def sync_seek():
			if self.seek_action.isChecked() != ex.seeking:
				self.seek_action.blockSignals(True)
				self.seek_action.setChecked(ex.seeking)
				self.seek_action.blockSignals(False)
		ex.listeners.append(sync_seek)
		self.panel_action = act = view.addAction('Explorer panel')
		act.setCheckable(True)
		act.setShortcut('Ctrl+P')
		act.toggled.connect(lambda on: self.set_panel_open(on))
		ex.hooks['panel'] = lambda: self.set_panel_open(not self.panel_open)
		self.panel_open = True
		self.set_panel_open(panel)

		self.status = QtWidgets.QLabel()
		mw.statusBar().addWidget(self.status, 1)
		ex.overlay_info = False
		ex.overlay_status = False
		ex.listeners.append(self._sync_status)
		ex.hooks['menu'] = self.native_menu
		ex.update()
		if size is not None:
			mw.resize(int(size[0]) + (self.panel_width + 22 if panel else 22), int(size[1]) + 50)
		else:
			mw.resize(1300, 820)
		self.set_panel_open(panel)

	PANEL_WIDTH = 400 # first width of the panel (then: the last one dragged, remembered)

	def save_simulation(self, path=None, rays=None):
		"""
		Save the simulation shown (ray_trace_utils.simulation_data_io.save_simulation()), with
		the explorer's groups; asks for the file (and whether to keep the rays) when not given.
		"""
		from ray_trace_utils.simulation_data_io import save_simulation, SIMULATION_EXTENSION
		ex = self.ex
		if path is None:
			path, _ = QtWidgets.QFileDialog.getSaveFileName(self.mw, 'Save the simulation', 'simulation' +
				SIMULATION_EXTENSION, 'Tracer simulation (*%s);;All files (*)' % SIMULATION_EXTENSION)
			if not path:
				return None
		if rays is None:
			tree = getattr(self.renderer.sim, 'tree', None)
			rays = True
			if tree is not None and len(getattr(tree, '_bunds', [])):
				answer = QtWidgets.QMessageBox.question(self.mw, 'Save the simulation', 'Keep the rays (to draw '
					'them)? Without them the file is much smaller.', QtWidgets.QMessageBox.Yes |
					QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Yes)
				if answer == QtWidgets.QMessageBox.Cancel:
					return None
				rays = answer == QtWidgets.QMessageBox.Yes
		groups = dict((name, [e.surface for e in entries]) for name, entries in ex.groups)
		QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
		try:
			save_simulation(path, self.renderer.sim, groups=groups, rays=rays)
			ex.message = 'simulation saved to %s' % path
		except Exception as err:
			ex.message = 'saving failed: %s' % err
		finally:
			QtWidgets.QApplication.restoreOverrideCursor()
		ex.update()
		return path

	def _splitter_moved(self, pos, index):
		if self.panel_open:
			self.panel_width = self.side.width()
			QtCore.QSettings('Tracer', 'Explorer').setValue('panel_width', self.panel_width)

	def set_panel_open(self, on):
		"""Unfold the panel, or fold it to the narrow strip along the window's left edge."""
		self.panel_open = bool(on)
		self.tabs.setVisible(self.panel_open)
		self.fold_button.setArrowType(QtCore.Qt.LeftArrow if self.panel_open else QtCore.Qt.RightArrow)
		self.fold_button.setToolTip('Fold the panel (p)' if self.panel_open else 'Unfold the panel (p)')
		if self.panel_action.isChecked() != self.panel_open:
			self.panel_action.blockSignals(True)
			self.panel_action.setChecked(self.panel_open)
			self.panel_action.blockSignals(False)
		if self.panel_open:
			self.side.setMaximumWidth(16777215)
			width = max(self.panel_width, self.tabs.minimumWidth() + 16)
		else:
			width = 16
			self.side.setMaximumWidth(16) # folded: the handle does not unfold it
		total = sum(self.splitter.sizes()) or self.mw.width()
		self.splitter.setSizes([width, max(total - width, 100)])

	def _sync_status(self):
		self.status.setText(self.ex.status_line())

	def native_menu(self, items):
		"""Show the context menu items (see Explorer.menu_items()) as a Qt menu at the pointer."""
		menu = QtWidgets.QMenu(self.mw)
		def add(m, text, action, first):
			text = text.strip()
			if action is None:
				if first:
					a = m.addAction(text) # title
					f = a.font()
					f.setBold(True)
					a.setFont(f)
					a.setEnabled(False)
				else:
					m.addSection(text)
			elif isinstance(action, list):
				sub = m.addMenu(text)
				for t, a in action:
					add(sub, t, a, False)
			elif text != 'Close':
				m.addAction(text).triggered.connect(lambda checked=False, f=action: f())
		for i, (text, action) in enumerate(items):
			if action is None and i:
				menu.addSeparator()
			add(menu, text, action, i == 0)
		menu.exec_(QtGui.QCursor.pos())

	def show(self):
		from pivy.sogui import SoGui
		self.mw.show()
		QtWidgets.QApplication.processEvents()
		if self.renderer.camera is None:
			# Framed again at the viewer's final size: framed before the window was laid out,
			# in a narrow viewer, the scene came out small.
			self.viewer.viewAll()
		# The GL view can stay black until something redraws it: redraw it a few times while
		# the window settles.
		def redraw():
			try:
				self.viewer.scheduleRedraw()
				wrap_widget(self.viewer.getGLWidget()).update()
			except RuntimeError: # closed meanwhile
				pass
		for ms in (0, 150, 400, 1000):
			QtCore.QTimer.singleShot(ms, redraw)
		SoGui.mainLoop()
