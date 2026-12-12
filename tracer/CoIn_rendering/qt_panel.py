"""
Qt side panel and native context menu for Renderer.explore(), with PySide2 (the Qt5 binding
that matches SoQt).

The viewer is placed in a QMainWindow with a dock on the left (View > Explorer panel, or p in
the viewer, shows and hides it; it can also float). The panel holds the surface information,
the fluxmap controls (show, colour map, lighting, vmin and vmax as sliders and fields), the
transparency and resolution of the selected surfaces, the background colour, and how rays are
drawn. Every control calls the Explorer, and the panel follows the Explorer's state (keys,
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

class ExplorerPanel(QtWidgets.QWidget):
	"""Controls of an Explorer (see the module docstring); follows its state."""
	def __init__(self, explorer, parent=None):
		QtWidgets.QWidget.__init__(self, parent)
		self.ex = ex = explorer
		self._syncing = False
		lay = QtWidgets.QVBoxLayout(self)
		lay.setContentsMargins(8, 8, 8, 8)
		lay.setSpacing(10)

		# Selection
		box = QtWidgets.QGroupBox('Selection')
		bl = QtWidgets.QVBoxLayout(box)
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

		# Fluxmap
		box = QtWidgets.QGroupBox('Flux map')
		bl = QtWidgets.QVBoxLayout(box)
		self.flux_check = QtWidgets.QCheckBox('Show the flux map of the selection')
		self.flux_check.toggled.connect(self._flux_toggled)
		bl.addWidget(self.flux_check)
		self.cmap_combo = QtWidgets.QComboBox()
		self.cmap_combo.addItems(COLORMAPS)
		self.cmap_combo.currentTextChanged.connect(lambda name: self._guard(ex.set_cmap, name))
		self.lit_check = QtWidgets.QCheckBox('Lit')
		self.lit_check.setToolTip('Shade the flux map with the scene lights (its colours then differ from the colour bar)')
		self.lit_check.toggled.connect(lambda on: self._guard(ex.set_lit, on))
		bl.addWidget(_row('Colour map', self.cmap_combo, self.lit_check))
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

		# Selected surfaces
		box = QtWidgets.QGroupBox('Selected surfaces')
		bl = QtWidgets.QVBoxLayout(box)
		self.trans_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
		self.trans_slider.setRange(0, 100)
		self.trans_label = QtWidgets.QLabel()
		self.trans_label.setMinimumWidth(self.trans_label.fontMetrics().horizontalAdvance('100 %') + 4)
		self.trans_slider.valueChanged.connect(lambda i: self._guard(ex.set_transparency, ex.selection, i/100.))
		bl.addWidget(_row('Transparency', self.trans_slider, self.trans_label, stretch_last=True))
		# Resolution: one spin box per direction of the geometry (resolution_axes), x2 and /2
		# buttons applied at once, Apply for typed values, Default for the surfaces' own.
		self.res_cells = QtWidgets.QLabel()
		self.res_cells.setWordWrap(True)
		bl.addWidget(_row('Resolution', self.res_cells, stretch_last=True))
		self.res_spins, self.res_labels, self.res_rows = [], [], []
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
		self.res_spins[0].valueChanged.connect(self._res_linked_value)
		self.res_link = QtWidgets.QCheckBox('Linked')
		self.res_link.setToolTip('One number for both directions (a sphere then has n x 2n bins)')
		self.res_link.toggled.connect(self._res_link_toggled)
		b_default = QtWidgets.QPushButton('Default')
		b_default.setToolTip("Back to each surface's own resolution, or the scene's")
		b_default.clicked.connect(lambda: self.ex.set_resolution(self.ex.selection, None))
		b_res = QtWidgets.QPushButton('Apply')
		b_res.clicked.connect(self._apply_resolution)
		bl.addWidget(_row(self.res_link, b_default, b_res))
		self.res_spin = self.res_spins[0] # the first (or only) direction
		lay.addWidget(box)
		self.surf_box = box

		# Scene
		box = QtWidgets.QGroupBox('Scene')
		bl = QtWidgets.QVBoxLayout(box)
		self.bg_button = ColorButton(ex.background, 'Background colour')
		self.bg_button.changed.connect(ex.set_background)
		bl.addWidget(_row('Background', self.bg_button))
		lay.addWidget(box)

		# Rays
		box = QtWidgets.QGroupBox('Rays')
		bl = QtWidgets.QVBoxLayout(box)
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

		# Keys
		keys = QtWidgets.QGroupBox('Keys (in the 3D view)')
		keys.setCheckable(True)
		keys.setChecked(False)
		kl = QtWidgets.QVBoxLayout(keys)
		klabel = QtWidgets.QLabel('\n'.join(HELP))
		klabel.setVisible(False)
		kl.addWidget(klabel)
		keys.toggled.connect(klabel.setVisible)
		lay.addWidget(keys)
		lay.addStretch(1)

		ex.listeners.append(self.sync)
		self.sync()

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
				ex.set_resolution(targets, (r, r2))
				return
		ex.set_resolution(targets, None if r == 0 else r)

	def _sync_resolution(self):
		"""Direction names, bins drawn and the resolution of the last selected surface."""
		ex = self.ex
		e = ex.selection[-1]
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
			linked = not N.ndim(r)
			self.res_link.setChecked(linked)
			self.res_spins[1].setEnabled(not linked)
			if linked:
				self.res_spins[0].setValue(0 if r is None else int(r))
				self.res_spins[1].setValue(self.res_spins[0].value())
			else:
				self.res_spins[0].setValue(int(r[0]))
				self.res_spins[1].setValue(int(r[1]))
		else:
			self.res_labels[0].setText('number')
			self.res_cells.setText('%s cells' % cells if cells else '')
			self.res_link.setChecked(True)
			self.res_spins[0].setValue(0 if r is None else int(max(r) if N.ndim(r) else r))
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

	def sync(self):
		"""Show the Explorer's state in the controls (signals ignored meanwhile)."""
		ex = self.ex
		self._syncing = True
		try:
			n = len(ex.selection)
			self.sel_label.setText('No surface selected' if not n else '%i surface%s selected' % (n, 's' if n > 1 else ''))
			self.info.setHtml(info_html(ex.info_lines()) if ex.current is not None else
				'<i>Click a surface in selection mode (Tab), or right-click it.</i>')

			shown = bool(ex.group)
			self.flux_check.setChecked(shown)
			if self.cmap_combo.findText(ex.cmap) < 0:
				self.cmap_combo.addItem(ex.cmap)
			self.cmap_combo.setCurrentText(ex.cmap)
			self.lit_check.setChecked(ex.lit)
			dr = ex.data_range() if shown else None
			for ctl in (self.vmin_ctl, self.vmax_ctl):
				ctl.setEnabled(dr is not None)
			if dr is not None:
				lo, hi = min(dr[0], ex.vmin), max(dr[1], ex.vmax)
				for ctl, v in ((self.vmin_ctl, ex.vmin), (self.vmax_ctl, ex.vmax)):
					ctl.set_range(lo, hi)
					ctl.set_value(v)
				self.range_label.setText('Data range: %s to %s  (%i surface%s)' % (_fmt(dr[0]), _fmt(dr[1]),
					len(ex.group), 's' if len(ex.group) > 1 else ''))
			else:
				self.range_label.setText('No flux map shown' if not shown else 'No flux on these surfaces')

			self.surf_box.setEnabled(bool(ex.selection))
			if ex.selection:
				t = ex.transparency_of(ex.selection[-1])
				self.trans_slider.setValue(int(round(100*t)))
				self.trans_label.setText('%i %%' % round(100*t))
				self._sync_resolution()

			self.bg_button.set_color(ex.background)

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

def wrap_widget(swig_widget):
	"""PySide2 QWidget of a pivy (SWIG) QWidget, such as viewer.getWidget()."""
	import shiboken2
	return shiboken2.wrapInstance(int(swig_widget.this), QtWidgets.QWidget)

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
		holder = QtWidgets.QWidget()
		hl = QtWidgets.QVBoxLayout(holder)
		hl.setContentsMargins(0, 0, 0, 0)
		self.viewer = viewer = SoGuiExaminerViewer(holder)
		hl.addWidget(wrap_widget(viewer.getWidget()))
		mw.setCentralWidget(holder)
		viewer.setBackgroundColor(coin.SbColor(*renderer.background))
		viewer.setTransparencyType(coin.SoGLRenderAction.SORTED_OBJECT_BLEND)
		root = coin.SoSeparator()
		if renderer.camera is not None:
			root.addChild(renderer.camera)
		root.addChild(renderer.r)
		viewer.setSceneGraph(root)
		ex.attach(viewer, window=mw)

		self.panel = ExplorerPanel(ex)
		scroll = QtWidgets.QScrollArea()
		scroll.setWidgetResizable(True)
		scroll.setWidget(self.panel)
		scroll.setMinimumWidth(380)
		scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
		self.dock = dock = QtWidgets.QDockWidget('Explorer', mw)
		dock.setObjectName('explorer_panel')
		dock.setWidget(scroll)
		mw.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)
		dock.setVisible(panel)
		view = mw.menuBar().addMenu('&View')
		act = dock.toggleViewAction()
		act.setText('Explorer panel')
		view.addAction(act)
		ex.hooks['panel'] = lambda: dock.setVisible(not dock.isVisible())

		self.status = QtWidgets.QLabel()
		mw.statusBar().addWidget(self.status, 1)
		ex.overlay_info = False
		ex.overlay_status = False
		ex.listeners.append(self._sync_status)
		ex.hooks['menu'] = self.native_menu
		ex.update()
		if size is not None:
			mw.resize(int(size[0]) + (390 if panel else 0), int(size[1]) + 50)
		else:
			mw.resize(1300, 820)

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
		SoGui.mainLoop()
