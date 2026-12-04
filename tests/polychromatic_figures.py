"""
Figures of the polychromatic ray tracing tests (tests/test_polychromatic.py), for the test guide:
the periodic absorbing layer of TestTrace.test_periodic_absorbing_layer.

	python -m tests.polychromatic_figures [output_directory]

Writes (default directory: tests/data/polychromatic):
- polychromatic_layer.png: the medium's spectral attenuation, and for three ray angles, per
  wavelength, the power absorbed by the bottom and lost in the medium, traced with polychromatic
  rays against Beer-Lambert on the slanted path.
- polychromatic_layer_3d.png: 3D view of one cell of the layer and of the traced rays, drawn by
  Tracer's Coin3D renderer (tracer.CoIn_rendering.rendering). Needs pivy with a GUI binding
  (e.g. SoQt) and a display; skipped with a message otherwise. If pivy is not importable from
  the environment, the system packages directory (PIVY_PATH, default
  /usr/lib/python3/dist-packages) is appended at the END of sys.path, so the environment's own
  packages keep precedence.
"""
import logging
import os
import sys

import numpy as N
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tests.test_polychromatic import PeriodicAbsorbingLayer, LAYER_ORIENTATIONS

# Categorical slots 1-3 of the default validated palette (pass all-pairs CVD checks), text inks, grid.
C1, C2, C3 = '#257de0', '#f47230', '#00b894'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e7e7e7'
per_um = 1e-6 # spectra per metre of wavelength -> per micrometre
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
	'ytick.color': TEXT2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
	'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
	'lines.linewidth': 2., 'lines.markersize': 5., 'savefig.dpi': 150})

def spectra_plot(out, n_rays=20):
	"""
	The periodic absorbing layer at the three ray angles of LAYER_ORIENTATIONS: the medium's
	spectral attenuation, then per wavelength the power absorbed by the bottom and lost in the
	medium, traced with polychromatic rays against Beer-Lambert on the slanted path.
	"""
	colors = (C1, C2, C3)
	fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={'width_ratios': [.8, 1, 1]})
	worst = 0.
	for (theta, crossings), color in zip(LAYER_ORIENTATIONS, colors):
		layer = PeriodicAbsorbingLayer(theta=theta)
		res = layer.trace(n_rays)
		nm, S, T = layer.grid*1e9, layer.source_spectrum(), layer.transmittance()
		worst = max(worst, N.abs(res['absorbed'] - S*T).max()/S.max(), N.abs(res['attenuated'] - S*(1. - T)).max()/S.max())
		label = 'θ = %.1f°, s = %.1f mm, %d crossing%s' % (N.degrees(theta), layer.path*1e3, crossings, 's'[:crossings > 1])
		a1.plot(nm, S*T*per_um, color=color, label=label)
		a1.plot(nm, res['absorbed']*per_um, 'o', color=color, mfc='white', mew=1.5)
		a2.plot(nm, S*(1. - T)*per_um, color=color)
		a2.plot(nm, res['attenuated']*per_um, 's', color=color, mfc='white', mew=1.5)
	for ax in (a1, a2):
		ax.plot(nm, S*per_um, color=TEXT2, lw=1.2, ls='--')
		ax.set_ylim(0, 2.)
		ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('Spectral power per ray (1/µm)')
	a2.text(1100, S[-1]*per_um + .06, 'incident', ha='right', fontsize=7.5, color=TEXT2)

	fine = N.linspace(layer.grid[0], layer.grid[-1], 400)
	a0.plot(fine*1e9, layer.absorption_coefficient(fine), color=TEXT)
	a0.set_ylim(0, 70)
	a0.set_xlabel('Wavelength (nm)'); a0.set_ylabel('Absorption coefficient α = 4πk/λ (1/m)')
	a0.set_title('Medium spectral attenuation', loc='left', color=TEXT)
	a0.text(.97, .95, 'index 1 + %.1f×10⁻⁶ i\n(k constant, α ∝ 1/λ)' % (layer.k*1e6), transform=a0.transAxes,
		ha='right', va='top', fontsize=7.5, color=TEXT2)
	a1.set_title('Absorbed by the bottom: S e^(−αs)', loc='left', color=TEXT)
	a2.set_title('Lost in the medium: S (1 − e^(−αs))', loc='left', color=TEXT)
	handles, labels = a1.get_legend_handles_labels()
	handles += [Line2D([], [], color=TEXT2, label='exact'),
		Line2D([], [], ls='', marker='o', color=TEXT2, mfc='white', mew=1.5, label='Tracer, PolychromaticAbsorber (bottom)'),
		Line2D([], [], ls='', marker='s', color=TEXT2, mfc='white', mew=1.5, label='Tracer, PolychromaticAttenuators (walls + bottom)'),
		Line2D([], [], color=TEXT2, lw=1.2, ls='--', label='incident spectrum (5800 K Planck shape)')]
	fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .045), ncol=4, fontsize=7.5)
	fig.text(.01, .01, 'Layer d = %.0f mm, period %.0f mm, %d rays per angle, %d-wavelength grid. Largest difference between Tracer and exact: %.0e of the peak.'
		% (layer.d*1e3, layer.period*1e3, n_rays, len(layer.grid), worst), fontsize=7.5, color=TEXT2)
	fig.tight_layout(rect=(0, .17, 1, 1))
	fig.savefig(os.path.join(out, 'polychromatic_layer.png'))
	plt.close(fig)
	print('polychromatic_layer.png: largest difference %.1e of the peak' % worst)

def view(center, distance, azim, elev):
	"""Camera position looking at center from the given azimuth and elevation (degrees)."""
	az, el = N.radians(azim), N.radians(elev)
	direction = N.r_[N.cos(el)*N.cos(az), N.cos(el)*N.sin(az), N.sin(el)]
	return N.asarray(center) + distance*direction, center

def render_3d(out, n_rays=9):
	"""
	One cell of the periodic absorbing layer: the rays cross the periodic walls (x = +-5 mm)
	three times, reappearing on the opposite wall, before the black bottom.
	"""
	try:
		import pivy
	except ImportError:
		sys.path.append(os.environ.get('PIVY_PATH', '/usr/lib/python3/dist-packages'))
	try:
		from tracer.CoIn_rendering.rendering import Renderer
	except ImportError as e:
		print('polychromatic_layer_3d.png skipped: pivy not available (%s)' % e)
		return
	color = N.r_[0xf4, 0x72, 0x30]/255.
	layer = PeriodicAbsorbingLayer()
	engine = layer.trace_engine(n_rays, width=.8*layer.period)
	half = layer.period/2.
	r = Renderer(engine, axes=False, background=(1., 1., 1.))
	r.rays(color=tuple(color), fade=True, line_width=2.5, clip=((-half, -half, -layer.d), (half, half, 0.)))
	r.geom(infinite_size=layer.period) # one cell: walls and bottom drawn period x period
	r.set_camera(*view((0., 0., -layer.d/2.), .04, azim=-72., elev=14.), height_angle=.5)
	image = r.screenshot(size=(1000, 800))

	fig, ax = plt.subplots(figsize=(8, 7.2))
	ax.imshow(image)
	ax.set_axis_off()
	ax.grid(False)
	ax.set_title('Periodic absorbing layer, polychromatic rays: d = 10 mm, index 1 + 1.5×10⁻⁶ i, period 10 mm\n'
		'%d rays at %.1f° from the normal, each crossing a periodic wall 3 times before the black bottom (z = −10 mm).\n'
		'One 10 × 10 mm cell drawn; the rays start along y at the top centre, spread for clarity.' % (n_rays, N.degrees(layer.theta)),
		loc='left', fontsize=9, color=TEXT)
	legend = [Line2D([], [], color=color, lw=2, label='ray segment (paler: less energy left)'),
		Patch(facecolor='#c9c9c9', edgecolor=TEXT2, label='periodic walls (darker), absorbing bottom (lighter)')]
	fig.legend(handles=legend, loc='lower center', ncol=2, frameon=False, fontsize=8)
	fig.text(.99, .985, "Rendered with Tracer's Coin3D Renderer; z axis up", ha='right', va='top', fontsize=7, color=TEXT2)
	fig.subplots_adjust(left=.01, right=.99, top=.9, bottom=.06)
	fig.savefig(os.path.join(out, 'polychromatic_layer_3d.png'))
	plt.close(fig)
	print('polychromatic_layer_3d.png written')

if __name__ == '__main__':
	out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'polychromatic')
	os.makedirs(out, exist_ok=True)
	logging.disable(logging.CRITICAL)
	spectra_plot(out)
	render_3d(out)
	print('Written to', out)
