"""Exported results opened again in the explorer (tracer.CoIn_rendering.results)."""
import os
import tempfile
import unittest

import numpy as N

from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.ray_bundle import RayBundle
from tracer.CoIn_rendering.rendering import Renderer
from tracer.CoIn_rendering.results import load_results, is_object
from tracer.CoIn_rendering import spectral
from ray_trace_utils import mesh_io
import tracer.optics_callables as oc
from tracer.sources import make_hyperspectral

def polychromatic():
	"""A plate with polychromatic results and a mirror without fluxmap, in one object."""
	N.random.seed(5)
	wl = N.linspace(300e-9, 2500e-9, 23)
	paint = oc.Lambertian_directional_axisymmetric_piecewise_spectralHyperspectralAbsorberReceiver(
		N.r_[0., N.pi/2.].repeat(3), N.tile(N.r_[.9, .1, .9], 2), N.tile(N.r_[300e-9, 550e-9, 2500e-9], 2))
	plate = Surface(RectPlateGM(2., 2.), paint, name='plate')
	mirror = Surface(RectPlateGM(1., 1.), oc.Reflective(0.), location=N.r_[0., 0., 5.], name='mirror')
	engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[plate, mirror], name='box')]))
	n = 3000
	v = N.vstack((N.random.uniform(-1., 1., n), N.random.uniform(-1., 1., n), N.ones(n)))
	spectra = N.outer(N.exp(-((wl - 700e-9)/400e-9)**2), N.random.uniform(.5, 1.5, n))/n
	b = RayBundle(v, N.tile(N.c_[[0., 0., -1.]], n), energy=N.trapezoid(spectra, wl, axis=0),
		ref_index=N.ones(n))
	make_hyperspectral(b, wl, spectra)
	engine.ray_tracer(b, reps=1, min_energy=1e-15)
	return engine

def one_wavelength():
	"""A plate whose rays have one wavelength each (spectral optics): band values only."""
	N.random.seed(6)
	plate = Surface(RectPlateGM(2., 2.), oc.LambertianSpectralReceiver(.7), name='plate')
	engine = TracerEngine(Assembly(objects=[AssembledObject(surfs=[plate])]))
	n = 2000
	b = RayBundle(N.vstack((N.random.uniform(-1, 1, n), N.random.uniform(-1, 1, n), N.ones(n))),
		N.tile([[0.], [0.], [-1.]], (1, n)), energy=N.ones(n)/n, ref_index=N.ones(n),
		wavelengths=N.random.uniform(400e-9, 800e-9, n))
	engine.ray_tracer(b, reps=1, min_energy=1e-12)
	return engine

class TestResults(unittest.TestCase):
	def setUp(self):
		self.tmp = tempfile.TemporaryDirectory()

	def tearDown(self):
		self.tmp.cleanup()

	def path(self, name):
		return os.path.join(self.tmp.name, name)

	def traced(self, engine, bands='300:2500:200'):
		ex = Renderer(engine, axes=False).explorer(resolution=4)
		ex.set_bands(spectral.Bands.parse(bands, 'bands', 'nm'))
		ex.selection = [e for e in ex.registry if e.surface.name == 'plate']
		return ex

	def opened(self, name):
		ex = Renderer(load_results(self.path(name)), axes=False).explorer()
		ex.selection = [e for e in ex.registry if e.surface.name == 'plate']
		return ex

	def test_round_trip_polychromatic(self):
		ref = self.traced(polychromatic())
		for ext in ('vtm', 'vtp', 'ply'):
			ref.export_scene(self.path('s.' + ext))
			ex = self.opened('s.' + ext)
			self.assertTrue(ex.results_only, ext)
			self.assertEqual(sorted(e.surface.name for e in ex.registry), ['mirror', 'plate'], ext)
			a = [m.flux for e in ref.registry for m in e.meshes if m.flux is not None]
			b = [m.flux for e in ex.registry for m in e.meshes if m.flux is not None]
			N.testing.assert_allclose(N.concatenate(b), N.concatenate(a), err_msg=ext)
			self.assertEqual(ex.spectral_kind(ex.registry), 'polychromatic', ext)
			# Exact spectra at the nodes, and band values in any bands (integrals of the stored spectra).
			N.testing.assert_allclose(ex.selection_spectrum()['average'], ref.selection_spectrum()['average'],
				rtol=1e-9, err_msg=ext)
			for text in ('300:2500:200', '450:1000:25'):
				bands = spectral.Bands.parse(text, 'bands', 'nm')
				ref.set_bands(bands)
				ex.set_bands(bands)
				N.testing.assert_allclose(ex.selection_spectrum(native=False)['power'],
					ref.selection_spectrum(native=False)['power'], rtol=1e-9, atol=1e-15, err_msg=ext)
			self.assertFalse(ex.bands_fixed())
			for kind in ('band', 'wavelength', 'weighted', 'mean_wavelength'):
				self.assertTrue(ex.flux_view_available(kind), kind)
				ref.show_flux_view(kind, band=3, wavelength=640e-9)
				ex.show_flux_view(kind, band=3, wavelength=640e-9)
				p = next(e for e in ex.registry if e.surface.name == 'plate').meshes[0].flux
				q = next(e for e in ref.registry if e.surface.name == 'plate').meshes[0].flux
				N.testing.assert_allclose(p, q, rtol=1e-9, err_msg='%s %s' % (ext, kind))
			ref.show_flux_view('total')
			ref.set_bands(spectral.Bands.parse('300:2500:200', 'bands', 'nm'))

	def test_not_available(self):
		ref = self.traced(polychromatic())
		ref.export_scene(self.path('s.vtm'))
		ex = self.opened('s.vtm')
		e = ex.selection[0]
		self.assertEqual(ex.set_resolution([e], 10), [])
		self.assertEqual(ex.set_counts([e], 10), [])
		self.assertEqual(ex.refine([e], None, 2.), [])
		self.assertIn('as exported', ex.message)
		self.assertFalse(ex.has_directions())
		self.assertIsNone(ex._rays_builder)
		self.assertNotIn('boundaries', ex.box_layers)
		self.assertNotIn('kd', ex.box_layers)
		menu = [t for t, a in ex.menu_items(e)]
		self.assertIn('  Resolution: as exported', menu)
		# Containers: the object, for widening.
		ex.click(e)
		ex.widen('object')
		self.assertEqual(sorted(x.surface.name for x in ex.selection), ['mirror', 'plate'])
		self.assertTrue(is_object(e.parents[-1][0]))
		info = '\n'.join(ex.info_lines())
		self.assertIn('as exported', info)
		self.assertIn('Lambertian_directional_axisymmetric_piecewise_spectralHyperspectralAbsorberReceiver', info)
		self.assertIn('RectPlateGM', info)

	def test_band_values_only(self):
		ref = self.traced(one_wavelength(), '400:800:50')
		ref.export_scene(self.path('s.vtm'))
		ex = self.opened('s.vtm')
		self.assertEqual(ex.spectral_kind(ex.registry), 'spectral')
		self.assertTrue(ex.bands_fixed())
		self.assertEqual(ex.ensure_bands().key(), ref.bands.key())
		N.testing.assert_allclose(ex.selection_spectrum(native=False)['power'],
			ref.selection_spectrum(native=False)['power'], rtol=1e-12)
		self.assertFalse(ex.flux_view_available('mean_wavelength'))
		self.assertTrue(ex.flux_view_available('band'))
		# Other bands: no values (greyed in the panel).
		ex.set_bands(spectral.Bands.parse('400:800:100', 'bands', 'nm'))
		self.assertEqual(ex.selection_spectrum(native=False)['skipped'], 1)

	def test_exported_view_and_glb(self):
		ref = self.traced(polychromatic())
		ref.show_flux_view('wavelength', wavelength=640e-9)
		ref.export_scene(self.path('s.vtm'))
		ref.export_scene(self.path('s.glb'))
		ex = self.opened('s.vtm')
		self.assertIn('640 nm', ex.exported_view())
		ex.show_flux_view('exported')
		p = ex.selection[0].meshes[0].flux
		q = next(e for e in ref.registry if e.surface.name == 'plate').meshes[0].flux
		N.testing.assert_allclose(p, q)
		# glb: flux and areas, the partial arrays left out (at most 8 values per mesh).
		g = self.opened('s.glb')
		N.testing.assert_allclose(g.selection[0].meshes[0].flux_total if hasattr(g.selection[0].meshes[0], 'flux_total')
			else g.selection[0].meshes[0].flux, next(e for e in ref.registry if e.surface.name == 'plate').meshes[0].flux_total,
			rtol=1e-6)
		self.assertFalse(g.has_spectra())
		# Faces rejoined from the glb triangles: the cells, with their areas (4 m2).
		self.assertEqual(g.selection[0].meshes[0].stored.faces.shape, (16, 4))
		self.assertAlmostEqual(g.selection[0].meshes[0].face_areas.sum(), 4., places=5)

	def test_reexport(self):
		ref = self.traced(polychromatic())
		ref.export_scene(self.path('s.vtm'))
		ex = self.opened('s.vtm')
		ex.export_scene(self.path('again.vtm'))
		a = sorted((m.name, m.cell_data['flux'].sum()) for m in mesh_io.read_meshes(self.path('s.vtm')) if 'flux' in m.cell_data)
		b = sorted((m.name, m.cell_data['flux'].sum()) for m in mesh_io.read_meshes(self.path('again.vtm'))
			if 'flux' in m.cell_data)
		self.assertEqual(a, b)

	def test_panel(self):
		from PySide2 import QtWidgets
		if QtWidgets.QApplication.instance() is None:
			os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
			TestResults.app = QtWidgets.QApplication([])
		from tracer.CoIn_rendering.qt_panel import ExplorerPanel, AnalysisPanel
		ref = self.traced(one_wavelength(), '400:800:50')
		ref.export_scene(self.path('s.vtm'))
		ex = self.opened('s.vtm')
		p = ExplorerPanel(ex)
		self.assertFalse(p.rays_box.isEnabled())
		self.assertFalse(any(r.isEnabled() for r in p.res_rows))
		a = AnalysisPanel(ex)
		self.assertFalse(a.sections['directions'].content.isEnabled())
		sp = a.spectrum
		self.assertFalse(sp.text.isEnabled()) # band values only: the exported bands
		model = sp.view_box.model()
		enabled = dict((sp.view_box.itemData(i), model.item(i).isEnabled()) for i in range(sp.view_box.count()))
		self.assertEqual(enabled, dict(total=True, band=True, wavelength=True, weighted=True, mean_wavelength=False,
			exported=False))

	def test_command_line(self):
		from unittest import mock
		from tracer.CoIn_rendering import explore, results
		ref = self.traced(polychromatic())
		ref.export_scene(self.path('s.vtm'))
		with mock.patch.object(results.StoredScene, 'explore', autospec=True, return_value='opened') as op:
			self.assertEqual(explore.main([self.path('s.vtm')]), 'opened')
		self.assertEqual(len(op.call_args[0][0]._asm.get_surfaces()), 2)

if __name__ == '__main__':
	unittest.main()
