"""3D files of meshes (ray_trace_utils.mesh_io) and of traced scenes (ray_trace_utils.scene_export)."""
import os
import json
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as N

from ray_trace_utils import mesh_io, scene_export
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.cylinder import FiniteCylinder
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.ray_bundle import RayBundle
from tracer.spatial_geometry import translate, rotx
import tracer.optics_callables as oc

def square_and_triangle():
	sq = mesh_io.Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], 'square',
		dict(flux=N.r_[2.5], spectrum=N.array([[1., 2., 3.]])), [[1., 0., 0.]], dict(note='a square', w=N.r_[1., 2.]),
		path=('assembly', 'object 0'))
	tri = mesh_io.Mesh([[0, 0, 1], [1, 0, 1], [0, 1, 1]], [[0, 1, 2]], 'triangle', dict(flux=N.r_[7.]), [[0., 0., 1.]],
		path=('assembly', 'object 1'))
	return sq, tri

class TestFormats(unittest.TestCase):
	def setUp(self):
		self.tmp = tempfile.TemporaryDirectory()
		self.d = self.tmp.name
		self.sq, self.tri = square_and_triangle()

	def tearDown(self):
		self.tmp.cleanup()

	def path(self, name):
		return os.path.join(self.d, name)

	def test_triangles(self):
		tris, face = self.sq.triangles()
		N.testing.assert_array_equal(tris, [[0, 1, 2], [0, 2, 3]])
		N.testing.assert_array_equal(face, [0, 0])
		# A degenerate quad (pole of a sphere): its repeated corner gives one triangle.
		m = mesh_io.Mesh(N.eye(3), [[0, 1, 2, 2]])
		self.assertEqual(len(m.triangles()[0]), 1)
		N.testing.assert_allclose(self.sq.face_normals(), [[0, 0, 1]])

	def test_stl(self):
		mesh_io.write_stl(self.path('a.stl'), [self.sq, self.tri])
		self.assertEqual(os.path.getsize(self.path('a.stl')), 84 + 50*3)
		T = mesh_io.read_stl(self.path('a.stl'))
		N.testing.assert_allclose(T[2], self.tri.vertices)
		N.testing.assert_allclose(T[1], self.sq.vertices[[0, 2, 3]])
		with open(self.path('b.stl'), 'w') as f:
			f.write('solid x\n facet normal 0 0 1\n  outer loop\n   vertex 0 0 0\n   vertex 1 0 0\n   vertex 0 1 0\n'
				'  endloop\n endfacet\nendsolid x\n')
		N.testing.assert_allclose(mesh_io.read_stl(self.path('b.stl')), [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])

	def test_obj(self):
		mesh_io.write_obj(self.path('a.obj'), [self.sq, self.tri])
		ms = mesh_io.read_obj(self.path('a.obj'))
		self.assertEqual([m.name for m in ms], ['assembly_object_0_square', 'assembly_object_1_triangle'])
		self.assertEqual(len(ms[0].faces), 2) # the quad, fanned
		N.testing.assert_allclose(ms[1].vertices, self.tri.vertices)
		self.assertEqual(mesh_io.read_triangles(self.path('a.obj')).shape, (3, 3, 3))

	def test_ply(self):
		mesh_io.write_ply(self.path('a.ply'), [self.sq, self.tri])
		V, faces, props = mesh_io.read_ply(self.path('a.ply'))
		self.assertEqual(len(V), 7)
		N.testing.assert_array_equal(faces[0], [0, 1, 2, 3])
		N.testing.assert_array_equal(faces[1], [4, 5, 6, 6]) # padded to 4 corners
		N.testing.assert_array_equal(props['surface'], [0, 1])
		N.testing.assert_allclose(props['flux'], [2.5, 7.])
		N.testing.assert_array_equal(props['red'], [255, 0])
		N.testing.assert_array_equal(props['spectrum_0'], [1., N.nan]) # NaN on the mesh without it
		back = mesh_io.read_meshes(self.path('a.ply')) # split back into the meshes, arrays rejoined
		self.assertEqual([(m.path, m.name) for m in back], [(('assembly', 'object 0'), 'square'),
			(('assembly', 'object 1'), 'triangle')])
		self.assertEqual(back[0].cell_data['spectrum'].shape, (1, 3))
		N.testing.assert_array_equal(back[1].faces, [[0, 1, 2, 2]])
		N.testing.assert_allclose(back[0].colors, [[1., 0., 0.]])

		header = open(self.path('a.ply'), 'rb').read().split(b'end_header')[0].decode()
		self.assertIn('comment surface 1: assembly/object 1/triangle', header)
		self.assertEqual(mesh_io.read_triangles(self.path('a.ply')).shape, (3, 3, 3))
		with open(self.path('b.ply'), 'w') as f:
			f.write('ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n'
				'element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n')
		V, faces, props = mesh_io.read_ply(self.path('b.ply'))
		N.testing.assert_array_equal(faces[0], [0, 1, 2])

	def test_read_meshes(self):
		for ext in ('vtm', 'vtp', 'glb'):
			mesh_io.write(self.path('a.' + ext), [self.sq, self.tri])
			back = mesh_io.read_meshes(self.path('a.' + ext))
			self.assertEqual([(m.path, m.name) for m in back], [(('assembly', 'object 0'), 'square'),
				(('assembly', 'object 1'), 'triangle')], ext)
			if ext != 'glb': # glb: triangles (rejoined into faces by their 'cell' value, not set here)
				N.testing.assert_allclose(back[0].vertices[back[0].faces[0]], self.sq.vertices, atol=1e-6, err_msg=ext)
			else:
				N.testing.assert_allclose(back[0].vertices[back[0].faces[0]], self.sq.vertices[:3], atol=1e-6)
				self.assertEqual(len(back[0].faces), 2)
			N.testing.assert_allclose([m.cell_data['flux'][0] for m in back], [2.5, 7.], err_msg=ext)
			N.testing.assert_allclose(back[0].cell_data['spectrum'][:1], [[1., 2., 3.]], err_msg=ext)
			self.assertNotIn('spectrum', back[1].cell_data if ext != 'vtp' else {}) # vtp: NaN (results.py drops it)
			self.assertEqual(str(back[0].field_data.get('note')), 'a square', ext)

	def test_vtp_and_vtm(self):
		for binary in (True, False):
			mesh_io.write_vtp(self.path('a.vtp'), self.sq, binary=binary)
			V, F, cells, fields = mesh_io.read_vtp(self.path('a.vtp'))
			N.testing.assert_allclose(V, self.sq.vertices)
			N.testing.assert_array_equal(F, [[0, 1, 2, 3]])
			N.testing.assert_allclose(cells['spectrum'], [[1., 2., 3.]])
			N.testing.assert_array_equal(cells['RGB'], [[255, 0, 0]])
			self.assertEqual(fields['note'], 'a square')
			self.assertEqual(fields['path'], 'assembly/object 0')
			N.testing.assert_allclose(fields['w'], [1., 2.])
		mesh_io.write(self.path('scene.vtm'), [self.sq, self.tri])
		root = ET.parse(self.path('scene.vtm')).getroot()
		top = root.find('vtkMultiBlockDataSet')
		self.assertEqual([b.get('name') for b in top.findall('Block')], ['assembly'])
		objs = top.find('Block').findall('Block')
		self.assertEqual([b.get('name') for b in objs], ['object 0', 'object 1'])
		files = [d.get('file') for d in root.iter('DataSet')]
		self.assertEqual(files, ['scene/0000_square.vtp', 'scene/0001_triangle.vtp'])
		self.assertTrue(all(os.path.exists(self.path(f)) for f in files))
		# One .vtp of the whole scene: merged, with a surface index.
		mesh_io.write(self.path('all.vtp'), [self.sq, self.tri])
		V, F, cells, fields = mesh_io.read_vtp(self.path('all.vtp'))
		N.testing.assert_array_equal(cells['surface'], [0, 1])
		N.testing.assert_allclose(cells['flux'], [2.5, 7.])
		self.assertEqual(fields['surfaces'], 'assembly/object 0/square\nassembly/object 1/triangle')

	def test_glb(self):
		mesh_io.write_glb(self.path('a.glb'), [self.sq, self.tri])
		data = open(self.path('a.glb'), 'rb').read()
		self.assertEqual(struct.unpack('<4sII', data[:12]), (b'glTF', 2, len(data)))
		doc, binary = mesh_io.read_glb(self.path('a.glb'))
		self.assertEqual(doc['buffers'][0]['byteLength'], len(binary))
		names = [n['name'] for n in doc['nodes']]
		self.assertEqual(names, ['Tracer scene', 'assembly', 'object 0', 'square', 'object 1', 'triangle'])
		sq = doc['nodes'][3]
		prim = doc['meshes'][sq['mesh']]['primitives'][0]
		P = mesh_io.gltf_accessor(doc, binary, prim['attributes']['POSITION'])
		N.testing.assert_allclose(P, self.sq.vertices[[0, 1, 2, 0, 2, 3]])
		C = mesh_io.gltf_accessor(doc, binary, prim['attributes']['COLOR_0'])
		N.testing.assert_allclose(C, N.tile([1., 0., 0., 1.], (6, 1)))
		F = mesh_io.gltf_accessor(doc, binary, prim['attributes']['_FLUX'])
		N.testing.assert_allclose(F, 2.5)
		self.assertEqual(sq['extras']['note'], 'a square')
		self.assertEqual(sq['extras']['attributes']['_SPECTRUM_1'], 'spectrum_1')
		N.testing.assert_allclose(doc['nodes'][0]['rotation'], [-N.sqrt(.5), 0., 0., N.sqrt(.5)])
		acc = doc['accessors'][prim['attributes']['POSITION']]
		self.assertEqual(acc['min'], [0., 0., 0.])
		for v in doc['bufferViews']:
			self.assertEqual(v['byteOffset'] % 4, 0)

	def test_unknown_format(self):
		with self.assertRaises(ValueError):
			mesh_io.write(self.path('a.xyz'), self.sq)

def traced_scene(polychromatic=False):
	"""A receiver plate (moved and turned, in a named object) under a beam, and a cylinder around it."""
	N.random.seed(3)
	if polychromatic:
		opt = oc.Lambertian_directional_axisymmetric_piecewise_PolychromaticPolychromaticReceiver(
			N.r_[0., N.pi/2.].repeat(2), N.tile(N.r_[.9, .3], 2), N.tile(N.r_[400e-9, 800e-9], 2))
	else:
		opt = oc.LambertianReceiver(.8)
	plate = Surface(RectPlateGM(2., 2.), opt, name='plate')
	wall = Surface(FiniteCylinder(6., 4.), oc.LambertianReceiver(.5), name='wall')
	obj = AssembledObject(surfs=[plate], name='receiver')
	obj.set_transform(N.dot(translate(1., 2., 3.), rotx(.3)))
	around = AssembledObject(surfs=[wall]) # catches the light the plate reflects
	around.set_transform(translate(1., 2., 3.))
	engine = TracerEngine(Assembly(objects=[obj, around]))
	n = 4000
	v = N.vstack((N.random.uniform(-.9, .9, n), N.random.uniform(-.9, .9, n), N.full(n, 1.)))
	F = obj.get_transform()
	v = N.dot(F[:3, :3], v) + F[:3, 3:4]
	d = N.tile(N.dot(F[:3, :3], [0., 0., -1.])[:, None], (1, n))
	kw = {}
	wl = N.linspace(400e-9, 800e-9, 5)
	b = RayBundle(v, d, energy=N.full(n, 1./n), ref_index=N.ones(n),
		**(dict(wavelengths=N.tile(wl[:, None], (1, n))) if polychromatic else {}))
	if polychromatic:
		b._create_property('spectra', N.full((5, n), 1./n/400e-9))
	engine.ray_tracer(b, reps=3, min_energy=1e-12)
	return engine, plate, wall

class TestSceneExport(unittest.TestCase):
	def test_meshes_and_data(self):
		engine, plate, wall = traced_scene()
		ms = scene_export.scene_meshes(engine, resolution=4)
		names = [(m.path, m.name) for m in ms]
		self.assertEqual(names, [(('assembly', 'receiver'), 'plate'), (('assembly', 'object 1'), 'wall')])
		m = ms[0]
		# Global corners: the plate moved with its object.
		F = plate._temp_frame
		corners = N.dot(F[:3, :3], N.array([[-1., -1., 0.], [1., 1., 0.]]).T).T + F[:3, 3]
		N.testing.assert_allclose(m.vertices.min(axis=0), corners.min(axis=0), atol=1e-12)
		N.testing.assert_allclose(m.cell_data['area'], .25)
		absorbed = plate.get_optics_manager().get_all_hits()[0].sum()
		self.assertAlmostEqual(m.cell_data['power'].sum(), absorbed, places=12)
		self.assertAlmostEqual(m.field_data['absorbed_W'], absorbed, places=12)
		self.assertEqual(m.field_data['geometry'], 'RectPlateGM')
		self.assertEqual(m.colors.shape, (16, 3))
		self.assertGreater(N.ptp(m.colors), 0.) # fluxmap colours
		w = ms[1]
		self.assertGreater(w.field_data['absorbed_W'], 0.)
		self.assertEqual(w.cell_data['flux'].shape, (len(w.faces),))
		self.assertAlmostEqual(w.cell_data['power'].sum(), wall.get_optics_manager().get_all_hits()[0].sum(), places=12)

	def test_export_files(self):
		engine, plate, wall = traced_scene()
		with tempfile.TemporaryDirectory() as d:
			for ext in mesh_io.FORMATS:
				p = os.path.join(d, 'scene' + ext)
				scene_export.export_scene(p, engine, resolution=4)
				self.assertGreater(os.path.getsize(p), 0)
			V, F, cells, fields = mesh_io.read_vtp(os.path.join(d, 'scene', '0000_plate.vtp'))
			self.assertEqual(fields['place'], 'assembly / receiver / plate')
			self.assertAlmostEqual(cells['power'].sum(), plate.get_optics_manager().get_all_hits()[0].sum(), places=12)

	def test_polychromatic_spectra(self):
		from tracer.CoIn_rendering import spectral
		engine, plate, wall = traced_scene(polychromatic=True)
		B = spectral.Bands.parse('400, 600, 800', 'bands', 'nm')
		ms = scene_export.scene_meshes(engine, resolution=2, bands=B)
		m = ms[0]
		wl = m.field_data['wavelengths_nm']
		N.testing.assert_allclose(wl, N.linspace(400., 800., 5))
		# Spectra (W/m2/nm) integrate to the flux; band fluxes add up to it.
		N.testing.assert_allclose(N.trapezoid(m.cell_data['spectrum'], wl, axis=1), m.cell_data['flux'], rtol=1e-10)
		N.testing.assert_allclose(m.cell_data['band_flux'].sum(axis=1), m.cell_data['flux'], rtol=1e-10)
		N.testing.assert_allclose(m.field_data['band_lo_m'], [400e-9, 600e-9])
		self.assertNotIn('spectrum', ms[1].cell_data) # the wall's optics are not polychromatic

class TestStlUtils(unittest.TestCase):
	def test_load_into_tracer(self):
		from ray_trace_utils import stl_utils
		# A unit cube, faces outwards.
		V = N.array([[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)])
		F = N.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])
		with tempfile.TemporaryDirectory() as d:
			p = os.path.join(d, 'cube.stl')
			stl_utils.make_stl(V, F, p)
			T = stl_utils.load_stl(p)
			self.assertEqual(T.shape, (12, 3, 3))
			obj = stl_utils.load_stl_into_tracer(p, oc.LambertianReceiver, dict(absorptivity=1.), option='triangle')
		self.assertEqual(len(obj.get_surfaces()), 12)
		engine = TracerEngine(Assembly(objects=[obj]))
		n = 500
		N.random.seed(2)
		b = RayBundle(N.vstack((N.random.uniform(.1, .9, n), N.random.uniform(.1, .9, n), N.full(n, 2.))),
			N.tile([[0.], [0.], [-1.]], (1, n)), energy=N.ones(n), ref_index=N.ones(n))
		engine.ray_tracer(b, reps=2, min_energy=1e-12)
		total = sum(s.get_optics_manager().get_all_hits()[0].sum() for s in obj.get_surfaces())
		self.assertAlmostEqual(total, n) # all absorbed on the top face

if __name__ == '__main__':
	unittest.main()
