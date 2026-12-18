"""
Triangulated surfaces: fluxmaps of triangular faces, per-face optics, PLY files.
"""
import os
import struct
import tempfile
import unittest

import numpy as N

from tracer.triangular_face import TriangularFace
from tracer.models.triangulated_surface import TriangulatedSurface, read_ply
import warnings
from tracer.optics_callables import LambertianReceiver, perfect_mirror
from tracer.spatial_geometry import rotx, translate
from tracer.assembly import Assembly
from tracer.ray_bundle import RayBundle
from tracer.tracer_engine import TracerEngine
from tracer.models.one_sided_mirror import rect_one_sided_mirror
from tracer.models.triangulated_surface import triangle_frames

def quad_areas(x, y, z):
	"""Areas of the faces of a mesh: half the cross product of the diagonals."""
	P = N.stack((x, y, z), axis=-1)
	return N.linalg.norm(N.cross(P[1:, 1:] - P[:-1, :-1], P[:-1, 1:] - P[1:, :-1]), axis=-1)/2.

class TestTriangleFluxmap(unittest.TestCase):
	def setUp(self):
		# Columns: the two vertices besides the origin (the TriangularFace convention).
		self.tri = TriangularFace(N.array([[2., .5], [0., 1.5], [0., 0.]]))
		self.area = abs(2.*1.5 - 0.*.5)/2.
		rng = N.random.RandomState(1)
		s, t = rng.rand(2, 4000)
		out = s + t > 1.
		s[out], t[out] = 1. - s[out], 1. - t[out] # uniform in the triangle
		v0, v1 = self.tri._verts[:, 0], self.tri._verts[:, 1]
		self.pts = N.outer(v0, s) + N.outer(v1, t)
		self.e = rng.rand(4000)

	def test_bins_match_the_mesh_faces(self):
		for res in (2, 3, 6):
			x, y, z = self.tri.mesh(res)
			flux = self.tri.get_fluxmap(self.e, self.pts, res)
			self.assertEqual(flux.shape, ((x.shape[0] - 1)*(x.shape[1] - 1),))
			# Energy back from flux times the mesh face areas (exact: flat faces).
			a = quad_areas(x, y, z).ravel()
			self.assertAlmostEqual(a.sum(), self.area)
			self.assertAlmostEqual((flux*a).sum(), self.e.sum())
		self.assertAlmostEqual(self.tri.get_fluxmap(self.e, self.pts, 2)[0], self.e.sum()/self.area)
		N.testing.assert_array_equal(self.tri.get_fluxmap(self.e, self.pts, None), self.tri.get_fluxmap(self.e, self.pts, 10))

	def test_hits_land_in_their_face(self):
		# One hit in each face's centre lands in that face.
		res = 4
		x, y, z = self.tri.mesh(res)
		cx = (x[1:, 1:] + x[:-1, :-1] + x[1:, :-1] + x[:-1, 1:])/4.
		cy = (y[1:, 1:] + y[:-1, :-1] + y[1:, :-1] + y[:-1, 1:])/4.
		pts = N.vstack((cx.ravel(), cy.ravel(), N.zeros(cx.size)))
		flux = self.tri.get_fluxmap(N.ones(cx.size), pts, res)
		N.testing.assert_array_equal(flux > 0, N.ones(cx.size, dtype=bool))
		a = quad_areas(x, y, z).ravel()
		N.testing.assert_allclose(flux*a, 1.)

class TestTriangulatedSurface(unittest.TestCase):
	def setUp(self):
		self.verts = N.vstack((N.zeros(3), N.eye(3)))
		self.faces = N.array([[0, 1, 2], [0, 1, 1], [0, 1, 3], [0, 2, 3], [1, 2, 3]]) # row 1 degenerate

	def test_copy_optics_and_face_index(self):
		opt = LambertianReceiver(.9)
		shared = TriangulatedSurface(self.verts, self.faces, opt)
		self.assertTrue(all(s.get_optics_manager() is opt for s in shared.surfaces))
		own = TriangulatedSurface(self.verts, self.faces, opt, copy_optics=True, name='pyramid')
		self.assertEqual(len(set(id(s.get_optics_manager()) for s in own.surfaces)), 4)
		self.assertFalse(any(s.get_optics_manager() is opt for s in own.surfaces))
		N.testing.assert_array_equal(own.face_index, [0, 2, 3, 4])
		self.assertEqual([s.name for s in own.surfaces], ['face 0', 'face 2', 'face 3', 'face 4'])
		self.assertEqual(own.name, 'pyramid')
		self.assertTrue(all(s.resolution == 2 for s in own.surfaces))

	def test_transform(self):
		T = N.dot(translate(1., 2., 3.), rotx(N.pi/2))
		obj = TriangulatedSurface(self.verts, self.faces, LambertianReceiver(.9), transform=T)
		N.testing.assert_allclose(obj.get_transform(), T)

	def test_scene_graph_uses_the_surface_resolution(self):
		try:
			from pivy import coin
		except ImportError:
			self.skipTest('needs pivy')
		obj = TriangulatedSurface(self.verts, self.faces, LambertianReceiver(.9))
		registry = []
		obj.get_scene_graph(resolution=20, registry=registry)
		self.assertEqual(len(registry), 4)
		for entry in registry:
			self.assertEqual(len(entry.meshes), 1)
			self.assertEqual(len(entry.meshes[0].coord_index)//5, 1) # one quad (4 indices + end)

class TestReadPly(unittest.TestCase):
	header = ['ply', 'format %s 1.0', 'comment test', 'element vertex 5', 'property float x',
		'property float y', 'property float z', 'property float confidence', 'element face 2',
		'property list uchar int vertex_indices', 'element extra 1', 'property int k', 'end_header']
	verts = N.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [.5, .5, 1.]])

	def write(self, fmt):
		fd, path = tempfile.mkstemp(suffix='.ply')
		os.close(fd)
		self.addCleanup(os.remove, path)
		head = '\n'.join(h % fmt if h.startswith('format') else h for h in self.header) + '\n'
		with open(path, 'wb') as f:
			f.write(head.encode('ascii'))
			if fmt == 'ascii':
				for v in self.verts:
					f.write(('%g %g %g 0.5\n' % tuple(v)).encode())
				f.write(b'4 0 1 2 3\n3 0 1 4\n7\n')
			else:
				for v in self.verts:
					f.write(struct.pack('<4f', v[0], v[1], v[2], .5))
				f.write(struct.pack('<B4i', 4, 0, 1, 2, 3) + struct.pack('<B3i', 3, 0, 1, 4))
				f.write(struct.pack('<i', 7))
		return path

	def test_ascii_and_binary(self):
		for fmt in ('ascii', 'binary_little_endian'):
			with self.subTest(fmt=fmt):
				v, f = read_ply(self.write(fmt))
				N.testing.assert_allclose(v, self.verts)
				N.testing.assert_array_equal(f, [[0, 1, 2], [0, 2, 3], [0, 1, 4]]) # quad as a fan

	def test_not_ply(self):
		fd, path = tempfile.mkstemp()
		os.write(fd, b'solid x\n')
		os.close(fd)
		self.addCleanup(os.remove, path)
		self.assertRaises(ValueError, read_ply, path)

class TestFaceSetTracing(unittest.TestCase):
	"""Rays traced on triangulated surfaces (from the former tests/models/test_face_set.py)."""
	def test_pyramid(self):
		"""Rays aimed at the centroid of each face of a right pyramid hit it there."""
		verts = N.vstack((N.zeros(3), N.eye(3))) # origin + unit along each axis
		faces = N.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
		assembly = Assembly(objects=[TriangulatedSurface(verts, faces, perfect_mirror)])
		centroids = verts[faces].mean(axis=1).T # 3 by 4
		outward = N.c_[[0., 0., -1.], [0., -1., 0.], [-1., 0., 0.], N.ones(3)/N.sqrt(3.)]
		rayb = RayBundle(centroids + outward, -outward, energy=N.ones(4))
		engine = TracerEngine(assembly)
		engine.ray_tracer(rayb, 1, .05)
		hits = engine.tree[-1].get_vertices()
		p = engine.tree[-1].get_parents()
		N.testing.assert_allclose(hits, centroids[:, p], atol=1e-12)

	def test_tetrahedron(self):
		"""Triangular mesh with oblique triangles: reflections off three symmetric faces land
		at the corners of an equilateral triangle on the floor."""
		theta = N.arange(N.pi/2., N.pi*2, 2*N.pi/3)
		base_verts = N.vstack((N.cos(theta), N.sin(theta), N.ones(3))).T
		verts = N.vstack((N.zeros(3), base_verts))
		faces = N.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
		fset = TriangulatedSurface(verts, faces, perfect_mirror)
		floor = rect_one_sided_mirror(5., 5., 1.)
		floor.set_location(N.r_[0., 0., 1.])
		assembly = Assembly(objects=[fset, floor])
		theta -= N.pi/3.
		pos = N.vstack((N.cos(theta), N.sin(theta), N.ones(3)*0.2)) * 0.2
		direct = N.vstack((N.zeros((2,3)), N.ones(3)))
		rayb = RayBundle(pos, direct, energy=N.ones(3))
		engine = TracerEngine(assembly)
		engine.ray_tracer(rayb, 2, .05)
		verts = engine.tree[-1].get_vertices()
		sizes = N.sqrt(N.sum((verts - N.roll(verts, 1, axis=1))**2, axis=0))
		self.assertAlmostEqual(sizes[0], sizes[1])
		self.assertAlmostEqual(sizes[2], sizes[1])

class TestStlBuilders(unittest.TestCase):
	"""ray_trace_utils.stl_utils builds its triangles as TriangulatedSurface does."""
	def setUp(self):
		rng = N.random.default_rng(4)
		self.tris = rng.normal(size=(20, 3, 3))
		self.tris[3, 2] = self.tris[3, 0] # degenerate: dropped

	def test_geometry_matches_triangulated_surface(self):
		from ray_trace_utils import stl_utils
		geoms, locs, rots = stl_utils.stl_to_tracer_geom(self.tris)
		rows, pos, R, edges = triangle_frames(self.tris.reshape(-1, 3), N.arange(60).reshape(-1, 3))
		self.assertEqual(len(geoms), 19)
		self.assertNotIn(3, rows)
		N.testing.assert_array_equal(N.array(locs), pos)
		N.testing.assert_array_equal(N.array(rots), R)
		for g, e in zip(geoms, edges):
			self.assertIsInstance(g, TriangularFace)
			N.testing.assert_array_equal(g._verts, e.T)
		# Each triangle's corners in its local frame map back to the global corners:
		for k, r in enumerate(rows):
			glob = pos[k][:, None] + N.dot(R[k], N.c_[N.zeros(3), edges[k].T])
			N.testing.assert_allclose(glob.T, self.tris[r], atol=1e-12)

	def test_object_has_own_optics_and_bounds(self):
		from ray_trace_utils import stl_utils
		obj = stl_utils.make_stl_tracer_object(self.tris, LambertianReceiver, dict(absorptivity=1.))
		surfs = obj.get_surfaces()
		self.assertEqual(len(surfs), 19)
		self.assertEqual(len({id(s.get_optics_manager()) for s in surfs}), 19)
		self.assertEqual(len(obj.get_boundaries()), 19)

	def test_polygon_option_deprecated(self):
		from ray_trace_utils import stl_utils
		with warnings.catch_warnings(record=True) as w:
			warnings.simplefilter('always')
			stl_utils.stl_to_tracer_geom(self.tris, option='polygon')
		self.assertTrue(any(issubclass(x.category, DeprecationWarning) for x in w))

if __name__ == '__main__':
	unittest.main()
