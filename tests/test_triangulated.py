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
from tracer.optics_callables import LambertianReceiver
from tracer.spatial_geometry import rotx, translate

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

if __name__ == '__main__':
	unittest.main()
