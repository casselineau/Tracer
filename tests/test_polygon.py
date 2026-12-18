"""
Polygon apertures (tracer.polygon): point-in-polygon test, boundary included as for the other
flat apertures, so that rays on an edge shared by two polygons do not leak between them.
"""
import unittest

import numpy as N
import shapely as S

from tracer.polygon import in_polygon, FlatSimplePolygonGM, PerforatedPolygonGM
from tracer.surface import Surface
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.ray_bundle import RayBundle
from tracer.tracer_engine import TracerEngine
from tracer.optics_callables import ReflectiveReceiver

def star(n=5, r_in=.4):
	ang = N.linspace(0., 2.*N.pi, 2*n + 1)[:-1]
	rad = N.where(N.arange(2*n) % 2, r_in, 1.)
	return N.vstack((rad*N.cos(ang), rad*N.sin(ang)))

class TestInPolygon(unittest.TestCase):
	def test_matches_shapely_off_boundary(self):
		rng = N.random.default_rng(0)
		x, y = rng.uniform(-1.1, 1.1, (2, 200000))
		for prof in (star(), star()[:, ::-1], N.c_[star(), star()[:, :1]]):
			poly = S.Polygon(prof.T)
			N.testing.assert_array_equal(in_polygon(prof, x, y), S.contains_xy(poly, x, y))

	def test_boundary_inside(self):
		sq = N.array([[-.5, -.5, .5, .5], [-.5, .5, .5, -.5]])
		x, y = N.r_[.5, 0., .5, -.5, -.5, .25], N.r_[0., .5, .5, -.5, .1, -.5] # edges and corners
		self.assertTrue(in_polygon(sq, x, y).all())
		self.assertTrue(in_polygon(star(), *star()).all()) # vertices
		self.assertFalse(in_polygon(sq, N.r_[.5 + 1e-12, 0.], N.r_[0., -.5 - 1e-12]).any())

	def test_perforation_rim_is_surface(self):
		gm = PerforatedPolygonGM(N.array([[-1., -1., 1., 1.], [-1., 1., 1., -1.]]), N.array([[0., 0.]]), N.r_[.5])
		self.assertTrue(gm._in_aperture(N.r_[.5, 0., .9], N.r_[0., -.5, .9]).all())
		self.assertFalse(gm._in_aperture(N.r_[0., .2], N.r_[0., .1]).any())

class TestSharedEdge(unittest.TestCase):
	def test_rays_on_shared_edge_hit(self):
		"""Two polygons sharing the edge x = 0: rays aimed exactly at it hit one of them."""
		left = FlatSimplePolygonGM(N.array([[-1., -1., 0., 0.], [-1., 1., 1., -1.]]))
		right = FlatSimplePolygonGM(N.array([[0., 0., 1., 1.], [-1., 1., 1., -1.]]))
		obj = AssembledObject(surfs=[Surface(left, ReflectiveReceiver(1.)), Surface(right, ReflectiveReceiver(1.))])
		n = 21
		y = N.linspace(-1., 1., n)
		rays = RayBundle(N.vstack((N.zeros(n), y, N.ones(n))), N.tile([[0.], [0.], [-1.]], (1, n)), energy=N.ones(n))
		engine = TracerEngine(Assembly(objects=[obj]))
		earliest, _ = engine.intersect_ray(rays, obj.get_surfaces(), [None, None])
		self.assertTrue((earliest >= 0).all(), 'rays through the seam: %s' % y[earliest < 0])
		self.assertTrue((earliest == 0).all()) # ties go to the first surface

if __name__ == '__main__':
	unittest.main()
