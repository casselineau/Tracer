# Golden-reference regression test for every geometry manager.
#
# For each geometry and two frames (identity and a rotated/translated one), a fixed set of
# rays that hit, miss, graze, run parallel or start inside/behind the surface is traced
# through the geometry manager protocol: find_intersections -> select_rays(hits) ->
# get_intersection_points_global / get_normals. The results are compared with a stored
# reference, so that refactoring the intersection code cannot silently change results.
#
# Regenerate the reference (only after an intended change of results):
#     python -m tests.test_geometry_reference --regenerate

import os
import sys
import unittest

import numpy as N

from tracer.ray_bundle import RayBundle
from tracer.spatial_geometry import generate_transform
from tracer.boundary_shape import BoundarySphere, BoundaryBox
from tracer.flat_surface import (FlatGeometryManager, RectPlateGM, ExtrudedRectPlateGM,
	PerforatedRectPlateGM, RoundPlateGM, StraightCutRoundPlateGM)
from tracer.polygon import FlatSimplePolygonGM, PerforatedPolygonGM
from tracer.triangular_face import TriangularFace
from tracer.sphere_surface import SphericalGM, HemisphereGM, CutSphereGM, SphericalRectFacet
from tracer.cylinder import InfiniteCylinder, FiniteCylinder, RectCutCylinder
from tracer.cone import InfiniteCone, FiniteCone, RectCutCone, ConicalFrustum, RectCutConicalFrustum
from tracer.paraboloid import (Paraboloid, ParabolicDishGM, HexagonalParabolicDishGM,
	RectangularParabolicDishGM, ParabolicCylinder, ParabolicTroughGM)
from tracer.ellipsoid import Ellipsoid, EllipsoidGM
from tracer.quadratic_surface import FlatQuadricSurfaceGM, RectFlatQuadricSurfaceGM

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'geometry_reference.npz')

def geometries():
	"""Name -> factory of every geometry manager configuration covered."""
	th = N.linspace(0., 2.*N.pi, 13)[:-1]
	star = N.vstack(((1. + .4*N.cos(3*th))*N.cos(-th), (1. + .4*N.cos(3*th))*N.sin(-th))) # clockwise, concave
	return {
		'FlatGeometryManager': lambda: FlatGeometryManager(),
		'RectPlateGM': lambda: RectPlateGM(1.5, 1.),
		'ExtrudedRectPlateGM': lambda: ExtrudedRectPlateGM(2., 1.6, N.c_[[0.2, 0.1]], .6, .4),
		'PerforatedRectPlateGM': lambda: PerforatedRectPlateGM(2., 1.6,
			N.array([[-.5, 0.], [.4, .3], [.3, -.4]]), N.r_[.3, .2, .25]),
		'RoundPlateGM': lambda: RoundPlateGM(1.),
		'RoundPlateGM_annulus': lambda: RoundPlateGM(1., .4),
		'StraightCutRoundPlateGM': lambda: StraightCutRoundPlateGM(1., .5),
		'FlatSimplePolygonGM': lambda: FlatSimplePolygonGM(star),
		'PerforatedPolygonGM': lambda: PerforatedPolygonGM(star,
			N.array([[0., 0.], [.6, .3]]), N.r_[.3, .15]),
		'TriangularFace': lambda: TriangularFace(N.c_[[1.2, .1, 0.], [-.3, 1., 0.]]),
		'SphericalGM': lambda: SphericalGM(1.),
		'HemisphereGM': lambda: HemisphereGM(1.),
		'CutSphereGM': lambda: CutSphereGM(1., BoundarySphere(radius=1.2, location=N.r_[0., 0., -1.])),
		'CutSphereGM_box': lambda: CutSphereGM(1., BoundaryBox(N.array([[-.6, -2., -2.], [2., .5, .3]]))),
		'SphericalRectFacet': lambda: SphericalRectFacet(1.5, 1.2, .8),
		'InfiniteCylinder': lambda: InfiniteCylinder(1.5),
		'FiniteCylinder': lambda: FiniteCylinder(1.5, 1.2),
		'FiniteCylinder_arc': lambda: FiniteCylinder(1.5, 1.2, ang_range=[.5, 4.]),
		'RectCutCylinder': lambda: RectCutCylinder(1.5, 1.2, 1.2, 1.),
		'InfiniteCone': lambda: InfiniteCone(.8, .3),
		'FiniteCone': lambda: FiniteCone(.8, 1.),
		'RectCutCone': lambda: RectCutCone(.8, 1., 1., .9),
		'ConicalFrustum': lambda: ConicalFrustum(-.4, .9, .6, .4),
		'RectCutConicalFrustum': lambda: RectCutConicalFrustum(-.4, .9, .6, .4, 1.2, 1.),
		'Paraboloid': lambda: Paraboloid(1., 1.5),
		'ParabolicDishGM': lambda: ParabolicDishGM(2., .6),
		'HexagonalParabolicDishGM': lambda: HexagonalParabolicDishGM(2., .6),
		'RectangularParabolicDishGM': lambda: RectangularParabolicDishGM(1.6, 1.2, .6),
		'RectangularParabolicDishGM_offaxis': lambda: RectangularParabolicDishGM(1., .8, 2.,
			off_axis_normal=N.r_[N.sin(.2), 0., N.cos(.2)]),
		'ParabolicCylinder': lambda: ParabolicCylinder(1.2),
		'ParabolicTroughGM': lambda: ParabolicTroughGM(1.8, .6, 1.4),
		'Ellipsoid': lambda: Ellipsoid(1.2, .8, 1.),
		'EllipsoidGM': lambda: EllipsoidGM(1.2, .8, 1.),
		'EllipsoidGM_truncated': lambda: EllipsoidGM(1.2, .8, 1., xlim=[-.5, 1.2], zlim=[-1., .4]),
		'FlatQuadricSurfaceGM': lambda: FlatQuadricSurfaceGM(.3, -.2, .1, .1, -.05, .1),
		'RectFlatQuadricSurfaceGM': lambda: RectFlatQuadricSurfaceGM(1.6, 1.2, .3, -.2, .1, .1, -.05, .1),
	}

FRAMES = {
	'identity': N.eye(4),
	'rotated': generate_transform(N.r_[1., 2., .5]/N.linalg.norm(N.r_[1., 2., .5]), 0.7, N.c_[[.3, -.2, .5]]),
}

def rays(frame):
	"""Deterministic rays, defined in the surface's local frame then moved to global."""
	rng = N.random.default_rng(1234)
	n = 600
	# Aimed at random points around the surface, from random positions all around it:
	# covers hits from both sides, misses, grazing and rays starting inside closed surfaces.
	start = rng.uniform(-2.5, 2.5, (3, n))
	target = rng.uniform(-1.3, 1.3, (3, n))
	# Vertical rays from above and below, and rays parallel to the local XY plane.
	m = 100
	start = N.hstack((start, N.vstack((rng.uniform(-1.3, 1.3, (2, m)), N.full(m, 3.))),
		N.vstack((rng.uniform(-1.3, 1.3, (2, m)), N.full(m, -3.))),
		N.vstack((rng.uniform(-1.3, 1.3, (2, m)), rng.uniform(-.5, .5, m)))))
	target = N.hstack((target, start[:, n:n+m] - N.r_[0, 0, 1.][:, None],
		start[:, n+m:n+2*m] + N.r_[0, 0, 1.][:, None],
		start[:, n+2*m:] + N.vstack((rng.normal(size=(2, m)), N.zeros(m)))))
	d = target - start
	d /= N.linalg.norm(d, axis=0)
	v = N.dot(frame[:3, :3], start) + frame[:3, 3][:, None]
	d = N.dot(frame[:3, :3], d)
	return RayBundle(v, d, energy=N.ones(v.shape[1]))

def trace(gm, frame):
	bund = rays(frame)
	prm = N.array(gm.find_intersections(frame, bund), dtype=float)
	hits = N.flatnonzero(N.isfinite(prm))
	gm.select_rays(hits)
	pts = N.array(gm.get_intersection_points_global()).reshape(3, -1)
	norms = N.array(gm.get_normals()).reshape(3, -1)
	gm.done()
	return prm, pts, norms

def compute_all():
	out = {}
	for gname, make in geometries().items():
		for fname, frame in FRAMES.items():
			prm, pts, norms = trace(make(), frame)
			key = gname + '/' + fname
			out[key + '/prm'] = prm
			out[key + '/pts'] = pts
			out[key + '/norms'] = norms
	return out

class TestGeometryReference(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		if not os.path.exists(REFERENCE):
			raise unittest.SkipTest('No geometry reference file, run with --regenerate')
		cls.ref = N.load(REFERENCE)

	def test_all_geometries_covered(self):
		keys = {k.split('/')[0] for k in self.ref.files}
		self.assertEqual(keys, set(geometries()))

def _make_test(gname, fname):
	def test(self):
		prm, pts, norms = trace(geometries()[gname](), FRAMES[fname])
		key = gname + '/' + fname
		ref_prm = self.ref[key + '/prm']
		# Same rays hit (exactly), at the same distances, points and normals.
		N.testing.assert_array_equal(N.isfinite(prm), N.isfinite(ref_prm), err_msg='hit pattern')
		hit = N.isfinite(ref_prm)
		N.testing.assert_allclose(prm[hit], ref_prm[hit], rtol=1e-9, atol=1e-11, err_msg='params')
		N.testing.assert_allclose(pts, self.ref[key + '/pts'], rtol=1e-9, atol=1e-11, err_msg='points')
		N.testing.assert_allclose(norms, self.ref[key + '/norms'], rtol=1e-9, atol=1e-11, err_msg='normals')
	return test

for _g in geometries():
	for _f in FRAMES:
		setattr(TestGeometryReference, 'test_%s_%s' % (_g, _f), _make_test(_g, _f))

if __name__ == '__main__':
	if '--regenerate' in sys.argv:
		import warnings
		with warnings.catch_warnings(), N.errstate(all='ignore'):
			warnings.simplefilter('ignore')
			data = compute_all()
		os.makedirs(os.path.dirname(REFERENCE), exist_ok=True)
		N.savez_compressed(REFERENCE, **data)
		print('Wrote %s (%i arrays)' % (REFERENCE, len(data)))
	else:
		unittest.main()
