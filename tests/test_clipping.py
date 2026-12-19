"""Shared clips (tracer.clipping): the regions, and clipped() composition on any geometry."""
import numpy as N
import pytest

from tracer.clipping import Rectangle, Disc, Slab, Polygon, Triangle, Hexagon, Sector, Hole, \
	Transformed, Bounds, clipped, inside_all
from tracer.paraboloid import Paraboloid, HexagonalParabolicDishGM
from tracer.flat_surface import FlatGeometryManager, RoundPlateGM
from tracer.cylinder import FiniteCylinder
from tracer.boundary_shape import BoundarySphere
from tracer.ray_bundle import RayBundle

rng = N.random.default_rng(3)
X, Y, Z = rng.uniform(-2., 2., (3, 5000))

@pytest.mark.parametrize('lo, hi', [(.3, 2.5), (.3, 5.5), (0., N.pi), (N.pi, 2.*N.pi), (1., 1.2), (4., 2.*N.pi)])
def test_sector_matches_angles(lo, hi):
	ang = N.arctan2(Y, X)
	ang[ang < 0] += 2.*N.pi
	ref = (ang >= lo) & (ang <= hi)
	got = Sector(lo, hi).inside(X, Y, Z)
	# Away from the edges, the cross products agree with the angles:
	far = N.minimum(N.abs(ang - lo), N.abs(ang - hi)) > 1e-9
	assert N.array_equal(got[far], ref[far])
	# Edge directions are inside:
	for a in (lo, hi):
		assert Sector(lo, hi).inside(N.cos(a), N.sin(a), 0.)

def test_regions():
	assert N.array_equal(Rectangle(.5, .3, center=(.1, 0.)).inside(X, Y, Z), (N.abs(X - .1) <= .5) & (N.abs(Y) <= .3))
	assert N.array_equal(Disc(1.).inside(X, Y, Z), X**2 + Y**2 <= 1.)
	assert N.array_equal(Slab(2, -.5).inside(X, Y, Z), Z >= -.5)
	assert N.array_equal(Hole(Disc(1., strict=True)).inside(X, Y, Z), X**2 + Y**2 >= 1.)
	square = Polygon([[-1., 1., 1., -1.], [-1., -1., 1., 1.]])
	assert N.array_equal(square.inside(X, Y, Z), Rectangle(1., 1.).inside(X, Y, Z))
	tri = Triangle([1., 0.], [0., 1.])
	assert N.array_equal(tri.inside(X, Y, Z), (X >= 0) & (Y >= 0) & (X + Y <= 1.))
	assert Hexagon(1.).inside(0., .99, 0.) and not Hexagon(1.).inside(.9, 0., 0.)

def test_transformed():
	R = N.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) # rotation by 90 degrees
	t = Transformed(Rectangle(.2, 1.), R, [-1., 0., 0.]) # rectangle frame: x' = -y, y' = x - 1
	assert N.array_equal(t.inside(X, Y, Z), (N.abs(Y) <= .2) & (N.abs(X - 1.) <= 1.))

def rays(n=20000):
	v = rng.uniform(-1.5, 1.5, (3, n))
	v[2] = 2.
	d = N.tile(N.c_[[0., 0., -1.]], (1, n))
	return RayBundle(v, d)

def test_clipped_composition():
	"""A paraboloid with a hexagonal aperture and a central hole."""
	gm = clipped(Paraboloid(1., 1.), Hexagon(1.), Hole(Disc(.3, strict=True)))
	b = rays()
	prm = gm.find_intersections(N.eye(4), b)
	x, y = b.get_vertices()[:2]
	expect = Hexagon(1.).inside(x, y, 0.) & (x**2 + y**2 >= .3**2)
	assert N.array_equal(N.isfinite(prm), expect)
	# Same hits as the dedicated class where there is no hole:
	ref = HexagonalParabolicDishGM(2., .25).find_intersections(N.eye(4), b)
	assert N.array_equal(prm[expect], ref[expect])
	# The original is not changed:
	assert not Paraboloid(1., 1.).get_clips()

def test_clipped_flat_and_derived():
	plane = clipped(FlatGeometryManager(), Disc(1.))
	plate = RoundPlateGM(Re=1.)
	b = rays()
	assert N.array_equal(plane.find_intersections(N.eye(4), b), plate.find_intersections(N.eye(4), b))
	# Added clips stack on the class's own, and the exact area is no longer claimed:
	half = clipped(RoundPlateGM(Re=1.), Slab(0, high=0.))
	assert len(half.get_clips()) == 2
	assert not half._clipping_is(RoundPlateGM)
	cyl = clipped(FiniteCylinder(1., 1.), Sector(0., N.pi))
	assert not cyl._clipping_is(FiniteCylinder)

def test_bounds():
	"""A bounding volume in the surface frame moves with the surface."""
	frame = N.eye(4)
	frame[:3,3] = [5., 0., 0.]
	gm = clipped(FlatGeometryManager(), Bounds(BoundarySphere(radius=1.)))
	b = rays()
	v = b.get_vertices().copy()
	v[0] += 5.
	prm = gm.find_intersections(frame, RayBundle(v, b.get_directions()))
	x, y = b.get_vertices()[:2]
	assert N.array_equal(N.isfinite(prm), x**2 + y**2 <= 1.)
