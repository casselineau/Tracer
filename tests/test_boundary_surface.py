# Unit tests for the boundary shape class and the boundary sphere class.

import unittest
import numpy as N

from tracer.spatial_geometry import generate_transform, rotx
from tracer.boundary_shape import *

class TestInBounds(unittest.TestCase):
    def setUp(self):
        self.points = N.array([
            [0.,0.,0.],
            [1.,1.,1.],
            [2.,2.,2.]])
    
    def test_sphere(self):
        """Sphere bounding volume"""
        sphere = BoundarySphere(radius=2.)
        N.testing.assert_array_equal(sphere.in_bounds(self.points), [True, True, False])
    
    def test_cylinder(self):
        """Cylinder bounding volume"""
        cyl = BoundaryCylinder(diameter=3.)
        N.testing.assert_array_equal(cyl.in_bounds(self.points), [True, True, False])
    
    def test_plane(self):
        """Translated plane section of a volume"""
        plane = BoundaryPlane(rotation=rotx(-N.pi/6)[:3,:3], location=N.r_[0., 1., 0.])
        N.testing.assert_array_equal(plane.in_bounds(self.points), [False, True, True])

class TestSphereBoundingRect(unittest.TestCase):
    def setUp(self):
        # Create some surfaces to intersect with spheres.
        self.at_origin_xy = N.eye(4)
        self.at_origin_yz = generate_transform(N.r_[0, 1, 0], N.pi/2, \
            N.c_[[0,0,0]])
        self.at_origin_slant = generate_transform(N.r_[0, 1, 0], N.pi/4, \
            N.c_[[0,0,0]])
        
        self.parallel_xy = generate_transform(N.r_[1, 0, 0], 0, N.c_[[0, 0, 1]])
        self.parallel_yz = self.at_origin_yz.copy()
        self.parallel_yz[0,3] += 1
        self.parallel_slanted = self.at_origin_slant.copy()
        self.parallel_slanted[[0,2],3] += N.sqrt(0.5)
    
    def test_sphere_at_origin(self):
        """For a bounding sphere at the origin, the right bounding rects are returned"""
        sphere = BoundarySphere(radius=2.)
        
        extents = sphere.bounding_rect_for_plane(self.at_origin_xy)
        self.assertEqual(extents, (-2., 2., -2., 2.))
        
        extents = sphere.bounding_rect_for_plane(self.at_origin_yz)
        self.assertEqual(extents, (-2., 2., -2., 2.))
        
        extents = sphere.bounding_rect_for_plane(self.at_origin_slant)
        self.assertEqual(extents, (-2., 2., -2., 2.))
        
        sqrt_3 = N.sqrt(3)
        extents = sphere.bounding_rect_for_plane(self.parallel_xy)
        self.assertEqual(extents, (-sqrt_3, sqrt_3, -sqrt_3, sqrt_3))
        
        extents = sphere.bounding_rect_for_plane(self.parallel_yz)
        self.assertEqual(extents, (-sqrt_3, sqrt_3, -sqrt_3, sqrt_3))
        
        extents = sphere.bounding_rect_for_plane(self.parallel_slanted)
        N.testing.assert_array_almost_equal(extents, \
            (-sqrt_3, sqrt_3, -sqrt_3, sqrt_3))
    
    def test_sphere_moved(self):
        """For a bounding sphere at 1,0,0 the right bounding rects are returned"""
        sphere = BoundarySphere(radius=2., location=N.r_[1,0,0])
        
        extents = sphere.bounding_rect_for_plane(self.at_origin_xy)
        self.assertEqual(extents, (-1., 3., -2., 2.))

        sqrt_3 = N.sqrt(3)
        extents = sphere.bounding_rect_for_plane(self.at_origin_yz)
        self.assertEqual(extents, (-sqrt_3, sqrt_3, -sqrt_3, sqrt_3))

        sqrt_h = N.sqrt(0.5)
        sqrt_35 = N.sqrt(3.5)
        extents = sphere.bounding_rect_for_plane(self.at_origin_slant)
        N.testing.assert_array_almost_equal(extents, \
            (sqrt_h - sqrt_35, sqrt_h + sqrt_35, -sqrt_35, sqrt_35), decimal=14)

        extents = sphere.bounding_rect_for_plane(self.parallel_xy)
        self.assertEqual(extents, (1 - sqrt_3, 1 + sqrt_3, -sqrt_3, sqrt_3))

        extents = sphere.bounding_rect_for_plane(self.parallel_yz)
        self.assertEqual(extents, (-2., 2., -2., 2.))

        Reff = N.sqrt(4 - (1 - N.sqrt(0.5))**2)
        extents = sphere.bounding_rect_for_plane(self.parallel_slanted)
        N.testing.assert_array_almost_equal(extents, \
            (sqrt_h - Reff, sqrt_h + Reff, -Reff, Reff))


from tracer.spatial_geometry import translate, roty
from tracer.ray_bundle import RayBundle
from tracer.sphere_surface import CutSphereGM

class TestTransformedBounds(unittest.TestCase):
    """
    in_bounds takes an (n,3) array of points in global coordinates. Use n != 3 so
    that a transposed implementation cannot pass, and move/rotate the boundaries
    through transform_frame (as an object or assembly does) so that boundaries
    ignoring their transform cannot pass either.
    """
    def setUp(self):
        # Object frame: rotated 90 deg about y (local z -> global x), then moved to (5, 0, 0).
        self.frame = N.dot(translate(5., 0., 0.), roty(N.pi/2))
        # In global coordinates, local (x,y,z) maps to (5+z, y, -x).
        self.points = N.array([
            [5., 0., 0.],    # local origin
            [5., 0.9, 0.],   # local (0, 0.9, 0)
            [5., 0., -0.9],  # local (0.9, 0, 0)
            [7., 0., 0.],    # local (0, 0, 2)
            [0., 0., 0.]])   # far away in local -z

    def test_sphere(self):
        sphere = BoundarySphere(radius=1.)
        sphere.transform_frame(self.frame)
        N.testing.assert_array_equal(sphere.in_bounds(self.points), [True, True, True, False, False])

    def test_sphere_local_location(self):
        """The sphere's own location is expressed in the object frame."""
        sphere = BoundarySphere(radius=1., location=N.r_[0., 0., 2.]) # global (7, 0, 0)
        sphere.transform_frame(self.frame)
        N.testing.assert_array_equal(sphere.in_bounds(self.points), [False, False, False, True, False])

    def test_cylinder(self):
        """Infinite along the local z axis, i.e. along global x after the transform."""
        cyl = BoundaryCylinder(diameter=2.)
        cyl.transform_frame(self.frame)
        N.testing.assert_array_equal(cyl.in_bounds(self.points), [True, True, True, True, True])
        far = N.array([[5., 2., 0.], [0., 0., 2.]])
        N.testing.assert_array_equal(cyl.in_bounds(far), [False, False])

    def test_cylinder_own_rotation(self):
        """The rotation argument of the cylinder is honoured."""
        cyl = BoundaryCylinder(diameter=2., rotation=roty(N.pi/2)[:3,:3]) # axis along x
        pts = N.array([[10., 0., 0.], [0., 0., 10.], [0., 0.5, 0.]])
        N.testing.assert_array_equal(cyl.in_bounds(pts), [True, False, True])

    def test_plane(self):
        """Keeps the local z >= 0 side, i.e. global x >= 5 after the transform."""
        plane = BoundaryPlane()
        plane.transform_frame(self.frame)
        N.testing.assert_array_equal(plane.in_bounds(self.points), [True, True, True, True, False])

    def test_box(self):
        box = BoundaryBox([[-1., -1., -1.], [1., 1., 1.]])
        box.transform_frame(self.frame)
        N.testing.assert_array_equal(box.in_bounds(self.points), [True, True, True, False, False])
        N.testing.assert_array_almost_equal(box._minpoint, [4., -1., -1.])
        N.testing.assert_array_almost_equal(box._maxpoint, [6., 1., 1.])

    def test_box_untransformed(self):
        """A box can be queried before any transform is applied."""
        box = BoundaryBox([[0., 0., 0.], [1., 2., 3.]])
        pts = N.array([[0.5, 1., 1.], [0.5, 1., 4.], [2., 0., 0.], [1., 2., 3.], [0., 0., 0.]])
        N.testing.assert_array_equal(box.in_bounds(pts), [True, False, False, True, True])

    def test_sphere_bounding_rect_off_plane(self):
        """Sphere centre off the plane: the section radius uses the centre's distance to the plane."""
        sphere = BoundarySphere(radius=2., location=N.r_[0., 0., 1.])
        xmin, xmax, ymin, ymax = sphere.bounding_rect_for_plane(N.eye(4))
        r = N.sqrt(3.)
        N.testing.assert_array_almost_equal([xmin, xmax, ymin, ymax], [-r, r, -r, r])
        # Moved by an object transform, the section must follow:
        sphere.transform_frame(translate(3., 0., 0.))
        xmin, xmax, ymin, ymax = sphere.bounding_rect_for_plane(N.eye(4))
        N.testing.assert_array_almost_equal([xmin, xmax, ymin, ymax], [3-r, 3+r, -r, r])

class TestCutSphereWithBounds(unittest.TestCase):
    """CutSphereGM clipped by each boundary type, all in a moved/rotated frame."""
    def setUp(self):
        # Sphere radius 2 centred at global (10, 0, 0); rays travel along -x from x=20.
        self.frame = translate(10., 0., 0.)
        n = 4
        self.bund = RayBundle(N.vstack((N.full(n, 20.), N.zeros(n), N.linspace(-1.5, 1.5, n))),
            N.tile(N.c_[[-1., 0, 0]], (1, n)))

    def _hits_x(self, bound):
        gm = CutSphereGM(2., bound)
        prm = gm.find_intersections(self.frame, self.bund)
        return 20. - prm # x coordinate of the selected hit (inf -> -inf when missed)

    def test_no_bound(self):
        x = self._hits_x(None)
        self.assertTrue((x > 10.).all()) # front (+x) side of the sphere

    def test_plane_keeps_back(self):
        """Plane through the centre keeping local z<=0 ... expressed as local -x side via rotation."""
        # Plane normal along -x (local z -> global -x): keep the x <= 10 half: rays hit the back side.
        plane = BoundaryPlane(rotation=roty(-N.pi/2)[:3,:3])
        x = self._hits_x(plane)
        self.assertTrue((x < 10.).all())
        self.assertTrue((x > 7.9).all())

    def test_sphere_bound_follows_frame(self):
        """Clipping sphere at local (-3,0,0), i.e. global (7,0,0): only the back half is kept."""
        x = self._hits_x(BoundarySphere(radius=3., location=N.r_[-3., 0., 0.]))
        self.assertTrue(N.isfinite(x).all()) # every ray hits the kept half
        self.assertTrue((x < 10.).all())

    def test_box_bound_follows_frame(self):
        """Box over local x<=0 keeps only the back half."""
        x = self._hits_x(BoundaryBox([[-3., -3., -3.], [0., 3., 3.]]))
        self.assertTrue(N.isfinite(x).all()) # every ray hits the kept half
        self.assertTrue((x < 10.).all())

    def test_cylinder_bound_follows_frame(self):
        """Cylinder of diameter 2 around the local z axis: |z| up to 1.5 rays, keeps rays near the axis."""
        x = self._hits_x(BoundaryCylinder(diameter=2., rotation=roty(N.pi/2)[:3,:3]))
        # Rays at z=+-0.5 hit the front within the cylinder; at z=+-1.5 neither hit is within r<=1.
        z = self.bund.get_vertices()[2]
        N.testing.assert_array_equal(N.isfinite(x), N.abs(z) < 1.)
        self.assertTrue((x[N.isfinite(x)] > 10.).all())
