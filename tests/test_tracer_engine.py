# -*- coding: utf-8 -*-
# Test that the tracer engine performs correct model construction, tracing and
# tracking of results.
#
# references:
# [1] Lens (optics), Wikipedia, http://en.wikipedia.org/wiki/Lens_%28optics%29

import unittest
import numpy as N
import math

from tracer.tracer_engine import TracerEngine
from tracer.ray_bundle import RayBundle
from tracer.sphere_surface import HemisphereGM
from tracer.boundary_shape import BoundarySphere
from tracer.assembly import Assembly
from tracer.object import AssembledObject

from tracer.surface import Surface
from tracer.flat_surface import FlatGeometryManager
from tracer.flat_surface import RoundPlateGM, RectPlateGM
import tracer.optics_callables as opt

from tracer.spatial_geometry import general_axis_rotation, rotx, translate

class TestTraceProtocol1(unittest.TestCase):
    """ 
    Tests intersect_ray and the bundle driver with a single flat surface, not rotated, with 
    a single interation 
    """
    def setUp(self):
        dir = N.array([[1,1,-1],[-1,1,-1],[-1,-1,-1],[1,-1,-1]]).T/math.sqrt(3)
        position = N.c_[[0,0,1],[1,-1,1],[1,1,1],[-1,1,1]]
        self._bund = RayBundle(position, dir, energy=N.ones(4))
        
        self.assembly = Assembly()
        object = AssembledObject()
        object.add_surface(Surface(FlatGeometryManager(), opt.perfect_mirror))
        self.assembly.add_object(object)
        self.engine = TracerEngine(self.assembly)
        
    def test_intersect_ray1(self):
        surfaces = self.assembly.get_surfaces()
        surfs_relevancy = N.ones((len(surfaces), self._bund.get_num_rays()), dtype=bool)
        
        # intersect_ray returns, per ray, the index of the first surface hit (-1: none)
        earliest_surf = self.engine.intersect_ray(self._bund, surfaces, surfs_relevancy)[0]
        N.testing.assert_array_equal(earliest_surf, [0, 0, 0, 0])

    def test_ray_tracer(self):
        """Ray tracer after one iteration returns what the surface would have"""
        params = self.engine.ray_tracer(self._bund,1,.05)[0]
        correct_pts = N.zeros((3,4))
        correct_pts[:2,0] = 1
        
        N.testing.assert_array_almost_equal(params, correct_pts)

class TestTraceProtocol2(unittest.TestCase):
    """
    Tests intersect_ray with a flat surface rotated around the x axis 45 degrees
    """
    def setUp(self):
        ns = -1/N.sqrt(2)
        dir = N.c_[[0,0,1],[0,0,-1],[0,ns,ns]]
        position = N.c_[[0,0,1],[0,1,2],[0,0,1]]
        self._bund = RayBundle(position, dir, energy=N.ones(3))
        
    def test_intersect_ray2(self):
        rot = general_axis_rotation([1,0,0],N.pi/4)
        surface = Surface(FlatGeometryManager(), opt.perfect_mirror, rotation=rot)
        assembly = Assembly()
        object = AssembledObject()
        object.add_surface(surface)
        assembly.add_object(object)
        
        engine = TracerEngine(assembly)
        surfaces = assembly.get_surfaces()
        surfs_relevancy = N.ones((len(surfaces), self._bund.get_num_rays()), dtype=bool)
        
        earliest_surf = engine.intersect_ray(self._bund, surfaces, surfs_relevancy)[0]
        # Only the second ray hits the (single) surface
        N.testing.assert_array_equal(earliest_surf, [-1, 0, -1])

class TestTraceProtocol3(unittest.TestCase):
    """
    Tests intersect_ray and the bundle driver with two rotated planes, with a single iteration
    """
    def setUp(self):
        self.x = 1/(math.sqrt(2))
        dir = N.c_[[0,self.x,-self.x],[0,1,0]]
        position = N.c_[[0,0,1],[0,0,1]]
        self._bund = RayBundle(position, dir, energy=N.ones(2))

        rot1 = general_axis_rotation([1,0,0],N.pi/4)
        rot2 = general_axis_rotation([1,0,0],N.pi/(-4))
        surf1 = Surface(FlatGeometryManager(), opt.perfect_mirror, rotation=rot1)
        surf2 = Surface(FlatGeometryManager(), opt.perfect_mirror, rotation=rot2)
        
        self.assembly = Assembly()
        object = AssembledObject()
        object.add_surface(surf1)
        object.add_surface(surf2)
        self.assembly.add_object(object)

        self.engine = TracerEngine(self.assembly)
        
    def test_intersect_ray(self):
        surfaces = self.assembly.get_surfaces()
        surfs_relevancy = N.ones((len(surfaces), self._bund.get_num_rays()), dtype=bool)
        
        earliest_surf = self.engine.intersect_ray(self._bund, surfaces, surfs_relevancy)[0]
        # Both rays hit the first surface first
        N.testing.assert_array_equal(earliest_surf, [0, 0])

    def test_ray_tracer1(self):
        params = self.engine.ray_tracer(self._bund, 1,.05)[0]
        correct_params = N.c_[[0,.5,.5],[0,1,1]]

        N.testing.assert_array_almost_equal(params,correct_params)

class TestTraceProtocol4(unittest.TestCase):
    """
    Tests intersect_ray and the bundle driver with two planes, where the rays hit different surfaces
    """
    def setUp(self):

        self.x = 1/(math.sqrt(2))
        dir = N.c_[[0,-self.x,self.x],[0,0,-1]]
        position = N.c_ [[0,2,1],[0,2,1]]
        self._bund = RayBundle(position, dir, energy=N.ones(2))
        
        rot1 = general_axis_rotation([1,0,0],N.pi/4)
        surf1 = Surface(FlatGeometryManager(), opt.perfect_mirror, rotation=rot1)
        surf2 = Surface(FlatGeometryManager(), opt.perfect_mirror)
        assembly = Assembly()
        object = AssembledObject()
        object.add_surface(surf1)
        object.add_surface(surf2)
        assembly.add_object(object)
        
        self.engine = TracerEngine(assembly)
        
    def test_ray_tracer1(self):
        params = self.engine.ray_tracer(self._bund, 1,.05)[0]
        correct_params = N.c_[[0,1.5,1.5],[0,2,0]]
        
        N.testing.assert_array_almost_equal(params,correct_params)

    def test_ray_tracer2(self):
        params = self.engine.ray_tracer(self._bund, 2,.05)[0]
        correct_params = N.c_[[0,2,2],[0,3,0]]
        
        N.testing.assert_array_almost_equal(params,correct_params)
    
    def test_too_much_intersections(self):
        """The tracer stops when all rays are escaping"""
        params = self.engine.ray_tracer(self._bund, 42, 0.05)[0]
        correct_params = N.array([]).reshape(3,0)

        N.testing.assert_array_almost_equal(params,correct_params)

class TestTraceProtocol5(unittest.TestCase):
    """
    Tests a spherical surface
    """
    def setUp(self):
        surface = Surface(HemisphereGM(1.), opt.perfect_mirror,
            rotation=general_axis_rotation(N.r_[1,0,0], N.pi))
        self._bund = RayBundle(energy=N.ones(3))
        self._bund.set_directions(N.c_[[0,1,0],[0,1,0],[0,-1,0]])
        self._bund.set_vertices(N.c_[[0,-2.,0.001],[0,0,0.001],[0,2,0.001]])

        assembly = Assembly()
        object = AssembledObject()
        object.add_surface(surface)
        assembly.add_object(object)
        
        self.engine = TracerEngine(assembly)

    def test_ray_tracer1(self):
        params = self.engine.ray_tracer(self._bund, 1, .05)[0]
        correct_params = N.c_[[0,-1,0],[0,1,0],[0,1,0]]
         
        N.testing.assert_array_almost_equal(params,correct_params, decimal=3)

class TestTraceProtocol6(unittest.TestCase):
    """
    Tests a spherical surface
    """
    def setUp(self):
        surface1 = Surface(HemisphereGM(2.), opt.perfect_mirror,
            rotation=general_axis_rotation(N.r_[1,0,0], N.pi/2.))
        surface2 = Surface(HemisphereGM(2.), opt.perfect_mirror, 
            location=N.array([0,-2,0]), 
            rotation=general_axis_rotation(N.r_[1,0,0], -N.pi/2.))
        
        self._bund = RayBundle()
        self._bund.set_directions(N.c_[[0,1,0]])
        self._bund.set_vertices(N.c_[[0,-1,0]])
        self._bund.set_energy(N.r_[[1]]) 
        self._bund.set_ref_index(N.r_[[1]])

        assembly = Assembly()
        object1 = AssembledObject()
        object2 = AssembledObject()
        object1.add_surface(surface1)
        object2.add_surface(surface2)
        assembly.add_object(object1)
        assembly.add_object(object2)

        self.engine = TracerEngine(assembly)
        
    def test_ray_tracers1(self):
        params = self.engine.ray_tracer(self._bund, 1, .05)[0]
        correct_params = N.c_[[0,2,0]]

        N.testing.assert_array_almost_equal(params,correct_params)

class TestRelevancyFormats(unittest.TestCase):
    """intersect_ray accepts the sparse relevancy (None / index arrays) and the dense boolean form."""
    def setUp(self):
        self.assembly = Assembly()
        for z in (0., 1.):
            obj = AssembledObject()
            obj.add_surface(Surface(FlatGeometryManager(), opt.perfect_mirror, location=N.r_[0., 0., z]))
            self.assembly.add_object(obj)
        # Rays going up from z=0.5 hit the plane z=1 (surface 1); going down hit z=0 (surface 0).
        self._bund = RayBundle(N.tile(N.c_[[0., 0., 0.5]], (1, 4)),
            N.c_[[0, 0, 1.], [0, 0, -1.], [0, 0, 1.], [0, 0, -1.]], energy=N.ones(4))
        self.engine = TracerEngine(self.assembly)

    def _run(self, rel):
        surfaces = self.assembly.get_surfaces()
        earliest = self.engine.intersect_ray(self._bund, surfaces, rel)[0]
        for s in surfaces:
            s.done()
        return earliest

    def test_all_rays(self):
        N.testing.assert_array_equal(self._run([None, None]), [1, 0, 1, 0])

    def test_dense_equivalent(self):
        dense = N.array([[True, True, False, False], [True, False, True, True]])
        sparse = [N.r_[0, 1], N.r_[0, 2, 3]]
        N.testing.assert_array_equal(self._run(dense), [1, 0, 1, -1])
        N.testing.assert_array_equal(self._run(sparse), [1, 0, 1, -1])

    def test_empty_surface(self):
        N.testing.assert_array_equal(self._run([N.zeros(0, dtype=int), None]), [1, -1, 1, -1])

class TestObjectRelevancy(unittest.TestCase):
    """
    Without acceleration, objects can exclude their own surfaces for the rays they
    emit (AssembledObject.surfaces_for_next_iteration). Two facing mirrors in one object:
    by default a ray bounces between them; with the exclusion it stops after one hit.
    """
    def _trace(self, exclude):
        obj = AssembledObject()
        obj.add_surface(Surface(FlatGeometryManager(), opt.perfect_mirror, location=N.r_[0., 0., 0.]))
        obj.add_surface(Surface(FlatGeometryManager(), opt.perfect_mirror, location=N.r_[0., 0., 1.]))
        if exclude:
            obj.surfaces_for_next_iteration = lambda rays, surface_id: \
                N.zeros((2, rays.get_num_rays()), dtype=bool)
        other = AssembledObject() # a second, finite, object off to the side, so that offsets into the next bundle matter
        other.add_surface(Surface(RectPlateGM(1., 1.), opt.perfect_mirror, location=N.r_[10., 0., 5.]))
        asm = Assembly()
        asm.add_object(other)
        asm.add_object(obj)
        bund = RayBundle(N.c_[[0., 0., 0.5], [0., 0., 0.5], [10., 0., 6.]],
            N.c_[[0, 0.1, 1.], [0, -0.1, -1.], [0, 0, -1.]]/N.sqrt([1.01, 1.01, 1.]), energy=N.ones(3))
        engine = TracerEngine(asm)
        engine.ray_tracer(bund, reps=6, min_energy=1e-10)
        return engine.tree

    def test_default_bounces(self):
        tree = self._trace(False)
        self.assertEqual(tree.num_bunds(), 7) # source + 6 bounces
        self.assertEqual(tree[6].get_num_rays(), 2) # the two rays trapped between the facing mirrors

    def test_exclusion_honoured(self):
        tree = self._trace(True)
        # After the first hit, rays leaving the two-mirror object may not hit it again.
        # The third ray is reflected once by the other object's plate, goes back up and escapes.
        self.assertEqual(tree.num_bunds(), 2)
        self.assertEqual(tree[1].get_num_rays(), 3)

from tracer.models.one_sided_mirror import rect_one_sided_mirror
class TestNestedAssemblies(unittest.TestCase):
    def setUp(self):
        """
        Prepare an assembly with two subassemblies: one assembly representing
        a spherical lens behind a flat screen, and one asssembly representing a
        perfect mirror.
        The mirror will be placed at the two subassemblies' focus, so a paraxial
        ray will come back on the other side of the optical axis.
        
        Reference:
        In [1], the lensmaker equation
        """
        # focal length = 1, thickness = 1/6
        R = 1./6.
        back_surf = Surface(HemisphereGM(R), opt.RefractiveHomogenous(1., 1.5, single_ray=False), location=N.r_[0., 0., -R/2.])
        front_surf = Surface(HemisphereGM(R), opt.RefractiveHomogenous(1., 1.5, single_ray=False),location=N.r_[0., 0., R/2.], rotation=rotx(N.pi/2.)[:3,:3])
        
        front_lens = AssembledObject(surfs=[back_surf, front_surf])

        back_surf = Surface(RoundPlateGM(R), opt.RefractiveHomogenous(1., 1.5, single_ray=False),
            location=N.r_[0., 0., -0.01])
        front_surf = Surface(RoundPlateGM(R), opt.RefractiveHomogenous(1., 1.5, single_ray=False),
            location=N.r_[0., 0., 0.01])

        glass_screen = AssembledObject(surfs=[back_surf, front_surf],
            transform=translate(0., 0., 0.5))
        
        lens_assembly = Assembly(objects=[glass_screen, front_lens])
        lens_assembly.set_transform(translate(0., 0., 1.))
        full_assembly = Assembly(objects=[rect_one_sided_mirror(1., 1., 0.)],
            subassemblies = [lens_assembly])
        
        self.engine = TracerEngine(full_assembly)
    
    def test_paraxial_ray(self):
        """A paraxial ray in reflected correctly"""
        bund = RayBundle()
        bund.set_vertices(N.c_[[0.01, 0., 2.]])
        bund.set_directions(N.c_[[0., 0., -1.]])
        bund.set_energy(N.r_[100.])
        bund.set_ref_index(N.r_[1])
        
        self.engine.ray_tracer(bund, 15, 10.)

        non_degenerate = self.engine.tree[-1].get_energy() > 10.
        v = self.engine.tree[-1].get_vertices()[:,non_degenerate]
        d = self.engine.tree[-1].get_directions()[:,non_degenerate]
        # Not high equality demanded, because of spherical aberration.
        N.testing.assert_array_almost_equal(v, N.c_[[-0.01, 0., 1.5]], 2)
        N.testing.assert_array_almost_equal(d, N.c_[[0., 0., 1.]], 2)

if __name__ == '__main__':
    unittest.main()
