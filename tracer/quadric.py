# Implements quadric surfaces.
#
# References:
# [1] http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter4.htm
# [2] http://en.wikipedia.org/wiki/Quadric

import numpy as N
from tracer.geometry_manager import GeometryManager

class QuadricGM(GeometryManager):
    """
    A base class for quadric surfaces, to be derived for creation of specific
    quadric geometries. All methods work in the local frame of the surface
    (see GeometryManager). Each subclass should define:

    get_ABC(v, d) - Given the local vertices and directions of the rays
        (3 by n each), return A, B, C, the coefficients of the quadratic
        equation A*t**2 + B*t + C = 0 of t, the parametric position on each
        ray where it hits the surface.

    _normals_local(hits, d) - Given the local hit points and ray directions
        (3 by k each), return the (not necessarily unit) normals to the
        surface at the hit points, see GeometryManager.

    and may define, to clip the surface:

    _inside_local(coords) - coords is a 2 by 3 by k array with the local
        coordinates of the two candidate intersections of each ray. Returns a
        2 by k boolean array marking the candidates that are on the surface.

    _prm_tol - candidate intersections closer than this to the ray vertex
        are discarded.
    """
    _prm_tol = 1e-6
    _inside_local = None # no clipping

    def _on_surface(self, points):
        """Area sampling: the parent surface clipped by _inside_local, if any."""
        if self._inside_local is None:
            return N.ones(points.shape[1], dtype=bool)
        return self._inside_local(points[None])[0]

    def _unit_normals(self, points):
        normals = self._normals_local(points, None)
        return normals/N.sqrt(N.sum(normals**2, axis=0))

    _outward_normals = _unit_normals

    def _intersect_local(self, v, d):
        """
        Solve the quadric equation for the local rays and select, for each ray,
        the closest valid intersection: in front of the ray vertex (beyond
        _prm_tol) and, if the surface is clipped, on the surface.

        Returns:
        A 1D array with the parametric position of intersection along each of
            the rays. Rays that missed the surface return +infinity.
        """
        params = N.full(v.shape[1], N.inf)

        # Gets the relevant A, B, C from whichever quadric surface, see [1]
        A, B, C = self.get_ABC(v, d)
        delta = B**2 - 4.*A*C
        inters = N.flatnonzero(delta >= 1e-6)
        if len(inters) == 0:
            return params
        A = A[inters]
        B = B[inters]
        C = C[inters]
        sqrt_delta = N.sqrt(delta[inters])

        hits = N.full((2, len(inters)), N.nan)
        is_linear = A == 0
        is_Bnull = B == 0
        # Linear equations (both candidates identical):
        lin = is_linear & ~is_Bnull
        hits[:,lin] = -C[lin]/B[lin]
        # B = 0 cases (N.sign(0) would give bad information):
        quad_B0 = ~is_linear & is_Bnull
        root = N.sqrt(-C[quad_B0]/A[quad_B0])
        hits[0,quad_B0] = -root
        hits[1,quad_B0] = root
        # Regular quadratic equations, numerically stable form; hits[1] is the
        # closest of two intersections in front of the ray:
        quad = ~is_linear & ~is_Bnull
        q = -0.5*(B[quad] + N.sign(B[quad])*sqrt_delta[quad])
        hits[0,quad] = q/A[quad]
        hits[1,quad] = C[quad]/q

        valid = hits > self._prm_tol
        if self._inside_local is not None:
            # Local coordinates of both candidates, 2 by 3 by k
            coords = v[:,inters] + d[:,inters]*hits[:,None,:]
            valid &= self._inside_local(coords)

        # Use the second candidate if valid, otherwise the first one if valid.
        hit = valid[0] | valid[1]
        second = valid[1][hit]
        params[inters[hit]] = N.where(second, hits[1,hit], hits[0,hit])
        return params

# vim: et:ts=4
