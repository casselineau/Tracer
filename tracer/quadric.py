# Implements quadric surfaces.
#
# References:
# [1] http://www.siggraph.org/education/materials/HyperGraph/raytrace/rtinter4.htm
# [2] http://en.wikipedia.org/wiki/Quadric

import numpy as N
from tracer.array_module import xp_of
from tracer.geometry_manager import GeometryManager
from tracer.clipping import inside_all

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

    and may define, to clip the surface, its clips (_clips(), see tracer.clipping), or redefine

    _inside_local(coords) - coords is a 2 by 3 by k array with the local
        coordinates of the two candidate intersections of each ray. Returns a
        2 by k boolean array marking the candidates that are on the surface
        (by default: those kept by the clips).

    _prm_tol - candidate intersections closer than this to the ray vertex
        are discarded.
    _root_rtol - candidate intersections whose relative error, from the rounding
        of the local ray vertices and directions, may exceed this are discarded
        (see _well_conditioned()). Unit-free: it depends on angles and ratios only.
    """
    _prm_tol = 1e-6
    _root_rtol = 1e-6

    def _inside_local(self, coords):
        """Candidates (2 by 3 by k local coordinates) kept by the clips (tracer.clipping)."""
        return inside_all(self.get_clips(), coords[:,0], coords[:,1], coords[:,2], self)

    def _clipped(self):
        return type(self)._inside_local is not QuadricGM._inside_local or bool(self.get_clips())

    def _on_surface(self, points):
        """Area sampling: the parent surface clipped by _inside_local, if clipped."""
        xp = xp_of(points)
        if not self._clipped():
            return xp.ones(points.shape[1], dtype=bool)
        return self._inside_local(points[None])[0]

    def _in_surface(self, points):
        """Which local points of the covering surface pass all the clips."""
        return self._inside_local(points[None])[0]

    def _unit_normals(self, points):
        xp = xp_of(points)
        normals = self._normals_local(points, None)
        return normals/xp.sqrt(xp.sum(normals**2, axis=0))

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
        xp = xp_of(v, d)
        params = xp.full(v.shape[1], N.inf)

        # Gets the relevant A, B, C from whichever quadric surface, see [1]
        A, B, C = self.get_ABC(v, d)
        delta = B**2 - 4.*A*C
        # Real roots. (An absolute threshold here depends on the length unit: delta >= 1e-6
        # dropped a quarter of the rays hitting a 1 mm sphere in a scene in metres.) Roots
        # that the rounded inputs do not determine are discarded below.
        inters = xp.flatnonzero(delta >= 0.)
        if len(inters) == 0:
            return params
        A = A[inters]
        B = B[inters]
        C = C[inters]
        sqrt_delta = xp.sqrt(delta[inters])

        hits = xp.full((2, len(inters)), N.nan)
        is_linear = A == 0
        is_Bnull = B == 0
        # Linear equations (both candidates identical):
        lin = is_linear & ~is_Bnull
        hits[:,lin] = -C[lin]/B[lin]
        # B = 0 cases (N.sign(0) would give bad information):
        quad_B0 = ~is_linear & is_Bnull
        root = xp.sqrt(-C[quad_B0]/A[quad_B0])
        hits[0,quad_B0] = -root
        hits[1,quad_B0] = root
        # Regular quadratic equations, numerically stable form; hits[1] is the
        # closest of two intersections in front of the ray:
        quad = ~is_linear & ~is_Bnull
        q = -0.5*(B[quad] + xp.sign(B[quad])*sqrt_delta[quad])
        hits[0,quad] = q/A[quad]
        hits[1,quad] = C[quad]/q

        valid = hits > self._prm_tol
        # Local coordinates of both candidates, 2 by 3 by k
        vi, di = v[:,inters], d[:,inters]
        if self._clipped():
            coords = vi + di*hits[:,None,:]
            valid &= self._inside_local(coords)
        # Only the candidate that would be used is checked: the second where valid, then
        # the first where the second is not (see _well_conditioned()).
        for k in (1, 0):
            c = xp.flatnonzero(valid[k] if k == 1 else (valid[0] & ~valid[1]))
            if len(c):
                vc, dc, tc = vi[:,c], di[:,c], hits[k,c]
                valid[k,c] = self._well_conditioned(vc, dc, tc, vc + dc*tc)

        # Use the second candidate if valid, otherwise the first one if valid.
        hit = valid[0] | valid[1]
        second = valid[1][hit]
        params[inters[hit]] = xp.where(second, hits[1,hit], hits[0,hit])
        return params

    def _well_conditioned(self, v, d, t, pts):
        """
        Candidates whose parametric position is determined by the local rays to a relative
        precision _root_rtol. With F the quadric's implicit function, A t**2 + B t + C =
        F(v + t d): rounding errors of v and d (relative eps) move a root t by about
        eps |grad F| (|v| + |t| |d|) / |grad F . d|, that is, relative to t,
        eps (1 + |v|/(|t| |d|)) / cos(angle between the ray and the normal).
        This discards rays grazing the surface within ~eps/_root_rtol radians, and roots
        that only exist through rounding (e.g. a ray parallel to a cylinder's axis, whose A
        is then of order eps**2, hit at ~1/eps**2).

        Arguments: v, d - local vertices and directions (3 by k); t - candidate parameters
        (k); pts - candidate points (3 by k).
        Returns: a boolean array (k).
        """
        xp = xp_of(v, d, t)
        eps = N.finfo(float).eps
        dot = lambda a, b: a[0]*b[0] + a[1]*b[1] + a[2]*b[2] # faster than N.sum(a*b, axis=0)
        dd = dot(d, d)
        n = self._normals_local(pts, d)
        with N.errstate(divide='ignore', invalid='ignore'):
            # rel <= tol, squared: eps**2 (1 + |v|/(t|d|))**2 |n|**2 |d|**2 <= tol**2 (n.d)**2
            lhs = (eps*(1. + xp.sqrt(dot(v, v)/dd)/xp.abs(t)))**2*dot(n, n)*dd
            return lhs <= self._root_rtol**2*dot(n, d)**2

# vim: et:ts=4
