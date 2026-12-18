"""Fraction of rays hitting a sphere of radius R when aimed uniformly over its disc (should be 1).
Shows the effect of QuadricGM's absolute discriminant threshold (delta >= 1e-6)."""
import numpy as N
from tracer.sphere_surface import SphericalGM
from tracer.ray_bundle import RayBundle
from tracer.spatial_geometry import generate_transform
for R in (1., 1e-1, 1e-2, 1e-3, 1e-4):
	gm = SphericalGM(R)
	n = 400000
	rng = N.random.default_rng(1)
	# rays parallel to -z, uniform over the disc of radius R: all should hit
	r = R*N.sqrt(rng.uniform(size=n)); ph = rng.uniform(0, 2*N.pi, n)
	v = N.vstack((r*N.cos(ph), r*N.sin(ph), N.full(n, 2*R)))
	d = N.tile([[0.], [0.], [-1.]], (1, n))
	b = RayBundle(v, d, energy=N.ones(n))
	prm = gm.find_intersections(N.eye(4), b)
	print(f'R={R:g}: fraction hitting {N.isfinite(prm).mean():.6f} (expected 1)')
