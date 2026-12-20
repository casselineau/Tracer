"""
Exact uniform area sampling helpers for the geometries (see GeometryManager.sample): direct samplers
of plane regions, inverse distributions of surfaces of revolution, sampling of graph surfaces
z = f(x, y) by their area element, and exact areas by quadrature. All work on NumPy or CuPy arrays
(xp); the scalar set-up is NumPy.
"""
import numpy as N

def triangles(xp, n, a, b, c):
	"""n uniform points (2 by n) in the triangle of the 2D vertices a, b, c."""
	r1, r2 = xp.random.uniform(size=n), xp.random.uniform(size=n)
	flip = r1 + r2 > 1.
	r1, r2 = xp.where(flip, 1. - r1, r1), xp.where(flip, 1. - r2, r2)
	return xp.vstack((a[0] + r1*(b[0] - a[0]) + r2*(c[0] - a[0]), a[1] + r1*(b[1] - a[1]) + r2*(c[1] - a[1])))

def convex_polygon(xp, n, vertices):
	"""n uniform points (2 by n) in a convex polygon (vertices 2 by m, in order): fan of triangles."""
	v = N.asarray(vertices, dtype=float)
	a = v[:,0]
	tri = [(a, v[:,k], v[:,k+1]) for k in range(1, v.shape[1] - 1)]
	areas = N.array([abs((b[0] - a[0])*(c[1] - a[1]) - (b[1] - a[1])*(c[0] - a[0]))/2. for a, b, c in tri])
	pick = xp.searchsorted(xp.asarray(N.cumsum(areas)/areas.sum()), xp.random.uniform(size=n), side='right')
	pick = xp.minimum(pick, len(tri) - 1)
	out = xp.empty((2, n))
	for k, (p, q, r) in enumerate(tri):
		sel = xp.flatnonzero(pick == k)
		if len(sel):
			out[:,sel] = triangles(xp, len(sel), p, q, r)
	return out

def by_area_element(xp, n, draw, element, element_max):
	"""
	n points of a parametrised surface with a uniform area density: parameters drawn uniformly by
	draw(m, xp) (2 by m), kept with probability element(params)/element_max (exact rejection on the
	area element, which only needs element <= element_max).
	"""
	parts, got = [], 0
	while got < n:
		m = max(int(1.2*(n - got)) + 64, 64)
		p = draw(m, xp)
		keep = xp.random.uniform(size=m)*element_max <= element(p)
		parts.append(p[:,keep])
		got += int(xp.count_nonzero(keep))
	return xp.hstack(parts)[:,:n]

def gauss_legendre_area(element, pieces, rtol=1e-14, max_order=1024):
	"""
	Integral of element(x, y) (vectorised, NumPy) over a union of pieces x0 <= x <= x1,
	ylo(x) <= y <= yhi(x) (functions of x), by tensor Gauss-Legendre quadrature of increasing order
	until two orders agree to rtol (the integrands here are analytic: the result is exact to
	rounding).
	"""
	def integral(order):
		t, w = N.polynomial.legendre.leggauss(order)
		total = 0.
		for x0, x1, ylo, yhi in pieces:
			x = (x0 + x1)/2. + (x1 - x0)/2.*t
			wx = (x1 - x0)/2.*w
			lo, hi = ylo(x), yhi(x)
			y = (lo + hi)[:,None]/2. + ((hi - lo)/2.)[:,None]*t[None,:]
			wy = ((hi - lo)/2.)[:,None]*w[None,:]
			total += N.sum(wx[:,None]*wy*element(N.broadcast_to(x[:,None], y.shape), y))
		return total
	order, previous = 16, integral(16)
	while order < max_order:
		order *= 2
		current = integral(order)
		if abs(current - previous) <= rtol*abs(current):
			return current
		previous = current
	return previous

def paraboloid_radial(a):
	"""
	Area of the paraboloid of revolution z = a r**2 within radius r, F(r) = ((1 + 4 a**2 r**2)**1.5
	- 1)/(12 a**2) (cancellation-free), and its inverse.
	"""
	if a == 0.:
		return (lambda r: r**2/2.), (lambda F, xp=N: xp.sqrt(2.*F))
	k = 4.*a**2
	F = lambda r: N.expm1(1.5*N.log1p(k*r**2))/(3.*k)
	inverse = lambda t, xp=N: xp.sqrt(xp.expm1(xp.log1p(3.*k*t)/1.5)/k)
	return F, inverse

def ellipsoid_area(A, B, C):
	"""Area of the ellipsoid of semi-axes A, B, C (Legendre's form with elliptic integrals)."""
	from scipy.special import ellipeinc, ellipkinc
	a, b, c = sorted((float(A), float(B), float(C)), reverse=True)
	if a == c:
		return 4.*N.pi*a**2
	phi = N.arccos(c/a)
	m = a**2*(b**2 - c**2)/(b**2*(a**2 - c**2))
	s = N.sin(phi)
	return 2.*N.pi*c**2 + 2.*N.pi*a*b/s*(ellipeinc(phi, m)*s**2 + ellipkinc(phi, m)*(1. - s**2))
