"""
Exact uniform area sampling helpers for the geometries (see GeometryManager.sample): closed-form
areas and their distributions, sampled by inversion (closed form, or safeguarded Newton steps to
rounding where the inverse has none), and exact rejection on an area element where a geometry has no
closed form. All work on NumPy or CuPy arrays (xp); the scalar set-up is NumPy.
"""
import numpy as N

def triangles(xp, n, a, b, c):
	"""n uniform points (2 by n) in the triangle of the 2D vertices a, b, c."""
	r1, r2 = xp.random.uniform(size=n), xp.random.uniform(size=n)
	flip = r1 + r2 > 1.
	r1, r2 = xp.where(flip, 1. - r1, r1), xp.where(flip, 1. - r2, r2)
	return xp.vstack((a[0] + r1*(b[0] - a[0]) + r2*(c[0] - a[0]), a[1] + r1*(b[1] - a[1]) + r2*(c[1] - a[1])))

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
		return (lambda r, xp=N: r**2/2.), (lambda F, xp=N: xp.sqrt(2.*F))
	k = 4.*a**2
	F = lambda r, xp=N: xp.expm1(1.5*xp.log1p(k*r**2))/(3.*k)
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

def _asinh_ratio(xp, u, sb, sa):
	"""asinh(u sb/sa)/sb, and its limit u/sa at sb = 0."""
	pos = sb > 0.
	return xp.where(pos, xp.arcsinh(u*sb/sa)/xp.where(pos, sb, 1.), u/sa)

def _wedge(xp, d, theta, phi, kappa):
	"""Area of the wedge (see _wedge_u) up to the angle phi: u = tan(phi - theta)."""
	return _wedge_u(xp, d, xp.tan(phi - theta), kappa)

def _wedge_u(xp, d, u, kappa):
	"""
	Area element sqrt(1 + kappa r**2) (the paraboloid z = sqrt(kappa) r**2/2; for kappa = 1 the measure
	sqrt(1 + |q|**2) dq of the flat quadric) over the wedge from the origin to the line at distance
	d with foot at angle theta, between the angles theta and phi (|phi - theta| < pi/2). Closed form:
	with u = tan(phi - theta) (the position along the line from its foot, over d), B = kappa d**2, A = 1 + B, s = sqrt(A + B u**2),
	area = d**2/3 [u s/2 + (A/2 + 1) asinh(u sqrt(B/A))/sqrt(B) - atan(u B (1 + u**2)/((1 + s)(s + u**2)))/B]
	(each term of the order of u: no cancellation as kappa -> 0, where it is the triangle d**2 u/2).
	"""
	B = kappa*d**2
	A = 1. + B
	s = xp.sqrt(A + B*u**2)
	t = u*(1. + u**2)/((1. + s)*(s + u**2))
	pos = B > 0.
	last = xp.where(pos, xp.arctan(t*B)/xp.where(pos, B, 1.), t)
	return d**2/3.*(u*s/2. + (A/2. + 1.)*_asinh_ratio(xp, u, xp.sqrt(B), xp.sqrt(A)) - last)

class PolygonGraph:
	"""
	The graph z = sqrt(kappa) (x**2 + y**2)/2 over a convex polygon (any position), with the measure
	r sqrt(1 + kappa r**2) dr dphi: exact area (closed form, sum over angular sectors from the
	origin, each between a near and a far edge of the polygon, the near one absent if the origin is
	inside), and sampling without rejection: a sector by its area, the angle by inversion of its
	closed-form distribution (safeguarded Newton steps, to rounding: no closed-form inverse), the
	radius by the closed-form inverse of the area within a radius.
	"""
	def __init__(self, vertices, kappa):
		v = N.array(vertices, dtype=float)
		if N.sum(v[0]*N.roll(v[1], -1) - v[1]*N.roll(v[0], -1)) < 0.:
			v = v[:,::-1] # counter-clockwise
		self.kappa = float(kappa)
		self.F, self.F_inverse = paraboloid_radial(N.sqrt(self.kappa)/2.) # element sqrt(1 + kappa r**2)
		P, Q = v, N.roll(v, -1, axis=1)
		cross = P[0]*Q[1] - P[1]*Q[0]
		size = N.abs(v).max()
		inside = N.all(cross >= -1e-14*size**2)
		edges = []
		for k in range(v.shape[1]):
			e = Q[:,k] - P[:,k]
			d = abs(cross[k])/N.hypot(*e)
			if d <= 1e-14*size:
				edges.append(None) # through the origin
				continue
			foot = P[:,k] - N.dot(P[:,k], e)/N.dot(e, e)*e
			edges.append((d, N.arctan2(foot[1], foot[0]), P[:,k], Q[:,k]))
		ang = N.arctan2(v[1], v[0])
		sectors = []
		if inside:
			for k, edge in enumerate(edges):
				if edge is None:
					continue
				a0 = ang[k]
				a1 = a0 + (ang[(k+1) % v.shape[1]] - a0) % (2.*N.pi)
				sectors.append((a0, a1, None, edge))
		else:
			ref = N.arctan2(v[1].mean(), v[0].mean())
			rel = N.sort((ang - ref + N.pi) % (2.*N.pi) - N.pi) + ref
			for a0, a1 in zip(rel[:-1], rel[1:]):
				if a1 - a0 <= 1e-15:
					continue
				mid = N.r_[N.cos((a0 + a1)/2.), N.sin((a0 + a1)/2.)]
				hits = []
				for edge in edges:
					if edge is None:
						continue
					d, th = edge[:2]
					c = N.cos((a0 + a1)/2. - th)
					if c <= 0.:
						continue
					r = d/c
					p = r*mid
					P0, Q0 = edge[2], edge[3]
					w = N.dot(p - P0, Q0 - P0)/N.dot(Q0 - P0, Q0 - P0)
					if -1e-9 <= w <= 1. + 1e-9:
						hits.append((r, edge))
				hits.sort(key=lambda h: h[0])
				sectors.append((a0, a1, hits[0][1], hits[-1][1]))
		self.sectors = sectors
		self.areas = N.array([self._sector_cdf(N, s, N.array([s[1]]))[0] for s in sectors])
		# The area, by the divergence theorem: the sum over the edges of the signed wedges from the
		# origin, the positions along each edge taken from the vertices (no angles: exact to rounding
		# for polygons thin or close to the origin).
		total, magnitude = 0., 0.
		for k in range(v.shape[1]):
			e = Q[:,k] - P[:,k]
			length = N.hypot(*e)
			t = e/length
			d = float(P[0,k]*t[1] - P[1,k]*t[0]) # signed distance, positive with the origin inside
			if d == 0.:
				continue
			s0 = float(N.dot(P[:,k], t))
			u0, u1 = s0/abs(d), (s0 + length)/abs(d)
			term = N.sign(d)*(_wedge_u(N, abs(d), u1, self.kappa) - _wedge_u(N, abs(d), u0, self.kappa))
			total += term
			magnitude += abs(term)
		self._area = float(total)
		# Digits lost to cancellation (polygons thin and far from the origin): the area and sampling
		# are exact to rounding times this.
		sector_parts = [abs(self._sector_cdf(N, s, N.array([s[1]]))[0]) for s in sectors]
		self.condition = max([magnitude/abs(total)] + [(2.*abs(_wedge(N, s[2][0], s[2][1], s[1], self.kappa))
			+ a)/a for s, a in zip(sectors, sector_parts) if s[2] is not None and a > 0.])

	def _line(self, xp, edge, phi):
		"""(d, theta) of an edge, and its radius at the angles phi (0 for no edge)."""
		if edge is None:
			return None, xp.zeros_like(phi)
		d, th = edge[:2]
		return (d, th), d/xp.cos(phi - th)

	def _sector_cdf(self, xp, s, phi):
		"""Area of the sector s from its first angle to phi."""
		a0, _, near, far = s
		out = _wedge(xp, far[0], far[1], phi, self.kappa) - _wedge(xp, far[0], far[1], a0, self.kappa)
		if near is not None:
			out = out - (_wedge(xp, near[0], near[1], phi, self.kappa) - _wedge(xp, near[0], near[1], a0, self.kappa))
		return out

	def _radii(self, xp, s, phi):
		return self._line(xp, s[2], phi)[1], self._line(xp, s[3], phi)[1]

	def area(self):
		return self._area

	def sample(self, xp, n):
		"""n points (2 by n) with the density of the area of the graph."""
		pick = xp.searchsorted(xp.asarray(N.cumsum(self.areas)/self.areas.sum()), xp.random.uniform(size=n), side='right')
		pick = xp.minimum(pick, len(self.sectors) - 1)
		out = xp.empty((2, n))
		for k, s in enumerate(self.sectors):
			sel = xp.flatnonzero(pick == k)
			m = len(sel)
			if not m:
				continue
			a0, a1 = s[0], s[1]
			target = xp.random.uniform(size=m)*self.areas[k]
			def pdf(phi, s=s):
				rn, rf = self._radii(xp, s, phi)
				return self.F(rf, xp) - self.F(rn, xp)
			phi = newton_inverse(xp, lambda phi, s=s: self._sector_cdf(xp, s, phi), pdf, target, xp.full(m, a0),
				xp.full(m, a1), a0 + target/self.areas[k]*(a1 - a0), max(abs(a0), abs(a1), 1.))
			rn, rf = self._radii(xp, s, phi)
			Fn = self.F(rn, xp)
			r = self.F_inverse(Fn + xp.random.uniform(size=m)*(self.F(rf, xp) - Fn), xp)
			r = xp.clip(r, rn, rf)
			out[:,sel] = xp.vstack((r*xp.cos(phi), r*xp.sin(phi)))
		return out

def newton_inverse(xp, cdf, pdf, target, lo, hi, x0, scale, iterations=100):
	"""
	The x in [lo, hi] (arrays) with cdf(x) = target, for an increasing closed-form cdf of density pdf:
	Newton steps kept inside the bracket (else bisection), to rounding.
	"""
	x = x0
	for _ in range(iterations):
		res = cdf(x) - target
		lo, hi = xp.where(res < 0., x, lo), xp.where(res > 0., x, hi)
		step = x - res/pdf(x)
		new = xp.where((step >= lo) & (step <= hi), step, (lo + hi)/2.) # a converged step may round onto the bracket
		done = not bool(xp.any(xp.abs(new - x) > 4.*N.finfo(float).eps*scale))
		x = new
		if done:
			break
	return x

class RankOneGraph:
	"""
	A graph z(x, y) over the rectangle |x| <= w, |y| <= h whose gradient varies along one direction:
	grad z = lam e t + g, t = e.p (parabolic cylinder z = lam t**2/2 + g.p + const). With
	y = lam t + e.g and c = 1 + (e_perp.g)**2 the area element is sqrt(c + y**2), the chord of the
	rectangle at t is linear in t between the corners: exact area in closed form; sampling of t by
	inversion of its closed-form distribution (newton_inverse), s = e_perp.p uniform on the chord.
	"""
	def __init__(self, w, h, lam, e, g):
		self.w, self.h, self.lam = float(w), float(h), float(lam)
		self.e = N.array(e, dtype=float)/N.hypot(*e)
		self.ep = N.r_[-self.e[1], self.e[0]]
		self.ge, self.c = float(N.dot(self.e, g)), 1. + float(N.dot(self.ep, g))**2
		corners = N.array([[-w, w, w, -w], [-h, -h, h, h]])
		ts = N.unique(N.dot(self.e, corners))
		self.pieces = []
		for t0, t1 in zip(ts[:-1], ts[1:]):
			L0, L1 = (float(N.diff(self.chord(N, N.r_[t]), axis=0)[0,0]) for t in (t0, t1))
			beta = (L1 - L0)/(t1 - t0)
			self.pieces.append((t0, t1, L0 - beta*t0, beta))
		self.areas = N.array([self._cdf(N, k, t1) for k, (t0, t1, _, _) in enumerate(self.pieces)])

	def chord(self, xp, t):
		"""s range (2 by n) of the rectangle on the line e.p = t."""
		lo, hi = xp.full(t.shape, -N.inf), xp.full(t.shape, N.inf)
		for k, half in ((0, self.w), (1, self.h)):
			if abs(self.ep[k]) > 1e-15:
				a, b = (-half - t*self.e[k])/self.ep[k], (half - t*self.e[k])/self.ep[k]
				lo, hi = xp.maximum(lo, xp.minimum(a, b)), xp.minimum(hi, xp.maximum(a, b))
		return xp.vstack((lo, hi))

	def _antiderivative(self, xp, k, t):
		_, _, alpha, beta = self.pieces[k]
		lam, c = self.lam, self.c
		y = lam*t + self.ge
		S = xp.sqrt(c + y**2)
		P = (y*S + c*xp.arcsinh(y/N.sqrt(c)))/2.
		Q = S**3/3.
		return ((alpha - beta*self.ge/lam)*P + beta/lam*Q)/lam

	def _cdf(self, xp, k, t):
		return self._antiderivative(xp, k, t) - self._antiderivative(xp, k, self.pieces[k][0])

	def element(self, xp, p):
		"""Its area element at the points p (2 by n)."""
		t = xp.asarray(self.e)[0]*p[0] + xp.asarray(self.e)[1]*p[1]
		return xp.sqrt(self.c + (self.lam*t + self.ge)**2)

	def _pdf(self, xp, k, t):
		_, _, alpha, beta = self.pieces[k]
		return (alpha + beta*t)*xp.sqrt(self.c + (self.lam*t + self.ge)**2)

	def area(self):
		return float(self.areas.sum())

	def sample(self, xp, n):
		pick = xp.searchsorted(xp.asarray(N.cumsum(self.areas)/self.areas.sum()), xp.random.uniform(size=n), side='right')
		pick = xp.minimum(pick, len(self.pieces) - 1)
		t = xp.empty(n)
		for k, (t0, t1, _, _) in enumerate(self.pieces):
			sel = xp.flatnonzero(pick == k)
			m = len(sel)
			if not m:
				continue
			target = xp.random.uniform(size=m)*self.areas[k]
			t[sel] = newton_inverse(xp, lambda x: self._cdf(xp, k, x), lambda x: self._pdf(xp, k, x), target,
				xp.full(m, t0), xp.full(m, t1), t0 + target/self.areas[k]*(t1 - t0), max(abs(t0), abs(t1)))
		lo, hi = self.chord(xp, t)
		s = lo + xp.random.uniform(size=n)*(hi - lo)
		e, ep = xp.asarray(self.e)[:,None], xp.asarray(self.ep)[:,None]
		return e*t + ep*s

class Parametrisation:
	"""
	A map of the unit square (u, v) onto a surface that covers a geometry (its parent, or a part of
	it containing the geometry): point(u, v, xp) gives the local points (3 by n), jacobian(u, v, xp)
	the area per unit (u, v) area (dA = jacobian du dv), inverse(points, xp) the (u, v) of local
	points of the covering surface. key - identifies the map (its parameters), for caches.
	"""
	def __init__(self, point, jacobian, inverse, key):
		self.point, self.jacobian, self.inverse, self.key = point, jacobian, inverse, key

def angle01(xp, y, x, start=0., span=2.*N.pi):
	"""The fraction of span from start of the angle of (x, y), in [0, 1) (2 pi periodic)."""
	return ((xp.arctan2(y, x) - start) % (2.*N.pi))/span

def rectangle_map(x0, x1, y0, y1, height=None, element=None, key=()):
	"""
	Parametrisation of the graph z = height(x, y, xp) (default the plane z = 0) over the
	rectangle [x0, x1] x [y0, y1], of area element element(x, y, xp) (default 1).
	"""
	dx, dy = x1 - x0, y1 - y0
	def point(u, v, xp):
		x, y = x0 + dx*u, y0 + dy*v
		return xp.vstack((x, y, xp.zeros_like(x) if height is None else height(x, y, xp)))
	def jacobian(u, v, xp):
		if element is None:
			return xp.full(u.shape, dx*dy)
		return dx*dy*element(x0 + dx*u, y0 + dy*v, xp)
	inverse = lambda p, xp: ((p[0] - x0)/dx, (p[1] - y0)/dy)
	return Parametrisation(point, jacobian, inverse, ('rectangle', x0, x1, y0, y1) + tuple(key))

def polar_map(r0, r1, height=None, element=None, key=()):
	"""
	Parametrisation of the graph z = height(x, y, xp) (default the plane) over the annulus
	r0 <= r <= r1: r = r0 + (r1 - r0) u, phi = 2 pi v; area element element(x, y, xp) (default 1).
	"""
	dr = r1 - r0
	def point(u, v, xp):
		r, phi = r0 + dr*u, 2.*N.pi*v
		x, y = r*xp.cos(phi), r*xp.sin(phi)
		return xp.vstack((x, y, xp.zeros_like(x) if height is None else height(x, y, xp)))
	def jacobian(u, v, xp):
		r, phi = r0 + dr*u, 2.*N.pi*v
		e = 1. if element is None else element(r*xp.cos(phi), r*xp.sin(phi), xp)
		return 2.*N.pi*dr*r*e
	inverse = lambda p, xp: ((xp.sqrt(p[0]**2 + p[1]**2) - r0)/dr, angle01(xp, p[1], p[0]))
	return Parametrisation(point, jacobian, inverse, ('polar', r0, r1) + tuple(key))

def axial_map(z0, z1, radius, slope, phi0=0., phi1=2.*N.pi, key=()):
	"""
	Parametrisation of a surface of revolution about z with radius(z, xp) between z0 and z1 and
	the angles phi0 to phi1: z = z0 + (z1 - z0) u, phi = phi0 + (phi1 - phi0) v; area element
	radius*sqrt(1 + slope(z, xp)**2), slope = dr/dz.
	"""
	dz, dphi = z1 - z0, phi1 - phi0
	def point(u, v, xp):
		z, phi = z0 + dz*u, phi0 + dphi*v
		r = radius(z, xp)
		return xp.vstack((r*xp.cos(phi), r*xp.sin(phi), z))
	def jacobian(u, v, xp):
		z = z0 + dz*u
		return abs(dz)*dphi*radius(z, xp)*xp.sqrt(1. + slope(z, xp)**2)
	inverse = lambda p, xp: ((p[2] - z0)/dz, angle01(xp, p[1], p[0], phi0, dphi))
	return Parametrisation(point, jacobian, inverse, ('axial', z0, z1, phi0, phi1) + tuple(key))

class QuadTree:
	"""
	Importance sampling of a geometry through its covering parametrisation (u, v in the unit
	square), from a quad mesh of exact surface points. Base cells of a base x base grid of (u, v)
	are tested at a lattice x lattice lattice of points (corners included); a cell whose points
	disagree on membership (a clip's edge), or next to one at its level (a band, so that a sliver
	between test points next to a found edge is caught further down), is split in four, down to
	depth levels. Each leaf's probability follows its area, estimated from its corners on the surface
	(half the cross product of the diagonals), times the share of its test points on the surface,
	mixed with floor_share of the area alone: every leaf keeps a positive probability, so estimates
	are unbiased whatever the mesh misses. Points are drawn uniformly in a leaf's (u, v) square and
	mapped by the exact parametrisation; the area density is the leaf's probability over its (u, v)
	area and the exact jacobian. Deterministic.
	"""
	def __init__(self, param, inside, base=16, depth=4, lattice=5, floor_share=.05):
		self.param, self.base, self.depth = param, base, depth
		m = lattice
		# nodes: (level, i, j) -> id; kind 0 leaf, 1 split (children at child + 2 a + b, a along u)
		self.key, self.kind, self.child = [], [], []
		ids = {}
		def add(key):
			ids[key] = len(self.key)
			self.key.append(key); self.kind.append(0); self.child.append(-1)
		for i in range(base):
			for j in range(base):
				add((0, i, j))
		todo = [(0, i, j) for i in range(base) for j in range(base)]
		frac_of = {}
		area_of = {}
		for level in range(depth + 1):
			n_l = base*2**level
			h = 1./n_l
			a = N.arange(m)/(m - 1.)
			ia, ja = N.array([k[1] for k in todo]), N.array([k[2] for k in todo])
			U = (ia[:,None,None] + a[None,:,None])*h
			V = (ja[:,None,None] + a[None,None,:])*h
			U, V = N.broadcast_arrays(U, V)
			xyz = param.point(U.ravel(), V.ravel(), N).reshape(3, len(todo), m, m)
			ok = inside(xyz.reshape(3, -1)).reshape(len(todo), m, m)
			frac = ok.mean(axis=(1, 2))
			d1 = xyz[:,:,-1,-1] - xyz[:,:,0,0]
			d2 = xyz[:,:,0,-1] - xyz[:,:,-1,0]
			area = N.sqrt(N.sum(N.cross(d1, d2, axis=0)**2, axis=0))/2.
			for k, f, ar in zip(todo, frac, area):
				frac_of[k], area_of[k] = f, ar
			if level == depth:
				break
			mixed = {k for k, f in zip(todo, frac) if 0. < f < 1.}
			split = set(mixed)
			for (L, i, j) in mixed:
				for di in (-1, 0, 1):
					for dj in (-1, 0, 1):
						nb = (L, i + di, (j + dj) % n_l)
						if nb in ids and self.kind[ids[nb]] == 0:
							split.add(nb)
			todo = []
			for k in sorted(split):
				L, i, j = k
				node = ids[k]
				self.kind[node], self.child[node] = 1, len(self.key)
				for da in (0, 1):
					for db in (0, 1):
						c = (L + 1, 2*i + da, 2*j + db)
						add(c)
						todo.append(c)
			if not todo:
				break
		leaves = [n for n in range(len(self.key)) if self.kind[n] == 0]
		area = N.maximum(N.array([area_of[self.key[n]] for n in leaves]), 1e-300) # degenerate cells keep a probability
		on = area*N.array([frac_of[self.key[n]] for n in leaves])
		q = floor_share*area/area.sum() + (1. - floor_share)*(on/on.sum() if on.sum() > 0. else area/area.sum())
		self.q = q/q.sum()
		self.cdf = N.cumsum(self.q)
		self.cdf[-1] = 1.
		keys = N.array([self.key[n] for n in leaves], dtype=float)
		size = 1./(base*2.**keys[:,0])
		self.leaf_u0, self.leaf_v0, self.leaf_size = keys[:,1]*size, keys[:,2]*size, size
		self.uv_area = size**2
		leaf_index = N.full(len(self.key), -1)
		leaf_index[leaves] = N.arange(len(leaves))
		self.node_leaf, self.node_kind, self.node_child = leaf_index, N.array(self.kind), N.array(self.child)
		self.n_leaves = len(leaves)

	def _dev(self, xp, name):
		value = getattr(self, name)
		if xp is N:
			return value
		from tracer.array_module import device_copy
		return device_copy(self, name, value, xp)

	def sample(self, xp, n, random=None):
		"""(u, v) of n points and their area densities (before the membership test)."""
		random = xp.random if random is None else random
		c = xp.minimum(xp.searchsorted(self._dev(xp, 'cdf'), random.uniform(size=n), side='right'), self.n_leaves - 1)
		size = self._dev(xp, 'leaf_size')[c]
		u = self._dev(xp, 'leaf_u0')[c] + random.uniform(size=n)*size
		v = self._dev(xp, 'leaf_v0')[c] + random.uniform(size=n)*size
		return u, v, self._dev(xp, 'q')[c]/self._dev(xp, 'uv_area')[c]/self.param.jacobian(u, v, xp)

	def _locate(self, xp, u, v):
		"""Leaf index of (u, v) points: base cell, then down the tree."""
		node = xp.clip((u*self.base).astype(int), 0, self.base - 1)*self.base + \
			xp.clip((v*self.base).astype(int), 0, self.base - 1)
		kind, child = self._dev(xp, 'node_kind'), self._dev(xp, 'node_child')
		for level in range(1, self.depth + 1):
			k = kind[node]
			if not bool(xp.any(k != 0)):
				break
			n_l = self.base*2**level
			a = xp.clip((u*n_l).astype(int), 0, n_l - 1) % 2
			b = xp.clip((v*n_l).astype(int), 0, n_l - 1) % 2
			node = xp.where(k == 1, child[node] + 2*a + b, node)
		return self._dev(xp, 'node_leaf')[node]

	def density(self, xp, points):
		"""Area density of local points of the covering surface."""
		u, v = self.param.inverse(points, xp)
		c = self._locate(xp, u, v)
		return self._dev(xp, 'q')[c]/self._dev(xp, 'uv_area')[c]/self.param.jacobian(u, v, xp)
