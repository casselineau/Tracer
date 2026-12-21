"""
Quasi-Monte Carlo draws for rendering (backward_trace(mode='render') with a camera).

The spp samples of each pixel take, for each sampling dimension, the points of a 2D Sobol net
(the radical inverse and the second Sobol dimension, a (0, m, 2)-net for spp = 2**m), randomised
per pixel and dimension: a random digital shift (XOR of 32 random bits per coordinate), a random
permutation of the samples (nested scrambling of their index bits) and uniform random low-order bits. Every draw is
then uniform on [0, 1)^2 and the draws of one sample in different dimensions are independent: the
pixel means are unbiased. The samples of a pixel are stratified in each 2D dimension (lower variance
for smooth integrands) but not independent: use between-batch statistics (render()), not the
within-batch ones of one Batch.

A dimension is (bounce, sampling event, index of the draw in the event). The rays a draw is for are
set by a context (rays(sample_ids, event)) at the places that know them (camera, optics of a hit
group, next-event estimation, roulette); the sampling code asks uniform2(n, xp), which returns None
- the caller then draws pseudo-random numbers as usual - when no sampler is active, out of a
context, or for another number of rays than the context's (a subset): every estimate stays unbiased,
and traces without a sampler draw exactly as before.

The pixel of a ray is sample_id // spp and its index in the pixel sample_id % spp (cameras number
their rays so); the random bits come from a hash of (seed, pixel, dimension), the seed drawn per trace.
"""
import contextlib
import numpy as N

_M64 = (1 << 64) - 1

def _second_sobol(bits=32):
	"""Direction numbers of the second Sobol dimension (polynomial x + 1), as 32-bit integers."""
	v = [1 << (bits - 1)]
	for _ in range(bits - 1):
		v.append(v[-1] ^ (v[-1] >> 1))
	return v

def net(m):
	"""The 2**m points of the 2D Sobol net, as 32-bit integers: (2, 2**m)."""
	n = 1 << m
	x, y = N.zeros(n, dtype=N.uint64), N.zeros(n, dtype=N.uint64)
	v2 = _second_sobol()
	for k in range(n):
		a = b = 0
		for j in range(m):
			if (k >> j) & 1:
				a ^= 1 << (31 - j)
				b ^= v2[j]
		x[k], y[k] = a, b
	return N.vstack((x, y))

class Sampler(object):
	"""
	The randomised nets of one trace. spp - samples per pixel, a power of two; seed - an integer.
	"""
	def __init__(self, spp, seed):
		spp = int(spp)
		if spp < 1 or spp & (spp - 1):
			raise ValueError('Quasi-Monte Carlo sampling needs a power of two samples per pixel, got %d' % spp)
		self.spp = spp
		self.m = spp.bit_length() - 1
		self.seed = int(seed) & _M64
		self.bounce = 0
		self.pixel = self.rank = None # per sample_id, when the pixels have different sample counts (samples())
		self._tables = {}

	def points(self, sample_ids, key, xp):
		"""(2, n) uniform draws of the rays sample_ids for dimension key."""
		base = N.uint64((self.seed ^ (int(key)*0xd1b54a32d192ed03)) & _M64)
		if self.pixel is None: # spp samples per pixel, numbered in order
			ids = xp.asarray(sample_ids).astype(xp.uint64)
			pixel, k = ids >> xp.uint64(self.m), ids & xp.uint64(self.spp - 1)
		else:
			if xp not in self._tables:
				self._tables[xp] = (xp.asarray(self.pixel), xp.asarray(self.rank))
			tp, tk = self._tables[xp]
			ids = xp.asarray(sample_ids)
			pixel, k = tp[ids], tk[ids]
		f = _fused(self.m) if xp is not N else _draw(self.m)
		with N.errstate(over='ignore'):
			x, y = f(pixel, k, base)
		return xp.vstack((x, y))

_FUSED = {}

def _fused(m):
	"""_draw(m) as one GPU kernel (cupy.fuse)."""
	if m not in _FUSED:
		import cupy
		_FUSED[m] = cupy.fuse(kernel_name='qmc_draw_%d' % m)(_draw(m))
	return _FUSED[m]

def _draw(m):
	"""
	The draws of the samples ids (uint64) of their pixels' randomised nets of 2**m points, for the
	dimension hash base: elementwise only (one fused kernel on the GPU, the same code with NumPy).
	"""
	V2 = _second_sobol()
	U = N.uint64
	C1, C2, C3, C4 = U(0x9e3779b97f4a7c15), U(0x632be59bd9b4e019), U(0x2545f4914f6cdd1d), U(0xffffffff)
	S30, S27, S31, S32 = U(30), U(27), U(31), U(32)
	M1, M2 = U(0xbf58476d1ce4e5b9), U(0x94d049bb133111eb)
	ONE, ZERO = U(1), U(0)
	def mix(h):
		h = (h ^ (h >> S30))*M1
		h = (h ^ (h >> S27))*M2
		return h ^ (h >> S31)
	def draw(pixel, k, base):
		h = mix(pixel*C1 ^ base)
		# a random permutation of the samples of the pixel: nested scrambling of the index bits (each
		# flipped by a hash of the higher ones; an XOR of the index would, with the linear net, only
		# shift the points again and tie the dimensions of a pixel together)
		idx = k & ZERO
		for j in range(m - 1, -1, -1):
			flip = mix(h ^ ((k >> U(j + 1)) + U(j + 1)*C3)) & ONE
			idx = idx | ((((k >> U(j)) & ONE) ^ flip) << U(j))
		# the net's point idx: radical inverse, and second Sobol dimension
		px, py = idx & ZERO, idx & ZERO
		for j in range(m):
			b = (idx >> U(j)) & ONE
			px = px | (b << U(31 - j))
			py = py ^ (b*U(V2[j]))
		h2 = mix(h ^ C2) # random digital shifts
		low = mix(h2 ^ ((k + ONE)*C1)) # random low-order bits, per sample
		x = ((px ^ (h2 & C4))*1. + (low & C4)*2.3283064365386963e-10)*2.3283064365386963e-10
		y = ((py ^ (h2 >> S32))*1. + (low >> S32)*2.3283064365386963e-10)*2.3283064365386963e-10
		top = 1. - 1.1102230246251565e-16
		return (x < top)*x + (x >= top)*top, (y < top)*y + (y >= top)*top
	return draw

_sampler = None # the sampler of the current trace (active())
_context = None # [sample ids, event, draws made]

@contextlib.contextmanager
def active(sampler):
	"""Draws of the enclosed trace from sampler (None: pseudo-random)."""
	global _sampler, _context
	saved = _sampler, _context
	_sampler, _context = sampler, None
	try:
		yield sampler
	finally:
		_sampler, _context = saved

def samples(pixel, rank):
	"""
	The pixel and rank in it of each sample (by sample_id), for pixels with different sample counts
	(powers of two, at most the sampler's spp): a pixel with 2**j samples takes an aligned block of
	its scrambled sequence, itself a net.
	"""
	if _sampler is not None:
		if len(rank) and int(N.max(rank)) >= _sampler.spp:
			raise ValueError('More samples in a pixel than the sampler\'s spp')
		_sampler.pixel, _sampler.rank = N.asarray(pixel, dtype=N.uint64), N.asarray(rank, dtype=N.uint64)
		_sampler._tables = {}

def next_bounce():
	"""The next draws are those of the next bounce."""
	if _sampler is not None:
		_sampler.bounce += 1

@contextlib.contextmanager
def rays(sample_ids, event):
	"""The enclosed draws are for the rays sample_ids (event: an integer naming the sampling step)."""
	global _context
	if _sampler is None:
		yield
		return
	saved = _context
	_context = [sample_ids, int(event), 0]
	try:
		yield
	finally:
		_context = saved

CAMERA, BSDF, LIGHT, ROULETTE = 1, 2, 3, 4

def uniform2(n, xp=N):
	"""
	(2, n) quasi-random uniform draws for the n rays of the current context, or None (no sampler, no
	context, or not as many rays): the caller then draws pseudo-random numbers as usual.
	"""
	if _sampler is None or _context is None or len(_context[0]) != n or not n:
		return None
	ids, event, count = _context
	_context[2] += 1
	key = ((_sampler.bounce*64 + event)*64 + count)
	return _sampler.points(ids, key, xp)
