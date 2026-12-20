"""Test helper: one random stream for NumPy and CuPy (see shared_draws)."""
import contextlib
import numpy as N

@contextlib.contextmanager
def shared_draws(seed=0):
	"""
	NumPy's and CuPy's random functions drawing from one NumPy stream (CuPy calls get CuPy arrays): rays
	kept on the GPU and rays copied to the host then make the same draws, so that the two paths can be
	compared to rounding instead of statistically.
	"""
	import cupy
	from tracer.array_module import to_numpy
	rs = N.random.RandomState(seed)
	names = ('uniform', 'normal', 'rand', 'randint', 'choice')
	saved = [(m, k, getattr(m, k)) for m in (N.random, cupy.random) for k in names]
	def wrap(name, gpu):
		def f(*a, **k):
			v = getattr(rs, name)(*[to_numpy(x) for x in a], **dict((kk, to_numpy(x)) for kk, x in k.items()))
			return cupy.asarray(v) if gpu else v
		return f
	try:
		for m, k, _ in saved:
			setattr(m, k, wrap(k, m is cupy.random))
		yield rs
	finally:
		for m, k, f in saved:
			setattr(m, k, f)
