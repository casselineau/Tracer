"""
NumPy or CuPy, from the arrays given: the optics parts that support it run the same code on the
CPU (NumPy arrays) or on a GPU (CuPy arrays, see TracerEngine.ray_tracer(optics_device=...)).
CuPy is only imported when CuPy arrays are present.
"""
import numpy

def xp_of(*arrays):
	"""cupy if one of arrays is a CuPy array, else numpy."""
	for a in arrays:
		if type(a).__module__.startswith('cupy'):
			import cupy
			return cupy
	return numpy

def to_numpy(a):
	"""A NumPy array (or scalar, None) from a NumPy or CuPy array."""
	if type(a).__module__.startswith('cupy'):
		return a.get()
	return a

def device_copy(owner, name, value, xp):
	"""
	value (a NumPy array of owner, e.g. a table) on the array module xp: itself for NumPy, a copy
	made once and kept on owner for CuPy.
	"""
	if xp is numpy:
		return value
	cache = owner.__dict__.setdefault('_device_copies', {})
	key = (name, id(value))
	if key not in cache:
		cache[key] = xp.asarray(value)
	return cache[key]
