"""
Images rendered in batches and in bands of pixel rows, with batch-to-batch uncertainties.

Memory grows with the number of rays traced at once (rays x wavelengths x 8 bytes, about 10 to 15
copies at the peak, see tracer.backward.ROADMAP): render() traces a camera's image band_rows rows at
a time, so that a large image needs no more memory than one band.
"""
import numpy as N
from tracer.backward.trace import backward_trace

class Render(object):
	"""
	Mean over the batches of a render, and its standard error per pixel (between batches).

	radiance, radiance_se - (H, W).
	rgb, rgb_se, xyz - (H, W, 3), for spectral cameras (spectral_grid), None otherwise.
	spectral - (H, W, len(grid)) mean spectral radiance, for spectral cameras without color_only.
	n_batches - number of batches.
	"""
	def __init__(self, sums, n_batches, grid):
		self.n_batches = n = n_batches
		self.grid = grid
		def mean(k):
			return None if k not in sums else sums[k][0]/n
		def se(k):
			if k not in sums or n < 2:
				return None
			s, s2 = sums[k]
			var = N.clip((s2 - s**2/n)/(n - 1.), 0., None)
			return N.sqrt(var/n)
		self.radiance, self.radiance_se = mean('values'), se('values')
		self.xyz, self.xyz_se = mean('xyz'), se('xyz')
		self.spectral = mean('spectral')
		if self.xyz is not None:
			from tracer.backward.color import xyz_to_rgb
			self.rgb = xyz_to_rgb(self.xyz)
			# standard error of the linear rgb from the batch rgb (linear in xyz)
			self.rgb_se = se('rgb')
		else:
			self.rgb = self.rgb_se = None

_job = None # (engine, sensor, emitters, trace_kw, bands) in worker processes (inherited by fork)

def _seeds(seed, n):
	"""One seed per trace: seed + index, or random ones drawn here (never shared by forked workers)."""
	if seed is not None:
		return [seed + i for i in range(n)]
	return list(N.random.randint(0, 2**31 - 1, size=n))

def _camera_batch(seeds):
	"""One batch of a camera render: the bands' images added up (dict of arrays)."""
	engine, camera, emitters, trace_kw, bands = _job
	batch = {}
	saved = camera.rows
	try:
		for rows, sd in zip(bands, seeds):
			N.random.seed(sd)
			camera.rows = rows
			b = backward_trace(engine, camera, emitters, **trace_kw)
			# each band's image is zero outside its rows: the bands add up to the batch's image
			parts = {'values': b.values}
			if camera.spectral_grid is not None:
				parts['xyz'] = b.xyz
				parts['rgb'] = b.rgb
				if b.spectral is not None:
					parts['spectral'] = b.spectral
			for key, x in parts.items():
				if key in batch:
					batch[key] += x
				else:
					batch[key] = N.array(x, dtype=float)
			del b
	finally:
		camera.rows = saved
	return batch

def _sensor_batch(sd):
	engine, sensor, emitters, trace_kw, bands = _job
	N.random.seed(sd)
	return backward_trace(engine, sensor, emitters, **trace_kw)

def _map(function, jobs, processes, job):
	"""function over jobs, in this process or in forked worker processes (results in order)."""
	global _job
	_job = job
	try:
		if processes is None or processes <= 1:
			for j in jobs:
				yield function(j)
			return
		import multiprocessing
		ctx = multiprocessing.get_context('fork')
		with ctx.Pool(processes) as pool:
			for r in pool.imap(function, jobs):
				yield r
	finally:
		_job = None

def render(engine, camera, emitters, n_batches, band_rows=None, seed=None, progress=None, processes=1, **trace_kw):
	"""
	Render camera's image in n_batches batches, each traced in bands of band_rows pixel rows (None:
	the whole image at once).

	seed - None, or an integer: each (batch, band) trace is seeded with seed + its index, for
		reproducible renders (the same image whatever the number of processes).
	progress - None, or a function progress(batch_index, n_batches) called after each batch.
	processes - number of worker processes tracing batches in parallel (fork; Linux and macOS).
		Memory grows with it: each process traces one band at a time.
	trace_kw - passed to backward_trace (nee, roulette, reps, accel, caustics, mode, ...); photons
		need mode='render'.
	Returns a Render.
	"""
	W, H = camera.resolution
	bands = [(0, H)] if band_rows is None else [(r, min(r + int(band_rows), H)) for r in range(0, H, int(band_rows))]
	seeds = _seeds(seed, n_batches*len(bands))
	jobs = [seeds[k*len(bands):(k + 1)*len(bands)] for k in range(n_batches)]
	sums = {}
	with engine.fixed_scene(): # the scene compiled once for all the batches (backend='warp')
		_add_batches(sums, _map(_camera_batch, jobs, processes, (engine, camera, emitters, trace_kw, bands)), n_batches, progress)
	return Render(sums, n_batches, camera.spectral_grid)

def _add_batches(sums, batches, n_batches, progress):
	for k, batch in enumerate(batches):
		for key, x in batch.items():
			if key not in sums:
				sums[key] = [N.zeros(x.shape), None if key == 'spectral' else N.zeros(x.shape)]
			sums[key][0] += x
			if key != 'spectral': # mean only for spectra (the squares would double the largest array)
				sums[key][1] += x**2
		del batch
		if progress is not None:
			progress(k, n_batches)

def trace_batches(engine, sensor, emitters, n_batches, seed=None, processes=1, **trace_kw):
	"""
	Independent backward traces of any sensor, in parallel worker processes if processes > 1 (fork).
	Returns the list of Batch objects, e.g. for Estimator.update(batch.values.ravel(), batch.n).
	seed - as for render(): the same batches whatever the number of processes.
	"""
	with engine.fixed_scene():
		return list(_map(_sensor_batch, _seeds(seed, n_batches), processes, (engine, sensor, emitters, trace_kw, None)))
