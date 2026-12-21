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
	spp - (H, W) mean samples per pixel and batch (adaptive sampling: they differ), or None (the camera's spp).
	"""
	spp = None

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

_job = None # (engine, sensor, emitters, trace_kw, bands, squares) in worker processes (inherited by fork)

def _seeds(seed, n):
	"""One seed per trace: seed + index, or random ones drawn here (never shared by forked workers)."""
	if seed is not None:
		return [seed + i for i in range(n)]
	return list(N.random.randint(0, 2**31 - 1, size=n))

def _camera_batch(seeds):
	"""One batch of a camera render: the bands' images added up (dict of arrays)."""
	engine, camera, emitters, trace_kw, bands, squares = _job
	batch = {}
	saved = camera.rows
	try:
		for rows, sd in zip(bands, seeds):
			N.random.seed(sd)
			camera.rows = rows
			b = backward_trace(engine, camera, emitters, **trace_kw)
			# each band's image is zero outside its rows: the bands add up to the batch's image
			parts = {'values': b.values}
			if squares: # adaptive sampling: the sum of the squared samples of each pixel
				parts['sq'] = ((b.M2 + b.n*b.values.ravel()**2)/float(b.n)**2).reshape(b.values.shape)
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
	engine, sensor, emitters, trace_kw, bands, squares = _job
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

def render(engine, camera, emitters, n_batches, band_rows=None, seed=None, progress=None, processes=1, adaptive=False,
		**trace_kw):
	"""
	Render camera's image in n_batches batches, each traced in bands of band_rows pixel rows (None:
	the whole image at once).

	seed - None, or an integer: each (batch, band) trace is seeded with seed + its index, for
		reproducible renders (the same image whatever the number of processes).
	progress - None, or a function progress(batch_index, n_batches) called after each batch.
	processes - number of worker processes tracing batches in parallel (fork; Linux and macOS).
		Memory grows with it: each process traces one band at a time.
	adaptive - adaptive sampling: after PILOT batches of camera.spp samples per pixel, each batch
		gives each pixel a number of samples (a power of two, see camera.spp_map): half uniform, half
		in proportion to its estimated relative error (noise over brightness, from the samples of the
		earlier batches, smoothed over 3 x 3 pixels), with as many samples in all as camera.spp per
		pixel, at least one per pixel and at most 16 times camera.spp. Unbiased: each batch's allocation is fixed before it is traced and
		the image is the plain mean of the batches; the between-batch standard errors stay valid.
		Needs processes=1 (each batch depends on the earlier ones). Render.spp: the mean allocation.
	trace_kw - passed to backward_trace (nee, roulette, reps, accel, caustics, mode, ...); photons
		need mode='render'.
	Returns a Render.
	"""
	W, H = camera.resolution
	bands = [(0, H)] if band_rows is None else [(r, min(r + int(band_rows), H)) for r in range(0, H, int(band_rows))]
	seeds = _seeds(seed, n_batches*len(bands))
	jobs = [seeds[k*len(bands):(k + 1)*len(bands)] for k in range(n_batches)]
	sums = {}
	job = (engine, camera, emitters, trace_kw, bands, adaptive)
	with engine.fixed_scene(): # the scene compiled once for all the batches (backend='warp')
		if not adaptive:
			_add_batches(sums, _map(_camera_batch, jobs, processes, job), n_batches, progress)
			return Render(sums, n_batches, camera.spectral_grid)
		if processes not in (None, 1):
			raise ValueError('Adaptive sampling needs processes=1: each batch depends on the earlier ones')
		saved = camera.spp_map
		# per pixel: sum of the batch values, of (n - 1) times the within-batch sample variance, of n - 1, of n
		stats = [N.zeros((H, W)) for _ in range(4)]
		try:
			for k, sd in enumerate(jobs):
				camera.spp_map = None if k < PILOT else _allocation(stats, k, camera.spp)
				n = N.full((H, W), camera.spp) if camera.spp_map is None else camera.spp_map
				batch = next(_map(_camera_batch, [sd], 1, job))
				X, sq = batch['values'], batch.pop('sq')
				var = N.clip(n**2*sq - n*X**2, 0., None)/N.maximum(n - 1, 1) # the samples' variance (n**2 sq: their squares)
				stats[0] += X
				stats[1] += (n - 1)*var
				stats[2] += n - 1
				stats[3] += n
				_add_batches(sums, [batch], n_batches, None)
				if progress is not None:
					progress(k, n_batches)
		finally:
			camera.spp_map = saved
	r = Render(sums, n_batches, camera.spectral_grid)
	r.spp = stats[3]/n_batches
	return r

PILOT = 2 # batches of uniform sampling before adaptive sampling (render(adaptive=True))

def _box(a):
	"""3 x 3 box mean of an image (edges replicated)."""
	p = N.pad(a, 1, mode='edge')
	return sum(p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3))/9.

def _allocation(stats, K, spp):
	"""
	Samples per pixel for the next batch from the K earlier ones (stats, see render): powers of two,
	half of them uniform and half in proportion to the estimated relative error per sample,
	sigma/(mean + 5% of the image mean) (sigma from the samples within the batches, pooled, smoothed
	over 3 x 3 pixels; the uniform half bounds the loss where these estimates are poor), as many
	samples as spp per pixel in all, from 1 to 16*spp.
	"""
	s_x, s_var, s_dof, s_n = stats
	mu = _box(s_x/K)
	s2 = _box(s_var)/N.maximum(_box(s_dof), 1e-300)
	w = N.sqrt(s2)/(N.abs(mu) + .05*N.abs(mu).mean() + 1e-300)
	if not w.sum() > 0.:
		return N.full(mu.shape, spp, dtype=int)
	target = spp*(.5 + .5*w/w.mean())
	top = int(N.log2(16*spp))
	budget = spp*w.size
	def counts(log_f):
		e = N.clip(N.round(N.log2(N.maximum(target, 1e-300)) + log_f), 0, top)
		return 2**e.astype(int)
	lo, hi = -64., 64.
	for _ in range(60): # the largest scaling within the budget
		mid = .5*(lo + hi)
		if counts(mid).sum() <= budget:
			lo = mid
		else:
			hi = mid
	return counts(lo)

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
		return list(_map(_sensor_batch, _seeds(seed, n_batches), processes, (engine, sensor, emitters, trace_kw, None, False)))
