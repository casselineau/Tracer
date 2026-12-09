"""Scoring of the contributions of backward paths."""
import numpy as N

class Batch(object):
	"""
	Result of one backward trace (one batch), per sensor bin.

	Attributes:
	flux - estimated flux (W) per bin, shaped as the sensor bins.
	irradiance - flux divided by the bin areas (W/m2).
	mean, M2, n - flat per-bin statistics of the n independent samples (paths) of the batch,
		for ray_trace_utils.estimator.Estimator.merge(); mean equals flux (flattened).

	Use flux with Estimator.update(batch.flux.ravel(), batch.n) for between-batch statistics
	(the reference), or Estimator.merge(batch.mean, batch.M2, batch.n) to also use the
	statistics of the samples within each batch.
	"""
	def __init__(self, flux, bin_areas, mean, M2, n, shape):
		self.flux = flux.reshape(shape)
		self.irradiance = (flux/bin_areas).reshape(shape)
		self.mean = mean
		self.M2 = M2
		self.n = n

class Tally(object):
	"""
	Scoring buffer of one backward trace: one running total per sensor sample (path), so
	that the contributions of a path at several bounces are summed before any statistics.

	Arguments:
	bin_of_sample - bin index of each sample (sensor ray), 1D integer array of length N.
	n_bins - number of bins.
	"""
	def __init__(self, bin_of_sample, n_bins):
		self.bin_of_sample = N.asarray(bin_of_sample, dtype=int)
		self.n_bins = int(n_bins)
		self.totals = N.zeros(len(self.bin_of_sample))

	def score(self, sample_ids, contributions):
		"""Add contributions (W) to the paths sample_ids."""
		if len(sample_ids):
			self.totals += N.bincount(sample_ids, weights=contributions, minlength=len(self.totals))

	def batch(self, bin_areas, shape):
		"""
		Per-bin estimates of this batch. Each sample s gives, for each bin b, the independent
		value Y_sb = N*X_s if s is in b (0 otherwise), X_s being its path total: their mean over
		the N samples is the bin flux sum(X_s, s in b) and M2 = N**2*sum(X_s**2) - N*flux**2.
		"""
		n = len(self.totals)
		flux = N.bincount(self.bin_of_sample, weights=self.totals, minlength=self.n_bins)
		sq = N.bincount(self.bin_of_sample, weights=self.totals**2, minlength=self.n_bins)
		M2 = N.clip(n**2*sq - n*flux**2, 0., None)
		return Batch(flux, N.ravel(bin_areas), flux.copy(), M2, n, shape)
