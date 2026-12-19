import numpy as N
from math import erf, sqrt

class Estimator(object):
	'''
	A class to automate a weighted Welford algorithm for batches of samples (rays).

	Each update() adds the result of one batch (its mean, an array of quantities) with a
	weight (its number of samples). The variance is that between batches, which is the right
	uncertainty whatever the correlations between the interactions of the rays within a batch:
	a batch mean of n samples has variance s2/n, s2 = M2/(B - 1) per sample (B batches), and the
	weighted mean of N samples in all has s2/N, with B - 1 degrees of freedom.

	The weights must not depend on the results: batches of sizes fixed in advance are fine, but
	sizes chosen from earlier batches (e.g. more rays where the interval was wide) bias the
	weighted mean. For those, use SequentialEstimator (weights fixed before each batch, from the
	plan), or equal weights here, update(values, 1): each batch's mean is unbiased whatever its
	size, and so is their plain mean (but the small batches then weigh as much as the large ones).

	Arguments:
	n_sigmas - width of the confidence interval in standard errors of a normal distribution.
		With student=True it sets the confidence level c = erf(n_sigmas/sqrt(2)) (3 -> 99.73%)
		and the interval uses the Student-t quantile of that level.
	relative_CI - get_CI() returns the interval divided by the mean.
	student - use the Student-t quantile, with n_eff - 1 degrees of freedom (n_eff: effective
		number of batches, or of samples after merge()), instead of n_sigmas. The intervals are
		then wider for few batches (x78.6 for 2 batches, x1.36 for 10 batches at 3 sigmas), and
		tend to the normal ones for many batches. False gives the former normal intervals.
	'''
	def __init__(self, n_sigmas=3., relative_CI=True, student=True):
		self.mean = N.array([0.])
		self.M2 = N.array([0.])
		self.n = 0.
		self.n2 = 0.
		self.batches = 0 # update() calls (merge() counts samples in n2 instead)
		self.n_sigmas = n_sigmas
		self.relative_CI = relative_CI
		self.student = student

	def update(self, values, num_samples):
		if N.ndim(num_samples) != 0:
			raise ValueError('num_samples: one weight per batch (see the class documentation)')
		self.batches += 1
		delta = values - self.mean
		self.n += num_samples
		if self.n == num_samples:
			self.mean = num_samples * delta / self.n
			self.M2 = num_samples * delta * (values - self.mean)
		else:
			self.mean += num_samples * delta / self.n
			self.M2 += num_samples * delta * (values - self.mean)
		self.n2 += num_samples**2.

	def merge(self, mean, M2, num_samples):
		'''
		Merge the statistics of a group of num_samples independent samples (rays or paths):
		their mean and M2 (sum of squared deviations from their mean), per quantity. Uses the
		parallel Welford formula (Chan et al.), so that a confidence interval is available from a
		single batch. The samples must be independent: with stratified sampling the interval is
		conservative (too wide), and with rare high contributions it may be underestimated.
		Do not mix merge() and update() on the same estimator.
		'''
		if self.batches:
			raise ValueError('Do not mix merge() and update() on the same estimator')
		mean = N.asarray(mean, dtype=float)
		M2 = N.asarray(M2, dtype=float)
		if num_samples <= 0:
			return
		n = self.n + num_samples
		delta = mean - self.mean
		self.mean = self.mean + delta*num_samples/n
		self.M2 = self.M2 + M2 + delta**2*self.n*num_samples/n
		self.n = n
		# Each sample has a unit weight: n2 counts them one by one.
		self.n2 += float(num_samples)

	def _factor(self, n_eff):
		if not self.student:
			return self.n_sigmas
		from scipy.stats import t
		c = erf(self.n_sigmas/sqrt(2.))
		return t.ppf(1. - (1. - c)/2., n_eff - 1.)

	def get_CI(self):
		# Returns the confidence interval value in relative terms if the self.relative_CI is True ie. divided by the current estimation value.
		if self.n == 0:
			return N.inf*N.ones(self.mean.shape)
		if self.batches:
			# batch means weighted by their sizes: variance of the mean M2/((B - 1) N), B - 1 degrees
			# of freedom (the former formula, M2/(N - n2/N)/n_eff, is the same for equal sizes but
			# far too wide for unequal ones)
			if self.batches < 2:
				return N.inf*N.ones(self.mean.shape)
			n_eff = float(self.batches)
			stdev = N.sqrt(self.M2/((self.batches - 1.)*self.n))
			CI = self._factor(n_eff)*stdev
		else:
			denom = (self.n-self.n2/self.n)
			if denom <= 0:
				return N.inf*N.ones(self.mean.shape)
			stdev = N.sqrt(self.M2/denom)
			n_eff = self.n**2/self.n2
			CI = self._factor(n_eff)*stdev/N.sqrt(n_eff)
		if self.relative_CI:
			CI = CI/self.mean
		CI[stdev==0.] = 0.
		return CI

class SequentialEstimator(object):
	'''
	Batches whose numbers of samples are planned from the earlier batches (e.g. more rays where the
	interval is wide), per quantity, with an unbiased final estimate.

	Weighting such batches by their numbers of samples (Estimator.update(values, n)) is biased:
	the sizes depend on the earlier results, so the weights do too. Here each batch's weight is
	fixed before the batch runs, from what is known then: weight() gives batch b the share
	n_b/(n_b + planned_after) of the weight not yet given out, and the last batch (planned_after
	= 0) takes all that is left, so that the weights sum to 1. Each batch mean is unbiased
	whatever its size, and each weight is known before its batch: the weighted sum is unbiased
	however often the plan changes. With a plan that holds, the weights are those of the sizes
	(the best ones); a plan that is not kept (fewer samples than planned) costs variance, never
	bias. The last batch must be declared as such (planned_after = 0) before it runs: stopping
	after seeing a batch and renormalising brings the bias back.

	Use, per batch: c = est.weight(n, planned_after); run the batch (n samples per quantity, or n
	for all); est.update(batch means).

	Uncertainty: variance of the estimate sum(c_b^2 s2/n_b), s2 per sample from the batches
	(sum n_b (x_b - m)^2/(B - 1), m their size-weighted mean), with B - 1 degrees of freedom.
	Until the last batch, mean and get_CI() use the weights given so far, renormalised (an
	interim reading, not unbiased).
	'''
	def __init__(self, n_sigmas=3., relative_CI=True, student=True):
		self.n_sigmas, self.relative_CI, self.student = n_sigmas, relative_CI, student
		self.given = 0. # weight given out so far, per quantity
		self.sum_cx = 0.
		self.sum_c2n = 0. # sum of c^2/n
		self.size = Estimator(n_sigmas, relative_CI, student) # size-weighted statistics, for s2
		self.batches = 0
		self.pending = None

	def weight(self, num_samples, planned_after):
		'''Weight of the next batch (to call before running it): num_samples in it, planned_after
		in the batches planned after it (0: this is the last), per quantity or for all.'''
		n = N.asarray(num_samples, dtype=float)
		after = N.asarray(planned_after, dtype=float)
		if N.any(n <= 0.) or N.any(after < 0.):
			raise ValueError('num_samples > 0 and planned_after >= 0')
		c = n/(n + after)*(1. - self.given)
		self.pending = (c, n)
		return c

	@property
	def complete(self):
		return N.allclose(self.given, 1.)

	def update(self, values):
		if self.pending is None:
			raise ValueError('weight() first, before running the batch')
		c, n = self.pending
		self.pending = None
		values = N.asarray(values, dtype=float)
		self.sum_cx = self.sum_cx + c*values
		self.sum_c2n = self.sum_c2n + c**2/n
		self.given = self.given + c
		# size-weighted Welford, per quantity (n may differ between quantities)
		s = self.size
		if self.batches == 0:
			s.n, s.mean, s.M2 = n*N.ones(values.shape), values.copy(), N.zeros(values.shape)
		else:
			total = s.n + n
			delta = values - s.mean
			s.mean = s.mean + delta*n/total
			s.M2 = s.M2 + n*delta*(values - s.mean)
			s.n = total
		self.batches += 1

	@property
	def mean(self):
		return self.sum_cx/N.where(N.asarray(self.given) > 0., self.given, 1.)

	def get_CI(self):
		m = self.mean
		if self.batches < 2:
			return N.inf*N.ones(N.shape(m))
		s2 = self.size.M2/(self.batches - 1.)
		var = s2*self.sum_c2n/N.asarray(self.given)**2
		CI = self.size._factor(float(self.batches))*N.sqrt(var)
		if self.relative_CI:
			CI = CI/m
		return N.where(var == 0., 0., CI)

def MCRT_to_CI(fun, target_CI, num_samples, n_sigmas=3., relative_CIs=True, *args, **kwargs):
	'''
	This function automates a Monte-Carlo simulation until a confidence interval is reached.
	:param fun: ray-tracing function
	:param num_samples: number of rays per iteration
	:param target_CI: targeted confidence interval
	:param n_sigmas: number of sigmas
	:param args: fun positional arguments
	:param kwargs: fun keyword arguments
	:return:
	'''
	estimator = Estimator(n_sigmas, relative_CIs)
	while (estimator.get_CI()>target_CI).any():
		samples = fun(num_rays=num_samples, *args, **kwargs)
		estimator.update(samples, num_samples=num_samples)
		print('Mean:', estimator.mean)
		print('CI:', estimator.get_CI(), '->', target_CI)
	print ('\n')
	return estimator

