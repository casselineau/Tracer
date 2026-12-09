import numpy as N
from math import erf, sqrt

class Estimator(object):
	'''
	A class to automate a weighted Welford algorithm for batches of samples (rays).

	Each update() adds the result of one batch (its mean, an array of quantities) with a
	weight (its number of samples). The variance is that between batches, which is the right
	uncertainty whatever the correlations between the interactions of the rays within a batch.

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
		self.n_sigmas = n_sigmas
		self.relative_CI = relative_CI
		self.student = student

	def update(self, values, num_samples):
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

