# -*- coding: utf-8 -*-
"""
Is the convergence estimate a reliable stopping criterion, proxy by proxy?

Reproduces the stopping rule of ray_trace_utils.estimator.MCRT_to_CI: rays traced in batches of 1000;
after each batch, the standard deviation of the batch means (weighted Welford, equal batches), the
confidence interval n_sigmas*sd/sqrt(batches) relative to the mean (0 where sd = 0), and the run stops
when every monitored interval is <= the target. Also with the Student t quantile for the batch count at
the same nominal confidence ('t').

'stream': one long stream of independent 1000-ray batch means per (scene, strategy), traced in chunks
with new seeds until a trace-time budget is spent (batch means of every result, CPU time per ray).
'analyse': the stopping rule replayed on disjoint stretches of each stream (replicates). The reference
of each result is the inverse-variance pooled mean over all strategies (all unbiased). Per strategy and
rule: replicates, coverage (the stopping interval contains the reference; all monitored results
jointly, and the worst single result) against the nominal confidence, fraction of wrong stops (some
monitored result off by more than the target), median and 90th percentile time to stop, and the mean
time per correct stop (mean time / fraction of correct stops: restarting until a stop is correct).

Not collected by pytest. From the repository root:
	OMP_NUM_THREADS=1 python -m tests.proxy_coverage_benchmark stream <scene> <strategy> <budget s> <out dir>
	python -m tests.proxy_coverage_benchmark analyse <scene> <out dir>
"""
import os, sys, glob, json, time
import numpy as N
from scipy import stats as SS
from scipy.special import erf

from tests import proxy_bounce_benchmark as B

BATCH = 1000
CHUNK = 5000
RUNS = {'pipe': B.run_pipe, 'solar': B.run_solar, 'cavity': B.run_cavity}
STRATEGIES = ('mean', 'source', 'source-mean 0.1', 'exponent, current surface', 'exponent, current surface, pure',
	'exponent, path, pure', 'incident', 'one wavelength per ray')
SETS = { # monitored results: (selection, target relative CI)
	'totals': (lambda name, frac: ' nm' not in name and ' um' not in name, .02),
	'spectra': (lambda name, frac: (' nm' in name or ' um' in name) and frac > .01, .05)}

def fname(out, scene, strategy):
	return os.path.join(out, '%s__%s.npz' % (scene, strategy.replace(' ', '_').replace(',', '')))

def stream(scene, strategy, budget, out):
	os.makedirs(out, exist_ok=True)
	names, means, us, spent, i, maxr = None, [], [], 0., 0, 0.
	while spent < budget:
		res = RUNS[scene](strategy, n=CHUNK, seed=100000 + i, raw=True)
		if names is None:
			names = sorted(res['out'])
		means.append(N.array([res['out'][q].reshape(-1, BATCH).mean(axis=1) for q in names]))
		us.append(res['us'])
		maxr = max(maxr, res['max_ratio'])
		spent += res['us']*CHUNK*1e-6
		i += 1
		X = N.concatenate(means, axis=1)
		N.savez(fname(out, scene, strategy), names=N.array(names), X=X, us=N.array(us), max_ratio=maxr)
		print('%s %s %s chunk %i, %.0f/%.0f s traced, %.1f µs/ray' % (time.strftime('%H:%M:%S'), scene, strategy, i, spent, budget, res['us']), flush=True)

def stopping(X, us, ref, monitored, target, k, rule):
	"""Replicates of the stopping rule on disjoint stretches of the batch means X (M, nb)."""
	M, nb = X.shape
	p = erf(k/N.sqrt(2.))
	Xc = X - ref[:,None] # centred for accurate running sums
	S1 = N.concatenate((N.zeros((M, 1)), N.cumsum(Xc, axis=1)), axis=1)
	S2 = N.concatenate((N.zeros((M, 1)), N.cumsum(Xc**2, axis=1)), axis=1)
	ns = N.arange(2, nb + 1)
	if rule == 't':
		factor = SS.t.ppf(.5 + p/2., ns - 1)
	else:
		factor = N.full(len(ns), float(k))
	reps, s = [], 0
	mon = N.array(monitored)
	while s + 2 <= nb:
		n = ns[:nb - s - 1] # batch counts available from s
		s1 = S1[mon][:, s + n] - S1[mon][:, [s]]
		s2 = S2[mon][:, s + n] - S2[mon][:, [s]]
		dev = s1/n # mean - ref
		var = N.maximum(s2 - s1**2/n, 0.)/(n - 1)
		sd = N.sqrt(var)
		mean = ref[mon][:,None] + dev
		with N.errstate(divide='ignore', invalid='ignore'):
			ci = factor[:len(n)]*sd/N.sqrt(n)
			rel = ci/mean
		rel[sd == 0.] = 0. # as Estimator.get_CI
		done = ~(rel > target).any(axis=0) # NaN counts as converged, as in MCRT_to_CI
		if not done.any():
			break
		j = N.argmax(done)
		nstop = n[j]
		err = N.abs(dev[:, j])
		reps.append(dict(n=int(nstop), covered=(err <= ci[:, j]).tolist(), relerr=(err/N.abs(ref[mon])).tolist()))
		s += nstop
	return reps

def analyse(scene, out, exclude=()):
	"""exclude: strategies left out (e.g. one wavelength per ray when the polychromatic band tallies, trapezoids
	between grid points, do not end at the band edges, so that the two tally different quantities)."""
	data = {}
	for s in STRATEGIES:
		if s in exclude:
			continue
		f = fname(out, scene, s)
		if os.path.exists(f):
			d = N.load(f)
			data[s] = dict(names=list(d['names']), X=d['X'], us=float(N.mean(d['us'])), max_ratio=float(d['max_ratio']))
	names = data[next(iter(data))]['names']
	m = N.array([data[s]['X'].mean(axis=1) for s in data])
	v = N.array([data[s]['X'].var(axis=1, ddof=1)/data[s]['X'].shape[1] for s in data])
	w = 1./N.maximum(v, 1e-300)
	ref = (w*m).sum(axis=0)/w.sum(axis=0)
	z = (m - ref)/N.sqrt(v) # consistency of the strategies with the reference
	summary = dict(scene=scene, names=names, ref=ref.tolist(), strategies={})
	print('\n==== %s: reference (per source ray) and |z| of each strategy against it' % scene)
	for i, q in enumerate(names):
		print('  %-36s %.5f  max|z| %.1f' % (q, ref[i], N.nanmax(N.abs(z[:, i]))))
	for set_name, (sel, target) in SETS.items():
		mon = [i for i, q in enumerate(names) if sel(q, ref[i])]
		print('\n== %s, %s (%i results, target %.0f%%): coverage of the stopping interval and time to stop' % (scene, set_name, len(mon), 100*target))
		print('%-34s %-5s %5s %8s %8s %8s %9s %9s %9s %11s' % ('strategy', 'rule', 'reps', 'nominal', 'joint', 'worst', 'wrong', 'median s', 'p90 s', 's/correct'))
		for s, d in data.items():
			for k in (1, 2, 3):
				for rule in ('z', 't'):
					reps = stopping(d['X'], d['us'], ref, mon, target, k, rule)
					if not reps:
						continue
					cov = N.array([r['covered'] for r in reps])
					wrong = N.array([max(r['relerr']) > target for r in reps])
					t = N.array([r['n'] for r in reps])*BATCH*d['us']*1e-6
					row = dict(reps=len(reps), nominal=float(erf(k/N.sqrt(2.))), joint=float(cov.all(axis=1).mean()),
						worst=float(cov.mean(axis=0).min()), wrong=float(wrong.mean()), median=float(N.median(t)),
						p90=float(N.percentile(t, 90)), mean=float(t.mean()), min_batches=int(min(r['n'] for r in reps)),
						per_correct=float(t.mean()/max(1. - wrong.mean(), 1e-9)))
					summary['strategies'].setdefault(s, {}).setdefault(set_name, {})['%s%i' % (rule, k)] = row
					print('%-34s %-5s %5i %8.3f %8.3f %8.3f %9.3f %9.3g %9.3g %11.3g' % (s[:34], '%s%i' % (rule, k), row['reps'], row['nominal'],
						row['joint'], row['worst'], row['wrong'], row['median'], row['p90'], row['per_correct']))
	json.dump(summary, open(os.path.join(out, '%s%s_summary.json' % (scene, '_excl' if exclude else '')), 'w'))

if __name__ == '__main__':
	if sys.argv[1] == 'stream':
		stream(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5])
	else:
		analyse(sys.argv[2], sys.argv[3], tuple(sys.argv[4:]))
