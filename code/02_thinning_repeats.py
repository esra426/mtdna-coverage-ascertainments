#!/usr/bin/env python3
"""02 - Breakpoint-support count thinning of existing MitoDelta calls, 100 repeats.

For every FDR-significant call whose local breakpoint depth (deletion-supporting +
wild-type reads) is at least T, T reads are drawn without replacement
(hypergeometric) and the call is retained when at least two deletion-supporting
reads survive, which is MitoDelta's own detection threshold. This resamples
existing calls only; it cannot discover candidates that deeper sequencing
would have found. Writes data/thin100.json.
"""
import csv, json, math, collections, os
import numpy as np
from scipy import stats
import statsmodels.api as sm

_HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('MTDNA_DATA', os.path.join(_HERE, os.pardir, 'data')) + os.sep

pools = {(r['sample'], r['cluster']): dict(pd=int(r['pd']), depth=float(r['depth']),
         age=float(r['age'])) for r in csv.DictReader(open(D + 'fig_pools.csv'))}
sig = [r for r in csv.DictReader(open(D + 'ds50.tsv'), delimiter='\t')
       if float(r['q_value']) < 0.05]
rng = np.random.default_rng(11)
out = {}
for T in (100, 150, 200):
    elig = [r for r in sig if int(r['delread']) + int(r['wtread']) >= T]
    keys = sorted({(r['sample'], r['cluster']) for r in elig})
    da = [k for k in keys if k[1] == 'Dopaminergic_neuron']
    betas, ps = [], []
    for _ in range(100):
        cnt = collections.Counter()
        for r in elig:
            d, w = int(r['delread']), int(r['wtread'])
            if stats.hypergeom.rvs(d + w, d, T, random_state=int(rng.integers(1e9))) >= 2:
                cnt[(r['sample'], r['cluster'])] += 1
        if len(da) >= 8:
            X = np.array([[math.log10(pools[k]['depth']), pools[k]['age'], pools[k]['pd']]
                          for k in da])
            y = np.array([float(cnt[k]) for k in da])
            m = sm.OLS(y, sm.add_constant(X)).fit(cov_type='HC1')
            betas.append(m.params[3]); ps.append(m.pvalues[3])
    out[T] = dict(pools=len(keys), donors=len({k[0] for k in keys}),
                  da_pd=[sum(1 for k in da if pools[k]['pd'] == 1),
                         sum(1 for k in da if pools[k]['pd'] == 0)],
                  beta_med=round(float(np.median(betas)), 2),
                  beta_range=[round(float(np.min(betas)), 2), round(float(np.max(betas)), 2)],
                  p_med=round(float(np.median(ps)), 3),
                  p_range=[round(float(np.min(ps)), 4), round(float(np.max(ps)), 3)],
                  pct_sig=round(100 * float(np.mean(np.array(ps) < 0.05)), 0))
json.dump(out, open(D + 'thin100.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
