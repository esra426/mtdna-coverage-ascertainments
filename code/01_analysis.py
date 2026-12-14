#!/usr/bin/env python3
# Primary statistical analyses and sensitivity analyses for the JHG study.
import csv, json, collections, math, re, statistics as st
import numpy as np
from scipy import stats
import statsmodels.api as sm
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('MTDNA_DATA', os.path.join(_HERE, os.pardir, 'data')) + os.sep
O = os.environ.get('MTDNA_OUT', os.path.join(_HERE, os.pardir, 'figures')) + os.sep
M = os.environ.get('MTDNA_MS', os.path.join(_HERE, os.pardir, 'manuscript')) + os.sep


rng = np.random.default_rng(7)
OUT = {}

# ---------- 1. Havuzlar ----------
pools = []
for r in csv.DictReader(open(D + 'fig_pools.csv')):
    pools.append(dict(sample=r['sample'], cluster=r['cluster'], pd=int(r['pd']),
                      depth=float(r['depth']), n_sig=float(r['n_sig']),
                      het=float(r['het']), per1k=float(r['per1k']),
                      age=float(r['age']), rin=float(r['rin']), pmi=float(r['pmi'])))
donors = sorted({p['sample'] for p in pools})
clusters = sorted({p['cluster'] for p in pools})
OUT['n_pools'] = len(pools); OUT['n_donors'] = len(donors); OUT['n_clusters'] = len(clusters)

have = {(p['sample'], p['cluster']) for p in pools}
missing = [(d, c) for d in donors for c in clusters if (d, c) not in have]
OUT['missing_pools'] = [f'{d}|{c}' for d, c in missing]

# ---------- 2. Analiz edilen cekirdek sayisi (ds50 = max 50) ----------
hl = collections.Counter()
for r in csv.DictReader(open(D + 'highlevel_annot.csv')):
    hl[(r['CELL_ID'].split('_')[0], r['IDENT'])] += 1
nrn = collections.Counter()
for r in csv.DictReader(open(D + 'neurons_annot.csv')):
    nrn[(r['donor'], r['IDENT'])] += 1
NMAP = {'Dopaminergic_neuron': ['neurons00', 'neurons01', 'neurons04'],
        'GABAergic_neuron': ['neurons03', 'neurons05'],
        'Glutamatergic_neuron': ['neurons02']}
GMAP = {'Astrocyte': 'Astro', 'Microglia': 'Micro', 'Oligodendrocyte': 'Oligo',
        'OPC': 'OPC', 'VC': 'VC'}
def dkey(s):
    return 's.' + re.sub(r'\D', '', s.split('_')[0]).zfill(4)
for p in pools:
    d, c = dkey(p['sample']), p['cluster']
    p['avail'] = hl[(d, GMAP[c])] if c in GMAP else -1     # notronal alt tip etiketleri eslesmiyor
    p['ncell'] = min(p['avail'], 50) if p['avail'] > 0 else -1
    p['at_cap'] = int(p['avail'] >= 50)
NN = [p for p in pools if p['avail'] > 0]
OUT['nuclei_dataset_total'] = int(sum(hl.values()))
OUT['nuclei_cap'] = 50
OUT['nuclei_upper_bound'] = 50 * len(pools)
OUT['nonneuronal'] = dict(n_pools=len(NN), at_cap=int(sum(p['at_cap'] for p in NN)),
                          avail_med=st.median([p['avail'] for p in NN]),
                          avail_min=min(p['avail'] for p in NN),
                          avail_max=max(p['avail'] for p in NN),
                          ncell_med=st.median([p['ncell'] for p in NN]))
dep_nn = np.array([p['depth'] for p in NN]); nc_nn = np.array([p['ncell'] for p in NN], float)
r_, p_ = stats.spearmanr(nc_nn, dep_nn); OUT['spearman_ncell_depth_nonneuronal'] = [round(r_, 3), p_]
dpn = dep_nn / nc_nn
OUT['depth_per_nucleus_nonneuronal'] = dict(min=round(dpn.min(), 1), med=round(float(np.median(dpn)), 1),
                                            max=round(dpn.max(), 1), fold=round(dpn.max() / dpn.min(), 1))
dep = np.array([p['depth'] for p in pools])
OUT['depth_range'] = [dep.min(), dep.max(), round(dep.max() / dep.min(), 1)]

# ---------- 3. Derinlik - cagri sayisi iliskisi ----------
ns = np.array([p['n_sig'] for p in pools])
rho, pv = stats.spearmanr(dep, ns); OUT['spearman_depth_nsig'] = [round(rho, 3), pv]
rho2, pv2 = stats.spearmanr(dep, [p['per1k'] for p in pools])
OUT['spearman_depth_per1k'] = [round(rho2, 3), pv2]

# donor cluster bootstrap CI
dmap = collections.defaultdict(list)
for i, p in enumerate(pools): dmap[p['sample']].append(i)
dl = list(dmap)
bs = []
for _ in range(2000):
    idx = []
    for d in rng.choice(dl, len(dl), replace=True): idx.extend(dmap[d])
    bs.append(stats.spearmanr(dep[idx], ns[idx])[0])
OUT['spearman_depth_nsig_bootCI'] = [round(np.percentile(bs, 2.5), 3), round(np.percentile(bs, 97.5), 3)]

# within-donor Spearman (donor-ici, between-donor karistiriciyi tamamen kaldirir)
wr = []
for d, idx in dmap.items():
    if len(idx) >= 5:
        rr = stats.spearmanr(dep[idx], ns[idx])[0]
        if not math.isnan(rr): wr.append(rr)
OUT['within_donor_rho'] = dict(n=len(wr), median=round(float(np.median(wr)), 3),
                               pos=int(sum(1 for x in wr if x > 0)),
                               wilcoxon_p=float(stats.wilcoxon(wr)[1]))

# ---------- 4. Yerel breakpoint coverage ----------
calls = [r for r in csv.DictReader(open(D + 'ds50.tsv'), delimiter='\t')]
sig = [r for r in calls if float(r['q_value']) < 0.05]
td = np.array([float(r['total_depth']) for r in sig])
het = np.array([float(r['heteroplasmy']) for r in sig])
OUT['n_calls_all'] = len(calls); OUT['n_calls_sig'] = len(sig)
OUT['local_depth'] = dict(min=int(td.min()), q1=float(np.percentile(td, 25)), med=float(np.median(td)),
                          q3=float(np.percentile(td, 75)), max=int(td.max()),
                          lt10=round(100 * float((td < 10).mean()), 1),
                          lt20=round(100 * float((td < 20).mean()), 1))
rh, ph = stats.spearmanr(td, het); OUT['spearman_localdepth_fraction'] = [round(rh, 3), ph]
# yuksek fraksiyonlu cagrilarin yerel derinligi
hi = td[het >= 20]
OUT['highfrac_localdepth'] = dict(n=int(len(hi)), med=float(np.median(hi)),
                                  pct_lt20=round(100 * float((hi < 20).mean()), 1))
# havuz derinligi ile yerel derinlik iliskisi
pd_depth = {(p['sample'], p['cluster']): p['depth'] for p in pools}
pl = np.array([pd_depth[(r['sample'], r['cluster'])] for r in sig])
OUT['spearman_pooldepth_localdepth'] = [round(stats.spearmanr(pl, td)[0], 3),
                                        float(stats.spearmanr(pl, td)[1])]

# ---------- 5. Hucre tipi bazinda PD-kontrol derinlik farki (BH) ----------
ct = {}
for c in clusters:
    a = [p['depth'] for p in pools if p['cluster'] == c and p['pd'] == 1]
    b = [p['depth'] for p in pools if p['cluster'] == c and p['pd'] == 0]
    u, pp = stats.mannwhitneyu(a, b)
    ct[c] = dict(n_pd=len(a), n_ct=len(b), med_pd=round(st.median(a), 1),
                 med_ct=round(st.median(b), 1), p=pp)
ps = [ct[c]['p'] for c in clusters]
order = np.argsort(ps); m = len(ps); adj = [0] * m; prev = 1
for k in range(m - 1, -1, -1):
    i = order[k]; prev = min(prev, ps[i] * m / (k + 1)); adj[i] = prev
for i, c in enumerate(clusters): ct[c]['q'] = adj[i]
OUT['depth_by_celltype'] = ct

# ---------- 6. Regresyon (donor-clustered) ----------
def fit(rows, y, xs, label):
    rows = [r for r in rows if not any(math.isnan(r[v]) for v in xs + [y])]
    X = sm.add_constant(np.array([[r[v] for v in xs] for r in rows], float))
    yy = np.array([r[y] for r in rows], float)
    g = np.array([r['sample'] for r in rows])
    m0 = sm.OLS(yy, X).fit()
    m1 = sm.OLS(yy, X).fit(cov_type='cluster', cov_kwds={'groups': g})
    res = {'n': len(rows), 'n_donor': len(set(g))}
    for j, v in enumerate(['const'] + xs):
        res[v] = dict(beta=round(m1.params[j], 3),
                      ci=[round(m1.conf_int()[j][0], 2), round(m1.conf_int()[j][1], 2)],
                      p_cluster=float(m1.pvalues[j]), p_naive=float(m0.pvalues[j]))
    return {label: res}

for p in pools:
    p['logdepth'] = math.log10(p['depth'])
    p['logcell'] = math.log10(p['ncell']) if p['ncell'] > 0 else float('nan')
    p['male'] = 0.0  # cinsiyet fig_pools'ta yok; asagida eklenecek
# cinsiyet bilgisi
sex = {}
for r in csv.DictReader(open(D + 'merged_burden.csv')):
    sex[r['sample']] = 1.0 if r['sex'] == 'male' else 0.0
for p in pools: p['male'] = sex.get(p['sample'], 0.0)

XS = ['logdepth', 'age', 'male', 'rin', 'pmi', 'pd']
MOD = {}
MOD.update(fit(pools, 'n_sig', XS, 'all_pools'))
for c in ['Dopaminergic_neuron', 'GABAergic_neuron', 'Glutamatergic_neuron']:
    MOD.update(fit([p for p in pools if p['cluster'] == c], 'n_sig', XS, c))
glia = [p for p in pools if p['cluster'] not in NMAP]
MOD.update(fit(glia, 'n_sig', XS, 'non_neuronal'))
MOD.update(fit([p for p in glia if p['ncell'] > 0], 'n_sig', ['logdepth', 'logcell', 'age', 'male', 'rin', 'pmi', 'pd'], 'non_neuronal_with_ncell'))
for c in clusters:
    MOD.update(fit([p for p in pools if p['cluster'] == c], 'n_sig', XS, 'ct_' + c))
OUT['models'] = MOD
OUT['nsig_by_celltype'] = {c: dict(
    med_pd=st.median([p['n_sig'] for p in pools if p['cluster'] == c and p['pd'] == 1]),
    med_ct=st.median([p['n_sig'] for p in pools if p['cluster'] == c and p['pd'] == 0]),
    med_all=st.median([p['n_sig'] for p in pools if p['cluster'] == c])) for c in clusters}

# ---------- 7. Sayim modelleri ----------
rows = [p for p in pools if not any(math.isnan(p[v]) for v in ['age', 'rin', 'pmi'])]
yy = np.array([p['n_sig'] for p in rows])
off = np.log(np.array([p['depth'] for p in rows]))
g = np.array([p['sample'] for p in rows])
base = np.array([[p['age'], p['male'], p['pd'], 1.0 if p['cluster'] == 'Dopaminergic_neuron' else 0.0]
                 for p in rows])
Xo = sm.add_constant(base)
Xc = sm.add_constant(np.column_stack([base, off / math.log(10)]))
cm = {}
for nm, fam, X, offs in [('poisson_offset', sm.families.Poisson(), Xo, off),
                         ('negbin_offset', sm.families.NegativeBinomial(alpha=1.0), Xo, off),
                         ('negbin_covariate', sm.families.NegativeBinomial(alpha=1.0), Xc, None)]:
    mm = sm.GLM(yy, X, family=fam, offset=offs).fit()
    mc = sm.GLM(yy, X, family=fam, offset=offs).fit(cov_type='cluster', cov_kwds={'groups': g})
    disp = float(np.sum(mm.resid_pearson ** 2) / mm.df_resid)
    cm[nm] = dict(beta_pd=round(mm.params[3], 3), p_naive=float(mm.pvalues[3]),
                  p_cluster=float(mc.pvalues[3]), aic=round(mm.aic, 1),
                  pearson_disp=round(disp, 2), df_resid=int(mm.df_resid))
OUT['count_models'] = cm

# ---------- 8. Sayim duzeyinde inceltme (read-level DEGIL) ----------
thin = {}
for T in (100, 150, 200):
    kept = collections.Counter(); sel = []
    for r in sig:
        dr, wt = int(r['delread']), int(r['wtread']); tot = dr + wt
        if tot < T: continue
        k = int(stats.hypergeom.rvs(tot, dr, T, random_state=int(rng.integers(1e6))))
        if k >= 2: sel.append((r['sample'], r['cluster']))
        kept[(r['sample'], r['cluster'])] += 1
    cnt = collections.Counter(sel)
    pk = [p for p in pools if (p['sample'], p['cluster']) in kept]
    for p in pk: p['thin'] = float(cnt[(p['sample'], p['cluster'])])
    thin[T] = dict(pools=len(pk), donors=len({p['sample'] for p in pk}),
                   calls=sum(cnt.values()),
                   da=[len([p for p in pk if p['cluster'] == 'Dopaminergic_neuron' and p['pd'] == 1]),
                       len([p for p in pk if p['cluster'] == 'Dopaminergic_neuron' and p['pd'] == 0])])
    f = fit([p for p in pk if p['cluster'] == 'Dopaminergic_neuron'], 'thin',
            ['logdepth', 'age', 'pd'], 'x')['x']
    thin[T]['da_pd_beta'] = f['pd']['beta']; thin[T]['da_pd_p'] = f['pd']['p_cluster']
OUT['thinning'] = thin

# ---------- 9. Common deletion ----------
cd = []
for r in sig:
    b5, b3 = int(r['break5']), int(r['break3'])
    if abs(b5 - 8469) <= 10 and abs(b3 - 13447) <= 10:
        cd.append(dict(sample=r['sample'], cluster=r['cluster'], pt=r['pt'],
                       b5=b5, b3=b3, delread=int(r['delread']), wtread=int(r['wtread']),
                       total=int(r['total_depth']), frac=round(float(r['heteroplasmy']), 1),
                       q=float(r['q_value'])))
OUT['common_deletion'] = sorted(cd, key=lambda x: -x['frac'])

# ---------- 10. Isı haritası matrisi ----------
with open(D + 'heatmap.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['donor', 'pd', 'cluster', 'depth', 'ncell', 'avail', 'n_sig'])
    for p in sorted(pools, key=lambda x: (-x['pd'], x['sample'])):
        w.writerow([p['sample'], p['pd'], p['cluster'], int(p['depth']), p['ncell'], p['avail'], int(p['n_sig'])])

json.dump(OUT, open(D + 'jhg_results.json', 'w'), indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str)[:7000])
