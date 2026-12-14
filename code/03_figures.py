#!/usr/bin/env python3
"""JHG Figure 1-2 (300 dpi PNG + PDF)."""
import csv, json, math, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from scipy import stats
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('MTDNA_DATA', os.path.join(_HERE, os.pardir, 'data')) + os.sep
O = os.environ.get('MTDNA_OUT', os.path.join(_HERE, os.pardir, 'figures')) + os.sep
M = os.environ.get('MTDNA_MS', os.path.join(_HERE, os.pardir, 'manuscript')) + os.sep



R = json.load(open(D + 'jhg_results.json'))
TH100 = json.load(open(D + 'thin100.json'))
NB = '\u2009'

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
                     'font.size': 7, 'axes.linewidth': 0.6, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.4, 'ytick.major.size': 2.4,
                     'legend.frameon': False, 'legend.fontsize': 6.5,
                     'savefig.dpi': 300, 'figure.dpi': 300})
PDc, CTc = '#B2182B', '#2166AC'
SHORT = {'Dopaminergic_neuron': 'DA', 'GABAergic_neuron': 'GABA', 'Glutamatergic_neuron': 'Glut',
         'Astrocyte': 'Astro', 'Microglia': 'Micro', 'Oligodendrocyte': 'Oligo',
         'OPC': 'OPC', 'VC': 'Vascular'}
CORD = ['Dopaminergic_neuron', 'GABAergic_neuron', 'Glutamatergic_neuron', 'Astrocyte',
        'Oligodendrocyte', 'OPC', 'Microglia', 'VC']


def panel(ax, letter, dx=-0.13, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# ---------------- data ----------------
pools = [dict(donor=r['donor'], pd=int(r['pd']), cluster=r['cluster'], depth=float(r['depth']),
              ncell=int(r['ncell']), avail=int(r['avail']), n_sig=float(r['n_sig']))
         for r in csv.DictReader(open(D + 'heatmap.csv'))]
calls = [r for r in csv.DictReader(open(D + 'ds50.tsv'), delimiter='\t')]
sig = [r for r in calls if float(r['q_value']) < 0.05]

# =========================================================================
# FIGURE 1
# =========================================================================
fig = plt.figure(figsize=(7.09, 6.3))
gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.25, 1],
                       width_ratios=[1.35, 1, 1], hspace=0.42, wspace=0.42,
                       left=0.085, right=0.975, top=0.94, bottom=0.075)

# --- (a) donor x cell-type depth heatmap ---
ax = fig.add_subplot(gs[0, 0:2])
dons = sorted({p['donor'] for p in pools}, key=lambda d: (-[p['pd'] for p in pools if p['donor'] == d][0], d))
M = np.full((len(dons), len(CORD)), np.nan)
lookup = {(p['donor'], p['cluster']): p for p in pools}
for i, d in enumerate(dons):
    for j, c in enumerate(CORD):
        if (d, c) in lookup:
            M[i, j] = math.log10(lookup[(d, c)]['depth'])
cmap = plt.get_cmap('viridis').copy()
cmap.set_bad('#DCDCDC')
im = ax.imshow(M, aspect='auto', cmap=cmap, norm=Normalize(0.5, 5.1), interpolation='nearest')
ax.set_xticks(range(len(CORD)))
ax.set_xticklabels([SHORT[c] for c in CORD], rotation=45, ha='right')
ax.set_yticks(range(len(dons)))
ax.set_yticklabels(dons, fontsize=4.6)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0)
npd = sum(1 for d in dons if [p['pd'] for p in pools if p['donor'] == d][0] == 1)
ax.set_xlim(-0.5, len(CORD) + 0.95)
for y0, n, col, lab in [(-0.5, npd, PDc, "Parkinson's"), (npd - 0.5, len(dons) - npd, CTc, 'Control')]:
    ax.add_patch(Rectangle((len(CORD) - 0.35, y0), 0.42, n, color=col, lw=0, clip_on=False))
    ax.text(len(CORD) + 0.32, y0 + n / 2, lab, rotation=90, va='center', ha='center',
            fontsize=6, color=col)
for lb, d in zip(ax.get_yticklabels(), dons):
    lb.set_color(PDc if [p['pd'] for p in pools if p['donor'] == d][0] == 1 else CTc)
cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.035)
cb.set_label('log$_{10}$ mitochondrial reads per pool', fontsize=6.5)
cb.ax.tick_params(labelsize=6)
cb.outline.set_linewidth(0.4)
ax.text(1.085, -0.055, 'grey = pool\nnot called', transform=ax.transAxes, fontsize=5.6,
        color='#666666', ha='center', va='top')
ax.set_title('Pooled input standardised to ≤50 nuclei; read depth spans 17 652-fold',
             fontsize=7, pad=4)
panel(ax, 'a', dx=-0.20, dy=1.10)

# --- (b) analysed nuclei vs depth ---
ax = fig.add_subplot(gs[0, 2])
nn = [p for p in pools if p['avail'] > 0]
ax.scatter([p['avail'] for p in nn], [p['depth'] for p in nn], s=7,
           c=[PDc if p['pd'] else CTc for p in nn], alpha=0.75, lw=0)
ax.axvline(50, color='#444444', ls='--', lw=0.7)
ax.text(43, 2.6e4, 'MitoDelta cap\n(50 nuclei)', fontsize=5.8, color='#444444', va='top', ha='right')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('Nuclei available in pool')
ax.set_ylabel('Mitochondrial reads per pool')
r = R['spearman_ncell_depth_nonneuronal']
ax.set_title(f'ρ = {r[0]} (P = {r[1]:.3f})\nanalysed nuclei vs depth', fontsize=6.6, pad=3)
clean(ax); panel(ax, 'b', dx=-0.30)

# --- (c) depth vs significant calls ---
ax = fig.add_subplot(gs[1, 0])
for g, col, lab in ((1, PDc, 'PD'), (0, CTc, 'Control')):
    s = [p for p in pools if p['pd'] == g]
    ax.scatter([p['depth'] for p in s], [p['n_sig'] for p in s], s=7, c=col, alpha=0.75, lw=0, label=lab)
x = np.array([p['depth'] for p in pools]); y = np.array([p['n_sig'] for p in pools])
b = np.polyfit(np.log10(x), y, 1)
xs = np.logspace(np.log10(x.min()), np.log10(x.max()), 50)
ax.plot(xs, np.polyval(b, np.log10(xs)), color='#222222', lw=0.9)
ax.set_xscale('log')
ax.set_xlabel('Mitochondrial reads per pool')
ax.set_ylabel('FDR-significant deletion calls')
rr = R['spearman_depth_nsig']; ci = R['spearman_depth_nsig_bootCI']; wd = R['within_donor_rho']
ax.set_title(f'ρ = {rr[0]} (donor-cluster 95% CI {ci[0]}–{ci[1]})\nwithin-donor ρ = {wd["median"]}, '
             f'{wd["pos"]}/{wd["n"]} donors positive', fontsize=6.4, pad=3)
ax.legend(loc='upper left', handletextpad=0.3, borderaxespad=0.2)
clean(ax); panel(ax, 'c')

# --- (d) normalisation does not remove it ---
ax = fig.add_subplot(gs[1, 1])
per1k = y / x * 1000
ax.scatter(x, per1k, s=7, c=[PDc if p['pd'] else CTc for p in pools], alpha=0.75, lw=0)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('Mitochondrial reads per pool')
ax.set_ylabel('Calls per 1 000 reads')
r2 = R['spearman_depth_per1k']
ax.set_title(f'Depth normalisation inverts the\nassociation: ρ = {r2[0]}', fontsize=6.6, pad=3)
clean(ax); panel(ax, 'd')

# --- (e) reads per nucleus ---
ax = fig.add_subplot(gs[1, 2])
rpn = np.array([p['depth'] / p['ncell'] for p in nn])
bins = np.logspace(np.log10(rpn.min()), np.log10(rpn.max()), 22)
ax.hist(rpn[[p['pd'] == 1 for p in nn]], bins=bins, color=PDc, alpha=0.65, lw=0, label='PD')
ax.hist(rpn[[p['pd'] == 0 for p in nn]], bins=bins, color=CTc, alpha=0.65, lw=0, label='Control')
ax.set_xscale('log')
ax.set_xlabel('Reads per counted nucleus (141 non-neuronal pools)')
ax.set_ylabel('Pools')
dpn = R['depth_per_nucleus_nonneuronal']
ax.set_title('0.12 to 990 reads per nucleus (8\u2009253-fold)', fontsize=6.8, pad=6)
ax.legend(loc='upper right', handletextpad=0.4)
clean(ax); panel(ax, 'e', dx=-0.30, dy=1.13)

fig.savefig(O + 'Figure1.png', bbox_inches='tight')
fig.savefig(O + 'Figure1.pdf', bbox_inches='tight')
plt.close(fig)

# =========================================================================
# FIGURE 2
# =========================================================================
fig = plt.figure(figsize=(7.09, 5.9))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.34,
                       left=0.09, right=0.97, top=0.93, bottom=0.085)

# --- (a) local coverage determines the reported fraction ---
ax = fig.add_subplot(gs[0, 0])
td = np.array([float(r['total_depth']) for r in sig])
hf = np.array([float(r['heteroplasmy']) for r in sig])
ax.scatter(td, hf, s=4, c='#777777', alpha=0.45, lw=0)
xs = np.logspace(np.log10(td.min()), np.log10(td.max()), 200)
ax.plot(xs, 200 / xs, color='#B2182B', lw=1.0, ls='--')
ax.text(4.5, 62, 'detection floor\n(2 reads / local depth)', fontsize=5.8, color='#B2182B')
cd = R['common_deletion']
ax.scatter([c['total'] for c in cd], [c['frac'] for c in cd], s=26, facecolor='none',
           edgecolor='#1B7837', lw=1.0, zorder=5)
for c in cd[:3]:
    ax.annotate(f"{SHORT[c['cluster']]} ({'PD' if c['pt']=='pd' else 'control'}) "
                f"{c['delread']}/{c['total']}", (c['total'], c['frac']), textcoords='offset points',
                xytext=(7, 3), fontsize=5.4, color='#1B7837')
ax.set_xscale('log'); ax.set_ylim(0, 105)
ax.set_xlabel('Local breakpoint read depth (deletion + wild-type reads)')
ax.set_ylabel('Reported deletion read fraction (%)')
sf = R['spearman_localdepth_fraction']
ax.set_title(f'Fraction is strongly inversely related to local coverage\n'
             f'(ρ = {sf[0]}, P < 10$^{{-300}}$); green, canonical common deletion', fontsize=6.4, pad=3)
clean(ax); panel(ax, 'a')

# --- (b) fraction by local coverage bin ---
ax = fig.add_subplot(gs[0, 1])
bins = [(0, 10, '<10'), (10, 20, '10-20'), (20, 50, '20-50'), (50, 1e12, '>=50')]
data, labs, ns = [], [], []
for lo, hi, lab in bins:
    m = (td >= lo) & (td < hi)
    data.append(hf[m]); labs.append(lab); ns.append(int(m.sum()))
bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True,
                medianprops=dict(color='#B2182B', lw=1.3),
                boxprops=dict(facecolor='#E8E8E8', lw=0.6),
                whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
for i, (d, n) in enumerate(zip(data, ns), 1):
    x = np.random.default_rng(3).normal(i, 0.07, len(d))
    ax.scatter(x, d, s=2.2, c='#555555', alpha=0.35, lw=0, zorder=3)
    ax.text(i, 92, f'n = {n}', fontsize=6, ha='center')
    ax.text(i, 86, f'{np.median(d):.0f}%', fontsize=6, ha='center', color='#B2182B')
ax.set_xticklabels(labs)
ax.set_ylim(0, 100)
ax.set_xlabel('Local breakpoint read depth (reads)')
ax.set_ylabel('Reported deletion read fraction (%)')
ax.set_title('Median fraction falls monotonically as coverage rises;\n54% of significant calls '
             'rest on fewer than 50 local reads', fontsize=6.4, pad=3)
clean(ax); panel(ax, 'b')

# --- (c) count models ---
ax = fig.add_subplot(gs[1, 0])
cm = R['count_models']
names = [('poisson_offset', 'Poisson\nlog-depth offset'),
         ('negbin_offset', 'Negative binomial\nlog-depth offset'),
         ('negbin_covariate', 'Negative binomial\nlog-depth covariate')]
ys = np.arange(len(names))[::-1]
for (k, lab), yy in zip(names, ys):
    b = cm[k]['beta_pd']
    se = abs(b) / max(stats.norm.isf(cm[k]['p_cluster'] / 2), 1e-6) if cm[k]['p_cluster'] < 1 else abs(b)
    hi = b + 1.96 * se
    ax.errorbar(b, yy, xerr=1.96 * se, fmt='o', ms=4, color='#222222', lw=0.9, capsize=2)
    ax.text(0.22, yy, f"P = {cm[k]['p_cluster']:.3f}", fontsize=6.2, ha='left', va='center')
ax.axvline(0, color='#999999', lw=0.7)
ax.set_yticks(ys); ax.set_yticklabels([f"{l}\ndispersion {cm[k]['pearson_disp']}, AIC {cm[k]['aic']:.0f}"
                    for k, l in names], fontsize=6)
ax.set_xlabel('PD coefficient (log rate), donor-clustered 95% CI')
ax.set_xlim(-1.45, 0.95)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5])
ax.tick_params(axis='y', pad=1)
ax.set_ylim(-0.6, 2.75)
ax.set_title('The disease coefficient depends on how depth enters\nthe model',
             fontsize=6.4, pad=3)
clean(ax); panel(ax, 'c', dx=-0.33)

# --- (d) count-level thinning ---
ax = fig.add_subplot(gs[1, 1])
th = R['thinning']
ks = sorted(th, key=lambda k: int(k))
xs2 = np.arange(len(ks))
ax.bar(xs2 - 0.19, [th[k]['pools'] for k in ks], 0.36, color='#555555', label='Pools retained')
ax.bar(xs2 + 0.19, [th[k]['donors'] for k in ks], 0.36, color='#AAAAAA', label='Donors retained')
ax.axhline(227, color='#B2182B', ls='--', lw=0.7)
ax.text(-0.42, 231, 'all 227 pools / 29 donors', fontsize=5.8, color='#B2182B', ha='left')
for i, k in enumerate(ks):
    ax.text(i, th[k]['pools'] + 8, f"DA pools {TH100[k]['da_pd'][0]} PD / {TH100[k]['da_pd'][1]} control\n" + ('median P < 0.001' if TH100[k]['p_med'] < 0.001 else f"median P = {TH100[k]['p_med']:.2f}"),
            fontsize=5.6, ha='center', zorder=6)
ax.set_xticks(xs2); ax.set_xticklabels([f'{k} reads' for k in ks])
ax.set_xlabel('Local breakpoint depth matched by support-count thinning')
ax.set_ylabel('Units retained')
ax.set_ylim(0, 268)
ax.legend(loc='upper center', handletextpad=0.4, ncol=2, bbox_to_anchor=(0.55, 1.0))
ax.set_title('Matching coverage discards most of the data; what changes\nis which pools survive, not the estimate across repeats',
             fontsize=6.4, pad=3)
clean(ax); panel(ax, 'd')

fig.savefig(O + 'Figure2.png', bbox_inches='tight')
fig.savefig(O + 'Figure2.pdf', bbox_inches='tight')
plt.close(fig)
print('figures written')
