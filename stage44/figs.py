"""SADF_stage44: three figures of paper A drawn from stored results.
  fig/nocal.pdf   - without calibration data: error relative to the oracle against the number of replicates, before and after rescaling (stage42/nc_*.json)
  fig/miscal.pdf  - a deviating data set used as calibration data, under the two readings (stage42/mc_*.json, mb_*.json)
  fig/regions.pdf - the two regions of the application: stations, product cells and elevation (app data)
usage: python3 figs.py"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'yellow': '#f2a600', 'ink': '#1f1f1f', 'grey': '#8a8a8a', 'grid': '#e6e6e6'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': C['grey'], 'axes.labelcolor': C['ink'], 'xtick.color': C['grey'], 'ytick.color': C['grey'], 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'serif'})
FIG = ROOT + 'paper/fig/'; D = ROOT + 'stage42/'
# ---------------- without calibration data
G = {'L1': 'BC1', 'L2b': 'BC2', 'L4': 'BC3', 'L5': 'BC4', 'L6': 'BC5', 'L3b': 'BC6'}; TS = (1, 5, 20); x = np.arange(3)
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True); shades = plt.cm.Blues(np.linspace(.35, .95, 6))
for ax, key, ttl in ((axs[0], 'num', r'(a) amplitude from $\hat\alpha_{\max}$'), (axs[1], 'num_scaled', '(b) after rescaling by the best constant')):
    for (l, nm), col in zip(G.items(), shades):
        R = json.load(open(D + f'nc_{l}.json'))['res']; y = [np.sum([q[key] for q in R[str(t)]]) / np.sum([q['den'] for q in R[str(t)]]) for t in TS]
        ax.plot(x, y, '-o', c=col, lw=1.4, ms=4); ax.annotate(nm, (x[-1], y[-1]), xytext=(5, 0), textcoords='offset points', va='center', fontsize=7, color=C['ink'])
    ax.axhline(1, c=C['grey'], lw=1, ls='--'); ax.set_xticks(x); ax.set_xticklabels([str(t) for t in TS]); ax.set_xlabel('number of replicates $T$'); ax.set_xlim(-.25, 2.55)
    ax.set_title(ttl, fontsize=8.5, loc='left', color=C['ink']); ax.grid(axis='y', color=C['grid'], lw=.6); ax.set_axisbelow(True)
axs[0].set_ylabel('MSE / oracle MSE'); axs[0].set_ylim(.95, 1.95)
# labels of panel (b) coincide at T = 20; write them once
for t_ in list(axs[1].texts): t_.remove()
axs[1].annotate('BC1–BC6', (x[-1], 1.01), xytext=(5, 0), textcoords='offset points', va='center', fontsize=7, color=C['ink'])
fig.tight_layout(); fig.savefig(FIG + 'nocal.pdf', bbox_inches='tight'); fig.savefig(ROOT + 'stage44/nocal.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# ---------------- deviating calibration data, two readings
V = (0.0, 0.1, 0.25, 0.5, 1.0); ST = {'full': ('restricted ($J$ as calibration data)', C['blue'], 'o', '-'), 'comb': ('combination with $J$ alone', C['aqua'], 's', '--'), 'nocal': ('unrestricted ($J$ as a source)', C['orange'], '^', '-')}
def ratios(f):
    R = json.load(open(f))['rows']; M = lambda k: np.mean([q[k] for q in R]); return {k: M(k) / M('oracle') for k in ST}
fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True, sharey=True)
for i, (l, nm) in enumerate((('L6', 'BC5'), ('L1', 'BC1'))):
    A = [ratios(D + f'mc_{l}_v{v}_r0.0.json') for v in V]; B = [A[0]] + [ratios(D + f'mb_{l}_v{v}.json') for v in V[1:]]
    for j, (dat, ttl) in enumerate(((A, 'component is a bias of $J$'), (B, 'component is part of the truth'))):
        ax = axs[i, j]
        for k, (lab, col, mk, ls) in ST.items(): ax.plot(V, [d[k] for d in dat], ls, marker=mk, c=col, lw=1.4, ms=4.5, label=lab)
        ax.axhline(1, c=C['grey'], lw=1, ls='--'); ax.set_yscale('log'); ax.set_yticks([1, 1.5, 2, 3, 4]); ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g')); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"({'abcd'[2*i+j]}) {nm}: {ttl}", fontsize=8.5, loc='left', color=C['ink']); ax.grid(axis='y', color=C['grid'], lw=.6); ax.set_axisbelow(True); ax.set_xticks(V); ax.set_xticklabels(['0', '0.1', '0.25', '0.5', '1'], fontsize=7.5)
        if i == 1: ax.set_xlabel('variance $v$ of the component specific to $J$')
        if j == 0: ax.set_ylabel('MSE / oracle MSE')
axs[0, 0].set_ylim(.93, 4.2); h, lb = axs[0, 0].get_legend_handles_labels(); fig.legend(h, lb, loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.03))
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG + 'miscal.pdf', bbox_inches='tight'); fig.savefig(ROOT + 'stage44/miscal.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# ---------------- regions of the application
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.3)); MK = {'ERA5': ('s', C['blue'], 16), 'ERA5-Land': ('.', C['ink'], 14), 'MERRA-2': ('D', C['orange'], 22)}
for ax, dd, nm in ((axs[0], ROOT + 'app_alabama', 'Alabama, 2022'), (axs[1], ROOT + 'app_colorado', 'Colorado Plateau and southern Rockies, 2013')):
    sys.path.insert(0, dd)
    for m in ('cvday', 'realfit'): sys.modules.pop(m, None)
    import cvday
    ref, meta, P = cvday.load(); cells = P.drop_duplicates(['product', 'lat', 'lon']); sys.path.remove(dd)
    allp = pd.concat([cells[['lat', 'lon', 'dem']].rename(columns={'dem': 'e'}), meta[['lat', 'lon']].assign(e=meta.elev_m)]); sc = ax.tricontourf(allp.lon, allp.lat, allp.e, levels=10, cmap='Greys', alpha=.55)
    for pr, (mk, col, sz) in MK.items():
        c = cells[cells['product'] == pr]; ax.scatter(c.lon, c.lat, marker=mk, s=sz, facecolors='none' if mk != '.' else col, edgecolors=col, lw=.8, label=pr)
    ax.scatter(meta.lon, meta.lat, marker='*', s=70, c=C['aqua'], edgecolors=C['ink'], lw=.5, label='reference stations', zorder=5)
    ax.set_title(('(a) ' if ax is axs[0] else '(b) ') + nm, fontsize=8.5, loc='left', color=C['ink']); ax.set_xlabel('longitude'); ax.set_aspect(1 / np.cos(np.radians(allp.lat.mean())))
    cb = fig.colorbar(sc, ax=ax, orientation='horizontal', pad=.2, fraction=.05, aspect=30); cb.set_label('elevation (m)', fontsize=7.5); cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)
    print(nm, 'stations', len(meta), 'cells', cells.groupby('product').size().to_dict(), 'elevation range', int(allp.e.min()), int(allp.e.max()))
axs[0].set_ylabel('latitude'); h, lb = axs[0].get_legend_handles_labels(); fig.legend(h, lb, loc='lower center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.04))
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG + 'regions.pdf', bbox_inches='tight'); fig.savefig(ROOT + 'stage44/regions.png', dpi=150, bbox_inches='tight'); plt.close(fig)
