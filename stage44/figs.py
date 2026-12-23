"""SADF_stage44: two figures of paper A drawn from stored results.
  fig/miscal.pdf  - a deviating data set used as calibration data, under the two readings (stage42/mc_*.json, mb_*.json)
  fig/regions.pdf - the two regions of the application: stations, product cells and elevation (app data)
usage: python3 figs.py"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'yellow': '#f2a600', 'ink': '#1f1f1f', 'grey': '#8a8a8a', 'grid': '#e6e6e6'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': C['grey'], 'axes.labelcolor': C['ink'], 'xtick.color': C['grey'], 'ytick.color': C['grey'], 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'serif'})
FIG = ROOT + 'paper/fig/'; D = ROOT + 'stage42/'
# ---------------- deviating calibration data, two readings
V = (0.0, 0.1, 0.25, 0.5, 1.0); ST = {'full': ('fusion, $J$ as calibration data', C['blue'], 'o', '-'), 'comb': ('combination with $J$ alone', C['aqua'], 's', '--'), 'nocal': ('fusion, $J$ as a source', C['orange'], '^', '-'), 'jfield': ('fusion, predicting $X+u_J$', C['yellow'], 'D', '-')}
def ratios(f, ks): R = json.load(open(f))['rows']; M = lambda k: np.mean([q[k] for q in R]); return {k: M(k) / M('oracle') for k in ks}
S52 = ROOT + 'stage52/'; OX = json.load(open(S52 + 'oracle_x.json')); K3 = ('full', 'comb', 'nocal')
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), sharex=True, sharey=True)
A = [{**ratios(D + f'mc_L6_v{v}_r0.0.json', K3), 'jfield': np.mean([q['jfield_X'] for q in json.load(open(S52 + f'jf_L6_v{v}.json'))['rows']]) / OX[f'L6_{v}']} for v in V]; B = [ratios(S52 + f'jf_L6_v{v}.json', K3 + ('jfield',)) for v in V]
for j, (dat, ttl) in enumerate(((A, 'component is a bias of $J$'), (B, 'component is part of the truth'))):
    ax = axs[j]
    for k, (lab, col, mk, ls) in ST.items(): ax.plot(V, [d[k] for d in dat], ls, marker=mk, c=col, lw=1.4, ms=4.5, label=lab)
    ax.axhline(1, c=C['grey'], lw=1, ls='--'); ax.set_yscale('log'); ax.set_yticks([1, 1.5, 2, 2.5]); ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g')); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(f"({'ab'[j]}) {ttl}", fontsize=8.5, loc='left', color=C['ink']); ax.grid(axis='y', color=C['grid'], lw=.6); ax.set_axisbelow(True); ax.set_xticks(V); ax.set_xticklabels(['0', '0.1', '0.25', '0.5', '1'], fontsize=7.5)
    ax.set_xlabel('variance $v$ of the component specific to $J$')
axs[0].set_ylabel('MSE / oracle MSE')
axs[0].set_ylim(.93, 2.8); h, lb = axs[0].get_legend_handles_labels(); fig.legend(h, lb, loc='lower center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.1))
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(FIG + 'miscal.pdf', bbox_inches='tight'); fig.savefig(ROOT + 'stage44/miscal.png', dpi=150, bbox_inches='tight'); plt.close(fig)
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
