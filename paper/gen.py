"""Tables and figures for the SADF paper draft, generated from the saved simulation results."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np
sys.path.insert(0, ROOT + 'sim_core'); sys.path.insert(0, ROOT + 'sim_checks')
import sadf, sadf_lmc as lm, stage2, stage1c
import matplotlib; matplotlib.use('Agg'); import matplotlib.ticker; import matplotlib.pyplot as plt
S1, S2 = ROOT + 'sim_core/', ROOT + 'sim_checks/'
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'yellow': '#f2a600', 'ink': '#1f1f1f', 'grey': '#8a8a8a', 'grid': '#e6e6e6'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': C['grey'], 'axes.labelcolor': C['ink'], 'xtick.color': C['grey'], 'ytick.color': C['grey'],
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'serif'})
MAIN = ['L1', 'L2b', 'L4', 'L5', 'L6', 'L3b']; LAB = {l: f'BC{i+1}' for i, l in enumerate(MAIN)}
def rows(fn, law): return json.load(open(fn))['rows'][law]
def arr(R, k): return np.array([r[k] for r in R])
def ms(v): return v.mean(), v.std(ddof=1) / np.sqrt(len(v))
def f3(x): return f'{x:.3f}'
out = {}
# ---- Table 1: generating models
def cor_str(B):
    s = np.sqrt(np.diag(B)); R = B / np.outer(s, s); return f'({R[0,1]:.1f}, {R[0,2]:.1f}, {R[1,2]:.1f})'
L = [r'\begin{tabular}{llcc}', r'\toprule', r'Model & $(B_{11},B_{22},B_{33})$ & $(\rho_{12},\rho_{13},\rho_{23})$ & $\delta^*$ \\', r'\midrule']
for l in MAIN:
    B = stage2.LAWS[l][0][:3, :3]; L.append(f'{LAB[l]} & ({B[0,0]:.2f}, {B[1,1]:.2f}, {B[2,2]:.2f}) & {cor_str(B)} & {lm.dstar(B):.3f} \\\\')
L += [r'\bottomrule', r'\end{tabular}']; open('tab/models.tex', 'w').write('\n'.join(L))
# ---- Table 2: m=20 pooled over 3 designs
L = [r'\begin{tabular}{lcccccc}', r'\toprule', r'Model & Diag & Full & S1+cal & Oracle & Full/best & Full$-$best (SE) \\', r'\midrule']; out['t2'] = {}
for l in MAIN:
    R = sum([rows(S1 + f's2_A_m20_d{d}.json', l) for d in (1, 2, 3)], []); A = {k: arr(R, k) for k in ['M1', 'M4', '1+J', 'oracle']}
    best = min(['M1', '1+J'], key=lambda k: A[k].mean()); dm, ds = ms(A['M4'] - A[best])
    out['t2'][l] = {k: float(A[k].mean()) for k in A} | {'n': len(R), 'ratio': float(A['M4'].mean() / A[best].mean())}
    L.append(f"{LAB[l]} & {f3(A['M1'].mean())} & {f3(A['M4'].mean())} & {f3(A['1+J'].mean())} & {f3(A['oracle'].mean())} & {A['M4'].mean()/A[best].mean():.2f} & {dm:+.4f} ({ds:.4f}) \\\\")
L += [r'\bottomrule', r'\end{tabular}']; open('tab/main.tex', 'w').write('\n'.join(L))
# ---- Table 3: number of calibration points (design 1)
F = {10: S1 + 's2_B_m10_d1.json', 20: S1 + 's2_A_m20_d1.json', 50: S1 + 's2_B_m50_d1.json'}
L = [r'\begin{tabular}{l' + 'ccc' * 3 + '}', r'\toprule', r' & \multicolumn{3}{c}{Diag / Oracle} & \multicolumn{3}{c}{Full / Oracle} & \multicolumn{3}{c}{Full $>2\times$Oracle (\%)} \\',
     r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}', r'Model & $m{=}10$ & 20 & 50 & 10 & 20 & 50 & 10 & 20 & 50 \\', r'\midrule']; out['t3'] = {}
for l in MAIN:
    a, b, c = [], [], []
    for m in (10, 20, 50):
        R = rows(F[m], l); A = {k: arr(R, k) for k in ['M1', 'M4', 'oracle']}
        a.append(A['M1'].mean() / A['oracle'].mean()); b.append(A['M4'].mean() / A['oracle'].mean()); c.append(100 * (A['M4'] > 2 * A['oracle']).mean())
    out['t3'][l] = {'diag': a, 'full': b, 'fail': c}
    L.append(f'{LAB[l]} & ' + ' & '.join(f'{x:.2f}' for x in a + b) + ' & ' + ' & '.join(f'{x:.1f}' for x in c) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']; pass  # tab/mcal.tex is written by audit/tab_mcal.py
# ---- Table 4: violated assumptions (design 1, m=20)
VL = {'L6J': r'G5, calibration data biased', 'L4J': r'G3, calibration data biased', 'L6rb.1': r'G5, $r_b=0.1$', 'L6rb.6': r'G5, $r_b=0.6$'}
L = [r'\begin{tabular}{lcccccc}', r'\toprule', r'Scenario & Diag & Full & S1+cal & Oracle & Full/best & Full/Oracle \\', r'\midrule']; out['t4'] = {}
for l, nm in VL.items():
    R = rows(S1 + 's2_C_m20_d1.json', l); A = {k: arr(R, k) for k in ['M1', 'M4', '1+J', 'oracle']}; best = min(['M1', '1+J'], key=lambda k: A[k].mean())
    out['t4'][l] = {k: float(A[k].mean()) for k in A}
    L.append(f"{nm} & {f3(A['M1'].mean())} & {f3(A['M4'].mean())} & {f3(A['1+J'].mean())} & {f3(A['oracle'].mean())} & {A['M4'].mean()/A[best].mean():.2f} & {A['M4'].mean()/A['oracle'].mean():.2f} \\\\")
L += [r'\bottomrule', r'\end{tabular}']; open('tab/violate.tex', 'w').write('\n'.join(L))
# ---- Table 5: no calibration data (rank K-1 vs unrestricted), stage1c
d = json.load(open(S1 + 's1c_m20_d1.json'))['rows']
GD = {'G1': r'$B_{11}=0$, rank 2', 'G2': r'$B_{11}=0.05$, rank 3', 'G3': r'rank 2, all biased', 'G4': r'rank 3', 'G5': r'rank 3, strong'}
L = [r'\begin{tabular}{llcccccc}', r'\toprule', r' & & & \multicolumn{3}{c}{without calibration data} & \multicolumn{2}{c}{with calibration data} \\', r'\cmidrule(lr){4-6}\cmidrule(lr){7-8}',
     r'Model & & $\delta^*$ & Rank 2 & Full & Oracle & Full & Oracle \\', r'\midrule']; out['t5'] = {}
for g, nm in GD.items():
    R = d[g]; A = {k: arr(R, k) for k in ['rank 2, no cal', 'unrestricted, no cal', 'oracle (no cal)', 'unrestricted, cal', 'oracle (cal)']}; out['t5'][g] = {k: float(v.mean()) for k, v in A.items()}
    L.append(f"NC{g[1]} & {nm} & {lm.dstar(stage1c.GEN[g]):.3f} & " + ' & '.join(f3(v.mean()) for v in A.values()) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']; open('tab/nocal.tex', 'w').write('\n'.join(L))
# ---- Table 6: NUTS vs MAP
R = json.load(open(S2 + 'nuts_all.json')); NM = {'L1': 'BC1', 'L4': 'BC3', 'L6': 'BC5', 'L3b': 'BC6'}
L = [r'\begin{tabular}{lccccccc}', r'\toprule', r'Model & Data set & Diag & Full (MAP) & Full (posterior) & Oracle & $\max\hat R$ & min ESS \\', r'\midrule']
for r in R:
    rh = max(v['rhat_max'] for v in r['diag'].values()); es = min(v['ess_min'] for v in r['diag'].values())
    L.append(f"{NM[r['law']]} & {r['rep']+1} & {f3(r['M1'])} & {f3(r['MAP'])} & {f3(r['NUTS'])} & {f3(r['oracle'])} & {rh:.3f} & {es:.0f} \\\\")
L += [r'\bottomrule', r'\end{tabular}']; open('tab/nuts.tex', 'w').write('\n'.join(L))
dd = np.array([r['NUTS'] - r['MAP'] for r in R]); out['nuts'] = {'mean_diff': float(dd.mean()), 'se': float(dd.std(ddof=1) / np.sqrt(len(dd))), 'n_better': int((dd < 0).sum()), 'n': len(dd)}
# ---- failure diagnosis (ms.json)
mm = json.load(open(S2 + 'ms.json')); out['ms'] = {}
for l, Rr in mm.items():
    A = {k: arr(Rr, k) for k in ['mse_default', 'oracle', 'nll_default', 'nll_at_truth', 'nll_best']}; fail = A['mse_default'] > 2 * A['oracle']
    out['ms'][l] = {'n': len(Rr), 'fail': float(fail.mean()), 'gap_min': float((A['nll_at_truth'] - A['nll_default'])[fail].min()), 'gap_max': float((A['nll_at_truth'] - A['nll_default'])[fail].max()),
                    'above_truth': float(((A['nll_default'] - A['nll_at_truth']) > .5).mean()), 'ms_improve': float(((A['nll_default'] - A['nll_best']) > .5).mean())}
# ---- no-cal with different ranges (nc.json)
nc = json.load(open(S2 + 'nc.json')); out['nc'] = {l: float(arr(R, 'M4nc').mean() / arr(R, 'oracle_nc').mean()) for l, R in nc.items() if R}
# ---- Figure 1: design
su = sadf.Setup(1, 20); g = np.random.default_rng(1)
s1 = np.c_[g.uniform(0, .75, 100), g.uniform(0, 1, 100)]; s2 = np.c_[g.uniform(.25, 1, 100), g.uniform(0, 1, 100)]
fig, ax = plt.subplots(figsize=(3.6, 3.6))
for x in np.arange(0, 1, .1):
    for y in np.arange(.25, .75, .1): ax.add_patch(plt.Rectangle((x, y), .1, .1, fill=True, fc='#e9f8f4', ec=C['aqua'], lw=.8))
ax.scatter(*su.grid.T, s=4, c=C['grey'], marker='.', lw=0, label='prediction grid')
ax.scatter(*s1.T, s=14, facecolors='none', edgecolors=C['blue'], lw=.9, marker='o', label='source 1 (points)')
ax.scatter(*s2.T, s=16, c=C['orange'], marker='^', lw=0, label='source 2 (points)')
ax.scatter(*su.sj.T, s=60, c=C['ink'], marker='*', lw=0, label='calibration data')
ax.add_patch(plt.Rectangle((0, 0), 0, 0, fc='#e9f8f4', ec=C['aqua'], lw=.8, label='source 3 (cell averages)'))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.set_xlabel('$s_1$'); ax.set_ylabel('$s_2$')
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.16), ncol=2, frameon=False, fontsize=7.5, handletextpad=.3, columnspacing=1)
fig.savefig('fig/design.pdf', bbox_inches='tight'); plt.close(fig)
# ---- Figure 2: mechanism (two panels, shared model axis)
R20 = {l: sum([rows(S1 + f's2_A_m20_d{d}.json', l) for d in (1, 2, 3)], []) for l in MAIN}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
ypos = np.arange(len(MAIN))[::-1]
for y, l in zip(ypos, MAIN):
    t = arr(R20[l], 'tJ_M1'); q = np.quantile(t, [.25, .5, .75])
    axs[0].plot(q[[0, 2]], [y, y], c=C['blue'], lw=2, solid_capstyle='round'); axs[0].plot(q[1], y, 'o', c=C['blue'], ms=5)
axs[0].axvline(.3, c=C['grey'], lw=1, ls='--'); axs[0].text(.31, ypos[-1] - .45, 'true $\\tau_J=0.3$', color=C['ink'], fontsize=7.5, va='center')
axs[0].set_yticks(ypos); axs[0].set_yticklabels([LAB[l] for l in MAIN]); axs[0].set_xlabel(r'$\hat\tau_J$ under the diagonal model')
axs[0].set_title('(a) calibration error SD absorbs the mismatch', fontsize=8.5, loc='left', color=C['ink'])
for y, l in zip(ypos, MAIN):
    for k, col, mk, off in [('M1', C['orange'], 's', .12), ('M4', C['blue'], 'o', -.12)]:
        rr = arr(R20[l], k) / arr(R20[l], 'oracle'); q = np.quantile(rr, [.25, .5, .75])
        axs[1].plot(q[[0, 2]], [y + off] * 2, c=col, lw=2, solid_capstyle='round'); axs[1].plot(q[1], y + off, mk, c=col, ms=5)
axs[1].axvline(1, c=C['grey'], lw=1, ls='--'); axs[1].set_yticks(ypos); axs[1].set_yticklabels([LAB[l] for l in MAIN]); axs[1].set_xscale('log')
axs[1].set_xticks([1, 2, 4, 8]); axs[1].set_xticklabels(['1', '2', '4', '8']); axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axs[1].set_xlim(.85, 9); axs[1].set_xlabel('MSE / oracle MSE (per data set)')
axs[1].text(axs[1].get_xlim()[1], ypos[-1] + .12, 'diagonal $B$', color=C['ink'], fontsize=7.5, ha='right', va='center')
axs[1].plot([], [], 's', c=C['orange'], label='diagonal $B$'); axs[1].plot([], [], 'o', c=C['blue'], label='unrestricted $B$')
axs[1].texts[-1].remove(); axs[1].legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7.5)
axs[1].set_title('(b) loss relative to the oracle', fontsize=8.5, loc='left', color=C['ink'])
axs[0].set_ylim(ypos[-1] - .8, ypos[0] + .5); axs[1].set_ylim(ypos[-1] - .8, ypos[0] + .5)
for a in axs: a.grid(axis='x', color=C['grid'], lw=.6); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig/mechanism.pdf', bbox_inches='tight'); fig.savefig('fig/mechanism.png', dpi=160, bbox_inches='tight'); plt.close(fig)
json.dump(out, open('numbers.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['nuts', 'ms', 'nc']}, indent=1)); print({l: round(v['ratio'], 3) for l, v in out['t2'].items()})
