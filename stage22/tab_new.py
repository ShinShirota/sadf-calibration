"""SADF_stage22: tables for the rewritten paper (draft of 18 December 2026) from stored results of stages 18-21."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
T = ROOT + 'paper/tab/'; G = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6'}
def w(name, lines): open(T + name, 'w').write('\n'.join(lines) + '\n'); print(name, len(lines))
# --- application, 73 days
E = json.load(open(ROOT + 'stage47/sc/eval73.json')); L = [r'\begin{tabular}{llccccccc}', r'\toprule', r' & Training & \multicolumn{6}{c}{RMSE ($^\circ$C)} & Weight on \\', r'\cmidrule(lr){3-8}', r'Region & stations & Cal. & Full & Full-S & Cal.+Full & Cal.+Full-S & RK & Full-S \\', r'\midrule']
L2 = [r'\begin{tabular}{llcccc}', r'\toprule', r' & Training & Full-S & (Cal.+Full-S) & (Cal.+Full-S) & (Cal.+Full-S) \\', r'Region & stations & $-$ Full & $-$ (Cal.+Full) & $-$ Cal. & $-$ Full-S \\', r'\midrule']
for reg, nm in (('AL', 'Alabama'), ('CO', 'Colorado')):
    for i, k in enumerate(('5', '8', '0')):
        e = E[f'{reg}_k{k}']; r = e['rmse']; best = min(r[c] for c in r); f = lambda c: (r'\textbf{%.3f}' if abs(r[c] - best) < 5e-4 else '%.3f') % r[c]
        L.append(f"{nm if i == 0 else ''} & {k if k != '0' else 'all'} & " + ' & '.join(f(c) for c in ('J', 'F', 'Fs', 'J+F', 'J+Fs')) + f" & {e['rk']:.3f} & {min(e['w_new']):.2f}--{max(e['w_new']):.2f} \\\\")
        L2.append(f"{nm if i == 0 else ''} & {k if k != '0' else 'all'} & " + ' & '.join('$%+.3f$ ($%.3f$)' % tuple(e['d'][c]) for c in ('Fs-F', 'J+Fs - J+F', 'J+Fs - J', 'J+Fs - Fs')) + r' \\')
    if reg == 'AL': L.append(r'\midrule'); L2.append(r'\midrule')
w('new73.tex', L + [r'\bottomrule', r'\end{tabular}']); w('new73d.tex', L2 + [r'\bottomrule', r'\end{tabular}'])
# --- coverage
L = [r'\begin{tabular}{llccccc}', r'\toprule', r' & & \multicolumn{3}{c}{plug-in} & \multicolumn{2}{c}{with parameter uncertainty} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}', r'Region & Stations & Cal. & Full-S & mixture & Full-S & mixture \\', r'\midrule']
for reg, nm in (('AL', 'Alabama'), ('CO', 'Colorado')):
    o = json.load(open(f'{ROOT}stage20/coverage_{reg}.json'))
    for i, k in enumerate(('5', '8', '0')):
        L.append(f"{nm if i == 0 else ''} & {k if k != '0' else 'all'} & " + ' & '.join('%.1f (%.1f)' % (100 * o[k]['0.9'][a], 100 * o[k]['0.95'][a]) for a in ('J', 'Fs', 'mix', 'Fs_laplace', 'mix_laplace')) + r' \\')
    if reg == 'AL': L.append(r'\midrule')
pass  # coverage.tex is written by stage43/tab_cov.py (with the rescaled mixture)
# --- simulations: no calibration data, shared structure
L = [r'\begin{tabular}{lccccccccccc}', r'\toprule', r' & & \multicolumn{3}{c}{median $\hat\alpha_{\max}$} & \multicolumn{3}{c}{MSE / oracle} & \multicolumn{3}{c}{after rescaling} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}', r'Model & $\alpha_{\max}$ & $T=1$ & 5 & 20 & $T=1$ & 5 & 20 & $T=1$ & 5 & 20 \\', r'\midrule']
for l in G:
    o = json.load(open(f'{ROOT}stage21/nc_{l}.json')); R = o['res']; m = lambda T_, key, f=np.mean: f([q[key] for q in R[str(T_)]])
    L.append(f"{G[l]} & {o['true_amax']:.2f} & " + ' & '.join('%.2f' % m(t, 'amax', np.median) for t in (1, 5, 20)) + ' & ' + ' & '.join('%.2f' % m(t, 'mse') for t in (1, 5, 20)) + ' & ' + ' & '.join('%.2f' % m(t, 'mse_scaled') for t in (1, 5, 20)) + r' \\')
pass  # nocalT.tex is written by stage42/tab42.py (larger simulation)
# --- simulations: is J calibration data?
D = {'L1': ('G1', 'none'), 'L4': ('G3', 'none'), 'L6': ('G5', 'none'), 'L4J': ('G3', 'correlated with sources'), 'L6J': ('G5', 'correlated with sources'), 'L6Ji': ('G5', 'independent of sources')}
L = [r'\begin{tabular}{llccccc}', r'\toprule', r' & & & \multicolumn{2}{c}{rejection rate} & median $\hat d_J$ & median $\hat\alpha$ \\', r'\cmidrule(lr){4-5}', r'Sources & Bias field of $J$ & $d_J$ & $T=5$ & $T=20$ & ($T=20$) & under $H_0$ ($T=20$) \\', r'\midrule']
for l, (g, desc) in D.items():
    o = json.load(open(f'{ROOT}stage21/ts_{l}.json')); R = o['rows']
    L.append(f"{g} & {desc} & {o['true_dJ']:.3f} & " + ' & '.join('%.2f' % np.mean([q[t]['lr'] > 7.815 for q in R]) for t in ('5', '20')) + ' & %.3f & %.2f' % (np.median([q['20']['dJ'] for q in R]), np.median([q['20']['alpha0'] for q in R])) + r' \\')
    if l == 'L6': L.append(r'\midrule')
w('caltest.tex', L + [r'\bottomrule', r'\end{tabular}'])
# --- simulations: shared structure and the combination
S = json.load(open(ROOT + 'stage48/shared_sim_numbers.json')); print(list(S)[:40]); print(S['L1_m10'])
assert abs(S['H5_m20']['full'] - 1.43) < .01 and abs(S['H2_m20']['full'] - .90) < .01
HN = {'H5': r'$\lambda=0.3$', 'H2': r'$\lambda=0.5$', 'H3': 'bias SD varies', 'H4': 'step', 'H6': 'bumps'}
L = [r'\begin{tabular}{l' + 'cccc' * 3 + '}', r'\toprule', r' & \multicolumn{4}{c}{$m=10$} & \multicolumn{4}{c}{$m=20$} & \multicolumn{4}{c}{$m=50$} \\', r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}', 'Model' + ' & F & Fs & C+F & C+Fs' * 3 + r' \\', r'\midrule']
for l in list(G) + list(HN):
    row = (G.get(l) or HN[l])
    for m in (10, 20, 50):
        q = S.get(f'{l}_m{m}'); row += ' & --- & --- & --- & ---' if q is None else ' & %.2f & %.2f & %.2f & %.2f (%.2f)' % (q['full'], q['fs'], q['comb_paper'], q['comb_new'], q['w_new'])
    L.append(row + r' \\'); 
    if l == 'L3b': L.append(r'\midrule')
w('simshared.tex', L + [r'\bottomrule', r'\end{tabular}'])
L = [r'\begin{tabular}{lcc}', r'\toprule', r' & Alabama & Colorado \\', r'\midrule']
for a, b, c in (('Fusion of the three products, per day', '0.983 (0.95)', '1.838 (1.00)'), ('Fusion of the three products, shared structure', '0.953 (0.97)', '1.817 (1.00)'), ('Mean of the three products', '1.075 (0.87)', '3.146 (0.58)'), ('Mean of the three products, elevation-adjusted', '1.071 (0.88)', '1.880 (0.95)'), ('Best single product, elevation-adjusted', '1.103', '2.058'), ('', '', ''),
                ('Full with 5 stations', '1.021', '1.893'), ('Full with 8 stations', '0.974', '1.922'), ('Full with all training stations', '0.865 (1.00)', '1.781 (1.00)'), ('Calibration data alone, 5 stations', '1.205', '2.633'), ('Calibration data alone, 8 stations', '1.066', '2.251'), ('Calibration data alone, all training stations', '0.816 (0.98)', '1.735 (0.99)')):
    L.append(r'\midrule' if not a else f'{a} & {b} & {c} \\\\')
w('nostation.tex', L + [r'\bottomrule', r'\end{tabular}'])
