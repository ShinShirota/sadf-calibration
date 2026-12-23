"""SADF_stage22: tables miscal.tex (stages 23, 24), hedge.tex (stage 29) and confirm.tex (stage 26) of the draft of 19 December 2026, from stored results."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
T = ROOT + 'paper/tab/'
def w(name, L): open(T + name, 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n'); print(name, len(L))
G = {'L6': 'G5', 'L1': 'G1'}
L = [r'\begin{tabular}{lcccccccc}', r'\toprule', r' & & & \multicolumn{3}{c}{deviation is a bias of $J$} & \multicolumn{3}{c}{deviation is part of the truth} \\', r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}', r'Sources & $v$ & $d_J/(\alpha+v)$ & Restr. & Comb. & Unrestr. & Restr. & Comb. & Unrestr. \\', r'\midrule']
def r(f):
    o = json.load(open(f)); R = o['rows']; M = lambda k: np.mean([q[k] for q in R]); return o, [M(k) / M('oracle') for k in ('full', 'comb', 'nocal')]
for l in G:
    for i, v in enumerate((0.0, 0.1, 0.25, 0.5, 1.0)):
        o, a = r(f'{ROOT}stage23/mc_{l}_v{v}_r0.0.json'); b = a if v == 0 else r(f'{ROOT}stage24/mb_{l}_v{v}.json')[1]
        L.append(f"{G[l] if i == 0 else ''} & {v:g} & {o['true_dJ'] / (1 + v):.2f} & " + ' & '.join('%.2f' % x for x in a + b) + r' \\')
    if l == 'L6': L.append(r'\midrule')
pass  # miscal.tex is written by stage42/tab42.py (larger simulation)
L = [r'\begin{tabular}{lccccccccc}', r'\toprule', r' & & \multicolumn{3}{c}{deviation is a bias of $J$} & \multicolumn{3}{c}{deviation is part of the truth} & \multicolumn{2}{c}{excess of $\hat Z_H$} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}', r'Sources & $v$ & $\hat Z_U$ & $\hat Z_J$ & $\hat Z_H$ & $\hat Z_U$ & $\hat Z_J$ & $\hat Z_H$ & observed & $\hat\Delta^2/4$ \\', r'\midrule']
for l, g in (('L6', 'G5'), ('L1', 'G1')):
    for i, v in enumerate((0.1, 0.25, 0.5, 1.0)):
        R = json.load(open(f'{ROOT}stage29/hg_{l}_v{v}.json'))['rows']; M = lambda k: np.mean([q[k] for q in R])
        L.append(f"{g if i == 0 else ''} & {v:g} & " + ' & '.join('%.2f' % (M(k + '1') / M('o1')) for k in 'UJH') + ' & ' + ' & '.join('%.2f' % (M(k + '2') / M('o2')) for k in 'UJH') + ' & %.3f & %.3f' % (M('H2') - M('J2'), M('delta2') / 4) + r' \\')
    if l == 'L6': L.append(r'\midrule')
pass  # this table is not in the draft of 21 December 2026
E = json.load(open(ROOT + 'stage47/sc/confirm_eval.json')); L = [r'\begin{tabular}{llccccccc}', r'\toprule', r' & Training & \multicolumn{5}{c}{RMSE ($^\circ$C)} & \multicolumn{2}{c}{Difference in MSE (SE)} \\', r'\cmidrule(lr){3-7}\cmidrule(lr){8-9}', r'Region & stations & Cal. & Full & Full-S & Cal.+Full & Cal.+Full-S & Full-S $-$ Full & (Cal.+Full-S) $-$ Full-S \\', r'\midrule']
for reg, nm in (('AL', 'Alabama'), ('CO', 'Colorado')):
    for i, k in enumerate(('5', '8', '0')):
        e = E[f'{reg}_k{k}']; q = e['rmse']; b = min(q.values()); f = lambda c: (r'\textbf{%.3f}' if abs(q[c] - b) < 5e-4 else '%.3f') % q[c]
        L.append(f"{nm if i == 0 else ''} & {k if k != '0' else 'all'} & " + ' & '.join(f(c) for c in ('J', 'F', 'Fs', 'J+F', 'J+Fs')) + ' & $%+.3f$ ($%.3f$) & $%+.3f$ ($%.3f$)' % (*e['d']['Fs-F'], *e['d']['J+Fs - Fs']) + r' \\')
    if reg == 'AL': L.append(r'\midrule')
w('confirm.tex', L)
