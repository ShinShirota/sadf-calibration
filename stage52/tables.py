"""SADF_stage52: tables miscal.tex, new73.tex, new73d.tex, confirm.tex of the draft of 23 December 2026 (after the audit), from stored results."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
T = ROOT + 'paper/tab/'; J = lambda f: json.load(open(f)); E = J(ROOT + 'stage52/extra_eval.json'); RK = J(ROOT + 'stage47/sc/eval73.json'); OX = J(ROOT + 'stage52/oracle_x.json')
def save(n, L): open(T + n + '.tex', 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
# --- a deviating data set
L = [r'\begin{tabular}{lcccccccccc}', r'\toprule', r' & & & \multicolumn{4}{c}{deviation is a bias of $J$} & \multicolumn{4}{c}{deviation is part of the truth} \\', r'\cmidrule(lr){4-7}\cmidrule(lr){8-11}', r'Sources & $v$ & $d_J/(\alpha+v)$ & $J$ cal. & Comb. & $J$ source & $J$ field & $J$ cal. & Comb. & $J$ source & $J$ field \\', r'\midrule']
for l, g in (('L6', 'BC5'), ('L1', 'BC1')):
    for i, v in enumerate((0.0, .1, .25, .5, 1.0)):
        o = J(f'{ROOT}stage42/mc_{l}_v{v}_r0.0.json'); q = J(f'{ROOT}stage52/jf_{l}_v{v}.json')['rows']; r = lambda R, k: np.mean([x[k] for x in R]) / np.mean([x['oracle'] for x in R]); a = [r(o['rows'], k) for k in ('full', 'comb', 'nocal')] + [np.mean([x['jfield_X'] for x in q]) / OX[f'{l}_{v}']]; b = [r(q, k) for k in ('full', 'comb', 'nocal', 'jfield')]
        L.append(f"{g if i == 0 else ''} & {v:g} & {o['true_dJ'] / (1 + v):.2f} & " + ' & '.join('%.2f' % x for x in a + b) + r' \\')
    if l == 'L6': L.append(r'\midrule')
save('miscal', L)
# --- application
REG = (('AL', 'Alabama'), ('CO', 'Colorado')); K = ((5, '5'), (8, '8'), (0, 'all')); C = ('J', 'F', 'Fs', 'sf', 'CF', 'CFs', 'Csf'); rng = lambda w: '%.2f--%.2f' % tuple(w); d = lambda q: f"${q['d']:+.3f}$ (${q['se']:.3f}$)"
def body(SET, tail, extra=()):
    L = []
    for t, n in REG:
        for i, (k, s) in enumerate(K):
            o = E[f'{SET}_{t}_k{k}']; v = [o['rmse'][c] for c in C] + [RK[f'{t}_k{k}'][e] for e in extra]; m = min(round(x, 3) for x in v); L.append(f"{n if i == 0 else ''} & {s} & " + ' & '.join((r'\textbf{%.3f}' if round(x, 3) == m else '%.3f') % x for x in v) + ''.join(' & ' + x for x in tail(o)) + r' \\')
        if t == 'AL': L.append(r'\midrule')
    return L
H = r'Region & stations & Cal. & Full & Full-S & $J$ field & Full & Full-S & $J$ field'
save('new73', [r'\begin{tabular}{llcccccccccc}', r'\toprule', r' & Training & \multicolumn{4}{c}{alone} & \multicolumn{3}{c}{combined with Cal.} & & \multicolumn{2}{c}{weight on} \\', r'\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){11-12}', H + r' & RK & Full-S & $J$ field \\', r'\midrule'] + body('main', lambda o: (rng(o['w']['Fs']), rng(o['w']['sf'])), ('rk',)))
save('confirm', [r'\begin{tabular}{llccccccccc}', r'\toprule', r' & Training & \multicolumn{4}{c}{alone} & \multicolumn{3}{c}{combined with Cal.} & \multicolumn{2}{c}{Difference in MSE (SE)} \\', r'\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}', H + r' & (a) & (b) \\', r'\midrule'] + body('confirm', lambda o: (d(o['d']['Fs-F']), d(o['d']['Csf-CFs']))))
L = [r'\begin{tabular}{llcccccc}', r'\toprule', r' & Training & Full-S & (Cal.+Full-S) & (Cal.+Full-S) & (Cal.+$J$ field) & (Cal.+$J$ field) & (Cal.+Diag-S) \\', r'Region & stations & $-$ Full & $-$ Cal. & $-$ (Cal.+Full) & $-$ Cal. & $-$ (Cal.+Full-S) & $-$ (Cal.+Full-S) \\', r'\midrule']
for t, n in REG:
    for i, (k, s) in enumerate(K): o = E[f'main_{t}_k{k}']['d']; L.append(f"{n if i == 0 else ''} & {s} & " + ' & '.join(d(o[q]) for q in ('Fs-F', 'CFs-J', 'CFs-CF', 'Csf-J', 'Csf-CFs', 'CDs-CFs')) + r' \\')
    if t == 'AL': L.append(r'\midrule')
save('new73d', L)
