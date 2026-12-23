"""SADF_stage51: summary and Table actual.tex (Appendix B): actual positions of the Alabama application."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, os, numpy as np
LAB = [('L1', 'BC1'), ('L2b', 'BC2'), ('L4', 'BC3'), ('L5', 'BC4'), ('L6', 'BC5'), ('L3b', 'BC6'), ('H5', r'$\lambda=0.3$'), ('H2', r'$\lambda=0.5$'), ('H3', 'bias SD varies'), ('H4', 'step'), ('H6', 'bumps')]; wf = lambda J, F: float(np.clip(-(J @ (F - J)) / max(((F - J) ** 2).sum(), 1e-300), 0, 1)); O = {}
L = [r'\begin{tabular}{lcccc}', r'\toprule', r'Model & F & Fs & C+Fs & $w^*$ \\', r'\midrule']
for l, n in LAB:
    R = json.load(open(f'{ROOT}stage51/l_AL_{l}.json'))['rows']; a, b, bs, cs = [np.array([r[k] for r in R]) for k in ('a', 'b', 'bs', 'cs')]; C = np.zeros(len(R)); W = []
    for g in range(0, len(R), 20): s = slice(g, g + 20); w = wf(np.concatenate([r['rJx'] for r in R[s]]), np.concatenate([r['rFs'] for r in R[s]])); W.append(w); C[s] = w * w * bs[s] + (1 - w) ** 2 * a[s] + 2 * w * (1 - w) * cs[s]
    A = a.mean(); ws = float(np.clip((A - cs.mean()) / (A + bs.mean() - 2 * cs.mean()), 0, 1)); best = ws ** 2 * bs.mean() + (1 - ws) ** 2 * A + 2 * ws * (1 - ws) * cs.mean(); o = O[l] = dict(n=len(R), F=b.mean() / A, Fs=bs.mean() / A, C=C.mean() / A, w=float(np.mean(W)), wbest=ws, best=best / A, wins=float((bs < b).mean()))
    L.append(f"{n} & {o['F']:.2f} & {o['Fs']:.2f} & {o['C']:.2f} ({o['w']:.2f}) & {ws:.2f} \\\\"); print(n, {k: round(v, 3) for k, v in o.items()})
    if l == 'L3b': L.append(r'\midrule')
open(ROOT + 'paper/tab/actual.tex', 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n'); json.dump(O, open(ROOT + 'stage51/actual_numbers.json', 'w'), indent=1)
g = [1 - o['Fs'] / o['F'] for o in O.values()]; print('gain', round(min(g), 3), round(max(g), 3), 'C-best', max(o['C'] - o['best'] for o in O.values()), 'C-min(Fs,1)', max(o['C'] - min(o['Fs'], 1) for o in O.values()))
