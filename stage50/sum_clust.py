"""SADF_stage50: summary of c_*.json: MSE relative to the calibration data alone, inside and outside the part with calibration points; weights shared within groups of 20."""
import json, os, numpy as np
LAB = [('L1', 'BC1'), ('L2b', 'BC2'), ('L4', 'BC3'), ('L5', 'BC4'), ('L6', 'BC5'), ('L3b', 'BC6'), ('H5', 'lam .3'), ('H2', 'lam .5'), ('H3', 'bias SD'), ('H4', 'step'), ('H6', 'bumps')]; OUT = {}
wf = lambda J, F: float(np.clip(-(J @ (F - J)) / max(((F - J) ** 2).sum(), 1e-300), 0, 1))
for typ in ('half', 'quarter'):
    print(typ, '            | all: F Fs C best | in: F Fs C | out: F Fs C | w  w*all')
    for l, n in LAB:
        f = f'c_{typ}_m20_{l}.json'
        if not os.path.exists(f): continue
        R = json.load(open(f))['rows']; A = {k: np.array([r[k] for r in R]) for k in ('a', 'b', 'bs', 'cs')}; C = np.zeros_like(A['a']); W = []
        for g in range(0, len(R), 20): s = slice(g, g + 20); w = wf(np.concatenate([r['rJx'] for r in R[s]]), np.concatenate([r['rFs'] for r in R[s]])); W.append(w); C[s] = w * w * A['bs'][s] + (1 - w) ** 2 * A['a'][s] + 2 * w * (1 - w) * A['cs'][s]
        a, b, bs, cs, c = [x.mean(0) for x in (A['a'], A['b'], A['bs'], A['cs'], C)]; ws = np.clip((a - cs) / (a + bs - 2 * cs), 0, 1); best = ws ** 2 * bs + (1 - ws) ** 2 * a + 2 * ws * (1 - ws) * cs
        OUT[f'{typ}_{l}'] = dict(n=len(R), F=(b / a).tolist(), Fs=(bs / a).tolist(), C=(c / a).tolist(), best=(best / a).tolist(), w=float(np.mean(W)), wbest=ws.tolist(), J=a.tolist())
        o = OUT[f'{typ}_{l}']; p = lambda k, i: f"{o[k][i]:.2f}"; print(f"{n:8s} n={len(R)} | {p('F',2)} {p('Fs',2)} {p('C',2)} {p('best',2)} | {p('F',0)} {p('Fs',0)} {p('C',0)} | {p('F',1)} {p('Fs',1)} {p('C',1)} | {o['w']:.2f} {ws[2]:.2f} (in {ws[0]:.2f} out {ws[1]:.2f}) MSE_J in {a[0]:.2f} out {a[1]:.2f}")
json.dump(OUT, open('clust_numbers.json', 'w'), indent=1)
