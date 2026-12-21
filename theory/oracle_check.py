"""SADF_stage8: numerical check of the bound for the shared weight.
Population = empirical distribution of the stored replicates of stage7 (one layout, one data generation model, one m).
For T replicates drawn with replacement: w_hat = shared weight from leave-one-out residuals.
 L(w) = A + 2wB + w^2 D : leave-one-out risk (population);  R(w) = (1-w)^2 a + w^2 b + 2w(1-w)c : prediction risk on the grid (population).
Reports excess L(w_hat)-min L, the bound 8(vB+vD)/(D T), and excess R(w_hat)-min R."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np, sys
rng = np.random.default_rng(1)
LAB = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6', 'H5': 'lam0.3', 'H2': 'lam0.5', 'H3': 'biasSD', 'H4': 'step', 'H6': 'bumps'}
TS = [1, 2, 5, 10, 20, 50]; NB = 4000; out = {}
clipq = lambda B, D: np.clip(-B / D, 0, 1)
for m in (10, 20, 50):
    for L in LAB:
        try: rows = json.load(open(f'{ROOT}sim_shared/p{m}_{L}.json'))['rows']
        except FileNotFoundError: continue
        rJ = np.array([np.array(r['dj']) - r['muJ'] for r in rows]); rF = np.array([np.array(r['dj']) - r['muF'] for r in rows]); d = rF - rJ
        al = (rJ ** 2).mean(1); be = (rJ * d).mean(1); de = (d ** 2).mean(1)          # per replicate
        A, B, D = al.mean(), be.mean(), de.mean(); vB, vD = be.var(), de.var()
        a, b, c = [np.mean([r[k] for r in rows]) for k in 'abc']
        Lf = lambda w: A + 2 * w * B + w * w * D; Rf = lambda w: (1 - w) ** 2 * a + w * w * b + 2 * w * (1 - w) * c
        wL = clipq(B, D); wR = float(np.clip((a - c) / (a + b - 2 * c), 0, 1))
        res = {'n': len(rows), 'wL': float(wL), 'wR': wR, 'a': a, 'b': b, 'c': c, 'minR': Rf(wR), 'minL': Lf(wL), 'D': D, 'T': {}}
        for T in TS:
            idx = rng.integers(0, len(rows), (NB, T)); w = clipq(be[idx].mean(1), de[idx].mean(1))
            res['T'][T] = {'exL': float((Lf(w) - Lf(wL)).mean()), 'bound': float(8 * (vB + vD) / (D * T)), 'exR': float((Rf(w) - Rf(wR)).mean()),
                           'exR_rel': float((Rf(w) - Rf(wR)).mean() / min(a, b)), 'w_sd': float(w.std()), 'w_mean': float(w.mean())}
        out[f'{L}_m{m}'] = res
        print(f"m={m:2d} {LAB[L]:7s} w*L={wL:.2f} w*R={wR:.2f} | exL*T: " + ' '.join(f"{res['T'][T]['exL']*T:.4f}" for T in TS) + f" | bound*T={res['T'][1]['bound']:.3f} | exR/min(a,b) %: " + ' '.join(f"{100*res['T'][T]['exR_rel']:5.1f}" for T in TS))
json.dump(out, open('oracle_numbers.json', 'w'), indent=1)
