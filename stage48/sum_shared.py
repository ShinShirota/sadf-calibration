"""SADF_stage48 (joint, B_t = c_t B); after stage19: MSE relative to the calibration data alone (J). F = Full per data set; Fs = Full with shared bias structure (groups of 20 data sets).
Combinations with a weight shared over the 20 data sets of a group: J+F with plug-in residuals (paper), J+Fs with exact residuals for J."""
import json, numpy as np
LAB = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6', 'H5': 'lambda=0.3', 'H2': 'lambda=0.5', 'H3': 'bias SD varies', 'H4': 'step', 'H6': 'bumps'}
w = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1)); cat = lambda G, k: np.concatenate([r[k] for r in G]); OUT = {}
for m in (10, 20, 50):
    print(f'\n== m={m}:  model          Full     Fs    | J+F (paper) [w]   J+Fs (new) [w]   best fixed w for J+Fs | wins')
    for L in LAB:
        try: R = json.load(open(f's{m}_{L}_d1.json'))['rows']
        except FileNotFoundError: continue
        A = np.mean([r['a'] for r in R]); e1, e2, W1, W2 = [], [], [], []
        for g in range(0, len(R), 20):
            G = R[g:g + 20]; w1 = w(cat(G, 'rJ'), cat(G, 'rF')); w2 = w(cat(G, 'rJx'), cat(G, 'rFs')); W1.append(w1); W2.append(w2)
            e1 += [w1 ** 2 * r['b'] + (1 - w1) ** 2 * r['a'] + 2 * w1 * (1 - w1) * r['c'] for r in G]; e2 += [w2 ** 2 * r['bs'] + (1 - w2) ** 2 * r['a'] + 2 * w2 * (1 - w2) * r['cs'] for r in G]
        b, bs, cs = [np.mean([r[k] for r in R]) for k in ('b', 'bs', 'cs')]; wb = float(np.clip((A - cs) / (A + bs - 2 * cs), 0, 1)); best = wb ** 2 * bs + (1 - wb) ** 2 * A + 2 * wb * (1 - wb) * cs
        d = np.array(e2) - np.array(e1); OUT[f'{L}_m{m}'] = dict(n=len(R), full=b / A, fs=bs / A, comb_paper=np.mean(e1) / A, comb_new=np.mean(e2) / A, w_paper=float(np.mean(W1)), w_new=float(np.mean(W2)), best_new=best / A, d=float(d.mean() / A), d_se=float(d.std(ddof=1) / np.sqrt(len(d)) / A), fs_better=float(np.mean([r['bs'] < r['b'] for r in R])))
        o = OUT[f'{L}_m{m}']; print(f"      {LAB[L]:15s} {o['full']:.2f}   {o['fs']:.2f}   |   {o['comb_paper']:.2f} [{o['w_paper']:.2f}]       {o['comb_new']:.2f} [{o['w_new']:.2f}]        {o['best_new']:.2f}    | Fs better than F in {100*o['fs_better']:.0f}% of data sets")
json.dump(OUT, open('shared_sim_numbers.json', 'w'), indent=1)
