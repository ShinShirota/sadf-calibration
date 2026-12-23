"""SADF_stage28: does the asymmetric scoring (exact residuals for the calibration data alone, plug-in for Full-S) favour Full-S?
Weights and held-out RMSE of the combination with (a) plug-in residuals for Full-S (paper) and (b) residuals of Full-S with (alpha_t, r_X,t) re-estimated without the station."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
wres = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1)); OUT = {}
for tag in ('AL', 'CO'):
    allrecs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')); X = {(o['k'], o['day'], o['fold']): o['Fs_exact'] for o in json.load(open(f'fsx_{tag}.json'))}
    for k in (5, 8, 0):
        recs = {(r[1], r[2]): r for r in allrecs if r[0] == k}; rows = []; RA = {f: [] for f in range(5)}; RB = {f: [] for f in range(5)}
        for o in json.load(open(f'{ROOT}stage47/sc/f73_{tag}_k{k}.json')):
            _, day, fold, tids, y, P, R = recs[(o['day'], o['fold'])]; fx = X[(k, o['day'], o['fold'])]; RA[fold].append(np.c_[o['J_exact'], o['Fs_res']]); RB[fold].append(np.c_[o['J_exact'], fx])
            for i, q in enumerate(tids): rows.append(dict(fold=fold, id=q, obs=y[i], J=P[0, i], Fs=o['Fs_pred'][i]))
        D = pd.DataFrame(rows); WA = {f: wres(*np.vstack(RA[f]).T) for f in range(5)}; WB = {f: wres(*np.vstack(RB[f]).T) for f in range(5)}; a, b = np.vstack(sum(RA.values(), [])), np.vstack(sum(RB.values(), []))
        rm = lambda W: float(np.sqrt((((D.fold.map(W) * D.Fs + (1 - D.fold.map(W)) * D.J) - D.obs) ** 2).mean())); ratio = float(np.sqrt((a[:, 1] ** 2).mean() / (b[:, 1] ** 2).mean()))
        OUT[f'{tag}_k{k}'] = dict(w_plugin=list(WA.values()), w_exact=list(WB.values()), rmse_plugin=rm(WA), rmse_exact=rm(WB), res_ratio=ratio)
        print(f"{tag} {('all' if k == 0 else k)!s:>3}: RMS plug-in / re-estimated residual of Full-S {ratio:.3f} | weight on Full-S: plug-in {np.mean(list(WA.values())):.3f} ({min(WA.values()):.2f}-{max(WA.values()):.2f}), re-estimated {np.mean(list(WB.values())):.3f} ({min(WB.values()):.2f}-{max(WB.values()):.2f}) | RMSE of combination {rm(WA):.3f} -> {rm(WB):.3f}")
json.dump(OUT, open('fsx_eval.json', 'w'), indent=1)
