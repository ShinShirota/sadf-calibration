"""SADF_stage40: paired comparison (station-cluster bootstrap) of the mean-plus-deviation predictors with the predictors for whole days. usage: paired.py TAG DIR_OF_C_FILES [ks]"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, sys, numpy as np, pandas as pd
tag, cd = sys.argv[1], sys.argv[2]; KS = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [5, 8, 0]
wres = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1))
allrecs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')); C1 = {(o['k'], o['day'], o['fold'], o['method']): o for o in json.load(open(f'{cd}/c1_{tag}.json'))}; C2 = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{cd}/c2_{tag}.json'))}
for k in KS:
    recs = {(r[1], r[2]): r for r in allrecs if r[0] == k}; F73 = json.load(open(f'{ROOT}stage18/f73_{tag}_k{k}.json')); rows = []; RN = {f: [] for f in range(5)}
    for o in F73:
        _, day, fold, tids, y, P, R = recs[(o['day'], o['fold'])]; RN[fold].append(np.c_[o['J_exact'], o['Fs_res']])
        for i, q in enumerate(tids): rows.append(dict(day=day, fold=fold, id=q, obs=y[i], J=P[0, i], Fs=o['Fs_pred'][i]))
    A = pd.DataFrame(rows); W = {f: wres(*np.vstack(RN[f]).T) for f in range(5)}; w = A.fold.map(W); A['Comb'] = w * A.Fs + (1 - w) * A.J
    rows = []; RN = {f: [] for f in range(5)}; WM = {}; MP = {}; RM = []
    for f in range(5):
        jm, fm, o = C1[(k, 'mean', f, 'Calibration only')], C1[(k, 'mean', f, 'Full')], C2[(k, 'mean', f)]; WM[f] = wres(np.array(o['J_exact']), np.array(o['Fs_res'])); RM.append(np.c_[o['J_exact'], o['Fs_res']])
        for i, q in enumerate(fm['test_ids']): MP[(f, q)] = (jm['pred'][i], fm['pred'][i])
    wm1 = wres(*np.vstack(RM).T)      # one weight for the mean field from all folds' residuals (uses the held-out fold's stations as training stations of other folds; for diagnosis only)
    for (kk, day, fold), o in C2.items():
        if kk != k or day == 'mean': continue
        j, f_ = C1[(k, day, fold, 'Calibration only')], C1[(k, day, fold, 'Full')]; RN[fold].append(np.c_[o['J_exact'], o['Fs_res']])
        for i, q in enumerate(f_['test_ids']): rows.append(dict(day=day, id=q, fold=fold, Ja=j['pred'][i], Fsa=o['Fs_pred'][i], Jm=MP[(fold, q)][0], Fm=MP[(fold, q)][1]))
    B = pd.DataFrame(rows); WA = {f: wres(*np.vstack(RN[f]).T) for f in range(5)}; M = A.merge(B, on=['day', 'id', 'fold']); wa, wm = M.fold.map(WA), M.fold.map(WM); ca = wa * M.Fsa + (1 - wa) * M.Ja
    M['J2'] = M.Jm + M.Ja; M['Fs2'] = M.Fm + M.Fsa; M['Comb2'] = (wm * M.Fm + (1 - wm) * M.Jm) + ca; M['Fm+ca'] = M.Fm + ca; M['half+ca'] = .5 * (M.Fm + M.Jm) + ca; M['w1+ca'] = wm1 * M.Fm + (1 - wm1) * M.Jm + ca
    for c in ('J', 'Fs', 'Comb'): M[c + '_mean'] = M[c].groupby(M.id).transform('mean')
    M['hyb'] = M.Comb_mean + ca - ca.groupby(M.id).transform('mean')      # station mean of the whole-day combination + day-to-day part of the decomposed one
    ids = np.array(sorted(M.id.unique())); Bt = np.random.default_rng(1).integers(0, len(ids), (4000, len(ids)))
    def mse(v):
        g = ((v - M.obs) ** 2).groupby(M.id).agg(['sum', 'count']).reindex(ids); s_, n = g['sum'].values, g['count'].values; return s_.sum() / n.sum(), s_[Bt].sum(1) / n[Bt].sum(1)
    Q = {c: mse(M[c]) for c in ['J', 'Fs', 'Comb', 'J2', 'Fs2', 'Comb2', 'Fm+ca', 'half+ca', 'w1+ca', 'hyb']}
    print(f"{tag} k={k or 'all'} n={len(M)}  RMSE: " + '  '.join(f"{c} {np.sqrt(v[0]):.3f}" for c, v in Q.items()))
    print('   dMSE vs whole-day [SE]: ' + '; '.join(f"{a}-{b}: {Q[a][0]-Q[b][0]:+.3f} [{(Q[a][1]-Q[b][1]).std():.3f}]" for a, b in (('J2', 'J'), ('Fs2', 'Fs'), ('Comb2', 'Comb'), ('Fm+ca', 'Comb'), ('half+ca', 'Comb'), ('w1+ca', 'Comb'), ('hyb', 'Comb'))), '| w_mean', [round(WM[f], 2) for f in range(5)], 'w1', round(wm1, 2), 'w_dev', [round(WA[f], 2) for f in range(5)], 'w_whole', [round(W[f], 2) for f in range(5)])
