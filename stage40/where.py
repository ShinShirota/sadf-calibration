"""SADF_stage40: where does the mean-plus-deviation predictor lose? Error of each predictor split into the station mean of the error over days and the rest."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
wres = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1))
def split(D, cols):
    out = {}
    for c in cols:
        e = D[c] - D.obs; m = e.groupby(D.id).transform('mean'); out[c] = (float(np.sqrt((e**2).mean())), float(np.sqrt((m**2).mean())), float(np.sqrt(((e-m)**2).mean())))
    return out
for tag in ('AL', 'CO'):
    allrecs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb'))
    C1 = {(o['k'], o['day'], o['fold'], o['method']): o for o in json.load(open(f'{ROOT}stage27/c1_{tag}.json'))}; C2 = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage27/c2_{tag}.json'))}
    for k in (5, 8, 0):
        recs = {(r[1], r[2]): r for r in allrecs if r[0] == k}; F73 = json.load(open(f'{ROOT}stage18/f73_{tag}_k{k}.json')); rows = []; RN = {f: [] for f in range(5)}
        for o in F73:
            _, day, fold, tids, y, P, R = recs[(o['day'], o['fold'])]; RN[fold].append(np.c_[o['J_exact'], o['Fs_res']])
            for i, q in enumerate(tids): rows.append(dict(day=day, fold=fold, id=q, obs=y[i], J=P[0, i], Fs=o['Fs_pred'][i]))
        A = pd.DataFrame(rows); W = {f: wres(*np.vstack(RN[f]).T) for f in range(5)}; w = A.fold.map(W); A['Comb'] = w * A.Fs + (1 - w) * A.J
        rows = []; RN = {f: [] for f in range(5)}; WM = {}; MP = {}
        for f in range(5):
            jm, fm, o = C1[(k, 'mean', f, 'Calibration only')], C1[(k, 'mean', f, 'Full')], C2[(k, 'mean', f)]; WM[f] = wres(np.array(o['J_exact']), np.array(o['Fs_res']))
            for i, q in enumerate(fm['test_ids']): MP[(f, q)] = (jm['pred'][i], fm['pred'][i], fm['obs'][i])
        for (kk, day, fold), o in C2.items():
            if kk != k or day == 'mean': continue
            j, f_ = C1[(k, day, fold, 'Calibration only')], C1[(k, day, fold, 'Full')]; RN[fold].append(np.c_[o['J_exact'], o['Fs_res']])
            for i, q in enumerate(f_['test_ids']): rows.append(dict(day=day, fold=fold, id=q, obs=f_['obs'][i], Ja=j['pred'][i], Fsa=o['Fs_pred'][i], Jm=MP[(fold, q)][0], Fm=MP[(fold, q)][1]))
        B = pd.DataFrame(rows); WA = {f: wres(*np.vstack(RN[f]).T) for f in range(5)}; wa, wm = B.fold.map(WA), B.fold.map(WM)
        B['J'] = B.Jm + B.Ja; B['Fs'] = B.Fm + B.Fsa; B['Comb'] = (wm * B.Fm + (1 - wm) * B.Jm) + (wa * B.Fsa + (1 - wa) * B.Ja)
        a, b = split(A, ['J', 'Fs', 'Comb']), split(B, ['J', 'Fs', 'Comb'])
        print(f"{tag} k={k or 'all'}  (total, station-mean part, rest)")
        for c in ('J', 'Fs', 'Comb'): print(f"   {c:5s} whole days {a[c][0]:.3f} = ({a[c][1]:.3f}, {a[c][2]:.3f})   mean+dev {b[c][0]:.3f} = ({b[c][1]:.3f}, {b[c][2]:.3f})")
        if k == 0:
            M = A.merge(B, on=['day', 'id'], suffixes=('_a', '_b')); ea = (M.Comb_a - M.obs_a); eb = (M.Comb_b - M.obs_b)
            g = pd.DataFrame(dict(a=ea, b=eb, id=M.id)).groupby('id').agg(lambda v: np.sqrt((v**2).mean())); g['ma'] = ea.groupby(M.id).mean(); g['mb'] = eb.groupby(M.id).mean(); print(g.round(2).to_string())
