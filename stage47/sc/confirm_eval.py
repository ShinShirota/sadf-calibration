"""SADF_stage26: held-out RMSE on the 73 unused days (same definitions as stage18/eval73.py; no regression kriging)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))) + '/'
import json, os, numpy as np, pandas as pd
wres = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1)); OUT = {}; OLD = json.load(open(ROOT + 'stage47/sc/eval73.json'))
for tag in ('AL', 'CO'):
    if not os.path.exists(f'c2_{tag}.json'): continue
    C1 = {(o['k'], o['day'], o['fold'], o['method']): o for o in json.load(open(f'c1_{tag}.json'))}; C2 = json.load(open(f'c2_{tag}.json'))
    for k in (5, 8, 0):
        rows = []; RP = {f: [] for f in range(5)}; RN = {f: [] for f in range(5)}
        for o in C2:
            if o['k'] != k: continue
            j, f_ = C1[(k, o['day'], o['fold'], 'Calibration only')], C1[(k, o['day'], o['fold'], 'Full')]; fold = o['fold']; RP[fold].append(np.c_[j['res'], f_['res']]); RN[fold].append(np.c_[o['J_exact'], o['Fs_res']])
            for i, q in enumerate(f_['test_ids']): rows.append(dict(fold=fold, id=q, obs=f_['obs'][i], J=j['pred'][i], F=f_['pred'][i], Fs=o['Fs_pred'][i]))
        D = pd.DataFrame(rows); WP = {f: wres(*np.vstack(RP[f]).T) for f in range(5)}; WN = {f: wres(*np.vstack(RN[f]).T) for f in range(5)}
        D['J+F'] = D.fold.map(WP) * D.F + (1 - D.fold.map(WP)) * D.J; D['J+Fs'] = D.fold.map(WN) * D.Fs + (1 - D.fold.map(WN)) * D.J
        ids = np.array(sorted(D.id.unique())); Bt = np.random.default_rng(1).integers(0, len(ids), (4000, len(ids)))
        def mse(c):
            g = ((D[c] - D.obs) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s_, n = g['sum'].values, g['count'].values; return s_.sum() / n.sum(), s_[Bt].sum(1) / n[Bt].sum(1)
        M = {c: mse(c) for c in ['J', 'F', 'Fs', 'J+F', 'J+Fs']}; key = f'{tag}_k{k}'; dif = lambda a, b: (float(M[a][0] - M[b][0]), float((M[a][1] - M[b][1]).std()))
        OUT[key] = dict(n=len(D), rmse={c: float(np.sqrt(M[c][0])) for c in M}, w_paper=list(WP.values()), w_new=list(WN.values()), d={'Fs-F': dif('Fs', 'F'), 'J+Fs - J+F': dif('J+Fs', 'J+F'), 'J+Fs - J': dif('J+Fs', 'J'), 'J+Fs - Fs': dif('J+Fs', 'Fs')})
        r = OUT[key]; print(f"{tag} {('all' if k == 0 else k)!s:>3} (n={len(D)}): " + '  '.join(f"{c} {r['rmse'][c]:.3f}" for c in M) + f" | w(Fs) {min(WN.values()):.2f}-{max(WN.values()):.2f}"); print('      original days:   ' + '  '.join(f"{c} {OLD[key]['rmse'][c]:.3f}" for c in M))
        print('      dMSE [SE]: ' + '; '.join(f"{a}: {v[0]:+.3f} [{v[1]:.3f}]" for a, v in r['d'].items()))
json.dump(OUT, open('confirm_eval.json', 'w'), indent=1)
