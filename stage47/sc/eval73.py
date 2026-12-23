"""SADF_stage18: held-out RMSE on all 73 analysed days. J = calibration data alone, F = Full fitted per day (paper), Fs = Full with the bias structure shared over days.
Combinations with a weight shared over the 73 days (per fold): J+F with plug-in residuals (paper), J+Fs with exact residuals for J and plug-in residuals for Fs."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))) + '/'
import json, pickle, numpy as np, pandas as pd
wres = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1)); OUT = {}
for tag, dd in (('AL', ROOT + 'app_alabama/'), ('CO', ROOT + 'app_colorado/')):
    allrecs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')); rk = json.load(open(dd + 'rk_numbers.json'))
    for k in (5, 8, 0):
        recs = {(r[1], r[2]): r for r in allrecs if r[0] == k}; F73 = json.load(open(f'f73_{tag}_k{k}.json')); rows = []; RP = {f: [] for f in range(5)}; RN = {f: [] for f in range(5)}
        for o in F73:
            _, day, fold, tids, y, P, R = recs[(o['day'], o['fold'])]; assert list(tids) == o['test_ids'] and len(R) == len(o['J_exact'])
            RP[fold].append(R); RN[fold].append(np.c_[o['J_exact'], o['Fs_res']])
            for i, q in enumerate(tids): rows.append(dict(fold=fold, id=q, obs=y[i], J=P[0, i], F=P[1, i], Fs=o['Fs_pred'][i]))
        D = pd.DataFrame(rows); WP = {f: wres(*np.vstack(RP[f]).T) for f in range(5)}; WN = {f: wres(*np.vstack(RN[f]).T) for f in range(5)}
        D['J+F'] = D.fold.map(WP) * D.F + (1 - D.fold.map(WP)) * D.J; D['J+Fs'] = D.fold.map(WN) * D.Fs + (1 - D.fold.map(WN)) * D.J
        ids = np.array(sorted(D.id.unique())); rng = np.random.default_rng(1); Bt = rng.integers(0, len(ids), (4000, len(ids)))
        def mse(c):
            g = ((D[c] - D.obs) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s_, n = g['sum'].values, g['count'].values; return s_.sum() / n.sum(), s_[Bt].sum(1) / n[Bt].sum(1)
        M = {c: mse(c) for c in ['J', 'F', 'Fs', 'J+F', 'J+Fs']}; key = f'{tag}_k{k}'; dif = lambda a, b: (float(M[a][0] - M[b][0]), float((M[a][1] - M[b][1]).std()))
        OUT[key] = dict(n=len(D), rmse={c: float(np.sqrt(M[c][0])) for c in M}, w_paper=[WP[f] for f in range(5)], w_new=[WN[f] for f in range(5)], rk=rk[f'{k}|RK-ERA5-Land']['rmse'],
                        d={'Fs-F': dif('Fs', 'F'), 'Fs-J': dif('Fs', 'J'), 'J+Fs - J+F': dif('J+Fs', 'J+F'), 'J+Fs - J': dif('J+Fs', 'J'), 'J+Fs - Fs': dif('J+Fs', 'Fs'), 'J+F - J': dif('J+F', 'J'), 'J+F - F': dif('J+F', 'F')})
        r = OUT[key]; print(f"{tag} {('all' if k == 0 else k)!s:>3} stations (n={len(D)}): J {r['rmse']['J']:.3f}  F {r['rmse']['F']:.3f}  Fs {r['rmse']['Fs']:.3f} | J+F {r['rmse']['J+F']:.3f} (w {min(WP.values()):.2f}-{max(WP.values()):.2f})  J+Fs {r['rmse']['J+Fs']:.3f} (w {min(WN.values()):.2f}-{max(WN.values()):.2f}) | RK {r['rk']:.3f}")
        print('      dMSE [SE]: ' + '; '.join(f"{a}: {v[0]:+.3f} [{v[1]:.3f}]" for a, v in r['d'].items() if a in ('Fs-F', 'J+Fs - J+F', 'J+Fs - J', 'J+Fs - Fs')))
json.dump(OUT, open('eval73.json', 'w'), indent=1)
