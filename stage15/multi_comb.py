"""SADF_stage15: combination of more than two predictors with weights shared over days (all training stations, every third analysed day).
Candidates: J = calibration data alone; F = Full; S = stations with a bias field (two-step shared; S1 = per day); N = fusion of the products without stations, level from the training stations.
Weights: least squares on the plug-in leave-one-out residuals of the training stations, on the simplex, pooled over the days, per fold."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd, itertools
from scipy.optimize import minimize
def simplex_ls(R):
    M = R.shape[1]; A = R.T @ R / len(R); o = minimize(lambda w: w @ A @ w, np.full(M, 1 / M), jac=lambda w: 2 * A @ w, method='SLSQP', bounds=[(0, 1)] * M, constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}]); w = np.clip(o.x, 0, None); return w / w.sum()
OUT = {}
for tag in ('AL', 'CO'):
    recs = {(r[1], r[2]): r for r in pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')) if r[0] == 0}; SF = json.load(open(f'sf_{tag}.json')); NS = pd.read_csv(f'{ROOT}stage13/pred_{tag}.csv').set_index(['day', 'id'])
    rows = []; RES = {f: [] for f in range(5)}; chk = []
    for o in SF:
        k, day, fold, tids, y, P, R = recs[(o['day'], o['fold'])]; assert list(tids) == o['test_ids'] and len(R) == len(o['train_ids'])
        tr = o['train_ids']; dn = np.array([NS.loc[(day, s), 'obs'] - NS.loc[(day, s), 'shared'] for s in tr]); lev = dn.mean(); rN = dn - (dn.sum() - dn) / (len(dn) - 1); pN = np.array([NS.loc[(day, s), 'shared'] for s in tids]) + lev
        RES[fold].append(np.c_[R[:, 0], R[:, 1], o['res_shared'], o['res_perday'], rN]); chk.append(np.corrcoef(R[:, 1], o['res_perday'])[0, 1])
        for i, s in enumerate(tids): rows.append(dict(fold=fold, id=s, obs=y[i], J=P[0, i], F=P[1, i], S=o['pred_shared'][i], S1=o['pred_perday'][i], N=pN[i]))
    D = pd.DataFrame(rows); names = ['J', 'F', 'S', 'S1', 'N']; print(f'\n== {tag}: {len(D)} station-days; median corr of leave-one-out residuals Full vs station-field (alignment check) {np.median(chk):.2f}')
    ids = np.array(sorted(D.id.unique())); rng = np.random.default_rng(1); Bt = rng.integers(0, len(ids), (4000, len(ids))); OUT[tag] = {}
    def mse(v):
        g = ((v - D.obs) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s, n = g['sum'].values, g['count'].values; return s.sum() / n.sum(), s[Bt].sum(1) / n[Bt].sum(1)
    sets = [('J',), ('F',), ('S',), ('S1',), ('N',), ('J', 'F'), ('J', 'S'), ('J', 'N'), ('J', 'F', 'S'), ('J', 'F', 'N'), ('J', 'F', 'S', 'N'), ('J', 'F', 'S', 'S1', 'N')]; ref = None
    for st in sets:
        idx = [names.index(a) for a in st]; W = {f: simplex_ls(np.vstack(RES[f])[:, idx]) if len(st) > 1 else np.ones(1) for f in range(5)}; v = sum(D.fold.map(lambda f, i=i: W[f][i]) * D[a] for i, a in enumerate(st)); f, b = mse(v)
        if st == ('J', 'F'): ref = (f, b)
        wm = np.mean([W[f] for f in range(5)], 0); OUT[tag]['+'.join(st)] = dict(rmse=float(np.sqrt(f)), w=wm.tolist(), wmin=np.min([W[f] for f in range(5)], 0).tolist(), wmax=np.max([W[f] for f in range(5)], 0).tolist(), mse=float(f)); r = OUT[tag]['+'.join(st)]
        if ref and len(st) > 1: r['d_JF'] = float(f - ref[0]); r['d_JF_se'] = float((b - ref[1]).std())
        print(f"  {'+'.join(st):12s} RMSE {np.sqrt(f):.3f}  weights {np.round(wm, 2)}" + (f"  dMSE vs J+F {r['d_JF']:+.3f} [{r['d_JF_se']:.3f}]" if 'd_JF' in r else ''))
json.dump(OUT, open('multi_comb.json', 'w'), indent=1)
