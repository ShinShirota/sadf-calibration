"""SADF_stage17: combination with shared weights for 5 and 8 training stations (every third analysed day).
J: calibration data alone (exact leave-one-out); F: per-day Full (plug-in); Fs: Full with shared bias structure; S: station bias field, shared; N: products only + level."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
from scipy.optimize import minimize
def simplex_ls(R):
    M = R.shape[1]; A = R.T @ R / len(R); o = minimize(lambda w: w @ A @ w, np.full(M, 1 / M), jac=lambda w: 2 * A @ w, method='SLSQP', bounds=[(0, 1)] * M, constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}]); w = np.clip(o.x, 0, None); return w / w.sum()
OUT = {}; names = ['J', 'F', 'Fs', 'S', 'N']
for tag in ('AL', 'CO'):
    allrecs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')); NS = pd.read_csv(f'{ROOT}stage13/pred_{tag}.csv').set_index(['day', 'id'])
    for k in (5, 8):
        recs = {(r[1], r[2]): r for r in allrecs if r[0] == k}; C = json.load(open(f'cand_{tag}_k{k}.json')); EX = {}
        for o in json.load(open(f'{ROOT}audit/exact_loo_{tag}{k}.json')):
            if o['method'] == 'Calibration only': EX[(o['day'], o['fold'], o['j'])] = o['res_exact']
        rows = []; RES = {f: [] for f in range(5)}; nfall = 0
        for o in C:
            day, fold = o['day'], o['fold']; _, _, _, tids, y, P, R = recs[(day, fold)]; assert list(tids) == o['test_ids'] and len(R) == len(o['train_ids']); tr = o['train_ids']
            rJ = np.array([EX.get((day, fold, j), np.nan) for j in range(len(tr))])
            if np.isnan(rJ).any(): rJ = R[:, 0]; nfall += 1
            dn = np.array([NS.loc[(day, q), 'obs'] - NS.loc[(day, q), 'shared'] for q in tr]); rN = dn - (dn.sum() - dn) / (len(dn) - 1); pN = np.array([NS.loc[(day, q), 'shared'] for q in tids]) + dn.mean()
            RES[fold].append(dict(new=np.c_[rJ, R[:, 1], o['Fs_res'], o['S_res'], rN], plug=np.c_[R[:, 0], R[:, 1], o['Fs_res'], o['S_res'], rN]))
            for i, q in enumerate(tids): rows.append(dict(fold=fold, id=q, obs=y[i], J=P[0, i], F=P[1, i], Fs=o['Fs_pred'][i], S=o['S_pred'][i], N=pN[i]))
        D = pd.DataFrame(rows); ids = np.array(sorted(D.id.unique())); rng = np.random.default_rng(1); Bt = rng.integers(0, len(ids), (4000, len(ids))); key = f'{tag}_k{k}'; OUT[key] = {}
        def mse(v):
            g = ((v - D.obs) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s_, n = g['sum'].values, g['count'].values; return s_.sum() / n.sum(), s_[Bt].sum(1) / n[Bt].sum(1)
        print(f'\n== {tag}, {k} training stations: {len(D)} station-days (exact residuals for J missing in {nfall} of {len(C)} cases)')
        print('  single: ' + '  '.join(f"{a} {np.sqrt(mse(D[a])[0]):.3f}" for a in names))
        for a in names: OUT[key][a] = float(np.sqrt(mse(D[a])[0]))
        f0 = b0 = None
        for st, sc in [(('J', 'F'), 'plug'), (('J', 'Fs'), 'new'), (('J', 'S'), 'new'), (('J', 'N'), 'new'), (('J', 'Fs', 'S'), 'new'), (('J', 'Fs', 'N'), 'new'), (('J', 'Fs', 'S', 'N'), 'new')]:
            idx = [names.index(a) for a in st]; W = {f: simplex_ls(np.vstack([r[sc] for r in RES[f]])[:, idx]) for f in range(5)}; v = sum(D.fold.map(lambda f, i=i: W[f][i]) * D[a] for i, a in enumerate(st)); f, b = mse(v)
            if f0 is None: f0, b0 = f, b
            wm = np.mean([W[f] for f in range(5)], 0); OUT[key]['+'.join(st)] = dict(rmse=float(np.sqrt(f)), w=wm.tolist(), d=float(f - f0), d_se=float((b - b0).std()))
            print(f"  {'+'.join(st):10s} RMSE {np.sqrt(f):.3f}  weights {np.round(wm, 2)}  dMSE vs paper method {f-f0:+.3f} [{(b-b0).std():.3f}]")
json.dump(OUT, open('multi_sparse.json', 'w'), indent=1)
