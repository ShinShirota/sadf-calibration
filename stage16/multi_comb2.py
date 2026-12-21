"""SADF_stage16: combination with shared weights, scoring by leave-one-out residuals with the per-day parameters re-estimated.
Candidates: J (calibration data alone; exact leave-one-out), Fs (Full, bias structure shared over days), S (stations with a bias field, shared), N (products only + level).
Compared with the plug-in scoring of the paper (J and per-day Full)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
from scipy.optimize import minimize
def simplex_ls(R):
    M = R.shape[1]; A = R.T @ R / len(R); o = minimize(lambda w: w @ A @ w, np.full(M, 1 / M), jac=lambda w: 2 * A @ w, method='SLSQP', bounds=[(0, 1)] * M, constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}]); w = np.clip(o.x, 0, None); return w / w.sum()
OUT = {}
for tag in ('AL', 'CO'):
    recs = {(r[1], r[2]): r for r in pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')) if r[0] == 0}; SF = {(o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage15/sf_{tag}.json'))}; RL = json.load(open(f'rl_{tag}.json')); NS = pd.read_csv(f'{ROOT}stage13/pred_{tag}.csv').set_index(['day', 'id'])
    rows = []; RES = {f: [] for f in range(5)}; names = ['J', 'F', 'Fs', 'S', 'N']; rms = []
    for o in RL:
        day, fold = o['day'], o['fold']; k, _, _, tids, y, P, R = recs[(day, fold)]; s = SF[(day, fold)]; assert list(tids) == o['test_ids'] == s['test_ids'] and o['train_ids'] == s['train_ids']
        tr = o['train_ids']; dn = np.array([NS.loc[(day, q), 'obs'] - NS.loc[(day, q), 'shared'] for q in tr]); rN = dn - (dn.sum() - dn) / (len(dn) - 1); pN = np.array([NS.loc[(day, q), 'shared'] for q in tids]) + dn.mean()
        RES[fold].append(dict(plug=np.c_[R[:, 0], R[:, 1], o['Fs_plug'], s['res_shared'], rN], refit=np.c_[o['J_exact'], R[:, 1], o['Fs_refit'], o['S_refit'], rN]))
        for i, q in enumerate(tids): rows.append(dict(fold=fold, id=q, obs=y[i], J=P[0, i], F=P[1, i], Fs=o['Fs_pred'][i], S=s['pred_shared'][i], N=pN[i]))
    D = pd.DataFrame(rows); ids = np.array(sorted(D.id.unique())); rng = np.random.default_rng(1); Bt = rng.integers(0, len(ids), (4000, len(ids))); OUT[tag] = {}
    allp = np.vstack([np.vstack([r['plug'] for r in RES[f]]) for f in range(5)]); allr = np.vstack([np.vstack([r['refit'] for r in RES[f]]) for f in range(5)])
    print(f'\n== {tag}: {len(D)} station-days. RMS of leave-one-out residuals of the training stations (J, F, Fs, S, N): plug-in', np.round(np.sqrt((allp ** 2).mean(0)), 3), ' re-estimated', np.round(np.sqrt((allr ** 2).mean(0)), 3), '(F: plug-in in both)')
    OUT[tag]['rms_plug'] = np.sqrt((allp ** 2).mean(0)).tolist(); OUT[tag]['rms_refit'] = np.sqrt((allr ** 2).mean(0)).tolist()
    def mse(v):
        g = ((v - D.obs) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s_, n = g['sum'].values, g['count'].values; return s_.sum() / n.sum(), s_[Bt].sum(1) / n[Bt].sum(1)
    for a in names: f, b = mse(D[a]); OUT[tag][a] = dict(rmse=float(np.sqrt(f))); print(f'  {a:10s} RMSE {np.sqrt(f):.3f}')
    f0, b0 = None, None
    for st, sc in [(('J', 'F'), 'plug'), (('J', 'Fs'), 'plug'), (('J', 'Fs'), 'refit'), (('J', 'S'), 'refit'), (('J', 'Fs', 'S'), 'plug'), (('J', 'Fs', 'S'), 'refit'), (('J', 'Fs', 'S', 'N'), 'plug'), (('J', 'Fs', 'S', 'N'), 'refit')]:
        idx = [names.index(a) for a in st]; W = {f: simplex_ls(np.vstack([r[sc] for r in RES[f]])[:, idx]) for f in range(5)}; v = sum(D.fold.map(lambda f, i=i: W[f][i]) * D[a] for i, a in enumerate(st)); f, b = mse(v)
        if f0 is None: f0, b0 = f, b
        wm = np.mean([W[f] for f in range(5)], 0); key = '+'.join(st) + '|' + sc; OUT[tag][key] = dict(rmse=float(np.sqrt(f)), w=wm.tolist(), d=float(f - f0), d_se=float((b - b0).std()), wfold=[W[f].tolist() for f in range(5)])
        print(f"  {'+'.join(st):12s} scoring {sc:6s} RMSE {np.sqrt(f):.3f}  weights {np.round(wm, 2)}  dMSE vs paper method {f-f0:+.3f} [{(b-b0).std():.3f}]")
json.dump(OUT, open('multi_comb2.json', 'w'), indent=1)
