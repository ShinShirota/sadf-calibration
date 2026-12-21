"""Same centred metric for the predictors that use 5, 8 or all training stations (cross-validation results of the paper), on the same station-days."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np, pandas as pd
out = json.load(open('eval_nocal.json'))
for tag, dd in [('AL', ROOT + 'app_alabama/'), ('CO', ROOT + 'app_colorado/')]:
    D = pd.read_csv(f'pred_{tag}.csv')[['day', 'id', 'obs', 'shared']]; sub = json.load(open(dd + 'cvsub_2022.json'))
    for k in (5, 8):
        C = pd.DataFrame([{'day': o['day'], 'id': s, f"{o['method']} k{k}": p} for o in sub if o['k'] == k and o['method'] in ('Calibration only', 'Full') for s, p in zip(o['test_ids'], o['pred'])]).groupby(['day', 'id']).first().reset_index(); D = D.merge(C, on=['day', 'id'], how='inner')
    Z = D.copy(); cols = [c for c in D.columns if c not in ('day', 'id')]
    for c in cols: Z[c] = D[c] - D.groupby('day')[c].transform('mean')
    ids = np.array(sorted(Z.id.unique())); rng = np.random.default_rng(1); Bt = rng.integers(0, len(ids), (4000, len(ids)))
    def mse(c):
        g = ((Z[c] - Z.obs) ** 2).groupby(Z.id).agg(['sum', 'count']).reindex(ids); s, n = g['sum'].values, g['count'].values; return s.sum() / n.sum(), s[Bt].sum(1) / n[Bt].sum(1)
    f0, b0 = mse('shared'); print(f'== {tag}: {len(Z)} station-days; no-station shared RMSE {np.sqrt(f0):.3f}')
    for c in cols[2:]:
        f, b = mse(c); out[tag][c] = dict(rmse=float(np.sqrt(f)), d_shared=float(f - f0), d_shared_se=float((b - b0).std())); print(f'  {c:22s} RMSE {np.sqrt(f):.3f}  dMSE vs no-station shared {f-f0:+.3f} [{(b-b0).std():.3f}]')
    sys.path.insert(0, dd); sys.modules.pop('realfit', None); import realfit as rf
    st = json.load(open(f'shared_{tag}.json')); x = np.array(st['x']); T = len(st['days']); sh = x[2 * T:]; th = np.r_[x[:2], sh]; B = rf.Bhat(th, 3, False); s = np.sqrt(np.diag(B)); al = np.exp(x[:2 * T].reshape(T, 2)[:, 0]); rX = np.exp(x[:2 * T].reshape(T, 2)[:, 1])
    out[tag]['shared_par'] = dict(bias_sd=s.tolist(), corr=[float(B[0, 1] / s[0] / s[1]), float(B[0, 2] / s[0] / s[2]), float(B[1, 2] / s[1] / s[2])], rb=float(np.exp(sh[0])), tau=np.exp(sh[1:4]).tolist(), alpha_q=np.quantile(al, [.1, .25, .5, .75, .9]).tolist(), rX_q=np.quantile(rX, [.25, .5, .75]).tolist())
    print('  shared parameters: bias SD', np.round(s, 2), 'corr (12,13,23)', np.round(out[tag]['shared_par']['corr'], 2), 'r_b', round(float(np.exp(sh[0])), 2), 'tau', np.round(np.exp(sh[1:4]), 2), '| alpha_t q10/25/50/75/90', np.round(out[tag]['shared_par']['alpha_q'], 1), 'rX_t q25/50/75', np.round(out[tag]['shared_par']['rX_q'], 2)); sys.path.remove(dd)
json.dump(out, open('eval_nocal.json', 'w'), indent=1)
