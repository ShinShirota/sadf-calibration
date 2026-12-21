"""Held-out RMSE (level included, as in the paper) of the model with a station bias field, against the calibration data alone, Full and their combination
with the shared weight, on every third analysed day, all training stations."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np, pandas as pd
out = {}
for tag, dd in [('AL', ROOT + 'app_alabama/'), ('CO', ROOT + 'app_colorado/')]:
    R = json.load(open(f'cvsf_{tag}.json')); cv = {(o['day'], o['fold'], o['method']): o for o in json.load(open(dd + 'cvday_2022.json'))}; pw = json.load(open(dd + 'pooled_weights.json')); rows = []
    for o in R:
        cal = cv[(o['day'], o['fold'], 'Calibration only')]; w = pw[f"0_{o['fold']}"][1][1]
        for i, s in enumerate(o['test_ids']): rows.append(dict(id=s, obs=o['obs'][i], sf=o['pred'][i], full=o['pred_full'][i], cal=cal['pred'][i], comb=w * o['pred_full'][i] + (1 - w) * cal['pred'][i]))
    D = pd.DataFrame(rows); ids = np.array(sorted(D.id.unique())); rng = np.random.default_rng(1); Bt = rng.integers(0, len(ids), (4000, len(ids)))
    def mse(c):
        g = ((D[c] - D.obs) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s, n = g['sum'].values, g['count'].values; return s.sum() / n.sum(), s[Bt].sum(1) / n[Bt].sum(1)
    f0, b0 = mse('sf'); out[tag] = {'n': len(D)}; print(f'== {tag}: {len(D)} station-days, {len(R)} fits')
    for c, nm in [('cal', 'Calibration only'), ('full', 'Full'), ('comb', 'Combination, shared weight'), ('sf', 'Station bias field')]:
        f, b = mse(c); out[tag][c] = dict(rmse=float(np.sqrt(f)), d=float(f0 - f), d_se=float((b0 - b).std())); print(f'  {nm:28s} RMSE {np.sqrt(f):.3f}   MSE(station field) - MSE(this) = {f0-f:+.3f} [{(b0-b).std():.3f}]')
    TH = np.array([o['theta'] for o in R]); import sys; sys.path.insert(0, dd); sys.modules.pop('realfit', None); import realfit as rf
    B = np.array([rf.Bhat(t, 4, False) for t in TH]); sd = np.sqrt(np.einsum('tii->ti', B)); print('  median bias SD (3 products, stations):', np.round(np.median(sd, 0), 2), '| median tau stations', np.round(np.median(np.exp(TH[:, 6])), 2)); out[tag]['sd'] = np.median(sd, 0).tolist(); sys.path.remove(dd)
json.dump(out, open('eval_stationfield.json', 'w'), indent=1)
