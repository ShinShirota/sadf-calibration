"""Validation at the reference stations of predictions made without any station data. Each day, observations and predictions are centred over the stations
(the level is not identified without calibration data). Metrics over station-days: RMSE of the centred values, correlation, and the slope of observed on predicted
(amplitude: 1 = right, below 1 = predicted contrasts too large). Station-cluster bootstrap SE for differences in MSE."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np, pandas as pd
out = {}
for tag, dd, yr in [('AL', ROOT + 'app_alabama/', 2022), ('CO', ROOT + 'app_colorado/', 2013)]:
    D = pd.read_csv(f'pred_{tag}.csv'); meta = pd.read_csv(dd + f'data/ref_{yr}.csv').set_index('id'); P = pd.concat([pd.read_csv(dd + f'data/era5_daily_{yr}.csv'), pd.read_csv(dd + f'data/merra2_daily_{yr}.csv')]); P = P[P.date.isin(D.day.unique())]
    for nm, g in P.groupby('product'):                          # nearest cell, and nearest cell adjusted to the station elevation with the day's lapse rate of that product
        cells = g[['lat', 'lon', 'dem']].drop_duplicates().values; near = {s: np.argmin((cells[:, 0] - m.lat) ** 2 + ((cells[:, 1] - m.lon) * np.cos(np.radians(m.lat))) ** 2) for s, m in meta.iterrows()}
        W = g.pivot_table(index='date', columns=['lat', 'lon'], values='tmax'); key = [(cells[j, 0], cells[j, 1]) for j in range(len(cells))]; lapse = {dy: np.polyfit(cells[:, 2], W.loc[dy, key].values.astype(float), 1)[0] for dy in W.index}
        D[nm] = [W.loc[r.day, key[near[r.id]]] for r in D.itertuples()]; D[nm + ' adj'] = [W.loc[r.day, key[near[r.id]]] + lapse[r.day] * (meta.loc[r.id, 'elev_m'] - cells[near[r.id], 2]) for r in D.itertuples()]
    names = sorted(P['product'].unique()); D['Mean of 3'] = D[names].mean(1); D['Mean of 3 adj'] = D[[n + ' adj' for n in names]].mean(1)
    cv = [o for o in json.load(open(dd + 'cvday_2022.json')) if o['method'] in ('Calibration only', 'Full')]; C = pd.DataFrame([{'day': o['day'], 'id': s, o['method']: p} for o in cv for s, p in zip(o['test_ids'], o['pred'])]).groupby(['day', 'id']).first().reset_index()
    D = D.merge(C, on=['day', 'id'], how='inner'); cols = ['perday', 'shared', 'shared_constB'] + names + [n + ' adj' for n in names] + ['Mean of 3', 'Mean of 3 adj', 'Calibration only', 'Full']
    Z = D.copy()
    for c in ['obs'] + cols: Z[c] = D[c] - D.groupby('day')[c].transform('mean')
    ids = np.array(sorted(Z.id.unique())); rng = np.random.default_rng(1); Bt = rng.integers(0, len(ids), (4000, len(ids)))
    def mse(c):
        g = ((Z[c] - Z.obs) ** 2).groupby(Z.id).agg(['sum', 'count']).reindex(ids); s, n = g['sum'].values, g['count'].values; return s.sum() / n.sum(), s[Bt].sum(1) / n[Bt].sum(1)
    f0, b0 = mse('shared'); out[tag] = {}; print(f'\n== {tag}: {len(Z)} station-days, {len(ids)} stations; SD of centred observations {Z.obs.std():.3f}')
    for c in cols:
        f, b = mse(c); slope = float((Z.obs * Z[c]).sum() / (Z[c] ** 2).sum()); cor = float(np.corrcoef(Z.obs, Z[c])[0, 1]); cs = float(np.sqrt(((slope * Z[c] - Z.obs) ** 2).mean()))
        out[tag][c] = dict(rmse=float(np.sqrt(f)), corr=cor, slope=slope, rmse_rescaled=cs, d_shared=float(f - f0), d_shared_se=float((b - b0).std()))
        print(f'  {c:18s} RMSE {np.sqrt(f):.3f}  corr {cor:.3f}  slope {slope:.2f}  RMSE after rescaling {cs:.3f}  dMSE vs shared {f-f0:+.3f} [{(b-b0).std():.3f}]')
json.dump(out, open('eval_nocal.json', 'w'), indent=1)
