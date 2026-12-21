"""SADF real-data illustration, daily fields: daily maximum temperature, Colorado Plateau and southern Rocky Mountains 2013.
Each selected day is fitted independently (no parameters shared across days).
Days: every 5th day of 2022 starting 3 Jan (73 days). 5-fold CV over the reference stations, fold assignment fixed across days.
usage: python3 cvday.py out.json DAY_INDEX_RANGE(e.g. 0-10) [methods separated by |]"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
from multiprocessing import Pool
import realfit as rf
DD = ROOT + 'app_colorado/data/'
LATMIN = -90
DAYS = [str(d.date()) for d in pd.date_range('2013-01-03', '2013-12-31', freq='5D')]
QUAD = {'ERA5': [(0, 0)], 'ERA5-Land': [(0, 0)], 'MERRA-2': [(-.125, -.15625), (-.125, .15625), (.125, -.15625), (.125, .15625)]}
_cache = {}
def load():
    if _cache: return _cache['ref'], _cache['meta'], _cache['P']
    meta = pd.read_csv(DD + 'ref_2013.csv')[['id', 'lat', 'lon', 'elev_m']]
    ref = pd.read_csv(DD + 'ref_daily_2013.csv')
    P = pd.concat([pd.read_csv(DD + 'era5_daily_2013.csv'), pd.read_csv(DD + 'merra2_daily_2013.csv')])
    P = P[P.lat >= LATMIN]
    _cache.update(ref=ref, meta=meta, P=P); return ref, meta, P
METHODS = {'Calibration only': ([], 'diag'), 'ERA5 + cal': (['ERA5'], 'diag'), 'ERA5-Land + cal': (['ERA5-Land'], 'diag'),
           'MERRA-2 + cal': (['MERRA-2'], 'diag'), 'Diag': (['ERA5', 'ERA5-Land', 'MERRA-2'], 'diag'),
           'Full': (['ERA5', 'ERA5-Land', 'MERRA-2'], 'full')}
def folds(meta):
    perm = np.random.default_rng(2022).permutation(len(meta)); return np.array_split(perm, 5)
def job(args):
    day, fold, meth = args; ref, meta, P = load(); names, typ = METHODS[meth]; diag = typ == 'diag'; K = len(names)
    r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    test_ids = set(meta.id[folds(meta)[fold]]); te = r[r.id.isin(test_ids)]; tr = r[~r.id.isin(test_ids)]
    if len(te) == 0: return None
    obs = []
    for k, nm in enumerate(names):
        for _, q in P[(P['product'] == nm) & (P.date == day)].iterrows():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in QUAD[nm]])
            obs.append({'src': k, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': K, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]
    c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    d = rf.Data(obs, K, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000); t0 = time.time()
    s0 = rf.th_start(d, diag); s1 = s0.copy(); s1[1] = np.log(3.0); s1[2] = np.log(.3)
    th, fval = rf.fit(d, diag, eta=2.0, starts=[s0, s1])
    pred = rf.predict_cal(d, th, diag) + c
    out = {'day': day, 'fold': fold, 'method': meth, 'test_ids': te.id.tolist(), 'obs': te.tmax.tolist(), 'pred': pred.tolist(),
           'n': d.n, 'nll': fval, 'sec': round(time.time() - t0, 1), 'theta': th.tolist(), 'tau': np.exp(th[3:4 + K]).tolist()}
    if K: B = rf.Bhat(th, K, diag); s = np.sqrt(np.diag(B)); out['Bcor'] = (B / np.outer(s, s)).tolist(); out['Bsd'] = s.tolist()
    return out
if __name__ == '__main__':
    a, b = map(int, sys.argv[2].split('-')); meths = sys.argv[3].split('|') if len(sys.argv) > 3 else list(METHODS)
    jobs = [(DAYS[i], f, me) for i in range(a, min(b, len(DAYS))) for me in meths for f in range(5)]
    res = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
    done = {(o['day'], o['fold'], o['method']) for o in res}; jobs = [j for j in jobs if j not in done]
    jobs.sort(key=lambda j: j[2] != 'Full')  # slow ones first for load balance
    t0 = time.time()
    with Pool(2) as p:
        for o in p.imap_unordered(job, jobs):
            if o is None: continue
            res.append(o); json.dump(res, open(sys.argv[1], 'w'))
            if len(res) % 10 == 0: print(len(res), round(time.time() - t0), flush=True)
