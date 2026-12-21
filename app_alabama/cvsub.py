"""Daily CV with a sparser calibration network: in each fold, k of the training stations are kept (the same k stations on every day).
Test stations and folds as in cvday.py. Each (day, fold, method, k) is fitted independently.
Stores predictions and the leave-one-out terms for stacking (stack.loo_and_pred).
usage: python3 cvsub.py out.json K1,K2 [methods separated by |]"""
import numpy as np, pandas as pd, json, sys, time, os
from multiprocessing import Pool
import realfit as rf, cvday, stack
METH = ['Calibration only', 'ERA5 + cal', 'Diag', 'Full']
def keep_ids(meta, fold, k):
    tr = meta.id[np.setdiff1d(np.arange(len(meta)), cvday.folds(meta)[fold])].tolist()
    g = np.random.default_rng(7000 + 100 * fold + k); return set(g.choice(tr, size=k, replace=False))
def job(args):
    day, fold, meth, k = args; ref, meta, P = cvday.load(); names, typ = cvday.METHODS[meth]; diag = typ == 'diag'; K = len(names)
    r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    test_ids = set(meta.id[cvday.folds(meta)[fold]]); te = r[r.id.isin(test_ids)]; tr = r[r.id.isin(keep_ids(meta, fold, k))]
    if len(te) == 0 or len(tr) < 3: return None
    obs = []
    for kk, nm in enumerate(names):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]])
            obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': K, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]
    c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    d = rf.Data(obs, K, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000); t0 = time.time()
    s0 = rf.th_start(d, diag); s1 = s0.copy(); s1[1] = np.log(3.0); s1[2] = np.log(.3)
    th, fval = rf.fit(d, diag, eta=2.0, starts=[s0, s1])
    yj, mu, s2, pm, pv = stack.loo_and_pred(d, th, diag)
    return {'day': day, 'fold': fold, 'method': meth, 'k': k, 'train_ids': tr.id.tolist(), 'test_ids': te.id.tolist(), 'obs': te.tmax.tolist(),
            'pred': (pm + c).tolist(), 'pv': pv.tolist(), 'yj': yj.tolist(), 'mu': mu.tolist(), 's2': s2.tolist(),
            'sec': round(time.time() - t0, 1), 'theta': th.tolist(), 'tau': np.exp(th[3:4 + K]).tolist()}
if __name__ == '__main__':
    ks = [int(x) for x in sys.argv[2].split(',')]; meths = sys.argv[3].split('|') if len(sys.argv) > 3 else METH
    jobs = [(dd, f, me, k) for k in ks for dd in cvday.DAYS for me in meths for f in range(5)]
    res = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
    done = {(o['day'], o['fold'], o['method'], o['k']) for o in res}; jobs = [j for j in jobs if j not in done]
    jobs.sort(key=lambda j: j[2] != 'Full'); t0 = time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            if o is not None: res.append(o)
            if i % 40 == 0: json.dump(res, open(sys.argv[1], 'w')); print(len(res), round(time.time() - t0), flush=True)
    json.dump(res, open(sys.argv[1], 'w'))
