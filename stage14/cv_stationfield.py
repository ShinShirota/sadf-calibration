"""SADF_stage14: cross-validation of the model in which the stations have their own bias field (4 x 4 unrestricted bias covariance, stations = fourth source),
predicting the station value a_4 + X(s) + u_4(s) at held-out stations. Per-day fits with the LKJ(2) penalty, all training stations, every third analysed day. Resumable.
usage: python3 cv_stationfield.py REGION_DIR TAG"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag = sys.argv[1], sys.argv[2]; sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
import realfit as rf, cvday, stack
S3 = np.sqrt(3.); CV = {(o['day'], o['fold']): o for o in json.load(open('cvday_2022.json')) if o['method'] == 'Full'}
def predict4(d, th):
    K = 4; V = rf.cov(d, th, False); Qy = np.linalg.solve(V, d.y); a, rX, rb = np.exp(th[:3]); B = rf.Bhat(th, K, False); z = S3 * d.Dp / rX; kx = (1 + z) * np.exp(-z); zb = S3 * d.Dp / rb; kb = (1 + zb) * np.exp(-zb)
    C = (a * kx + B[3][d.src_l][None, :] * kb) @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A * (d.src[None, :] == 3); return C @ Qy
def job(args):
    day, fold = args; o0 = CV[(day, fold)]; ref, meta, P = cvday.load(); r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    te = r[r.id.isin(o0['test_ids'])]; tr = r[~r.id.isin(o0['test_ids'])]; obs = []; names = cvday.METHODS['Full'][0]
    for kk, nm in enumerate(names):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    d = rf.Data(obs, 4, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000); t0 = time.time(); f3 = np.array(o0['theta'])
    starts = [np.r_[f3[:6], f3[6], 0., f3[7:13], 0., 0., 0., np.log(s)] for s in (.3, .8)]; th, fv = rf.fit(d, False, eta=2.0, starts=starts)
    return {'day': day, 'fold': fold, 'test_ids': te.id.tolist(), 'obs': te.tmax.tolist(), 'pred': (predict4(d, th) + c).tolist(), 'pred_full': o0['pred'], 'theta': th.tolist(), 'sec': round(time.time() - t0, 1)}
if __name__ == '__main__':
    out = f'{ROOT}stage14/cvsf_{tag}.json'; res = json.load(open(out)) if os.path.exists(out) else []; done = {(o['day'], o['fold']) for o in res}
    jobs = [(d_, f) for d_ in cvday.DAYS[::3] for f in range(5) if (d_, f) in CV and (d_, f) not in done]; t0 = time.time(); i = -1
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs)):
            assert o['test_ids'] == CV[(o['day'], o['fold'])]['test_ids']; res.append(o)
            if i % 6 == 0: json.dump(res, open(out, 'w'))
            if time.time() - t0 > 500: break
    json.dump(res, open(out, 'w')); print(tag, len(res), 'done; remaining', len(jobs) - i - 1, round(time.time() - t0), 's', 'mean sec', np.mean([o['sec'] for o in res]).round(1), flush=True)
