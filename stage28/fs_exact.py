"""SADF_stage28: leave-one-out residuals of Full-S with the two parameters of the day (alpha_t, r_X,t) re-estimated without the station that is left out
(the shared structure is kept as estimated from the training stations of the fold). Input: stage18/f73_{TAG}_k{K}.json. Resumable.
usage: python3 fs_exact.py REGION_DIR TAG NPROC"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag, NP = sys.argv[1], sys.argv[2], int(sys.argv[3]); sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday, stack
S3 = np.sqrt(3.); NAMES = cvday.METHODS['Full'][0]; FN = f'{ROOT}stage28/fsx_{tag}.json'
def job(args):
    k, o = args; day = o['day']; ref, meta, P = cvday.load(); r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner'); tr = r[r.id.isin(o['train_ids'])].reset_index(drop=True); assert tr.id.tolist() == o['train_ids']
    prod = []
    for kk, nm in enumerate(NAMES):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); prod.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    th0 = np.array(o['Fs_theta']); res = []
    for j in range(len(tr)):
        keep = tr.drop(j); obs = [dict(q) for q in prod] + [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in keep.itertuples()]; c = float(np.mean([q['y'] for q in obs]))
        for q in obs: q['y'] -= c
        d = rf.Data(obs, 3, rf.proj([tr.lat[j]], [tr.lon[j]]), np.array([tr.elev_m[j] / 1000]))
        def aka(rX): z = S3 * d.D / rX; e = np.exp(-z); return d.A @ ((1 + z) * e) @ d.A.T, d.A @ (z * z * e) @ d.A.T
        Vb = rf.cov(d, th0, False) - np.exp(th0[0]) * aka(np.exp(th0[1]))[0]
        def f(x):
            a = np.exp(x[0]); K0, K1 = aka(np.exp(x[1])); V = a * K0 + Vb
            try: Lc = np.linalg.cholesky(V)
            except np.linalg.LinAlgError: return 1e12, np.zeros(2)
            Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return .5 * (d.y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * a * (Wm * K0).sum(), .5 * a * (Wm * K1).sum()])
        th = np.r_[minimize(f, th0[:2], jac=True, method='L-BFGS-B', bounds=rf.bounds(d, False)[:2], options={'maxiter': 60}).x, th0[2:]]; res.append(float(tr.tmax[j] - (stack.loo_and_pred(d, th, False)[3][0] + c)))
    return {'k': k, 'day': day, 'fold': o['fold'], 'Fs_exact': res}
if __name__ == '__main__':
    res = json.load(open(FN)) if os.path.exists(FN) else []; done = {(o['k'], o['day'], o['fold']) for o in res}
    jobs = [(k, o) for k in (0, 5, 8) for o in json.load(open(f'{ROOT}stage18/f73_{tag}_k{k}.json')) if (k, o['day'], o['fold']) not in done]; t0 = time.time(); i = -1
    with Pool(NP) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs)):
            res.append(o)
            if i % 20 == 0: json.dump(res, open(FN, 'w'))
            if time.time() - t0 > 530: break
    json.dump(res, open(FN, 'w')); print(tag, len(res), 'done; remaining', len(jobs) - i - 1, round(time.time() - t0), 's', flush=True)
