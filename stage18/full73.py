"""SADF_stage18: the basic form on all 73 analysed days: calibration data alone (J, exact leave-one-out) and Full with the bias structure shared over days (Fs, two-step).
For each (day, fold): J_exact = leave-one-out residuals of the training stations with all parameters of J re-estimated; Fs_pred, Fs_res (plug-in; two per-day parameters).
K = 0 means all training stations. Resumable. usage: python3 full73.py REGION_DIR TAG K"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag, KST = sys.argv[1], sys.argv[2], int(sys.argv[3]); sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday, stack
S3 = np.sqrt(3.); NAMES = cvday.METHODS['Full'][0]; JN, JT = cvday.METHODS['Calibration only']; assert len(JN) == 0
src = json.load(open('cvday_2022.json')) if KST == 0 else [o for o in json.load(open('cvsub_2022.json')) if o['k'] == KST]
CV = {(o['day'], o['fold'], o['method']): o for o in src if o['method'] in ('Full', 'Calibration only')}
def stations(day, fold):
    o0 = CV[(day, fold, 'Full')]; ref, meta, P = cvday.load(); r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True); te = r[r.id.isin(o0['test_ids'])]
    tr = r[r.id.isin(o0['train_ids'])] if 'train_ids' in o0 else r[~r.id.isin(o0['test_ids'])]; assert te.id.tolist() == o0['test_ids']; return te.reset_index(drop=True), tr.reset_index(drop=True), P
def shared(fold):
    TH = np.array([o['theta'] for (dy, f, m), o in CV.items() if f == fold and m == 'Full']); B = np.mean([rf.Bhat(t, 3, False) for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3))
    return np.r_[np.median(TH[:, 2:7], 0), [np.log(L[i, i]) if i == j else L[i, j] for (i, j) in rf.Lidx(3, False)]]
_SH = {}
def job(args):
    day, fold = args; te, tr, P = stations(day, fold); t0 = time.time(); obs = []
    if fold not in _SH: _SH[fold] = shared(fold)
    for kk, nm in enumerate(NAMES):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    d = rf.Data(obs, 3, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000); th0 = np.r_[np.array(CV[(day, fold, 'Full')]['theta'])[:2], _SH[fold]]
    def aka(rX): z = S3 * d.D / rX; e = np.exp(-z); return d.A @ ((1 + z) * e) @ d.A.T, d.A @ (z * z * e) @ d.A.T
    Vb = rf.cov(d, th0, False) - np.exp(th0[0]) * aka(np.exp(th0[1]))[0]
    def f(x):
        a = np.exp(x[0]); K0, K1 = aka(np.exp(x[1])); V = a * K0 + Vb
        try: Lc = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(2)
        Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return .5 * (d.y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * a * (Wm * K0).sum(), .5 * a * (Wm * K1).sum()])
    th = np.r_[minimize(f, th0[:2], jac=True, method='L-BFGS-B', bounds=rf.bounds(d, False)[:2], options={'maxiter': 60}).x, th0[2:]]; yj, mu, s2, pm, pv = stack.loo_and_pred(d, th, False)
    out = {'day': day, 'fold': fold, 'train_ids': tr.id.tolist(), 'test_ids': te.id.tolist(), 'Fs_pred': (pm + c).tolist(), 'Fs_res': (yj - mu).tolist(), 'Fs_theta': th.tolist()}
    thj = np.array(CV[(day, fold, 'Calibration only')]['theta']); rj = []
    for j in range(len(tr)):
        keep = tr.drop(j); ob = [{'src': 0, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in keep.itertuples()]; cc = float(np.mean([q['y'] for q in ob]))
        for q in ob: q['y'] -= cc
        dk = rf.Data(ob, 0, rf.proj([tr.lat[j]], [tr.lon[j]]), np.array([tr.elev_m[j] / 1000])); tk, _ = rf.fit(dk, JT == 'diag', eta=2.0, starts=[thj]); rj.append(float(tr.tmax[j] - (stack.loo_and_pred(dk, tk, JT == 'diag')[3][0] + cc)))
    out['J_exact'] = rj; out['sec'] = round(time.time() - t0, 1); return out
if __name__ == '__main__':
    fn = f'{ROOT}stage18/f73_{tag}_k{KST}.json'; res = json.load(open(fn)) if os.path.exists(fn) else []; done = {(o['day'], o['fold']) for o in res}
    jobs = [(d_, f) for d_ in cvday.DAYS for f in range(5) if (d_, f, 'Full') in CV and (d_, f) not in done]; t0 = time.time(); i = -1
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs)):
            res.append(o)
            if i % 10 == 0: json.dump(res, open(fn, 'w'))
            if time.time() - t0 > 500: break
    json.dump(res, open(fn, 'w')); print(tag, KST, len(res), 'done; remaining', len(jobs) - i - 1, round(time.time() - t0), 's', flush=True)
