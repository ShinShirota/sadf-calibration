"""SADF_stage15: the model with a bias field for the stations (stations = fourth source, 4 x 4 unrestricted bias covariance), with the bias structure shared over days in two steps:
 step 1: per-day fits (stage14/cvsf_TAG.json);  step 2: for each fold, shared part = mean over days of the bias covariance and median of log r_b and log error SDs;
 then (alpha_t, rX_t) re-estimated per day with the shared part fixed.
Outputs, for each (day, fold): held-out predictions and plug-in leave-one-out residuals of the training stations, for the per-day and the two-step versions.
usage: python3 sf_shared.py REGION_DIR TAG"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag = sys.argv[1], sys.argv[2]; sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday
S3 = np.sqrt(3.); SF = {(o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage14/cvsf_{tag}.json'))}; NAMES = cvday.METHODS['Full'][0]
def build(day, fold):
    o0 = SF[(day, fold)]; ref, meta, P = cvday.load(); r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True); te = r[r.id.isin(o0['test_ids'])]; tr = r[~r.id.isin(o0['test_ids'])]; obs = []
    for kk, nm in enumerate(NAMES):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    return rf.Data(obs, 4, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000), c, te, tr
def pred_loo(d, th):
    V = rf.cov(d, th, False); Q = np.linalg.inv(V); Qy = Q @ d.y; j = np.where(d.src == 3)[0]; res = Qy[j] / Q[j, j]                       # leave-one-out residual of each training station
    a, rX, rb = np.exp(th[:3]); B = rf.Bhat(th, 4, False); z = S3 * d.Dp / rX; kx = (1 + z) * np.exp(-z); zb = S3 * d.Dp / rb; kb = (1 + zb) * np.exp(-zb)
    C = (a * kx + B[3][d.src_l][None, :] * kb) @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A * (d.src[None, :] == 3); return C @ Qy, res
def shared_part(fold):
    TH = np.array([o['theta'] for (dy, f), o in SF.items() if f == fold]); B = np.mean([rf.Bhat(t, 4, False) for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(4)); sh = np.median(TH[:, 2:8], 0); Lv = []
    for (i, j) in rf.Lidx(4, False): Lv.append(np.log(L[i, i]) if i == j else L[i, j])
    return np.r_[sh, Lv]
def job(args):
    day, fold = args; d, c, te, tr = build(day, fold); o0 = SF[(day, fold)]; th1 = np.array(o0['theta']); p1, r1 = pred_loo(d, th1); sh = shared_part(fold)
    def f(x):
        th = np.r_[x, sh]; V, dV = rf.cov(d, th, False, True)
        try: Lc = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(2)
        Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return .5 * (d.y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * (Wm * dV[0]).sum(), .5 * (Wm * dV[1]).sum()])
    b = rf.bounds(d, False)[:2]; o = minimize(f, th1[:2], jac=True, method='L-BFGS-B', bounds=b); th2 = np.r_[o.x, sh]; p2, r2 = pred_loo(d, th2)
    return {'day': day, 'fold': fold, 'test_ids': te.id.tolist(), 'train_ids': tr.id.tolist(), 'obs': te.tmax.tolist(), 'pred_perday': (p1 + c).tolist(), 'res_perday': r1.tolist(), 'pred_shared': (p2 + c).tolist(), 'res_shared': r2.tolist(), 'theta_shared': th2.tolist()}
if __name__ == '__main__':
    t0 = time.time()
    with Pool(2) as p: res = p.map(job, sorted(SF))
    for o in res: assert np.allclose(o['pred_perday'], SF[(o['day'], o['fold'])]['pred'], atol=1e-5)
    json.dump(res, open(f'{ROOT}stage15/sf_{tag}.json', 'w')); print(tag, len(res), round(time.time() - t0), 's')
