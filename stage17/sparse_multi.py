"""SADF_stage17: shared-structure candidates with 5 or 8 training stations (every third analysed day).
step fit4: per-day fits of the model with a bias field for the stations (K = 4), resumable -> s4_TAG_kK.json
step cand: for each (day, fold): Fs (Full, bias structure shared: two-step from the 73 per-day Full fits of the fold) and S (station bias field, shared part from fit4),
           held-out predictions and plug-in leave-one-out residuals (per-day parameters few, so plug-in ~ re-estimated) -> cand_TAG_kK.json
usage: python3 sparse_multi.py REGION_DIR TAG K fit4|cand"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag, KST, step = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday, cvsub, stack
S3 = np.sqrt(3.); NAMES = cvday.METHODS['Full'][0]; OUT = ROOT + 'stage17/'
SUB = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvsub_2022.json')) if o['k'] == KST and o['method'] in ('Full', 'Calibration only')}; DAYS = [d_ for d_ in cvday.DAYS[::3]]
def build(day, fold, K):
    o0 = SUB[(day, fold, 'Full')]; ref, meta, P = cvday.load(); r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    tr = r[r.id.isin(o0['train_ids'])]; te = r[r.id.isin(o0['test_ids'])]; assert tr.id.tolist() == o0['train_ids'] and te.id.tolist() == o0['test_ids']; obs = []
    for kk, nm in enumerate(NAMES):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    return rf.Data(obs, K, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000), c, te, tr
def fit4(args):
    day, fold = args; d, c, te, tr = build(day, fold, 4); f3 = np.array(SUB[(day, fold, 'Full')]['theta']); t0 = time.time()
    th, fv = rf.fit(d, False, eta=2.0, starts=[np.r_[f3[:6], f3[6], 0., f3[7:13], 0., 0., 0., np.log(s)] for s in (.3, .8)]); return {'day': day, 'fold': fold, 'theta': th.tolist(), 'sec': round(time.time() - t0, 1)}
def shared(TH, K):
    B = np.mean([rf.Bhat(t, K, False) for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(K)); return np.r_[np.median(TH[:, 2:4 + K], 0), [np.log(L[i, i]) if i == j else L[i, j] for (i, j) in rf.Lidx(K, False)]]
def two_fit(d, th0):
    Vb = None
    def aka(rX): z = S3 * d.D / rX; e = np.exp(-z); return d.A @ ((1 + z) * e) @ d.A.T, d.A @ (z * z * e) @ d.A.T
    Vb = rf.cov(d, th0, False) - np.exp(th0[0]) * aka(np.exp(th0[1]))[0]
    def f(x):
        a = np.exp(x[0]); K0, K1 = aka(np.exp(x[1])); V = a * K0 + Vb
        try: Lc = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(2)
        Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return .5 * (d.y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * a * (Wm * K0).sum(), .5 * a * (Wm * K1).sum()])
    return np.r_[minimize(f, th0[:2], jac=True, method='L-BFGS-B', bounds=rf.bounds(d, False)[:2], options={'maxiter': 60}).x, th0[2:]]
def pred_res(d, th, K):
    V = rf.cov(d, th, False); Q = np.linalg.inv(V); Qy = Q @ d.y; j = np.where(d.src == 3)[0]; a, rX, rb = np.exp(th[:3]); z = S3 * d.Dp / rX; C = a * (1 + z) * np.exp(-z)
    if K == 4: zb = S3 * d.Dp / rb; C = C + rf.Bhat(th, 4, False)[3][d.src_l][None, :] * (1 + zb) * np.exp(-zb)
    C = C @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A * (d.src[None, :] == 3); return C @ Qy, Qy[j] / Q[j, j]
_SH = {}
def cand(args):
    day, fold = args
    if fold not in _SH:
        S4 = json.load(open(f'{OUT}s4_{tag}_k{KST}.json')); _SH[fold] = (shared(np.array([o['theta'] for (dy, f, m), o in SUB.items() if f == fold and m == 'Full']), 3), shared(np.array([o['theta'] for o in S4 if o['fold'] == fold]), 4), {(o['day'], o['fold']): o for o in S4})
    sh3, sh4, S4d = _SH[fold]; o0 = SUB[(day, fold, 'Full')]; out = {'day': day, 'fold': fold, 'train_ids': o0['train_ids'], 'test_ids': o0['test_ids'], 'obs': o0['obs']}
    d, c, te, tr = build(day, fold, 3); th = two_fit(d, np.r_[np.array(o0['theta'])[:2], sh3]); p, r = pred_res(d, th, 3); out['Fs_pred'] = (p + c).tolist(); out['Fs_res'] = r.tolist()
    d4, c4, _, _ = build(day, fold, 4); th4 = two_fit(d4, np.r_[np.array(S4d[(day, fold)]['theta'])[:2], sh4]); p, r = pred_res(d4, th4, 4); out['S_pred'] = (p + c4).tolist(); out['S_res'] = r.tolist(); return out
if __name__ == '__main__':
    jobs = [(d_, f) for d_ in DAYS for f in range(5) if (d_, f, 'Full') in SUB]; t0 = time.time()
    if step == 'fit4':
        fn = f'{OUT}s4_{tag}_k{KST}.json'; res = json.load(open(fn)) if os.path.exists(fn) else []; done = {(o['day'], o['fold']) for o in res}; jobs = [j for j in jobs if j not in done]; i = -1
        with Pool(2) as p:
            for i, o in enumerate(p.imap_unordered(fit4, jobs)):
                res.append(o)
                if i % 6 == 0: json.dump(res, open(fn, 'w'))
                if time.time() - t0 > 500: break
        json.dump(res, open(fn, 'w')); print(tag, KST, 'fit4', len(res), 'remaining', len(jobs) - i - 1, round(time.time() - t0), 's', flush=True)
    else:
        with Pool(2) as p: res = p.map(cand, jobs)
        json.dump(res, open(f'{OUT}cand_{tag}_k{KST}.json', 'w')); print(tag, KST, 'cand', len(res), round(time.time() - t0), 's', flush=True)
