"""SADF_stage27: persistent bias by a decomposition into the mean over the 73 analysed days at each location and the deviations from it.
Deviations: products minus the mean of the cell, training stations minus their own mean; fitted as in stage 26 (Full per day, Full-S, calibration data alone).
Mean field (day = "mean"): one field per (k, fold): cell means and means of the training stations; Full and calibration data alone (single field; Fs_pred is then the Full prediction).
The prediction for a held-out station on a day is the predicted mean plus the predicted deviation. Based on SADF_stage26:
Days: every fifth day starting 5 January (73 days), two days after each analysed day; same stations, folds and subsets of training stations as before.
phase 1: per (k, day, fold): calibration data alone and Full fitted to the day (as real/cvsub.py), with plug-in leave-one-out terms.   k = 0: all training stations.
phase 2: per (k, day, fold): Full-S (two-step shared structure from the phase-1 fits of the fold) and exact leave-one-out residuals of the calibration data alone (as stage18/full73.py).
Resumable; each call works for about 9 minutes. usage: python3 confirm.py REGION_DIR TAG YEAR PHASE"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag, year, phase = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday, cvsub, stack
DAYS = list(cvday.DAYS) + ['mean']
_ref, _meta, _P = cvday.load(); _Pd = _P[_P.date.isin(cvday.DAYS)].copy(); _cm = _Pd.groupby(['product', 'lat', 'lon']).tmax.transform('mean'); PM = _Pd.assign(tmax=_cm).drop_duplicates(['product', 'lat', 'lon']).assign(date='mean'); PA = _Pd.assign(tmax=_Pd.tmax - _cm)
_Rd = _ref[_ref.date.isin(cvday.DAYS)]; SM = _Rd.groupby('id').tmax.mean()
# stage 40: a station that misses some of the 73 days has a mean over other days than the products; adjust it by the same difference computed from the products at the nearest cells (average of the three products)
def _shift(sid, lat, lon):
    have = _Rd[_Rd.id == sid].date; sh = []
    for nm in _Pd['product'].unique():
        E = _Pd[_Pd['product'] == nm]; c = E.drop_duplicates(['lat', 'lon']); c = c.assign(d=(c.lat - lat) ** 2 + (c.lon - lon) ** 2).sort_values('d').iloc[0]; cell = E[(E.lat == c.lat) & (E.lon == c.lon)].set_index('date').tmax; sh.append(cell.reindex(have).mean() - cell.mean())
    return float(np.mean(sh))
if os.environ.get('SADF_ADJ', '1') == '1': SM = SM - pd.Series({q.id: _shift(q.id, q.lat, q.lon) for q in _meta.itertuples() if q.id in SM.index})
S3 = np.sqrt(3.); NAMES = cvday.METHODS['Full'][0]; OUT = ROOT + 'stage40/'; F1 = f'{OUT}c1_{tag}.json'; F2 = f'{OUT}c2_{tag}.json'
def split(day, fold, k):
    ref, meta, P = cvday.load(); test_ids = set(meta.id[cvday.folds(meta)[fold]])
    r = meta.merge(SM.rename('tmax').reset_index(), on='id', how='inner').reset_index(drop=True) if day == 'mean' else meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    te = r[r.id.isin(test_ids)].reset_index(drop=True); tr = (r[~r.id.isin(test_ids)] if k == 0 else r[r.id.isin(cvsub.keep_ids(meta, fold, k))]).reset_index(drop=True)
    if day != 'mean': tr = tr.assign(tmax=tr.tmax - tr.id.map(SM).values)      # training stations: deviations from their own means; held-out stations keep the raw value (used only as the observation)
    return te, tr, (PM if day == 'mean' else PA)
def build(day, te, tr, P, names):
    obs = []
    for kk, nm in enumerate(names):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': len(names), 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    return rf.Data(obs, len(names), rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000), c
def job1(args):
    k, day, fold, meth = args; te, tr, P = split(day, fold, k)
    if len(te) == 0 or len(tr) < 3: return None
    names, typ = cvday.METHODS[meth]; diag = typ == 'diag'; d, c = build(day, te, tr, P, names); t0 = time.time(); s0 = rf.th_start(d, diag); s1 = s0.copy(); s1[1] = np.log(3.0); s1[2] = np.log(.3)
    th, fval = rf.fit(d, diag, eta=2.0, starts=[s0, s1]); yj, mu, s2, pm, pv = stack.loo_and_pred(d, th, diag)
    return {'k': k, 'day': day, 'fold': fold, 'method': meth, 'train_ids': tr.id.tolist(), 'test_ids': te.id.tolist(), 'obs': te.tmax.tolist(), 'pred': (pm + c).tolist(), 'res': (yj - mu).tolist(), 'theta': th.tolist(), 'sec': round(time.time() - t0, 1)}
CV, _SH = {}, {}; KS = [int(x) for x in os.environ.get('SADF_K', '0,5,8').split(',')]
def shared(k, fold):
    TH = np.array([o['theta'] for (kk, dy, f, m), o in CV.items() if kk == k and f == fold and m == 'Full' and dy != 'mean']); B = np.mean([rf.Bhat(t, 3, False) for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3))
    return np.r_[np.median(TH[:, 2:7], 0), [np.log(L[i, i]) if i == j else L[i, j] for (i, j) in rf.Lidx(3, False)]]
def job2(args):
    k, day, fold = args; te, tr, P = split(day, fold, k); t0 = time.time(); o0 = CV[(k, day, fold, 'Full')]; assert te.id.tolist() == o0['test_ids'] and tr.id.tolist() == o0['train_ids']
    if (k, fold) not in _SH: _SH[(k, fold)] = shared(k, fold)
    d, c = build(day, te, tr, P, NAMES); th0 = np.r_[np.array(o0['theta'])[:2], _SH[(k, fold)]]
    def aka(rX): z = S3 * d.D / rX; e = np.exp(-z); return d.A @ ((1 + z) * e) @ d.A.T, d.A @ (z * z * e) @ d.A.T
    Vb = rf.cov(d, th0, False) - np.exp(th0[0]) * aka(np.exp(th0[1]))[0]
    def f(x):
        a = np.exp(x[0]); K0, K1 = aka(np.exp(x[1])); V = a * K0 + Vb
        try: Lc = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(2)
        Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return .5 * (d.y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * a * (Wm * K0).sum(), .5 * a * (Wm * K1).sum()])
    th = np.array(o0['theta']) if day == 'mean' else np.r_[minimize(f, th0[:2], jac=True, method='L-BFGS-B', bounds=rf.bounds(d, False)[:2], options={'maxiter': 60}).x, th0[2:]]; yj, mu, s2, pm, pv = stack.loo_and_pred(d, th, False)
    out = {'k': k, 'day': day, 'fold': fold, 'Fs_pred': (pm + c).tolist(), 'Fs_res': (yj - mu).tolist(), 'Fs_theta': th.tolist()}; thj = np.array(CV[(k, day, fold, 'Calibration only')]['theta']); rj = []
    for j in range(len(tr)):
        keep = tr.drop(j); ob = [{'src': 0, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in keep.itertuples()]; cc = float(np.mean([q['y'] for q in ob]))
        for q in ob: q['y'] -= cc
        dk = rf.Data(ob, 0, rf.proj([tr.lat[j]], [tr.lon[j]]), np.array([tr.elev_m[j] / 1000])); tk, _ = rf.fit(dk, True, eta=2.0, starts=[thj]); rj.append(float(tr.tmax[j] - (stack.loo_and_pred(dk, tk, True)[3][0] + cc)))
    out['J_exact'] = rj; out['sec'] = round(time.time() - t0, 1); return out
if __name__ == '__main__':
    r1 = json.load(open(F1)) if os.path.exists(F1) else []; t0 = time.time(); i = -1
    if phase == 1:
        done = {(o['k'], o['day'], o['fold'], o['method']) for o in r1}; jobs = [(k, d_, f, m) for k in KS for d_ in ['mean'] + DAYS[:-1] for f in range(5) for m in ('Full', 'Calibration only') if (k, d_, f, m) not in done]; res, fn, fun = r1, F1, job1
    else:
        CV.update({(o['k'], o['day'], o['fold'], o['method']): o for o in r1}); res = json.load(open(F2)) if os.path.exists(F2) else []; done = {(o['k'], o['day'], o['fold']) for o in res}
        jobs = [(k, d_, f) for k in KS for d_ in ['mean'] + DAYS[:-1] for f in range(5) if (k, d_, f, 'Full') in CV and (k, d_, f) not in done]; fn, fun = F2, job2
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(fun, jobs)):
            if o is not None: res.append(o)
            if i % 20 == 0: json.dump(res, open(fn, 'w'))
            if time.time() - t0 > 530: break
    json.dump(res, open(fn, 'w')); print(tag, 'phase', phase, len(res), 'done; remaining', len(jobs) - i - 1, round(time.time() - t0), 's', flush=True)
