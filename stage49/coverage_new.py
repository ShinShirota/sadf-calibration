"""SADF_stage49 (Full-S = joint estimate with B_t = c_t B; parameters of the day: alpha, r_X and log c with prior N(0,1)); after stage20: coverage of plug-in predictive intervals for the new basic form: J (calibration data alone), Fs (Full with shared bias structure) and the mixture
with weights (1 - w, w), w = the shared weight of the fold. Nominal 90% and 95% central intervals for the held-out station values.
usage: python3 coverage_new.py REGION_DIR TAG"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, os, pickle
from scipy.stats import norm
from scipy.optimize import brentq
dd, tag = sys.argv[1], sys.argv[2]; sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
import realfit as rf, cvday, stack
NAMES = cvday.METHODS['Full'][0]; JT = cvday.METHODS['Calibration only'][1]; wres = lambda R: float(np.clip(-(R[:, 0] @ (R[:, 1] - R[:, 0])) / max(((R[:, 1] - R[:, 0]) ** 2).sum(), 1e-300), 0, 1))
def job(args):
    k, day, fold, o, thJ = args; ref, meta, P = cvday.load(); r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True); te = r[r.id.isin(o['test_ids'])]; tr = r[r.id.isin(o['train_ids'])]; obs = []
    for kk, nm in enumerate(NAMES):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    st = [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; obs += st; c = float(np.mean([q['y'] for q in obs]))
    for q in obs: q['y'] -= c
    pp, pe = rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000; d = rf.Data(obs, 3, pp, pe); _, _, _, pm, pv = stack.loo_and_pred(d, np.array(o['Fs_theta']), False); assert np.allclose(pm + c, o['Fs_pred'], atol=1e-6)
    th = np.array(o['Fs_theta']); S3 = np.sqrt(3.)
    def aka(rX): z = S3 * d.D / rX; e = np.exp(-z); return d.A @ ((1 + z) * e) @ d.A.T, d.A @ (z * z * e) @ d.A.T
    V0 = rf.cov(d, np.r_[th[:7], [-40. if a_ == b_ else 0. for (a_, b_) in rf.Lidx(3, False)]], False) - np.exp(th[0]) * aka(np.exp(th[1]))[0]; WK = rf.cov(d, th, False) - np.exp(th[0]) * aka(np.exp(th[1]))[0] - V0
    def grad(x):
        a = np.exp(x[0]); K0, K1 = aka(np.exp(x[1])); W_ = np.exp(x[2]) * WK; Vi = np.linalg.inv(a * K0 + W_ + V0); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return np.array([.5 * a * (Wm * K0).sum(), .5 * a * (Wm * K1).sum(), .5 * (Wm * W_).sum() + x[2]])
    def full(x):
        t_ = np.r_[x[:2], th[2:]]
        for p, (a_, b_) in enumerate(rf.Lidx(3, False)): t_[7 + p] = t_[7 + p] + x[2] / 2 if a_ == b_ else t_[7 + p] * np.exp(x[2] / 2)
        return t_
    x0 = np.r_[th[:2], 0.]; h = 1e-3; H = np.array([(grad(x0 + h * e) - grad(x0 - h * e)) / (2 * h) for e in np.eye(3)]); H = (H + H.T) / 2; ev, U = np.linalg.eigh(H); ev = np.maximum(ev, 1e-2); b = rf.bounds(d, False)[:2]
    rs = np.random.default_rng(abs(hash((day, fold, k))) % (2 ** 32)); X = x0 + (rs.standard_normal((30, 3)) / np.sqrt(ev)) @ U.T; X = np.clip(X, [b[0][0], b[1][0], -6.], [b[0][1], b[1][1], 6.]); mL, vL = [], []
    for x in X: _, _, _, pm_, pv_ = stack.loo_and_pred(d, full(x), False); mL.append((pm_ + c).tolist()); vL.append(pv_.tolist())
    oj = [{'src': 0, 'pts': q['pts'], 'elev': q['elev'], 'y': q['y'] + c} for q in st]; cj = float(np.mean([q['y'] for q in oj]))
    for q in oj: q['y'] -= cj
    dj = rf.Data(oj, 0, pp, pe); _, _, _, pmj, pvj = stack.loo_and_pred(dj, thJ, JT == 'diag'); return k, day, fold, te.tmax.tolist(), (pmj + cj).tolist(), pvj.tolist(), (pm + c).tolist(), pv.tolist(), mL, vL
if __name__ == '__main__':
    out = {}; recs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb'))
    for k in (5, 8, 0):
        F = json.load(open(f'{ROOT}stage47/sc/f73_{tag}_k{k}.json')); src = json.load(open('cvday_2022.json')) if k == 0 else [o for o in json.load(open('cvsub_2022.json')) if o['k'] == k]; TJ = {(o['day'], o['fold']): np.array(o['theta']) for o in src if o['method'] == 'Calibration only'}
        W = {f: wres(np.vstack([np.c_[o['J_exact'], o['Fs_res']] for o in F if o['fold'] == f])) for f in range(5)}; rc = {(r[1], r[2]): r for r in recs if r[0] == k}
        with Pool(2) as p: R = p.map(job, [(k, o['day'], o['fold'], o, TJ[(o['day'], o['fold'])]) for o in F])
        y, mj, vj, mf, vf, w = [], [], [], [], [], []
        for (_, day, fold, yy, a, b, c_, e, _m, _v) in R:
            assert np.allclose(a, rc[(day, fold)][5][0], atol=1e-5); y += yy; mj += a; vj += b; mf += c_; vf += e; w += [W[fold]] * len(yy)
        y, mj, sj, mf, sf_, w = map(np.array, (y, mj, np.sqrt(vj), mf, np.sqrt(vf), w)); res = {}
        for lev in (.90, .95):
            z = norm.ppf(.5 + lev / 2); cj_ = np.mean(np.abs(y - mj) <= z * sj); cf = np.mean(np.abs(y - mf) <= z * sf_); cdf = lambda x, i: (1 - w[i]) * norm.cdf(x, mj[i], sj[i]) + w[i] * norm.cdf(x, mf[i], sf_[i]); a_ = (1 - lev) / 2
            lo = np.array([brentq(lambda x: cdf(x, i) - a_, min(mj[i], mf[i]) - 12 * max(sj[i], sf_[i]), max(mj[i], mf[i]) + 12 * max(sj[i], sf_[i])) for i in range(len(y))]); hi = np.array([brentq(lambda x: cdf(x, i) - (1 - a_), min(mj[i], mf[i]) - 12 * max(sj[i], sf_[i]), max(mj[i], mf[i]) + 12 * max(sj[i], sf_[i])) for i in range(len(y))])
            res[str(lev)] = dict(J=float(cj_), Fs=float(cf), mix=float(np.mean((y >= lo) & (y <= hi))), width_J=float(np.mean(2 * z * sj)), width_Fs=float(np.mean(2 * z * sf_)), width_mix=float(np.mean(hi - lo)))
        LP = {(o['day'], o['fold']): o for o in json.load(open('laplace_2022.json')) if o['k'] == k}; pit = []; pit2 = []; pitF = []; i0 = 0
        for (_, day, fold, yy, a, b, c_, e, mL, vL) in R:
            lp = LP.get((day, fold)); n_ = len(yy); sl = slice(i0, i0 + n_); i0 += n_
            FF = norm.cdf((y[sl][None, :] - np.array(mL)) / np.sqrt(np.array(vL))).mean(0); pitF += list(FF)
            if lp is None or list(np.round(lp['obs'], 6)) != list(np.round(yy, 6)): pit += [np.nan] * n_; pit2 += [np.nan] * n_; continue
            FJ = norm.cdf((y[sl][None, :] - np.array(lp['mJ'])) / np.sqrt(np.array(lp['vJ']))).mean(0); pit += list((1 - w[sl]) * FJ + w[sl] * norm.cdf(y[sl], mf[sl], sf_[sl])); pit2 += list((1 - w[sl]) * FJ + w[sl] * FF)
        pit = np.array(pit); ok = ~np.isnan(pit); pit2 = np.array(pit2); pitF = np.array(pitF)
        for lev in (.90, .95): res[str(lev)]['mix_laplaceJ'] = float(np.mean((pit[ok] >= (1 - lev) / 2) & (pit[ok] <= 1 - (1 - lev) / 2))); res[str(lev)]['n_laplace'] = int(ok.sum()); cv = lambda p_: float(np.mean((p_ >= (1 - lev) / 2) & (p_ <= 1 - (1 - lev) / 2))); res[str(lev)]['mix_laplace'] = cv(pit2[ok]); res[str(lev)]['Fs_laplace'] = cv(pitF)
        out[str(k)] = res; print(tag, 'all' if k == 0 else k, {lev: {a: round(100 * v, 1) if not a.startswith('width') else round(v, 2) for a, v in r.items()} for lev, r in res.items()}, flush=True)
    json.dump(out, open(f'{ROOT}stage49/coverage_{tag}.json', 'w'), indent=1)
