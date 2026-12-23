"""SADF_stage43: predictive intervals with the predictive standard deviations rescaled by leave-one-out residuals of the training stations.
For each fold, c_F^2 = mean over training station-days of (plug-in leave-one-out residual of Full-S / its leave-one-out predictive SD)^2, and
c_J^2 = mean of (exact leave-one-out residual of the calibration data alone / its plug-in leave-one-out predictive SD)^2; both shared over the 73 days.
The predictive SDs of the two predictors at the held-out stations are multiplied by c_F and c_J; the interval is that of the mixture with weights (1 - w, w), as in stage 20.
Only training stations enter c_F, c_J and w. usage: python3 recal.py REGION_DIR TAG"""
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
    pp, pe = rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000; d = rf.Data(obs, 3, pp, pe); yj, mu, s2, pm, pv = stack.loo_and_pred(d, np.array(o['Fs_theta']), False); assert np.allclose(pm + c, o['Fs_pred'], atol=1e-6) and np.allclose(yj - mu, o['Fs_res'], atol=1e-5)
    oj = [{'src': 0, 'pts': q['pts'], 'elev': q['elev'], 'y': q['y'] + c} for q in st]; cj = float(np.mean([q['y'] for q in oj]))
    for q in oj: q['y'] -= cj
    dj = rf.Data(oj, 0, pp, pe); _, _, s2j, pmj, pvj = stack.loo_and_pred(dj, thJ, JT == 'diag')
    return dict(k=k, day=day, fold=fold, y=te.tmax.tolist(), mj=(pmj + cj).tolist(), vj=pvj.tolist(), mf=(pm + c).tolist(), vf=pv.tolist(), zF=((yj - mu) / np.sqrt(s2)).tolist(), zJ=(np.array(o['J_exact']) / np.sqrt(s2j)).tolist(), rF=(yj - mu).tolist(), sF=np.sqrt(s2).tolist(), rJ=list(o['J_exact']), sJ=np.sqrt(s2j).tolist())
def cover(y, mj, sj, mf, sf, w, lev):
    cdf = lambda x, i: (1 - w[i]) * norm.cdf(x, mj[i], sj[i]) + w[i] * norm.cdf(x, mf[i], sf[i]); a_ = (1 - lev) / 2; B = lambda i: (min(mj[i], mf[i]) - 14 * max(sj[i], sf[i]), max(mj[i], mf[i]) + 14 * max(sj[i], sf[i]))
    lo = np.array([brentq(lambda x: cdf(x, i) - a_, *B(i)) for i in range(len(y))]); hi = np.array([brentq(lambda x: cdf(x, i) - (1 - a_), *B(i)) for i in range(len(y))]); return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))
if __name__ == '__main__':
    out = {}
    for k in (5, 8, 0):
        F = json.load(open(f'{ROOT}stage47/sc/f73_{tag}_k{k}.json')); src = json.load(open('cvday_2022.json')) if k == 0 else [o for o in json.load(open('cvsub_2022.json')) if o['k'] == k]; TJ = {(o['day'], o['fold']): np.array(o['theta']) for o in src if o['method'] == 'Calibration only'}
        W = {f: wres(np.vstack([np.c_[o['J_exact'], o['Fs_res']] for o in F if o['fold'] == f])) for f in range(5)}
        with Pool(2) as p: R = p.map(job, [(k, o['day'], o['fold'], o, TJ[(o['day'], o['fold'])]) for o in F], chunksize=8)
        cF = {f: float(np.sqrt(np.mean(np.concatenate([r['zF'] for r in R if r['fold'] == f]) ** 2))) for f in range(5)}; cJ = {f: float(np.sqrt(np.mean(np.concatenate([r['zJ'] for r in R if r['fold'] == f]) ** 2))) for f in range(5)}
        cJm = {f: float(np.median(np.abs(np.concatenate([r['zJ'] for r in R if r['fold'] == f]))) / 0.6745) for f in range(5)}; cFm = {f: float(np.median(np.abs(np.concatenate([r['zF'] for r in R if r['fold'] == f]))) / 0.6745) for f in range(5)}
        from scipy.optimize import minimize
        def lsc(f):   # scales (c_J, c_F) maximising the leave-one-out log score of the mixture over the training station-days of fold f
            g = lambda key: np.concatenate([r[key] for r in R if r['fold'] == f]); rJ, sJ, rF, sF = g('rJ'), g('sJ'), g('rF'), g('sF'); w_ = W[f]
            nl = lambda v: -np.log((1 - w_) * norm.pdf(rJ, 0, np.exp(v[0]) * sJ) + w_ * norm.pdf(rF, 0, np.exp(v[1]) * sF) + 1e-300).sum()
            return np.exp(minimize(nl, [0., 0.], method='Nelder-Mead').x)
        LS = {f: lsc(f) for f in range(5)}
        cat = lambda key: np.concatenate([r[key] for r in R]); y, mj, sj, mf, sf = cat('y'), cat('mj'), np.sqrt(cat('vj')), cat('mf'), np.sqrt(cat('vf')); fo = np.concatenate([[r['fold']] * len(r['y']) for r in R]); w = np.array([W[f] for f in fo]); aJ = np.array([cJ[f] for f in fo]); aF = np.array([cF[f] for f in fo]); bJ = np.array([LS[f][0] for f in fo]); bF = np.array([LS[f][1] for f in fo]); res = dict(cF=cF, cJ=cJ, cF_med=cFm, cJ_med=cJm, ls={f: LS[f].tolist() for f in range(5)})
        for lev in (.90, .95):
            z = norm.ppf(.5 + lev / 2); res[str(lev)] = dict(J=float(np.mean(np.abs(y - mj) <= z * sj)), Fs=float(np.mean(np.abs(y - mf) <= z * sf)), J_recal=float(np.mean(np.abs(y - mj) <= z * sj * aJ)), Fs_recal=float(np.mean(np.abs(y - mf) <= z * sf * aF)))
            res[str(lev)]['mix'], res[str(lev)]['width_mix'] = cover(y, mj, sj, mf, sf, w, lev); res[str(lev)]['mix_recal'], res[str(lev)]['width_mix_recal'] = cover(y, mj, sj * aJ, mf, sf * aF, w, lev); res[str(lev)]['mix_ls'], res[str(lev)]['width_mix_ls'] = cover(y, mj, sj * bJ, mf, sf * bF, w, lev)
        out[str(k)] = res; print(tag, 'all' if k == 0 else k, 'log-score scales (cJ, cF)', [np.round(LS[f], 2).tolist() for f in range(5)], 'cF', [round(cF[f], 2) for f in range(5)], 'cJ', [round(cJ[f], 2) for f in range(5)], {lev: {a: round(100 * v, 1) if not a.startswith('width') else round(v, 2) for a, v in res[lev].items()} for lev in ('0.9', '0.95')}, flush=True)
        json.dump(out, open(f'{ROOT}stage49/recal_{tag}.json', 'w'), indent=1)
