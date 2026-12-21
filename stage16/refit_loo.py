"""SADF_stage16: candidates with the bias structure shared over days, and leave-one-out residuals for which the per-day parameters are re-estimated
without the station left out (the shared part is kept fixed).
 Fs: Full with (r_b, error SDs, B) shared (two-step: mean of B and medians of the logs over the 73 per-day fits of the fold), (alpha_t, rX_t) per day.
 S : stations with a bias field, shared part from stage15 (sf_TAG.json), (alpha_t, rX_t) per day.
 J : calibration data alone, all parameters per day; exact leave-one-out (all parameters re-estimated).
All training stations, every third analysed day. Resumable. usage: python3 refit_loo.py REGION_DIR TAG"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag = sys.argv[1], sys.argv[2]; sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday, stack
sys.argv = [sys.argv[0], dd, tag]; sys.path.insert(0, ROOT + 'stage15'); import sf_shared as SFm
S3 = np.sqrt(3.); CV = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvday_2022.json')) if o['method'] in ('Full', 'Calibration only')}; SF = {(o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage15/sf_{tag}.json'))}
def full_shared(fold):
    TH = np.array([o['theta'] for (dy, f, m), o in CV.items() if f == fold and m == 'Full']); B = np.mean([rf.Bhat(t, 3, False) for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3))
    return np.r_[np.median(TH[:, 2:7], 0), [np.log(L[i, i]) if i == j else L[i, j] for (i, j) in rf.Lidx(3, False)]]
class Two:
    """negative log likelihood in (log alpha, log rX) with the rest of theta fixed; optionally with observation `drop` removed"""
    def __init__(self, d, th):
        self.d = d; self.sh = th[2:]; self.Vb = rf.cov(d, th, False) - np.exp(th[0]) * self.aka(np.exp(th[1]))[0]
    def aka(self, rX):
        z = S3 * self.d.D / rX; e = np.exp(-z); A = self.d.A; return A @ ((1 + z) * e) @ A.T, A @ (z * z * e) @ A.T
    def f(self, x, keep):
        a = np.exp(x[0]); K0, K1 = self.aka(np.exp(x[1])); V = (a * K0 + self.Vb)[np.ix_(keep, keep)]; y = self.d.y[keep]
        try: Lc = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(2)
        Vi = np.linalg.inv(V); al = Vi @ y; Wm = Vi - np.outer(al, al); return .5 * (y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * a * (Wm * K0[np.ix_(keep, keep)]).sum(), .5 * a * (Wm * K1[np.ix_(keep, keep)]).sum()])
    def fit(self, x0, keep, bounds): return minimize(self.f, x0, args=(keep,), jac=True, method='L-BFGS-B', bounds=bounds, options={'maxiter': 60}).x
def loo_res(d, th, ksrc):
    Q = np.linalg.inv(rf.cov(d, th, False)); Qy = Q @ d.y; j = np.where(d.src == ksrc)[0]; return Qy[j] / Q[j, j]
def refit_res(d, th, ksrc):
    tw = Two(d, th); b = rf.bounds(d, False)[:2]; allk = np.arange(d.n); out = []
    for j in np.where(d.src == ksrc)[0]:
        x = tw.fit(th[:2], np.delete(allk, j), b); thj = np.r_[x, th[2:]]; Q = np.linalg.inv(rf.cov(d, thj, False)); out.append((Q @ d.y)[j] / Q[j, j])
    return np.array(out)
def job(args):
    day, fold = args; t0 = time.time(); o = {'day': day, 'fold': fold}
    # Fs
    d, te, tr, c, diag = stack.build(day, fold, 'Full'); th0 = np.r_[np.array(CV[(day, fold, 'Full')]['theta'])[:2], full_shared(fold)]; tw = Two(d, th0); x = tw.fit(th0[:2], np.arange(d.n), rf.bounds(d, False)[:2]); th = np.r_[x, th0[2:]]
    o['train_ids'] = tr.id.tolist(); o['test_ids'] = te.id.tolist(); o['Fs_pred'] = (stack.loo_and_pred(d, th, False)[3] + c).tolist(); o['Fs_plug'] = loo_res(d, th, 3).tolist(); o['Fs_refit'] = refit_res(d, th, 3).tolist()
    # S
    d4, c4, te4, tr4 = SFm.build(day, fold); th4 = np.array(SF[(day, fold)]['theta_shared']); assert tr4.id.tolist() == o['train_ids']; o['S_refit'] = refit_res(d4, th4, 3).tolist()
    # J: exact leave-one-out, all parameters re-estimated
    dj, tej, trj, cj, diagj = stack.build(day, fold, 'Calibration only'); thj = np.array(CV[(day, fold, 'Calibration only')]['theta']); rj = []
    for j in range(len(trj)):
        r = trj.reset_index(drop=True); keep = r.drop(j); obs = [{'src': dj.K, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in keep.itertuples()]; cc = float(np.mean([q['y'] for q in obs]))
        for q in obs: q['y'] -= cc
        dk = rf.Data(obs, dj.K, rf.proj([r.lat[j]], [r.lon[j]]), np.array([r.elev_m[j] / 1000])); tk, _ = rf.fit(dk, diagj, eta=2.0, starts=[thj]); rj.append(float(r.tmax[j] - (stack.loo_and_pred(dk, tk, diagj)[3][0] + cc)))
    o['J_exact'] = rj; o['sec'] = round(time.time() - t0, 1); return o
if __name__ == '__main__':
    out = f'{ROOT}stage16/rl_{tag}.json'; res = json.load(open(out)) if os.path.exists(out) else []; done = {(o['day'], o['fold']) for o in res}; jobs = [k for k in sorted(SF) if k not in done]; t0 = time.time(); i = -1
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs)):
            res.append(o)
            if i % 4 == 0: json.dump(res, open(out, 'w'))
            if time.time() - t0 > 480: break
    json.dump(res, open(out, 'w')); print(tag, len(res), 'done; remaining', len(jobs) - i - 1, round(time.time() - t0), 's; mean sec', np.mean([o['sec'] for o in res]).round(1), flush=True)
