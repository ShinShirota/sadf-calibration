"""SADF_stage51: simulation of Section 6.6 with the actual positions of the application: cells of ERA5, ERA5-Land (points) and MERRA-2 (cell averages) as sources 1-3 and all stations as calibration points.
Distances are divided by the longer side of the region, so that the parameters of Section 6.1 apply. Prediction grid 11 x 11 inside the region. Location-dependent misspecification (bias SD, step, bumps) is defined in coordinates scaled to [0,1]^2.
J, Full (single data set) and Full-S (joint, B_t = c_t B, groups of 20) with stage47/joint.py.   usage: python3 layout_sim.py AL|CO LAW  -> l_{TAG}_{LAW}.json (resumes by group of 20, 5 groups)"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; [os.environ.setdefault(v, '1') for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')]
import sys, json, time, numpy as np, pandas as pd
sys.path[:0] = [ROOT + 'app_alabama', ROOT + 'stage47', ROOT + 'stage19', ROOT + 'sim_core', ROOT + 'sim_stacking', ROOT + 'sim_outside']
import realfit as rf, joint, stage2, harm, shared_sim as ss
tag, law = sys.argv[1:3]; dd, yr = {'AL': (ROOT + 'app_alabama/', 2022), 'CO': (ROOT + 'app_colorado/', 2013)}[tag]; out = f'{ROOT}stage51/l_{tag}_{law}.json'; S3 = np.sqrt(3.); G, NG = 20, 5; PO = 4.
QUAD = {'ERA5': [(0, 0)], 'ERA5-Land': [(0, 0)], 'MERRA-2': [(-.125, -.15625), (-.125, .15625), (.125, -.15625), (.125, .15625)]}; box = {'AL': (30.45, 35.0, -88.5, -84.9), 'CO': (35.8, 40.0, -110., -105.)}[tag]
la0 = (box[0] + box[1]) / 2; kx = 111.2 * np.cos(np.radians(la0)); side = max((box[1] - box[0]) * 111.2, (box[3] - box[2]) * kx); pr = lambda a: np.c_[(a[:, 1] - box[2]) * kx, (a[:, 0] - box[0]) * 111.2] / side
uv = lambda a: np.c_[(a[:, 1] - box[2]) / (box[3] - box[2]), (a[:, 0] - box[0]) / (box[1] - box[0])]
P = pd.concat([pd.read_csv(dd + f'data/era5_daily_{yr}.csv'), pd.read_csv(dd + f'data/merra2_daily_{yr}.csv')]); st = pd.read_csv(dd + f'data/ref_{yr}.csv'); obs, LL = [], []
for k, nm in enumerate(QUAD):
    for c in P[P['product'] == nm][['lat', 'lon']].drop_duplicates().values: q = c + np.array(QUAD[nm]); LL.append(q); obs.append(dict(src=k, pts=pr(q), elev=0., y=0.))
for c in st[['lat', 'lon']].values: LL.append(c[None]); obs.append(dict(src=3, pts=pr(c[None]), elev=0., y=0.))
g = np.linspace(.05, .95, 11); gg = np.array([[box[0] + v * (box[1] - box[0]), box[2] + u * (box[3] - box[2])] for u in g for v in g]); D0 = rf.Data(obs, 3, pr(gg), np.zeros(121)); D0.M = PO + PO * (D0.src[:, None] == D0.src[None]); m = len(st); iJ = np.where(D0.src == 3)[0]; H = np.eye(121) - 1 / 121
UV = uv(np.vstack(LL)); X = np.vstack([D0.lat_pts, pr(gg)]); mat = lambda D, r: (1 + S3 * D / r) * np.exp(-S3 * D / r); DX = np.hypot(*(X[:, None] - X[None]).transpose(2, 0, 1)); LX = np.linalg.cholesky(mat(DX, .3) + 1e-8 * np.eye(len(X)))
hl = harm.LAWS.get(law, dict(base=law)); B0, rb = stage2.LAWS[hl['base']]; nl = len(D0.lat_pts); isb = np.where(D0.src_l < 3)[0]; s_l = D0.src_l[isb]; Lu = np.linalg.cholesky(np.asarray(B0)[:3, :3][s_l][:, s_l] * mat(D0.D[np.ix_(isb, isb)], rb) + 1e-8 * np.eye(len(isb)))
sig = np.where(UV[isb, 0] < .5, *hl['amp']) if 'amp' in hl else np.ones(len(isb)); hk = np.zeros(len(isb))
if 'step' in hl: hk = np.array(hl['step'])[s_l] * (UV[isb, 0] + .3 * UV[isb, 1] > .65)
if 'bump3' in hl: hk = np.array(hl['bump3'])[s_l] * np.exp(-((UV[isb] - [.6, .5]) ** 2).sum(1) / (2 * .12 ** 2))
tau = np.r_[.2, .2, .2, .3][D0.src]; lam = hl.get('lam', 1.); DJ = D0.D[np.ix_(np.where(D0.src_l == 3)[0], np.where(D0.src_l == 3)[0])]
def draw(rng):
    x = LX @ rng.standard_normal(len(X)); f = x[:nl].copy(); f[isb] = lam * x[isb] + sig * (Lu @ rng.standard_normal(len(isb))) + hk
    return x[nl:], D0.A @ f + rng.normal(0, 2., 1)[0] + np.r_[rng.normal(0, 2., 3), 1.][D0.src] + tau * rng.standard_normal(D0.n)
class Dy: pass
def data(y): d = Dy(); d.__dict__.update(D0.__dict__); d.y = y; return d
def pred(th, y, want=False):
    V = rf.cov(D0, th, False); Q = np.linalg.inv(V); z = S3 * D0.Dp / np.exp(th[1]); p = (np.exp(th[0]) * ((1 + z) * np.exp(-z)) @ D0.A.T + PO) @ (Q @ y); return p, (Q @ y)[iJ] / np.diag(Q)[iJ]
S = json.load(open(out)) if os.path.exists(out) else dict(tag=tag, law=law, m=m, n=[int((D0.src == k).sum()) for k in range(4)], rows=[]); LI = rf.Lidx(3, False)
for q in range(len(S['rows']) // G, NG):
    t0 = time.time(); rng = np.random.default_rng(920000000 + 1000 * q + sum(map(ord, tag + law))); dat = [draw(rng) for _ in range(G)]; ds = [data(y) for _, y in dat]; TF = []
    for d in ds: t0_ = np.r_[0., np.log(.3), np.log(.3), np.log(.3) * np.ones(4), [np.log(np.sqrt(.5)) if i == j else 0. for i, j in LI]]; TF.append(joint.fit_scaled(rf, [d], t0_[None], maxfun=300)[0][0])
    TF = np.array(TF); B = np.mean([rf.Bhat(t, 3, False) for t in TF], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3)); sh = np.r_[np.median(TF[:, 2:7], 0), [np.log(L[i, j]) if i == j else L[i, j] for i, j in LI]]; TS, info = joint.fit_scaled(rf, ds, np.c_[TF[:, :2], np.tile(sh, (G, 1))])
    for (xg, y), tF, tS in zip(dat, TF, TS):
        yJ = y[iJ]; x = min((ss.minimize_J(DJ, yJ, s) if hasattr(ss, 'minimize_J') else ss.fitJ(DJ, yJ, s) for s in (np.log([1., .3, .3]),)), key=lambda v: 0); Q = np.linalg.inv(ss.VJfun(DJ, x)[0]); z = S3 * np.hypot(*(pr(gg)[:, None] - D0.lat_pts[D0.src_l == 3][None]).transpose(2, 0, 1)) / np.exp(x[1]); eJ = H @ (((np.exp(x[0]) * (1 + z) * np.exp(-z)) + PO) @ (Q @ yJ) - xg); r = []
        for j in range(m): kp = np.delete(np.arange(m), j); xx = ss.fitJ(DJ[np.ix_(kp, kp)], yJ[kp], x); QQ = np.linalg.inv(ss.VJfun(DJ, xx)[0]); r.append(float((QQ @ yJ)[j] / QQ[j, j]))
        pF, _ = pred(tF, y); pS, rS = pred(tS, y); eF, eS = H @ (pF - xg), H @ (pS - xg); S['rows'].append(dict(a=float((eJ ** 2).mean()), b=float((eF ** 2).mean()), bs=float((eS ** 2).mean()), cs=float((eJ * eS).mean()), rJx=r, rFs=rS.tolist()))
    json.dump(S, open(out, 'w')); M = lambda k: np.mean([v[k] for v in S['rows'][-G:]]); print(tag, law, q, f'{time.time()-t0:.0f}s', info['success'], S['n'], 'a %.2f F/J %.2f Fs/J %.2f' % (M('a'), M('b') / M('a'), M('bs') / M('a')), 'sd log c %.2f' % np.std(info['logc']), flush=True)
