"""SADF_stage29: the cost of the wrong reading (Delta^2) and the minimax-regret predictor in the application.
Uses the unrestricted common-kernel fit of stage 25 (stations as 4th source, deviations from the 73-day means, all stations). Prediction points: centres of the ERA5-Land cells.
P_1, P_J, P_U as in the note; alpha_L,t = alpha_max,t - min_s alpha_max,s (Proposition 3). Minimax regret over the triangle {P_J, alpha_L P_1, alpha_max P_1}: centre of the smallest enclosing ball in the metric M.
usage: python3 hedge_real.py REGION_DIR TAG"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, json, numpy as np
dd, tag = sys.argv[1], sys.argv[2]; sys.argv = ['x', dd, tag, 'H1', '1', '-']; sys.path.insert(0, ROOT + 'stage25'); import unres_real as ur
rf, cvday = ur.rf, ur.cvday; S3 = np.sqrt(3.)
def centre(M, V):          # V: 3 x 2 vertices in coefficients of (P_J, P_1); returns coefficients of the minimax-regret predictor and the worst regret
    L = np.linalg.cholesky(M + 1e-12 * np.eye(2)); X = V @ L; best = None
    for i, j in ((0, 1), (0, 2), (1, 2)):
        c = (X[i] + X[j]) / 2; r2 = ((X[i] - c) ** 2).sum(); k = 3 - i - j
        if ((X[k] - c) ** 2).sum() <= r2 + 1e-12 and (best is None or r2 < best[1]): best = (c, r2)
    if best is None:
        a, b, c_ = X; d = 2 * (a[0] * (b[1] - c_[1]) + b[0] * (c_[1] - a[1]) + c_[0] * (a[1] - b[1])); ux = ((a @ a) * (b[1] - c_[1]) + (b @ b) * (c_[1] - a[1]) + (c_ @ c_) * (a[1] - b[1])) / d; uy = ((a @ a) * (c_[0] - b[0]) + (b @ b) * (a[0] - c_[0]) + (c_ @ c_) * (b[0] - a[0])) / d
        cc = np.array([ux, uy]); best = (cc, ((a - cc) ** 2).sum())
    return np.linalg.solve(L.T, best[0]), float(best[1])
if __name__ == '__main__':
    rng = np.random.default_rng(0)        # check of centre() against brute force
    for _ in range(200):
        A = rng.standard_normal((2, 2)); M = A @ A.T + .1 * np.eye(2); aL, aM = np.sort(rng.uniform(0, 3, 2)); V = np.array([[1, 0], [0, aL], [0, aM]]); c, r2 = centre(M, V); f = lambda q: max((v - q) @ M @ (v - q) for v in V)
        assert abs(f(c) - r2) < 1e-8 and all(f(c + .02 * rng.standard_normal(2)) >= r2 - 1e-9 for _ in range(30))
    h = json.load(open(f'{ROOT}stage25/{tag}_a1_all_H1.json')); days = h['days']; T = len(days); x = np.array(h['x']); r = np.exp(x[T]); D = ur.data(); ref, meta, P = cvday.load(); one = np.ones(4); rows = []
    B = rf.Bhat(np.r_[x[0], x[T], x[T], x[T + 1:]], 4, False); AM = np.array([1 / (one @ np.linalg.solve(B + np.exp(a) * np.outer(one, one), one)) for a in x[:T]]); aLs = AM - AM.min()
    for t, day in enumerate(days):
        d = D[day]; th = np.r_[x[t], x[T], x[T], x[T + 1:]]; V = rf.cov(d, th, False); G = B + np.exp(x[t]) * np.outer(one, one); q = P[(P['product'] == 'ERA5-Land') & (P.date == day)]; g = rf.proj(q.lat.values, q.lon.values); n = len(g); Hc = np.eye(n) - 1 / n
        z = S3 * np.sqrt(((g[:, None] - d.lat_pts[None]) ** 2).sum(-1)) / r; Kp = ((1 + z) * np.exp(-z)) @ d.A.T; Vi = np.linalg.inv(V); A1 = Hc @ Kp @ Vi; AJ = Hc @ (Kp * G[3, d.src][None, :]) @ Vi
        M = np.array([[np.trace(AJ @ V @ AJ.T), np.trace(AJ @ V @ A1.T)], [np.trace(AJ @ V @ A1.T), np.trace(A1 @ V @ A1.T)]]) / n; am, aL = AM[t], aLs[t]; dv = np.array([1., -am]); delta2 = float(dv @ M @ dv)
        c, r2 = centre(M, np.array([[1, 0], [0, aL], [0, am]])); PJ, P1 = AJ @ d.y, A1 @ d.y
        rows.append(dict(day=day, amax=float(am), aL=float(aL), delta2=delta2, emp=float(((PJ - am * P1) ** 2).mean()), varU=float(am * am * M[1, 1]), varJ=float(M[0, 0]), corr=float(M[0, 1] / np.sqrt(M[0, 0] * M[1, 1])), p=float(c[0]), a_rel=float(c[1] / am), worst=r2, emp_varU=float(((am * P1) ** 2).mean()), emp_varJ=float((PJ ** 2).mean())))
    R = lambda k: np.array([q[k] for q in rows]); json.dump(rows, open(f'{ROOT}stage29/hr_{tag}.json', 'w'))
    print(f"== {tag}: sums over {T} days (deg C^2 per grid point, means over days): Var P_U {R('varU').mean():.3f}, Var P_J {R('varJ').mean():.3f}, Delta^2 {R('delta2').mean():.3f} (empirical {R('emp').mean():.3f}); corr(P_J, P_U) median {np.median(R('corr')):.2f}")
    print(f"   Delta / SD(P_U): median over days {np.median(np.sqrt(R('delta2') / R('varU'))):.2f} (IQR {np.percentile(np.sqrt(R('delta2') / R('varU')), 25):.2f}-{np.percentile(np.sqrt(R('delta2') / R('varU')), 75):.2f}); RMS Delta {np.sqrt(R('delta2').mean()):.2f} C; worst regret of one-sided choice {R('delta2').mean():.3f} vs minimax {R('worst').mean():.3f} (Delta^2/4 = {R('delta2').mean()/4:.3f})")
    print(f"   minimax predictor p P_J + a P_1: p median {np.median(R('p')):.2f} (IQR {np.percentile(R('p'), 25):.2f}-{np.percentile(R('p'), 75):.2f}); a / alpha_max median {np.median(R('a_rel')):.2f}; alpha_L / alpha_max median {np.median(R('aL') / R('amax')):.2f}")
