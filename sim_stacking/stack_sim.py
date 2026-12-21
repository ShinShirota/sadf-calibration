"""SADF_stage5: stacking / selection over candidate estimation models, by LOO predictive density of the calibration data.
Candidates: J (calibration only), 1+J, Diag (M1), Full (M4, unrestricted B, eta=2).
For each candidate with fitted theta and marginal covariance V over its observations (calibration data last):
  Q = V^{-1}, LOO mean d_j - (Q d)_j / Q_jj, LOO var 1/Q_jj (hyperparameters held fixed).
Stacking weights maximize sum_j log sum_m w_m N(d_j; mu_mj, s2_mj). Error metric as in stage2 (centred grid MSE).
usage: python3 stack_sim.py out.json LAWS reps m design_seed"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, json, sys, time
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.stats import norm
sys.path.insert(0, ROOT + 'sim_core')
import sadf, sadf_lmc as lm, sadf_free as sf, stage2
def loo(V, d, m):
    Q = np.linalg.inv(V); g = Q @ d; q = np.diag(Q)[-m:]; return d[-m:] - g[-m:] / q, 1 / q
def stack_w(L):
    f = lambda v: -np.log(L @ (np.exp(v - v.max()) / np.exp(v - v.max()).sum()) + 1e-300).sum()
    o = minimize(f, np.zeros(L.shape[1]), method='BFGS'); w = np.exp(o.x - o.x.max()); return w / w.sum()
NAMES = ['J', '1+J', 'Diag', 'Full']
def fit_all(su, d, m):
    P, LD = [], []
    for S in [(), (0,)]:
        i = su.idx(S); th, _ = sadf.fit(su, i, False, d=d[i], free=sadf.FREE(S, False))
        V = su.V(th, False)[np.ix_(i, i)]; P.append(su.Cg(th)[:, i] @ np.linalg.solve(V, d[i])); LD.append(loo(V, d[i], m))
    i = su.idx((0, 1, 2)); th, _ = sadf.fit(su, i, False, d=d[i], free=sadf.FREE((0, 1, 2), False))
    V = su.V(th, False)[np.ix_(i, i)]; P.append(su.Cg(th)[:, i] @ np.linalg.solve(V, d[i])); LD.append(loo(V, d[i], m))
    th, i = lm.fit(su, d, eta=2.0, cal=True); V = sf.V(su, th)[np.ix_(i, i)]
    P.append((np.exp(th[0]) * su.kg(np.exp(th[1])) + sadf.P_beta)[:, i] @ np.linalg.solve(V, d[i])); LD.append(loo(V, d[i], m))
    return P, LD

def work(args):
    law, seed, reps, m, dseed = args; su = sadf.Setup(dseed, m); B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb)
    ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); rng = np.random.default_rng(seed)
    Kor = np.linalg.solve(V0, Cg0.T).T; err = lambda p, x: float((((p - x) @ su.H) ** 2).mean()); out = []
    for r in range(reps):
        z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:]; d[250:] += 1.0
        P, LD = fit_all(su, d, m)
        dj = d[-m:]; Lm = np.array([norm.pdf(dj, mu, np.sqrt(s2)) for mu, s2 in LD]).T; lpd = np.log(Lm).sum(0)
        row = {n: err(p, xg) for n, p in zip(NAMES, P)}; row['oracle'] = err(Kor @ d, xg); row['lpd'] = lpd.tolist()
        w4 = stack_w(Lm); row['w4'] = w4.tolist(); row['Stack4'] = err(sum(w * p for w, p in zip(w4, P)), xg)
        w2 = stack_w(Lm[:, [0, 3]]); row['w2'] = w2.tolist(); row['Stack2'] = err(w2[0] * P[0] + w2[1] * P[3], xg)
        row['Sel4'] = row[NAMES[int(np.argmax(lpd))]]; out.append(row)
    return law, out
if __name__ == '__main__':
    laws = sys.argv[2].split(','); reps = int(sys.argv[3]); m = int(sys.argv[4]); dseed = int(sys.argv[5])
    nchunk = max(2, reps // 25); chunk = reps // nchunk
    jobs = [(l, 500000 + 100000 * dseed + 1000 * m + 10 * k + j, chunk, m, dseed) for k, l in enumerate(laws) for j in range(nchunk)]
    res = {l: [] for l in laws}; t0 = time.time()
    with Pool(2) as p:
        for law, out in p.imap_unordered(work, jobs):
            res[law] += out; json.dump({'m': m, 'design_seed': dseed, 'rows': res}, open(sys.argv[1], 'w'))
            print(law, len(res[law]), round(time.time() - t0), flush=True)
