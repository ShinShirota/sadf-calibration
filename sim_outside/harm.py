"""SADF_stage6: data generation models outside the model family, where fusion can be harmful.
Latent field X ~ GP(0, alpha k(.; rX=0.3)) on all latent observation points and the grid; sources
  Y_k = a_k + agg{ lambda_k X + u_k + h_k }(cell or point) + eps,  calibration J = a_J + X + eta.
u_k: coregionalized Gaussian bias with matrix B0 and range rb (as before) times an amplitude field sigma(s);
h_k: deterministic shared bump. Laws:
  H1 shared local bump: h_k(s) = delta exp(-|s-c|^2/(2 w^2)), delta=2, w=0.08, c=(0.6,0.5), same for all sources; u from G1 (independent).
  H2 multiplicative: lambda_k = 0.5 for all sources; u from G1.
  H3 non-stationary bias amplitude: sigma(s)=0.3 for x<0.5 and 1.5 for x>=0.5, u from G5 (correlated).
Candidates and stacking as in stage5 (J, 1+J, Diag, Full; stacking of J and Full)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, json, sys, time
from multiprocessing import Pool
sys.path.insert(0, ROOT + 'sim_core'); sys.path.insert(0, ROOT + 'sim_stacking')
import sadf, stage2, stack_sim as ss
S3 = np.sqrt(3.0)
def locs(seed, m):
    g = np.random.default_rng(seed)
    s1 = np.c_[g.uniform(0, .75, 100), g.uniform(0, 1, 100)]; s2 = np.c_[g.uniform(.25, 1, 100), g.uniform(0, 1, 100)]
    cx = np.arange(.05, 1, .1); cy = np.arange(.30, .75, .1); q = np.array([-1 / 30, 0, 1 / 30])
    quad = np.array([[x + dx, y + dy] for x in cx for y in cy for dx in q for dy in q]); sj = g.uniform(0, 1, (m, 2))
    return np.vstack([s1, s2, quad, sj])
def mat(D, r): z = S3 * D / r; return (1 + z) * np.exp(-z)
LAWS = {'H1': dict(base='L1', bump=2.0), 'H2': dict(base='L1', lam=0.5), 'H3': dict(base='L6', amp=(0.3, 1.5)),
        'H1s': dict(base='L1', bump=1.0), 'H2s': dict(base='L1', lam=0.75),
        'H4': dict(base='L1', step=(2.0, 1.5, -1.0)), 'H5': dict(base='L1', lam=0.3), 'H6': dict(base='L1', bump3=(3.0, 3.0, -3.0))}
class Gen:
    def __init__(s, su, dseed, m, law):
        s.su = su; s.m = m; Q = locs(dseed, m); s.Q = Q; L = LAWS[law]; s.L = L
        assert np.allclose(sadf.dist(Q, Q), su.D)
        P = np.vstack([Q, su.grid]); s.LX = np.linalg.cholesky(mat(sadf.dist(P, P), .3) + 1e-8 * np.eye(len(P)))
        B0, rb = stage2.LAWS[L['base']]; Kb = mat(sadf.dist(Q[:650], Q[:650]), rb)
        s.Lu = np.linalg.cholesky(np.kron(B0[:3, :3], Kb) + 1e-8 * np.eye(1950))
        s.sig = np.ones(650)
        if 'amp' in L: s.sig = np.where(Q[:650, 0] < .5, L['amp'][0], L['amp'][1])
        s.h = np.zeros(650)
        if 'bump' in L: s.h = L['bump'] * np.exp(-((Q[:650] - [.6, .5]) ** 2).sum(1) / (2 * .08 ** 2))
        s.lam = L.get('lam', 1.0); s.hk = np.zeros((3, 650))
        if 'step' in L:   # source-specific step across a line (front-like), x + 0.3 y > 0.65
            for k in range(3): s.hk[k] = L['step'][k] * (Q[:650, 0] + .3 * Q[:650, 1] > .65)
        if 'bump3' in L:
            for k in range(3): s.hk[k] = L['bump3'][k] * np.exp(-((Q[:650] - [.6, .5]) ** 2).sum(1) / (2 * .12 ** 2))
    def draw(s, rng):
        x = s.LX @ rng.standard_normal(s.LX.shape[0]); xq, xg = x[:650 + s.m], x[650 + s.m:]
        u = (s.Lu @ rng.standard_normal(1950)).reshape(3, 650) * s.sig
        src = np.zeros(650); own = [slice(0, 100), slice(100, 200), slice(200, 650)]
        for k in range(3): src[own[k]] = s.lam * xq[own[k]] + u[k, own[k]] + s.h[own[k]] + s.hk[k, own[k]]
        obs = np.concatenate([src[:200], src[200:650].reshape(50, 9).mean(1)])
        a = rng.standard_normal(3); off = np.concatenate([np.full(100, a[0]), np.full(100, a[1]), np.full(50, a[2])])
        d = np.concatenate([obs + off + .2 * rng.standard_normal(250), 1.0 + xq[650:] + .3 * rng.standard_normal(s.m)])
        return xg, d
from scipy.optimize import minimize
def stack_mean(y, M):
    """stacking of means: simplex weights minimizing sum_j (y_j - sum_c w_c mu_cj)^2 (leave-one-out means)."""
    C = M.shape[1]; o = minimize(lambda w: ((y - M @ w) ** 2).sum(), np.full(C, 1 / C), method='SLSQP', bounds=[(0, 1)] * C,
                                 constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}]); w = np.clip(o.x, 0, 1); return w / w.sum()
def work(args):
    law, seed, reps, m, dseed = args; su = sadf.Setup(dseed, m); G = Gen(su, dseed, m, law); rng = np.random.default_rng(seed)
    err = lambda p, x: float((((p - x) @ su.H) ** 2).mean()); out = []
    for r in range(reps):
        xg, d = G.draw(rng); P, LD = ss.fit_all(su, d, m)
        dj = d[-m:]; Lm = np.array([ss.norm.pdf(dj, mu, np.sqrt(s2)) for mu, s2 in LD]).T
        row = {n: err(p, xg) for n, p in zip(ss.NAMES, P)}
        w2 = ss.stack_w(Lm[:, [0, 3]]); row['w2'] = w2.tolist(); row['Stack2'] = err(w2[0] * P[0] + w2[1] * P[3], xg)
        w2m = stack_mean(dj, np.array([LD[0][0], LD[3][0]]).T); row['w2m'] = w2m.tolist(); row['Stack2m'] = err(w2m[0] * P[0] + w2m[1] * P[3], xg)
        w4 = ss.stack_w(Lm); row['Stack4'] = err(sum(w * p for w, p in zip(w4, P)), xg); row['lpd'] = np.log(Lm).sum(0).tolist(); out.append(row)
    return law, out
if __name__ == '__main__':
    laws = sys.argv[2].split(','); reps = int(sys.argv[3]); m = int(sys.argv[4]); dseed = int(sys.argv[5])
    nchunk = max(2, reps // 25); chunk = reps // nchunk
    jobs = [(l, 900000 + 100000 * dseed + 1000 * m + 10 * k + j, chunk, m, dseed) for k, l in enumerate(laws) for j in range(nchunk)]
    res = {l: [] for l in laws}; t0 = time.time()
    with Pool(2) as p:
        for law, out in p.imap_unordered(work, jobs):
            res[law] += out; json.dump({'m': m, 'design_seed': dseed, 'rows': res}, open(sys.argv[1], 'w')); print(law, len(res[law]), round(time.time() - t0), flush=True)
