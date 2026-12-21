"""SADF_stage11: test of whether a candidate data set J can be used as calibration data, with parameters shared over T replicates (same locations in every replicate).
H1: all K+1 data sets are sources, Gt unrestricted. H0: row J of Gt is constant (J is calibration data). LR = 2 T (nll_H0 - nll_H1), reference chi^2_K.
usage: python3 calcheck_shared.py out.json CASE reps m seed"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, ROOT + 'stage10'); import calcheck as C0
K, NS, TS = 3, 60, [1, 5, 20, 73]
def make(Gfun, src):
    S = jnp.array(src)
    def nll(p, Y, Dm):
        r = jnp.exp(p[0]); tau2 = jnp.exp(2 * p[1:5]); G = Gfun(p); V = G[S][:, S] * C0.kern(Dm, r) + jnp.diag(tau2[S]) + 1e-9 * jnp.eye(len(src))
        C = jnp.linalg.cholesky(V); Z = jax.scipy.linalg.solve_triangular(C, Y, lower=True); return (Y.shape[1] * jnp.sum(jnp.log(jnp.diag(C))) + .5 * jnp.sum(Z * Z)) / Y.shape[1]
    return jax.jit(jax.value_and_grad(nll))
def fit(vg, p0, Y, Dm):
    f = lambda p: tuple(np.asarray(v, float) for v in vg(jnp.array(p), Y, Dm)); lo = np.full(len(p0), -6.); hi = np.full(len(p0), 4.); lo[0], hi[0] = np.log(.03), np.log(3.)
    o = minimize(f, p0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)), options={'maxiter': 800}); return o.x, o.fun
def run(case, reps, m, seed):
    rng = np.random.default_rng(seed); al, r, Bt, tau = C0.truth(case); out = []; src = np.repeat(np.arange(4), [NS] * K + [m]); v0, v1 = make(C0.Gt_H0, src), make(C0.Gt_H1, src); Gt = Bt + al
    for rep in range(reps):
        X = rng.uniform(size=(K * NS + m, 2)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); V = Gt[src][:, src] * np.asarray(C0.kern(D, r)) + np.diag(tau[src] ** 2)
        Yall = np.linalg.cholesky(V) @ rng.standard_normal((len(src), max(TS))); Dm = jnp.array(D); row = {}
        for T in TS:
            Y = jnp.array(Yall[:, :T]); p0 = np.concatenate([[np.log(.3)], np.log([.3, .3, .3, .2]), C0.chol_par(np.eye(3) * .7 + .3), [0.]]); x0, f0 = fit(v0, p0, Y, Dm)
            G0 = np.asarray(C0.Gt_H0(jnp.array(x0))); starts = [np.concatenate([x0[:5], C0.chol_par(G0 + np.diag([0, 0, 0, 1e-3]))]), np.concatenate([[np.log(.3)], np.log([.3, .3, .3, .2]), C0.chol_par(np.eye(4) * .7 + .8)])]
            x1, f1 = min((fit(v1, s, Y, Dm) for s in starts), key=lambda t: t[1]); G1 = np.asarray(C0.Gt_H1(jnp.array(x1))); w = np.linalg.solve(G1 + 1e-10 * np.eye(4), np.ones(4)); amax = 1 / w.sum()
            row[T] = {'lr': float(2 * T * (f0 - f1)), 'dJ': float(G1[3, 3] - amax), 'vJ': float(w[3] * amax), 'amax': float(amax), 'alpha0': float(np.exp(x0[11]))}
        out.append(row)
    return out
if __name__ == '__main__':
    case, reps, m, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); t0 = time.time(); res = run(case, reps, m, seed)
    json.dump({'case': case, 'm': m, 'rows': res}, open(sys.argv[1], 'w'))
    print(case, m, len(res), f'{time.time()-t0:.0f}s', ' | '.join(f"T={T}: reject(chi2_3) {np.mean([o[T]['lr'] > 7.815 for o in res]):.2f}, median dJ {np.median([o[T]['dJ'] for o in res]):.3f}, alpha(H0) {np.median([o[T]['alpha0'] for o in res]):.2f}" for T in TS), flush=True)
