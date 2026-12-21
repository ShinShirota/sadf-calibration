"""SADF_stage10: can a candidate data set J be used as calibration data?
All K+1 data sets are treated as sources with common Matern-3/2 kernel: Cov(Y_a(s), Y_b(t)) = Gt_ab k(s-t; r) + 1{same obs} tau_a^2.
  H1 (no calibration data): Gt = L L' unrestricted ((K+1) x (K+1)).
  H0 (J is calibration data): Gt = [[B + alpha 11', alpha 1], [alpha 1', alpha]], i.e. row J of Gt is constant (K equality constraints).
LR = 2 (loglik_H1 - loglik_H0), reference chi^2_K.  d_J = Gt_JJ - alpha_max(Gt) from the H1 fit.
usage: python3 calcheck.py out.json CASE reps m seed"""
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True)
K, NS = 3, 60
def kern(d, r): z = np.sqrt(3.) * d / r; return (1 + z) * jnp.exp(-z)
def unpack_L(v, n):
    L = jnp.zeros((n, n)); i, j = np.tril_indices(n); L = L.at[i, j].set(v); return L.at[np.arange(n), np.arange(n)].set(jnp.exp(jnp.diag(L)))
def Gt_H1(p): L = unpack_L(p[5:15], 4); return L @ L.T
def Gt_H0(p):
    L = unpack_L(p[5:11], 3); a = jnp.exp(p[11]); G = jnp.full((4, 4), a); return G.at[:3, :3].add(L @ L.T)
def make_nll(Gfun, src):
    S = jnp.array(src)
    def nll(p, y, Dm):
        r = jnp.exp(p[0]); tau2 = jnp.exp(2 * p[1:5]); G = Gfun(p); V = G[S][:, S] * kern(Dm, r) + jnp.diag(tau2[S]) + 1e-9 * jnp.eye(len(src))
        C = jnp.linalg.cholesky(V); z = jax.scipy.linalg.solve_triangular(C, y, lower=True); return jnp.sum(jnp.log(jnp.diag(C))) + .5 * z @ z
    return jax.jit(jax.value_and_grad(nll))
def fit(vg, p0, y, Dm):
    f = lambda p: tuple(np.asarray(v, float) for v in vg(jnp.array(p), y, Dm)); lo = np.full(len(p0), -6.); hi = np.full(len(p0), 4.); lo[0], hi[0] = np.log(.03), np.log(3.)
    o = minimize(f, p0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)), options={'maxiter': 600}); return o.x, o.fun
def chol_par(G):
    L = np.linalg.cholesky(G + 1e-8 * np.eye(len(G))); i, j = np.tril_indices(len(G)); v = L[i, j].copy(); v[i == j] = np.log(v[i == j]); return v
def truth(case):
    al, r = 1., .3; s = np.sqrt([.5, 1., 2.]); B = .6 * np.outer(s, s); np.fill_diagonal(B, s ** 2); Bt = np.zeros((4, 4)); Bt[:3, :3] = B
    if case == 'H1a': Bt[3, 3] = .25                                    # J has its own bias, independent of the sources' biases
    if case == 'H1b': Bt[3, 3] = .25; Bt[3, :3] = Bt[:3, 3] = .6 * .5 * s  # J has a bias correlated .6 with each source's bias
    if case == 'H1c': Bt += .25                                          # a bias shared by all data sets including J (not detectable)
    if case == 'H1d': Bt[3, 3] = .05                                    # small own bias
    return al, r, Bt, np.array([.3, .3, .3, .1])
def run(case, reps, m, seed):
    rng = np.random.default_rng(seed); al, r, Bt, tau = truth(case); out = []; src = np.repeat(np.arange(4), [NS] * K + [m]); v0, v1 = make_nll(Gt_H0, src), make_nll(Gt_H1, src)
    for rep in range(reps):
        X = rng.uniform(size=(K * NS + m, 2)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        Gt = Bt + al; V = Gt[src][:, src] * np.asarray(kern(D, r)) + np.diag(tau[src] ** 2); y = jnp.array(np.linalg.cholesky(V) @ rng.standard_normal(len(src))); Dm = jnp.array(D)
        p0 = np.concatenate([[np.log(.3)], np.log([.3, .3, .3, .2]), chol_par(np.eye(3) * .7 + .3), [0.]]); x0, f0 = fit(v0, p0, y, Dm)
        G0 = np.asarray(Gt_H0(jnp.array(x0))); starts = [np.concatenate([x0[:5], chol_par(G0 + np.diag([0, 0, 0, 1e-3]))]), np.concatenate([[np.log(.3)], np.log([.3, .3, .3, .2]), chol_par(np.eye(4) * .7 + .8)])]
        best = min((fit(v1, s, y, Dm) for s in starts), key=lambda t: t[1]); x1, f1 = best; G1 = np.asarray(Gt_H1(jnp.array(x1))); w = np.linalg.solve(G1 + 1e-10 * np.eye(4), np.ones(4)); amax = 1 / w.sum()
        out.append({'lr': float(2 * (f0 - f1)), 'dJ': float(G1[3, 3] - amax), 'd': (np.diag(G1) - amax).tolist(), 'vstar': (w * amax).tolist(), 'amax': float(amax), 'alpha0': float(np.exp(x0[11])), 'tauJ0': float(np.exp(x0[4])), 'tauJ1': float(np.exp(x1[4])), 'r0': float(np.exp(x0[0]))})
    return out
if __name__ == '__main__':
    case, reps, m, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); t0 = time.time(); res = run(case, reps, m, seed)
    al, r, Bt, tau = truth(case); Gt = Bt + al; w = np.linalg.solve(Gt, np.ones(4)); amax = 1 / w.sum()
    json.dump({'case': case, 'm': m, 'truth': {'alpha_max': amax, 'd': (np.diag(Gt) - amax).tolist(), 'vstar': (w * amax).tolist()}, 'rows': res}, open(sys.argv[1], 'w'))
    lr = np.array([o['lr'] for o in res]); print(case, m, len(res), f'{time.time()-t0:.0f}s', 'reject at 5%% (chi2_3=7.81): %.2f' % np.mean(lr > 7.815), 'mean LR %.2f' % lr.mean(), 'median dJ %.3f (true %.3f)' % (np.median([o['dJ'] for o in res]), Gt[3, 3] - amax), flush=True)
