"""SADF_stage11: estimation without calibration data, with the covariance parameters shared over T replicates (same locations in every replicate).
Model (common kernel, zero means): Cov(Y_a(s), Y_b(t)) = G_ab k(s-t; r) + 1{same obs} tau_a^2, G = B + alpha 11' (K x K, unrestricted), fitted by maximum likelihood.
Reported: alpha_max = (1'G^{-1}1)^{-1}, v* = G^{-1}1 alpha_max, d_k = G_kk - alpha_max, and the predictor of the latent field on a grid with alpha' = alpha_max:
its correlation with the latent field (shape), its MSE, and its MSE after the best rescaling (amplitude removed), all relative to the oracle predictor (true parameters).
usage: python3 nocal_shared.py out.json MODEL reps seed"""
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True)
K, NS, NG, TS = 3, 60, 60, [1, 5, 20, 73]
kern = lambda d, r: (1 + np.sqrt(3.) * d / r) * jnp.exp(-np.sqrt(3.) * d / r)
def unpack_L(v, n):
    L = jnp.zeros((n, n)); i, j = np.tril_indices(n); L = L.at[i, j].set(v); return L.at[np.arange(n), np.arange(n)].set(jnp.exp(jnp.diag(L)))
SRC = np.repeat(np.arange(K), NS)
@jax.jit
def nll(p, Y, Dm):                                   # Y: n x T
    r = jnp.exp(p[0]); tau2 = jnp.exp(2 * p[1:4]); L = unpack_L(p[4:10], 3); G = L @ L.T
    V = G[SRC][:, SRC] * kern(Dm, r) + jnp.diag(tau2[SRC]) + 1e-9 * jnp.eye(K * NS); C = jnp.linalg.cholesky(V); Z = jax.scipy.linalg.solve_triangular(C, Y, lower=True)
    return (Y.shape[1] * jnp.sum(jnp.log(jnp.diag(C))) + .5 * jnp.sum(Z * Z)) / Y.shape[1]
vg = jax.jit(jax.value_and_grad(nll))
def chol_par(G):
    L = np.linalg.cholesky(G); i, j = np.tril_indices(len(G)); v = L[i, j].copy(); v[i == j] = np.log(v[i == j]); return v
def fit(Y, Dm):
    f = lambda p: tuple(np.asarray(v, float) for v in vg(jnp.array(p), Y, Dm)); best = None
    for G0 in (np.eye(3) * .7 + .8, np.eye(3) * 1.5 + .3):
        p0 = np.concatenate([[np.log(.3)], np.log([.3] * 3), chol_par(G0)]); lo = np.full(10, -6.); hi = np.full(10, 4.); lo[0], hi[0] = np.log(.03), np.log(3.)
        o = minimize(f, p0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)), options={'maxiter': 800})
        if best is None or o.fun < best.fun: best = o
    p = best.x; L = np.asarray(unpack_L(jnp.array(p[4:10]), 3)); return np.exp(p[0]), np.exp(p[1:4]), L @ L.T
def truth(model):
    al, r, tau = 1., .3, np.full(3, .3)
    if model == 'G5': s = np.sqrt([.5, 1., 2.]); B = .6 * np.outer(s, s); np.fill_diagonal(B, s ** 2)       # all sources share bias, delta* = 0.47
    if model == 'G1': B = np.diag([.25, .5, .5])                                                             # independent biases, delta* = 0.10
    if model == 'R2': B = np.zeros((3, 3)); B[1:, 1:] = [[1., .6], [.6, 1.]]                                # source 1 has no bias: delta* = 0
    if model == 'R2b': Lm = np.array([[.7, 0.], [-.5, .8], [.2, -.9]]); B = Lm @ Lm.T                          # rank 2, every source biased, delta* = 0?
    return al, r, tau, B
def summary(G):
    w = np.linalg.solve(G, np.ones(K)); amax = 1 / w.sum(); return amax, w * amax, np.diag(G) - amax
def pred(G, r, tau, a, D, Dg, Y): V = G[SRC][:, SRC] * np.asarray(kern(D, r)) + np.diag(tau[SRC] ** 2); return a * np.asarray(kern(Dg, r)) @ np.linalg.solve(V, Y)
def run(model, reps, seed):
    rng = np.random.default_rng(seed); al, r, tau, B = truth(model); G = B + al; out = []
    for rep in range(reps):
        X = rng.uniform(size=(K * NS, 2)); g = rng.uniform(size=(NG, 2)); P = np.vstack([g, X]); Dall = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); D = Dall[NG:, NG:]; Dg = Dall[:NG, NG:]; kk = np.asarray(kern(Dall, r))
        # joint draw of the latent field on grid + sources, T replicates
        S = np.zeros((NG + K * NS, NG + K * NS)); S[:NG, :NG] = al * kk[:NG, :NG]; S[:NG, NG:] = al * kk[:NG, NG:]; S[NG:, :NG] = S[:NG, NG:].T; S[NG:, NG:] = G[SRC][:, SRC] * kk[NG:, NG:] + np.diag(tau[SRC] ** 2)
        Z = np.linalg.cholesky(S + 1e-9 * np.eye(len(S))) @ rng.standard_normal((len(S), max(TS))); Xg, Y = Z[:NG], Z[NG:]; row = {}
        Po = pred(G, r, tau, al, D, Dg, Y); mo = ((Po - Xg) ** 2).mean()
        for T in TS:
            rh, th, Gh = fit(jnp.array(Y[:, :T]), jnp.array(D)); amax, vs, d = summary(Gh); Pm = pred(Gh, rh, th, amax, D, Dg, Y)   # evaluated on all 73 replicates
            c = (Pm * Xg).sum() / (Pm * Pm).sum(); cor = np.mean([np.corrcoef(Pm[:, t], Xg[:, t])[0, 1] for t in range(Y.shape[1])]); coro = np.mean([np.corrcoef(Po[:, t], Xg[:, t])[0, 1] for t in range(Y.shape[1])])
            row[T] = dict(amax=float(amax), vs=vs.tolist(), d=d.tolist(), r=float(rh), mse=float(((Pm - Xg) ** 2).mean() / mo), mse_scaled=float(((c * Pm - Xg) ** 2).mean() / mo), c=float(c), cor=float(cor), cor_or=float(coro))
        out.append(row)
    return out
if __name__ == '__main__':
    model, reps, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); res = run(model, reps, seed); al, r, tau, B = truth(model); amax, vs, d = summary(B + al)
    json.dump({'model': model, 'truth': dict(alpha=al, amax=float(amax), vs=vs.tolist(), d=d.tolist()), 'rows': res}, open(sys.argv[1], 'w'))
    print(model, len(res), f'{time.time()-t0:.0f}s', 'true alpha_max %.3f v* %s d %s' % (amax, np.round(vs, 2), np.round(d, 3)), flush=True)
    for T in TS:
        A = np.array([o[T]['amax'] for o in res]); print(f"  T={T:2d}: alpha_max median {np.median(A):.2f} IQR [{np.quantile(A,.25):.2f}, {np.quantile(A,.75):.2f}] | MSE/oracle with alpha_max {np.mean([o[T]['mse'] for o in res]):.2f}, after rescaling {np.mean([o[T]['mse_scaled'] for o in res]):.3f} | corr {np.mean([o[T]['cor'] for o in res]):.3f} (oracle {np.mean([o[T]['cor_or'] for o in res]):.3f}) | v* median {np.round(np.median([o[T]['vs'] for o in res], 0), 2)} | d median {np.round(np.median([o[T]['d'] for o in res], 0), 3)}", flush=True)
