"""SADF_stage12: latent-field variance that changes over replicates, bias structure shared.
Replicates fall in NGRP groups (e.g. seasons) with latent variance alpha_g; in replicate t of group g
  Cov(Y_a(s), Y_b(t)) = (M_ab + gamma_g) k(s-t; r) + 1{same obs} tau_a^2,   G_g = M + gamma_g 11'.
(M, gamma) is determined only up to M + c11', gamma_g - c; the identified set for the latent variance of group g is
  [gamma_g - min_h gamma_h, gamma_g + delta*(M)],  delta*(M) = (1'M^{-1}1)^{-1}... computed from G_g as alpha_max(G_g).
Bias: u_t = p + w_t with p fixed over replicates (covariance rho B) and w_t independent (covariance (1-rho) B).
MODE nocal: K sources, no calibration data. MODE test: K sources + candidate J (m points); H0: row J of M constant; LR vs chi^2_K.
usage: python3 vary_alpha.py out.json MODE MODEL rho reps seed"""
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True)
K, NS, MJ, NGRP, TS = 3, 60, 20, 4, [20, 72]; ANOM = os.environ.get('SADF_ANOM', '0') == '1'   # ANOM: subtract the mean over replicates at each location before fitting
ALPHA = np.array([.3, 1., 3., 10.])
kern = lambda d, r: (1 + np.sqrt(3.) * d / r) * jnp.exp(-np.sqrt(3.) * d / r)
def unpack_L(v, n):
    L = jnp.zeros((n, n)); i, j = np.tril_indices(n); L = L.at[i, j].set(v); return L.at[np.arange(n), np.arange(n)].set(jnp.exp(jnp.diag(L)))
def chol_par(G):
    L = np.linalg.cholesky(G + 1e-9 * np.eye(len(G))); i, j = np.tril_indices(len(G)); v = L[i, j].copy(); v[i == j] = np.log(v[i == j]); return v
def M_free(p, nd): L = unpack_L(p, nd); return L @ L.T
def M_H0(p, nd): L = unpack_L(p[:6], 3); return jnp.zeros((4, 4)).at[:3, :3].set(L @ L.T)          # J has no bias; gamma_g is then alpha_g
def make(Mfun, src, nd, nm):
    S = jnp.array(src); n = len(src)
    def nll(p, Ys, Dm, wts):                         # Ys: NGRP x n x Tg (zero-padded columns), wts: number of replicates per group
        r = jnp.exp(p[0]); tau2 = jnp.exp(2 * p[1:1 + nd]); M = Mfun(p[1 + nd:1 + nd + nm], nd); gam = jnp.exp(p[1 + nd + nm:]); Kk = kern(Dm, r); V0 = M[S][:, S] * Kk + jnp.diag(tau2[S]) + 1e-9 * jnp.eye(n)
        def one(g, Y, w):
            C = jnp.linalg.cholesky(V0 + g * Kk); Z = jax.scipy.linalg.solve_triangular(C, Y, lower=True); return w * jnp.sum(jnp.log(jnp.diag(C))) + .5 * jnp.sum(Z * Z)
        return jnp.sum(jax.vmap(one)(gam, Ys, wts)) / jnp.sum(wts)
    return jax.jit(jax.value_and_grad(nll))
def fit(vg, p0, args):
    f = lambda p: tuple(np.asarray(v, float) for v in vg(jnp.array(p), *args)); lo = np.full(len(p0), -7.); hi = np.full(len(p0), 5.); lo[0], hi[0] = np.log(.03), np.log(3.)
    o = minimize(f, p0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)), options={'maxiter': 1000, 'maxfun': 1500}); return o.x, o.fun
def truthB(model):
    if model == 'G5': s = np.sqrt([.5, 1., 2.]); B = .6 * np.outer(s, s); np.fill_diagonal(B, s ** 2)
    if model == 'R2b': Lm = np.array([[.7, 0.], [-.5, .8], [.2, -.9]]); B = Lm @ Lm.T
    return B
def amax(G): return 1 / np.linalg.solve(G, np.ones(len(G))).sum()
CON = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1]], float)
def run(mode, model, rho, reps, seed, bJ=0.):
    rng = np.random.default_rng(seed); B = truthB(model); r, out = .3, []; nd = K + (mode == 'test'); m = MJ if mode == 'test' else 0
    src = np.repeat(np.arange(nd), [NS] * K + ([m] if m else [])); tau = np.array([.3] * K + [.1])[:nd]; Bt = np.zeros((nd, nd)); Bt[:K, :K] = B
    if mode == 'test' and bJ > 0: Bt[K, K] = bJ                                   # alternative: J has its own bias
    n = len(src); v1 = make(M_free, src, nd, nd * (nd + 1) // 2); v0 = make(M_H0, src, nd, 6) if mode == 'test' else None
    for rep in range(reps):
        X = rng.uniform(size=(n, 2)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); Kk = np.asarray(kern(D, r)); Tm = max(TS); grp = np.arange(Tm) % NGRP
        Lb = np.linalg.cholesky(Bt[src][:, src] * Kk + 1e-9 * np.eye(n)); Lk = np.linalg.cholesky(Kk + 1e-9 * np.eye(n))
        P = np.sqrt(rho) * (Lb @ rng.standard_normal(n))[:, None]; Y = Lk @ rng.standard_normal((n, Tm)) * np.sqrt(ALPHA[grp]) + P + np.sqrt(1 - rho) * Lb @ rng.standard_normal((n, Tm)) + tau[src][:, None] * rng.standard_normal((n, Tm)); row = {}
        for T in TS:
            Tg = T // NGRP; YT = Y[:, :T] - (Y[:, :T].mean(1, keepdims=True) if ANOM else 0.); Ys = jnp.array(np.stack([YT[:, grp[:T] == g] for g in range(NGRP)])); args = (Ys, jnp.array(D), jnp.full(NGRP, float(Tg)))
            best = None
            for M0 in (np.eye(nd) * .7 + .3, np.eye(nd) * 1.5 + .05):
                p0 = np.concatenate([[np.log(.3)], np.log(np.r_[[.3] * K, [.2]][:nd]), chol_par(M0), np.log(ALPHA)]); x, f = fit(v1, p0, args)
                if best is None or f < best[1]: best = (x, f)
            x1, f1 = best; nm = nd * (nd + 1) // 2; M = np.asarray(M_free(jnp.array(x1[1 + nd:1 + nd + nm]), nd)); gam = np.exp(x1[1 + nd + nm:]); Ms = M[:K, :K] if mode == 'nocal' else M
            res = dict(up=[float(amax(Ms + g)) for g in gam], low=[float(g - gam.min()) for g in gam], con=[float(c @ M[:K, :K] @ c) for c in CON], r=float(np.exp(x1[0])))
            w = np.linalg.solve(Ms + gam[1], np.ones(len(Ms))); res['vs'] = (w / w.sum()).tolist()
            if mode == 'test':
                p0 = np.concatenate([[np.log(.3)], np.log([.3, .3, .3, .2]), chol_par(np.eye(3) * .7 + .3), np.log(ALPHA)]); x0, f0 = fit(v0, p0, args)
                M0h = np.asarray(M_H0(jnp.array(x0[5:11]), 4)); g0 = np.exp(x0[11:]); c = .5 * g0.min(); xs = np.concatenate([x0[:5], chol_par(M0h + c + np.diag([0, 0, 0, 1e-3])), np.log(g0 - c)]); x1b, f1b = fit(v1, xs, args)
                res['lr'] = float(2 * T * (f0 - min(f1, f1b))); res['alpha0'] = g0.tolist()
            row[T] = res
        out.append(row)
    return out
if __name__ == '__main__':
    mode, model, rho, reps, seed = sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); bJ = float(sys.argv[7]) if len(sys.argv) > 7 else 0.; t0 = time.time(); res = run(mode, model, rho, reps, seed, bJ); B = truthB(model)
    tr = dict(up=[float(amax(B + a)) for a in ALPHA], low=(ALPHA - ALPHA.min()).tolist(), con=[float(c @ B @ c) for c in CON], dstar=float(amax(B + 1.) - 1.)); json.dump({'mode': mode, 'model': model, 'rho': rho, 'bJ': bJ, 'anom': ANOM, 'truth': tr, 'rows': res}, open(sys.argv[1], 'w'))
    print(mode, model, 'rho', rho, 'bJ', bJ, len(res), f'{time.time()-t0:.0f}s', 'truth: up', np.round(tr['up'], 2), 'low', tr['low'], 'contrasts', np.round(tr['con'], 2), flush=True)
    for T in TS:
        md = lambda k: np.round(np.median([o[T][k] for o in res], 0), 2); s = f"  T={T}: up {md('up')} low {md('low')} contrasts {md('con')}"
        if mode == 'test': s += f" | reject {np.mean([o[T]['lr'] > 7.815 for o in res]):.2f} | alpha(H0) {md('alpha0')}"
        print(s, flush=True)
