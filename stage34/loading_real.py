"""SADF_stage34: loadings in the application from days with different latent variances (no data set is taken as calibration data).
Data sets: ERA5, ERA5-Land, MERRA-2 and the stations present on all 73 days; deviations from the 73-day means.
Day t:  Cov = Delta_t (lambda lambda')[source, source] o K_{r0} + sum_c G_c[source, source] o K_{r_c} + offsets + noise;  lambda = (1, l2, l3, lJ) (ERA5 = 1), Delta_t >= 0,
G_c (4 x 4) positive semidefinite and unrestricted, dictionary (r0/3, r0, 3 r0), r0 from stage 25. The part of the latent variance common to all days is absorbed in G at r0.
Reports lambda_hat and likelihood-ratio statistics for lambda_J = 1 (1 df) and for all loadings equal (3 df).   usage: python3 loading_real.py REGION_DIR TAG"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=2'
import sys, json, time, numpy as np
dd, tag = sys.argv[1], sys.argv[2]; sys.argv = ['x', dd, tag, 'H1', '1', '-']; sys.path.insert(0, ROOT + 'stage25'); import unres_real as ur
import jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True); S3 = np.sqrt(3.); rf = ur.rf; assert rf.P_TREND == 0
D = ur.data(); days = list(D); T = len(days); d0 = D[days[0]]; rp = np.where(d0.src < 3)[0]; cp = np.where(d0.src_l < 3)[0]; n_p = len(rp)
key = lambda p: (round(float(p[0]), 6), round(float(p[1]), 6)); st = None; info = {}
for dy in days:
    d = D[dy]; ks = {}
    for i in np.where(d.src == 3)[0]: ks[key(d.obs[i]['pts'][0])] = (d.y[i], d.elev[i], d.obs[i]['pts'][0])
    info[dy] = ks; st = set(ks) if st is None else st & set(ks)
st = sorted(st); m = len(st); n = n_p + m; pts = np.vstack([d0.lat_pts[cp]] + [info[days[0]][k][2][None] for k in st]); A = np.zeros((n, len(pts))); A[:n_p, :len(cp)] = d0.A[np.ix_(rp, cp)]; A[n_p:, len(cp):] = np.eye(m)
src = np.r_[d0.src[rp], np.full(m, 3)]; elev = np.r_[d0.elev[rp], [info[days[0]][k][1] for k in st]]; M = rf.P_BETA + rf.P_GAMMA * np.outer(elev, elev) + rf.P_A * (src[:, None] == src[None, :])
Y = np.stack([np.r_[D[dy].y[rp], [info[dy][k][0] for k in st]] for dy in days], 1); Dm = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)); h = json.load(open(f'{ROOT}stage25/{tag}_a1_all_H1.json')); r0 = float(np.exp(h['x'][T])); R = [r0 / 3, r0, 3 * r0]; C = 3
Kr = lambda r: A @ ((1 + S3 * Dm / r) * np.exp(-S3 * Dm / r)) @ A.T; KB = jnp.array(np.stack([Kr(r) for r in R])); K0 = jnp.array(Kr(r0)); Mj = jnp.array(M); Yj = jnp.array(Y); sj = jnp.array(src); ti, tj = np.tril_indices(4)
def unpack(v): L = jnp.zeros((4, 4)).at[ti, tj].set(v); return L.at[np.arange(4), np.arange(4)].set(jnp.exp(jnp.diag(L)))
def nll(q):          # q = [Delta_t (T), log tau (4), Cholesky parameters of G_c (10 each), l2, l3, lJ]
    W = Mj + jnp.diag(jnp.exp(2 * q[T:T + 4])[sj]) + 1e-8 * jnp.eye(n)
    for c in range(C):
        L = unpack(q[T + 4 + 10 * c:T + 14 + 10 * c]); W = W + (L @ L.T)[sj][:, sj] * KB[c]
    lam = jnp.concatenate([jnp.ones(1), q[T + 34:T + 37]])[sj]; Kl = jnp.outer(lam, lam) * K0; Lw = jnp.linalg.cholesky(W); B = jax.scipy.linalg.solve_triangular(Lw, jax.scipy.linalg.solve_triangular(Lw, Kl, lower=True).T, lower=True)
    ev, Q = jnp.linalg.eigh((B + B.T) / 2); Z = Q.T @ jax.scipy.linalg.solve_triangular(Lw, Yj, lower=True); den = 1 + q[:T][None, :] * jnp.clip(ev, 0)[:, None]; return T * jnp.sum(jnp.log(jnp.diag(Lw))) + .5 * jnp.sum(jnp.log(den)) + .5 * jnp.sum(Z * Z / den)
vg = jax.jit(jax.value_and_grad(nll))
def chol_par(G): L = np.linalg.cholesky(G + 1e-9 * np.eye(4)); v = L[ti, tj].copy(); v[ti == tj] = np.log(v[ti == tj]); return v
def fit(lb, ub, starts):
    bounds = [(0., 500.)] * T + [(-6, 3)] * 4 + [(-8, 5)] * 30 + list(zip(lb, ub)); best = None
    for q0 in starts:
        q0 = np.array(q0); q0[T + 34:] = np.clip(q0[T + 34:], lb, ub); o = minimize(lambda q: tuple(np.asarray(v, float) for v in vg(jnp.array(q))), q0, jac=True, method='L-BFGS-B', bounds=bounds, options={'maxiter': 6000, 'maxfun': 9000})
        if best is None or o.fun < best.fun: best = o
    return best.x, float(best.fun)
t0 = time.time(); v0 = float(Y.var()); base = [np.concatenate([np.full(T, v0 * f), np.log([.3] * 4)] + [chol_par(np.eye(4) * s * v0 + s * v0 * .3)] * C + [l]) for f, s, l in ((.5, .1, [1., 1., 1.]), (1., .03, [.9, .9, 1.2]))]
xf, ff = fit([.2] * 3, [5.] * 3, base); x1, f1 = fit([.2, .2, 1.], [5., 5., 1.], [xf] + base); xe, fe = fit([1.] * 3, [1.] * 3, [xf] + base); lam = xf[T + 34:]
xf2, ff2 = fit([.2] * 3, [5.] * 3, [x1, xe]); 
def nllB(q):         # proportional model: every spatial component (latent and bias) is scaled by s_t; q = [s_t (T), log tau (4), Cholesky parameters of G_c (10 each)]
    N = Mj + jnp.diag(jnp.exp(2 * q[T:T + 4])[sj]) + 1e-8 * jnp.eye(n); Sm = jnp.zeros((n, n))
    for c in range(C):
        L = unpack(q[T + 4 + 10 * c:T + 14 + 10 * c]); Sm = Sm + (L @ L.T)[sj][:, sj] * KB[c]
    Lw = jnp.linalg.cholesky(N); B = jax.scipy.linalg.solve_triangular(Lw, jax.scipy.linalg.solve_triangular(Lw, Sm, lower=True).T, lower=True)
    ev, Q = jnp.linalg.eigh((B + B.T) / 2); Z = Q.T @ jax.scipy.linalg.solve_triangular(Lw, Yj, lower=True); den = 1 + q[:T][None, :] * jnp.clip(ev, 0)[:, None]; return T * jnp.sum(jnp.log(jnp.diag(Lw))) + .5 * jnp.sum(jnp.log(den)) + .5 * jnp.sum(Z * Z / den)
vgB = jax.jit(jax.value_and_grad(nllB)); bestB = None
for q0 in ([np.concatenate([np.ones(T), np.log([.3] * 4)] + [chol_par(np.eye(4) * s * v0 + s * v0 * .3)] * C) for s in (.1, .3)]):
    o = minimize(lambda q: tuple(np.asarray(v, float) for v in vgB(jnp.array(q))), q0, jac=True, method='L-BFGS-B', bounds=[(1e-4, 500.)] * T + [(-6, 3)] * 4 + [(-8, 5)] * 30, options={'maxiter': 6000, 'maxfun': 9000})
    if bestB is None or o.fun < bestB.fun: bestB = o
fB = float(bestB.fun); sB = bestB.x[:T]
if ff2 < ff: xf, ff, lam = xf2, ff2, xf2[T + 34:]
out = dict(tag=tag, n=n, stations=m, r0=r0, lam=lam.tolist(), nll_free=ff, nll_lJ1=f1, nll_equal=fe, nll_proportional=fB, s=sB.tolist(), Delta=xf[:T].tolist(), tau=np.exp(xf[T:T + 4]).tolist()); json.dump(out, open(f'{ROOT}stage34/loading_{tag}.json', 'w'))
print(f"{tag}: n = {n} ({m} stations on all days), r0 = {r0:.2f}; loadings relative to ERA5: ERA5-Land {lam[0]:.2f}, MERRA-2 {lam[1]:.2f}, stations {lam[2]:.2f}; LR for lambda_J = 1: {2*(f1-ff):.1f} (1 df); LR for all loadings equal: {2*(fe-ff):.1f} (3 df); loadings under lambda_J = 1: {np.round(x1[T+34:T+36], 2)}; Delta median {np.median(xf[:T]):.2f}; tau {np.round(np.exp(xf[T:T+4]), 2)}  [{time.time()-t0:.0f} s]", flush=True)
print(f"   log likelihood relative to the model with equal loadings (same number of parameters per day): free loadings (+3 parameters) {fe-ff:+.1f}; proportional model (all spatial components scaled by s_t; 1 parameter fewer) {fe-fB:+.1f}; s_t: min {sB.min():.2f}, median {np.median(sB):.2f}, max {sB.max():.2f}", flush=True)
