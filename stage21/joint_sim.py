"""SADF_stage21: simulations in the layout of the paper (two point sources, one areal source, m = 20 calibration points; offsets integrated out),
with the covariance parameters shared over T replicates and estimated jointly by maximum likelihood (common kernel for latent field and biases).
  Cov(obs_i, obs_j) = Gt[block_i, block_j] kbar(i, j; r) + P_beta + P_a 1{same block} + 1{i = j} tau_block^2
MODE nocal: the three sources only; Gt (3 x 3) unrestricted. Reports alpha_max and the predictor with alpha' = alpha_max against the oracle without calibration data.
MODE test : sources + candidate data J; H1: Gt (4 x 4) unrestricted; H0: row J of Gt constant (J is calibration data); LR = 2T(nll0 - nll1), chi^2_3.
usage: python3 joint_sim.py nocal LAW   |   python3 joint_sim.py test LAW NGROUPS"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, ROOT + 'sim_core'); import sadf, stage2
M_CAL, DSEED = 20, 1; su = sadf.Setup(DSEED, M_CAL); S3 = np.sqrt(3.); Dl = jnp.array(su.D); BLK = np.repeat(np.arange(4), [100, 100, 50, M_CAL])
def aggc(K): return jnp.concatenate([K[:, :200], K[:, 200:650].reshape(K.shape[0], 50, 9).mean(2), K[:, 650:]], 1)
def kbar(r): z = S3 * Dl / r; return aggc(aggc((1 + z) * jnp.exp(-z)).T).T
def unpack_L(v, n):
    L = jnp.zeros((n, n)); i, j = np.tril_indices(n); L = L.at[i, j].set(v); return L.at[np.arange(n), np.arange(n)].set(jnp.exp(jnp.diag(L)))
def chol_par(G):
    L = np.linalg.cholesky(G + 1e-9 * np.eye(len(G))); i, j = np.tril_indices(len(G)); v = L[i, j].copy(); v[i == j] = np.log(v[i == j]); return v
def G_free(p, nd): L = unpack_L(p, nd); return L @ L.T
def G_H0(p, nd): L = unpack_L(p[:6], 3); a = jnp.exp(p[6]); return jnp.full((4, 4), a).at[:3, :3].add(L @ L.T)
def make(Gfun, nd, ng):
    n = int((BLK < nd).sum()); blk = jnp.array(BLK[:n]); same = jnp.array((BLK[:n, None] == BLK[None, :n]).astype(float))
    def Vfun(p):
        r = jnp.exp(p[0]); tau2 = jnp.exp(2 * p[1:1 + nd]); G = Gfun(p[1 + nd:1 + nd + ng], nd); return G[blk][:, blk] * kbar(r)[:n, :n] + sadf.P_beta + sadf.P_a * same + jnp.diag(tau2[blk]) + 1e-9 * jnp.eye(n)
    def nll(p, S):
        C = jnp.linalg.cholesky(Vfun(p)); Z = jax.scipy.linalg.solve_triangular(C, S, lower=True); return jnp.sum(jnp.log(jnp.diag(C))) + .5 * jnp.trace(jax.scipy.linalg.solve_triangular(C.T, Z, lower=False))
    return jax.jit(jax.value_and_grad(nll)), jax.jit(Vfun)
def fit(vg, p0, S):
    f = lambda p: tuple(np.asarray(v, float) for v in vg(jnp.array(p), S)); lo = np.full(len(p0), -7.); hi = np.full(len(p0), 4.); lo[0], hi[0] = np.log(.03), np.log(3.)
    o = minimize(f, p0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)), options={'maxiter': 1500, 'maxfun': 2500}); return o.x, o.fun
def amax(G): return 1 / np.linalg.solve(G, np.ones(len(G))).sum()
def draws(law, n, seed0, B0=None):
    B0, rb = stage2.LAWS[law] if B0 is None else (B0, .3); V0, Cg0, Cgg = su.V0(B0, rb=rb); ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); rng = np.random.default_rng(seed0)
    Z = L @ rng.standard_normal((len(ST), n)); xg, d = Z[:121], Z[121:].copy(); d[250:] += 1.0; return xg, d, B0, V0, Cg0
if __name__ == '__main__':
    mode, law = sys.argv[1], sys.argv[2]; t0 = time.time(); kg = lambda r: np.asarray(aggc((1 + S3 * jnp.array(su.Dg) / r) * jnp.exp(-S3 * jnp.array(su.Dg) / r)))
    if mode == 'nocal':
        xg, d, B0, V0, Cg0 = draws(law, 100, 910000 + sum(map(ord, law))); Y = d[:250]; vg, Vf = make(G_free, 3, 6); G0 = B0[:3, :3] + 1.; Po = Cg0[:, :250] @ np.linalg.solve(V0[:250, :250], Y); eo = (su.H @ (Po - xg)); mo = (eo ** 2).mean(); res = {}
        for T, ngrp in ((1, 30), (5, 20), (20, 5), (100, 1)):
            rows = []
            for g in range(ngrp):
                Yg = Y[:, g * T:(g + 1) * T]; S = jnp.array(Yg @ Yg.T / T); best = None
                for Gs in (np.eye(3) * .7 + .8, np.eye(3) * 1.5 + .3):
                    x, f = fit(vg, np.concatenate([[np.log(.3)], np.log([.3] * 3), chol_par(Gs)]), S)
                    if best is None or f < best[1]: best = (x, f)
                x = best[0]; G = np.asarray(G_free(jnp.array(x[4:10]), 3)); am = amax(G); V = np.asarray(Vf(jnp.array(x))); P = (am * kg(np.exp(x[0]))[:, :250] + sadf.P_beta) @ np.linalg.solve(V, Yg); e = su.H @ (P - xg[:, g * T:(g + 1) * T])
                xc = su.H @ xg[:, g * T:(g + 1) * T]; pc = su.H @ P; c = (pc * xc).sum() / (pc * pc).sum(); eo_g = eo[:, g * T:(g + 1) * T]
                rows.append(dict(amax=float(am), mse=float((e ** 2).mean() / (eo_g ** 2).mean()), mse_scaled=float(((c * pc - xc) ** 2).mean() / (eo_g ** 2).mean()), vs=(np.linalg.solve(G, np.ones(3)) * am).tolist(), r=float(np.exp(x[0]))))
            res[T] = rows; A = [q['amax'] for q in rows]; print(f"{law} T={T:3d} ({ngrp} groups): alpha_max median {np.median(A):.2f} [{np.min(A):.2f}, {np.max(A):.2f}] (true {amax(G0):.2f}) | MSE/oracle {np.mean([q['mse'] for q in rows]):.2f}, after rescaling {np.mean([q['mse_scaled'] for q in rows]):.2f}", flush=True)
        json.dump({'law': law, 'true_amax': float(amax(G0)), 'true_vs': (np.linalg.solve(G0, np.ones(3)) * amax(G0)).tolist(), 'res': res}, open(f'{ROOT}stage21/nc_{law}.json', 'w'))
    else:
        ng_ = int(sys.argv[3]); B0 = None
        if law == 'L6Ji': B0 = stage2.LAWS['L6'][0].copy(); B0[3, 3] = .25                       # J has its own bias field, independent of the sources' biases
        xg, d, B0, V0, Cg0 = draws(law, 20 * ng_, 920000 + sum(map(ord, law)), B0); v0, _ = make(G_H0, 4, 7); v1, _ = make(G_free, 4, 10); Gt = B0 + 1.; rows = []
        for g in range(ng_):
            row = {}
            for T in (5, 20):
                Yg = d[:, g * 20:g * 20 + T]; S = jnp.array(Yg @ Yg.T / T); x0, f0 = fit(v0, np.concatenate([[np.log(.3)], np.log([.3, .3, .3, .3]), chol_par(np.eye(3) * .7 + .3), [0.]]), S)
                G0h = np.asarray(G_H0(jnp.array(x0[5:12]), 4)); cands = [fit(v1, s, S) for s in (np.concatenate([x0[:5], chol_par(G0h + np.diag([0, 0, 0, 1e-3]))]), np.concatenate([[np.log(.3)], np.log([.3] * 4), chol_par(np.eye(4) * .7 + .8)]))]
                x1, f1 = min(cands, key=lambda t: t[1]); G1 = np.asarray(G_free(jnp.array(x1[5:15]), 4)); row[T] = dict(lr=float(2 * T * (f0 - f1)), dJ=float(G1[3, 3] - amax(G1)), alpha0=float(np.exp(x0[11])), tauJ0=float(np.exp(x0[4])), tauJ1=float(np.exp(x1[4])))
            rows.append(row)
        json.dump({'law': law, 'true_dJ': float(Gt[3, 3] - amax(Gt)), 'rows': rows}, open(f'{ROOT}stage21/ts_{law}.json', 'w'))
        print(law, len(rows), 'groups', f'{time.time()-t0:.0f}s', 'true d_J %.3f' % (Gt[3, 3] - amax(Gt)), ' | '.join(f"T={T}: reject {np.mean([q[T]['lr'] > 7.815 for q in rows]):.2f}, median d_J {np.median([q[T]['dJ'] for q in rows]):.3f}, alpha(H0) {np.median([q[T]['alpha0'] for q in rows]):.2f}, tau_J H0 {np.median([q[T]['tauJ0'] for q in rows]):.2f} H1 {np.median([q[T]['tauJ1'] for q in rows]):.2f}" for T in (5, 20)), flush=True)
