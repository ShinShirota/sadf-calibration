"""SADF_stage45: part B of stage 31 with 50 groups and a separate output file per case (appendix table of paper A).
SADF_stage31: (A) the identified set when the range of the latent field is unknown too; (B) is the estimated upper end still a bound when the bias is not of the assumed form?
Layout of the paper (2 point sources, 1 areal source, offsets integrated), no calibration data.
(A) truth: common kernel (G1, G5), alpha = 1, r_X = 0.3. With the bias covariance unrestricted, a latent field (alpha', r') is compatible iff alpha' <= 1/lambda_max(V^{-1/2} kbar(r') V^{-1/2}).
(B) truth: bias = sum of two components with different ranges (not intrinsic coregionalization):  Cov(u_k(s), u_l(s')) = B1_kl k(.; r1) + B2_kl k(.; r2).
    The model of the paper (one kernel, G unrestricted) is fitted jointly to T = 20 replicates; alpha_hat_max and the predictor with alpha_hat_max are compared with the truth alpha = 1,
    with alpha_np from the true V (shape r = 0.3 known) and with the oracle predictor.  usage: python3 robust_ranges.py B NGROUPS CASE(0-2)"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, numpy as np, jax.numpy as jnp
sys.path.insert(0, ROOT + 'stage21'); sys.path.insert(0, ROOT + 'sim_core'); import joint_sim as js, sadf, stage2
su, S3 = js.su, js.S3; n = 250; BLK = js.BLK[:n]; same = (BLK[:, None] == BLK[None, :]).astype(float); kb = lambda r: np.asarray(js.kbar(r))[:n, :n]; kg = lambda r: np.asarray(js.aggc((1 + S3 * jnp.array(su.Dg) / r) * jnp.exp(-S3 * jnp.array(su.Dg) / r)))[:, :n]
kern = lambda D, r: (1 + S3 * D / r) * np.exp(-S3 * D / r)
def anp(V, r):
    Lc = np.linalg.cholesky(V); M = np.linalg.solve(Lc, np.linalg.solve(Lc, kb(r)).T); return 1 / np.linalg.eigvalsh((M + M.T) / 2).max()
if sys.argv[1] == 'A':
    vg, Vf = js.make(js.G_free, 3, 6); rs = [.1, .15, .2, .3, .45, .6, 1.0]
    for l, g in (('L1', 'G1'), ('L6', 'G5')):
        G = stage2.LAWS[l][0][:3, :3] + 1.; V = np.asarray(Vf(jnp.array(np.concatenate([[np.log(.3)], np.log([.3] * 3), js.chol_par(G)]))))
        print(f"{g}: alpha_max {js.amax(G):.2f}; largest compatible alpha' by r': " + ', '.join(f"{r}: {anp(V, r):.2f}" for r in rs))
else:
    ng, T, only = int(sys.argv[2]), 20, int(sys.argv[3]); H = su.H; vg, Vf = js.make(js.G_free, 3, 6); OUT = {}
    CASES = {'short + long': (np.diag([.3, .5, .8]), .1, .5 * np.ones((3, 3)), .6), 'own short, shared long (weak)': (np.diag([.5, 1., 2.]), .15, .15 * np.ones((3, 3)), .8), 'own long, shared short': (np.diag([.3, .5, .8]), .6, .4 * np.ones((3, 3)), .1)}
    for ic, (name, (B1, r1, B2, r2)) in enumerate(CASES.items()):
        if ic != only: continue
        V = kb(.3) + B1[BLK][:, BLK] * kb(r1) + B2[BLK][:, BLK] * kb(r2) + sadf.P_beta + sadf.P_a * same + .09 * np.eye(n); Cg = kg(.3) + sadf.P_beta; Cgg = kern(su.Dgg, .3) + sadf.P_beta
        ST = np.block([[Cgg, Cg], [Cg.T, V]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); Z = L @ np.random.default_rng(4500 + ic).standard_normal((len(ST), T * ng)); xg, d = Z[:121], Z[121:]
        a_np = anp(V, .3); rows = []
        for g in range(ng):
            Y = d[:, g * T:(g + 1) * T]; X = H @ xg[:, g * T:(g + 1) * T]; S = jnp.array(Y @ Y.T / T); best = None
            for Gs in (np.eye(3) * .7 + .8, np.eye(3) * 1.5 + .3):
                x, f = js.fit(vg, np.concatenate([[np.log(.3)], np.log([.3] * 3), js.chol_par(Gs)]), S)
                if best is None or f < best[1]: best = (x, f)
            x = best[0]; G = np.asarray(js.G_free(jnp.array(x[4:10]), 3)); am = js.amax(G); r = np.exp(x[0]); Vh = np.asarray(Vf(jnp.array(x))); P = H @ (am * kg(r)) @ np.linalg.solve(Vh, Y); PO = H @ Cg @ np.linalg.solve(V, Y); pc = (P * X).sum() / (P * P).sum()
            PT = H @ kg(.3) @ np.linalg.solve(V, Y)       # true V, true shape, alpha = 1 is the oracle; alpha_np times this pattern is the nonparametric upper-end predictor
            rows.append(dict(amax=float(am), r=float(r), mse=float(((P - X) ** 2).mean()), mse_scaled=float(((pc * P - X) ** 2).mean()), slope=float(pc), oracle=float(((PO - X) ** 2).mean()), mse_np=float(((a_np * PT - X) ** 2).mean())))
        M = lambda k: np.mean([q[k] for q in rows]); OUT[name] = dict(alpha_np=float(a_np), rows=rows)
        print(f"{name}: alpha_np (true V, r = 0.3) {a_np:.2f} | fitted one-kernel model: alpha_hat_max median {np.median([q['amax'] for q in rows]):.2f} [{min(q['amax'] for q in rows):.2f}, {max(q['amax'] for q in rows):.2f}], range {M('r'):.2f}; MSE/oracle {M('mse')/M('oracle'):.2f}, after rescaling {M('mse_scaled')/M('oracle'):.2f} (best scale {M('slope'):.2f}); predictor alpha_np x true pattern: {M('mse_np')/M('oracle'):.2f}", flush=True)
    json.dump(OUT, open(ROOT + 'stage45/rb_' + str(only) + '.json', 'w'))
