"""SADF_stage29: a predictor that hedges between the two readings of a deviation of J.
Unrestricted fit (J as (K+1)-th source, common kernel, structure shared over T = 20 replicates): G~ and V are identified. Two identified predictors of the centred field:
  P_U = alpha_max H sum_l kbar(g, A_l) V^{-1} D          (deviation of J is a bias of J; amplitude at the upper end)
  P_J = H sum_l G~_{Jl} kbar(g, A_l) V^{-1} D            (the field that J measures: deviation of J is part of the truth)
Target T_pi = X + pi u_J; best predictor is pi P_J + (1 - pi) alpha P_1, so the regret of p P_J + a P_1 is a known quadratic form.
Hedge = (P_U + P_J) / 2: minimax regret over {pi = 0 with alpha = alpha_max, pi = 1}; worst regret = Delta^2 / 4, Delta^2 = E||P_J - P_U||^2 (identified).
Data as in stage 24: J = offset + X + c + noise, c independent of the source biases, variance v. Scored against X (reading 1) and X + c (reading 2).
usage: python3 hedge_sim.py LAW v NGROUPS"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, time, numpy as np, jax.numpy as jnp
sys.path.insert(0, ROOT + 'stage21'); sys.path.insert(0, ROOT + 'sim_core')
import joint_sim as js, sadf, stage2
su, S3, T = js.su, js.S3, 20; m = js.M_CAL; Dc = su.D[650:, 650:]; Dgc = su.Dg[:, 650:]; kern = lambda D, r: (1 + S3 * D / r) * np.exp(-S3 * D / r)
if __name__ == '__main__':
    law, v, ng = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); t0 = time.time(); B0 = stage2.LAWS[law][0].copy(); B0[3, :] = B0[:, 3] = 0.
    xg, d, B0, V0, Cg0 = js.draws(law, T * ng, 940000 + sum(map(ord, law)) + int(1000 * v), B0); H = su.H
    Dall = np.block([[su.Dgg, Dgc], [Dgc.T, Dc]]); Lc = np.linalg.cholesky(v * kern(Dall, .3) + 1e-9 * np.eye(141)); c = Lc @ np.random.default_rng(950000 + int(1000 * v)).standard_normal((141, T * ng))
    d = d.copy(); d[250:] += c[121:]; V1o = V0.copy(); V1o[250:, 250:] += v * kern(Dc, .3); CgB = Cg0.copy(); CgB[:, 250:] += v * kern(Dgc, .3)     # true covariances: reading 1 uses Cg0, reading 2 uses CgB
    v0, Vf0 = js.make(js.G_H0, 4, 7); v1, Vf1 = js.make(js.G_free, 4, 10); kg = lambda r: np.asarray(js.aggc((1 + S3 * jnp.array(su.Dg) / r) * jnp.exp(-S3 * jnp.array(su.Dg) / r))); BLK = js.BLK; rows = []
    for g in range(ng):
        Dg_ = d[:, g * T:(g + 1) * T]; X1 = H @ xg[:, g * T:(g + 1) * T]; X2 = X1 + H @ c[:121, g * T:(g + 1) * T]; S = jnp.array(Dg_ @ Dg_.T / T)
        x0, f0 = js.fit(v0, np.concatenate([[np.log(.3)], np.log([.3] * 4), js.chol_par(np.eye(3) * .7 + .3), [0.]]), S); G0h = np.asarray(js.G_H0(jnp.array(x0[5:12]), 4))
        x1, f1 = min([js.fit(v1, s, S) for s in (np.concatenate([x0[:5], js.chol_par(G0h + np.diag([0, 0, 0, 1e-3]))]), np.concatenate([[np.log(.3)], np.log([.3] * 4), js.chol_par(np.eye(4) * .7 + .8)]))], key=lambda t: t[1])
        PF = H @ (np.exp(x0[11]) * kg(np.exp(x0[0]))) @ np.linalg.solve(np.asarray(Vf0(jnp.array(x0))), Dg_)                        # Full: restricted fit
        G1 = np.asarray(js.G_free(jnp.array(x1[5:15]), 4)); am = js.amax(G1); K = kg(np.exp(x1[0])); Vi = np.linalg.inv(np.asarray(Vf1(jnp.array(x1)))); AU = H @ (am * K) @ Vi; AJ = H @ (K * G1[3, BLK][None, :]) @ Vi
        PU, PJ = AU @ Dg_, AJ @ Dg_; PH = .5 * (PU + PJ); V1 = np.linalg.inv(Vi); delta2 = float(np.trace((AJ - AU) @ V1 @ (AJ - AU).T) / 121)     # identified cost of the wrong reading (per grid point)
        O1 = H @ Cg0 @ np.linalg.solve(V1o, Dg_); O2 = H @ CgB @ np.linalg.solve(V1o, Dg_); ms = lambda P, X: float(((P - X) ** 2).mean())
        rows.append(dict(o1=ms(O1, X1), o2=ms(O2, X2), F1=ms(PF, X1), F2=ms(PF, X2), U1=ms(PU, X1), U2=ms(PU, X2), J1=ms(PJ, X1), J2=ms(PJ, X2), H1=ms(PH, X1), H2=ms(PH, X2), delta2=delta2, emp=float(((PJ - PU) ** 2).mean()), amax=float(am), dJ=float(G1[3, 3] - am)))
        json.dump({'law': law, 'v': v, 'rows': rows}, open(f'{ROOT}stage29/hg_{law}_v{v}.json', 'w'))
    M = lambda k: np.mean([r[k] for r in rows]); r_ = lambda k: M(k + '1') / M('o1'), M(k + '2') / M('o2')
    print(f"{law} v={v} ({ng} groups, {time.time()-t0:.0f}s) MSE/oracle [reading 1, reading 2]: Full {r_('F')[0]:.2f} {r_('F')[1]:.2f} | P_U {r_('U')[0]:.2f} {r_('U')[1]:.2f} | P_J {r_('J')[0]:.2f} {r_('J')[1]:.2f} | hedge {r_('H')[0]:.2f} {r_('H')[1]:.2f} || Delta^2 identified {M('delta2'):.4f}, empirical {M('emp'):.4f}; U1-o1 {M('U1')-M('o1'):.4f}; J1-U1 {M('J1')-M('U1'):.4f}, U2-J2 {M('U2')-M('J2'):.4f}; H1-U1 {M('H1')-M('U1'):.4f}, H2-J2 {M('H2')-M('J2'):.4f} (theory Delta^2/4 = {M('delta2')/4:.4f})", flush=True)
