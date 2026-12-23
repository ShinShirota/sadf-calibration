"""SADF_stage52: as stage42/readingb_sim.py (same data), with one more predictor: jfield, the model with a bias field for J fitted as in nocal, used to predict X + c, the field that J measures (P_J of Section 4.3, estimated).
Every predictor is also scored against X (keys *_X).
SADF_stage24 (second reading: J is right and every source lacks a component c of the truth; target = X + c; the data have the same law as in stage 23 with rho = 0).
Based on SADF_stage23: what happens when a data set with a spatial bias of its own is used as calibration data?
Layout of the paper (2 point sources, 1 areal source, m = 20 points of J), T = 20 replicates per group, bias structure shared (joint ML, common kernel).
J has a bias field with variance v and correlation rho with every source bias. All predictors are scored against the TRUE centred latent field on the grid.
  cal   : J alone (per replicate ML)                         full  : fusion with J as calibration data, structure shared (H0 model)
  comb  : cal + full, weight shared over the group, exact LOO residuals for cal, plug-in for full (scored on J, as in the paper)
  nocal : J as a 4th source with its own bias field, alpha' = alpha_max (no-calibration branch)
  oracle: true covariance (knows the bias of J)
usage: python3 miscal_sim.py LAW v rho NGROUPS"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, time, numpy as np, jax.numpy as jnp
from scipy.optimize import minimize
sys.path.insert(0, ROOT + 'stage21'); sys.path.insert(0, ROOT + 'sim_core')
import joint_sim as js, sadf, stage2
su, S3, T = js.su, js.S3, 20; m = js.M_CAL; PJ = sadf.P_beta + sadf.P_a
Dc = su.D[650:, 650:]; Dgc = su.Dg[:, 650:]; kern = lambda D, r: (1 + S3 * D / r) * np.exp(-S3 * D / r)
def fitJ(J, D):
    def nll(p):
        V = np.exp(p[0]) * kern(D, np.exp(p[1])) + PJ + np.exp(2 * p[2]) * np.eye(len(J))
        try: C = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e10
        z = np.linalg.solve(C, J); return np.log(np.diag(C)).sum() + .5 * z @ z
    best = None
    for s in ([0., np.log(.3), np.log(.3)], [0., np.log(.6), np.log(.5)]):
        o = minimize(nll, s, method='L-BFGS-B', bounds=[(-7, 4), (np.log(.03), np.log(3.)), (-7, 4)])
        if best is None or o.fun < best.fun: best = o
    return best.x
def predJ(p, J, D, Dnew):   # predictive mean of (offset + X) at new points
    V = np.exp(p[0]) * kern(D, np.exp(p[1])) + PJ + np.exp(2 * p[2]) * np.eye(len(J)); return (np.exp(p[0]) * kern(Dnew, np.exp(p[1])) + PJ) @ np.linalg.solve(V, J)
if __name__ == '__main__':
    law, v, rho, ng = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); t0 = time.time()
    B0 = stage2.LAWS[law][0].copy(); B0[3, :] = B0[:, 3] = 0.
    assert np.linalg.eigvalsh(B0).min() > -1e-9
    xg, d, B0, V0, Cg0 = js.draws(law, T * ng, 940000 + sum(map(ord, law)) + int(1000 * v), B0); H = su.H
    Dall = np.block([[su.Dgg, Dgc], [Dgc.T, Dc]]); Lc = np.linalg.cholesky(v * kern(Dall, .3) + 1e-9 * np.eye(141)); c = Lc @ np.random.default_rng(950000 + int(1000 * v)).standard_normal((141, T * ng))
    d = d.copy(); xg0 = xg; d[250:] += c[121:]; xg = xg + c[:121]      # J measures X + c; the target is X + c
    V0 = V0.copy(); V0[250:, 250:] += v * kern(Dc, .3); Cg0 = Cg0.copy(); Cg0[:, 250:] += v * kern(Dgc, .3)
    v0, Vf0 = js.make(js.G_H0, 4, 7); v1, Vf1 = js.make(js.G_free, 4, 10); kg = lambda r: np.asarray(js.aggc((1 + S3 * jnp.array(su.Dg) / r) * jnp.exp(-S3 * jnp.array(su.Dg) / r)))
    Gt = B0 + 1.; Gt[3, 3] += v; rows = []
    for g in range(ng):
        Dg_ = d[:, g * T:(g + 1) * T]; X = H @ xg[:, g * T:(g + 1) * T]; S = jnp.array(Dg_ @ Dg_.T / T)
        x0, f0 = js.fit(v0, np.concatenate([[np.log(.3)], np.log([.3] * 4), js.chol_par(np.eye(3) * .7 + .3), [0.]]), S)
        G0h = np.asarray(js.G_H0(jnp.array(x0[5:12]), 4)); x1, f1 = min([js.fit(v1, s, S) for s in (np.concatenate([x0[:5], js.chol_par(G0h + np.diag([0, 0, 0, 1e-3]))]), np.concatenate([[np.log(.3)], np.log([.3] * 4), js.chol_par(np.eye(4) * .7 + .8)]))], key=lambda t: t[1])
        V = np.asarray(Vf0(jnp.array(x0))); Q = np.linalg.inv(V); a0 = np.exp(x0[11]); PF = H @ (a0 * kg(np.exp(x0[0]))) @ Q @ Dg_; RF = (Q @ Dg_)[250:] / np.diag(Q)[250:, None]
        G1 = np.asarray(js.G_free(jnp.array(x1[5:15]), 4)); am = js.amax(G1); QD = np.linalg.solve(np.asarray(Vf1(jnp.array(x1))), Dg_); PN = H @ (am * kg(np.exp(x1[0]))) @ QD; ks = np.r_[np.zeros(100), np.ones(100), 2 * np.ones(50), 3 * np.ones(m)].astype(int); PP = H @ (G1[3, ks][None, :] * kg(np.exp(x1[0]))) @ QD; V1i = np.linalg.inv(np.asarray(Vf1(jnp.array(x1)))); RP = (V1i @ Dg_)[250:] / np.diag(V1i)[250:, None]; X0 = H @ xg0[:, g * T:(g + 1) * T]
        PO = H @ Cg0 @ np.linalg.solve(V0, Dg_); PJm = np.zeros_like(PF); RJ = np.zeros((m, T))
        for t in range(T):
            J = Dg_[250:, t]; p = fitJ(J, Dc); PJm[:, t] = H @ predJ(p, J, Dc, Dgc)
            for j in range(m):
                k = np.arange(m) != j; pj = fitJ(J[k], Dc[np.ix_(k, k)]); RJ[j, t] = J[j] - predJ(pj, J[k], Dc[np.ix_(k, k)], Dc[j:j + 1][:, k])[0]
        dd = RF - RJ; w = float(np.clip(-(RJ * dd).sum() / (dd * dd).sum(), 0, 1)); eJ, eF = PJm - X, PF - X; dz = eF - eJ; wb = float(np.clip(-(eJ * dz).mean() / (dz * dz).mean(), 0, 1)); ms = lambda e: float((e ** 2).mean())
        dp = RP - RJ; wp = float(np.clip(-(RJ * dp).sum() / (dp * dp).sum(), 0, 1)); PC = PJm + wp * (PP - PJm)
        rows.append(dict(jfield=ms(PP - X), jcomb=ms(PC - X), wp=wp, full_X=ms(PF - X0), nocal_X=ms(PN - X0), jfield_X=ms(PP - X0), d2=ms(PP - PN), cal=ms(eJ), full=ms(eF), comb=ms(eJ + w * dz), best=ms(eJ + wb * dz), nocal=ms(PN - X), oracle=ms(PO - X), w=w, wbest=wb, alpha0=float(a0), amax=float(am), dJ=float(G1[3, 3] - am), lr=float(2 * T * (f0 - f1)), tauJ0=float(np.exp(x0[4]))))
        json.dump({'law': law, 'v': v, 'rho': rho, 'true_dJ': float(Gt[3, 3] - js.amax(Gt)), 'true_amax': float(js.amax(Gt)), 'rows': rows}, open(f'{ROOT}stage52/jf_{law}_v{v}.json', 'w'))
    M = lambda k: np.mean([r[k] for r in rows]); print(f"{law} v={v} rho={rho} ({len(rows)} groups, {time.time()-t0:.0f}s): oracle {M('oracle'):.3f} | cal {M('cal'):.3f} full {M('full'):.3f} comb {M('comb'):.3f} (w {M('w'):.2f}; best fixed {M('best'):.3f}, w {M('wbest'):.2f}) nocal {M('nocal'):.3f} | alpha0 {M('alpha0'):.2f} amax {M('amax'):.2f} jfield {M('jfield'):.3f} jcomb {M('jcomb'):.3f} dJ {M('dJ'):.3f} reject {np.mean([r['lr'] > 7.815 for r in rows]):.2f}", flush=True)
