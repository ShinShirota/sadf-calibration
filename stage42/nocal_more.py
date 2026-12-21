"""SADF_stage42: the simulation without calibration data of Section 6.3 (stage21/joint_sim.py, mode nocal) with more groups of replicates:
300 groups for T = 1, 200 for T = 5 and 100 for T = 20, from 2000 new draws per model (seed 930000 + sum of character codes of the model name).
usage: python3 nocal_more.py LAW   -> nc_{LAW}.json in this folder"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, json, time, numpy as np
law = sys.argv[1]; sys.argv = ['x', 'none', law]; sys.path.insert(0, ROOT + 'stage21')
import joint_sim as js
import jax.numpy as jnp
su, sadf = js.su, js.sadf; S3 = js.S3; kg = lambda r: np.asarray(js.aggc((1 + S3 * jnp.array(su.Dg) / r) * jnp.exp(-S3 * jnp.array(su.Dg) / r))); t0 = time.time()
xg, d, B0, V0, Cg0 = js.draws(law, 2000, 930000 + sum(map(ord, law))); Y = d[:250]; vg, Vf = js.make(js.G_free, 3, 6); G0 = B0[:3, :3] + 1.; Po = Cg0[:, :250] @ np.linalg.solve(V0[:250, :250], Y); eo = su.H @ (Po - xg); res = {}
for T, ngrp in ((1, 300), (5, 200), (20, 100)):
    rows = []
    for g in range(ngrp):
        Yg = Y[:, g * T:(g + 1) * T]; S = jnp.array(Yg @ Yg.T / T); best = None
        for Gs in (np.eye(3) * .7 + .8, np.eye(3) * 1.5 + .3):
            x, f = js.fit(vg, np.concatenate([[np.log(.3)], np.log([.3] * 3), js.chol_par(Gs)]), S)
            if best is None or f < best[1]: best = (x, f)
        x = best[0]; G = np.asarray(js.G_free(jnp.array(x[4:10]), 3)); am = js.amax(G); V = np.asarray(Vf(jnp.array(x))); P = (am * kg(np.exp(x[0]))[:, :250] + sadf.P_beta) @ np.linalg.solve(V, Yg); e = su.H @ (P - xg[:, g * T:(g + 1) * T])
        xc = su.H @ xg[:, g * T:(g + 1) * T]; pc = su.H @ P; c = (pc * xc).sum() / (pc * pc).sum(); eo_g = eo[:, g * T:(g + 1) * T]
        rows.append(dict(amax=float(am), mse=float((e ** 2).mean() / (eo_g ** 2).mean()), mse_scaled=float(((c * pc - xc) ** 2).mean() / (eo_g ** 2).mean()), num=float((e ** 2).mean()), num_scaled=float(((c * pc - xc) ** 2).mean()), den=float((eo_g ** 2).mean()), r=float(np.exp(x[0]))))
    res[T] = rows; A = [q['amax'] for q in rows]
    print(f"{law} T={T:3d} ({ngrp} groups, {time.time()-t0:.0f}s): alpha_max median {np.median(A):.2f} [{np.min(A):.2f}, {np.max(A):.2f}] (true {js.amax(G0):.2f}) | MSE/oracle mean of ratios {np.mean([q['mse'] for q in rows]):.2f}, ratio of means {np.sum([q['num'] for q in rows])/np.sum([q['den'] for q in rows]):.2f}; rescaled {np.mean([q['mse_scaled'] for q in rows]):.2f}, {np.sum([q['num_scaled'] for q in rows])/np.sum([q['den'] for q in rows]):.2f}", flush=True)
    json.dump({'law': law, 'true_amax': float(js.amax(G0)), 'res': res}, open(f'{ROOT}stage42/nc_{law}.json', 'w'))
