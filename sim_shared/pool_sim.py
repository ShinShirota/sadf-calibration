"""SADF_stage7: replicate data sets from one layout and one data generation model, to study stacking weights shared over replicates.
Candidates: J (calibration data only) and Full (unrestricted B, eta=2). For each data set stores
  grid-MSE components a=mean(e_J^2), b=mean(e_F^2), c=mean(e_J e_F) (e = centred grid error), so MSE(w) = w^2 a + (1-w)^2 b + 2w(1-w) c,
  and the leave-one-out terms of the calibration data (d_j, mu, s2) for both candidates; oracle MSE for models in the family.
Laws: G-laws of stage2 (Gaussian, in the family) and H-laws of stage6 (outside the family).
usage: python3 pool_sim.py out.json LAW reps m design_seed"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, json, sys, time
from multiprocessing import Pool
sys.path.insert(0, ROOT + 'sim_core'); sys.path.insert(0, ROOT + 'sim_stacking'); sys.path.insert(0, ROOT + 'sim_outside')
import sadf, sadf_lmc as lm, sadf_free as sf, stage2, harm
from stack_sim import loo
def fit_JF(su, d, m):
    i = su.idx(()); th, _ = sadf.fit(su, i, False, d=d[i], free=sadf.FREE((), False))
    V = su.V(th, False)[np.ix_(i, i)]; PJ = su.Cg(th)[:, i] @ np.linalg.solve(V, d[i]); LJ = loo(V, d[i], m)
    th, i = lm.fit(su, d, eta=2.0, cal=True); V = sf.V(su, th)[np.ix_(i, i)]
    PF = (np.exp(th[0]) * su.kg(np.exp(th[1])) + sadf.P_beta)[:, i] @ np.linalg.solve(V, d[i]); LF = loo(V, d[i], m)
    return PJ, PF, LJ, LF
def work(args):
    law, seed, reps, m, dseed = args; su = sadf.Setup(dseed, m); rng = np.random.default_rng(seed); out = []
    if law in stage2.LAWS:
        B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb); ST = np.block([[Cgg, Cg0], [Cg0.T, V0]])
        L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); Kor = np.linalg.solve(V0, Cg0.T).T
        def draw():
            z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:].copy(); d[250:] += 1.0; return xg, d
    else:
        G = harm.Gen(su, dseed, m, law); Kor = None
        def draw(): return G.draw(rng)
    for r in range(reps):
        xg, d = draw(); PJ, PF, LJ, LF = fit_JF(su, d, m)
        eJ = (PJ - xg) @ su.H; eF = (PF - xg) @ su.H
        row = {'a': float((eJ ** 2).mean()), 'b': float((eF ** 2).mean()), 'c': float((eJ * eF).mean()), 'dj': d[-m:].tolist(),
               'muJ': LJ[0].tolist(), 's2J': LJ[1].tolist(), 'muF': LF[0].tolist(), 's2F': LF[1].tolist()}
        if Kor is not None: row['oracle'] = float((((Kor @ d - xg) @ su.H) ** 2).mean())
        out.append(row)
    return law, out
if __name__ == '__main__':
    law = sys.argv[2]; reps = int(sys.argv[3]); m = int(sys.argv[4]); dseed = int(sys.argv[5]); nch = max(2, reps // 25); ch = reps // nch
    jobs = [(law, 700000 + 100000 * dseed + 1000 * m + j, ch, m, dseed) for j in range(nch)]; res = []; t0 = time.time()
    with Pool(2) as p:
        for _, out in p.imap(work, jobs): res += out; json.dump({'law': law, 'm': m, 'design_seed': dseed, 'rows': res}, open(sys.argv[1], 'w'))
    print(law, m, len(res), round(time.time() - t0), flush=True)
