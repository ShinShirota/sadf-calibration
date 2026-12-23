"""SADF_stage48: simulation of Section 6.6 with the final form of Full-S: joint penalised likelihood with B_t = c_t B, log c_t ~ N(0, 1) (stage47/joint.py, fit_scaled).
Same data sets as stage19 (layout 1) and stage41 (layouts 2, 3). Errors and residuals of the other predictors are copied from there; bs, cs, rFs are replaced. Start: mean of B and medians of the per-data-set fits.
usage: python3 sim_joint.py LAW m design_seed   -> s{m}_{LAW}_d{seed}.json (resumes by group)"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; [os.environ.setdefault(v, '1') for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')]
import sys, json, time, numpy as np
from types import SimpleNamespace as NS
for p in (ROOT + 'stage19', ROOT + 'sim_core', ROOT + 'stage47'): sys.path.insert(0, p)
import shared_sim as ss, sadf, sadf_free as sf, sadf_lmc as lm, stage2, harm, joint
from stack_sim import loo
import importlib.util; sp = importlib.util.spec_from_file_location('realfit', ROOT + 'app_alabama/realfit.py'); rf = importlib.util.module_from_spec(sp); sp.loader.exec_module(rf)
law, m, dseed, G = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 20; out = f'{ROOT}stage48/s{m}_{law}_d{dseed}.json'
old = json.load(open(f'{ROOT}stage19/s{m}_{law}.json' if dseed == 1 else f'{ROOT}stage41/s{m}_{law}_d{dseed}.json'))['rows']; reps = len(old); st = json.load(open(out)) if os.path.exists(out) else {'law': law, 'm': m, 'design_seed': dseed, 'info': [], 'rows': []}
if len(st['rows']) == reps: sys.exit(0)
su = sadf.Setup(dseed, m); nch = max(2, reps // 25); ch = reps // nch; data = []
for j in range(nch):                                                                      # same draws as shared_sim.run
    rng = np.random.default_rng(700000 + 100000 * dseed + 1000 * m + j)
    if law in stage2.LAWS:
        B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb); ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST)))
        for r in range(ch): z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:].copy(); d[250:] += 1.0; data.append((xg, d))
    else:
        Gn = harm.Gen(su, dseed, m, law)
        for r in range(ch): data.append(Gn.draw(rng))
src = np.repeat(np.arange(4), [100, 100, 50, m]); pts = [np.zeros((9 if s == 2 else 1, 2)) for s in src]; M = sadf.P_beta + sadf.P_a * (src[:, None] == src[None, :])
def D(y): return NS(n=su.n, K=3, src=src, lat_pts=np.zeros(1), elev=np.zeros(1), obs=[{'pts': p} for p in pts], D=su.D, M=M, y=y)
iJ = su.idx(())
for g in range(len(st['rows']) // G, reps // G):
    t0 = time.time(); ds = data[g * G:(g + 1) * G]; TH = np.array([lm.fit(su, d, eta=2.0, cal=True)[0] for _, d in ds]); B = np.mean([sf.unpack(t) @ sf.unpack(t).T for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3))
    P0 = (np.exp(TH[0][0]) * su.kg(np.exp(TH[0][1])) + sadf.P_beta) @ np.linalg.solve(sf.V(su, TH[0]), ds[0][1]); assert np.isclose((((P0 - ds[0][0]) @ su.H) ** 2).mean(), old[g * G]['b'], rtol=1e-3), 'data differ from stage19'
    sh = np.r_[np.median(TH[:, 2:7], 0), [np.log(L[i, j]) if i == j else L[i, j] for (i, j) in sf.LI]]; th0 = np.c_[TH[:, :2], np.tile(sh, (G, 1))]
    T1, info = joint.fit_scaled(rf, [D(d) for _, d in ds], th0, check=(g == 0 and 'check' in sys.argv)); rows = []
    for (xg, d), th, o in zip(ds, T1, old[g * G:(g + 1) * G]):
        V = sf.V(su, th); P = (np.exp(th[0]) * su.kg(np.exp(th[1])) + sadf.P_beta) @ np.linalg.solve(V, d); e = (P - xg) @ su.H; VJi = None
        thJ, _ = sadf.fit(su, iJ, False, d=d[iJ], free=sadf.FREE((), False)); PJ = su.Cg(thJ)[:, iJ] @ np.linalg.solve(su.V(thJ, False)[np.ix_(iJ, iJ)], d[iJ]); eJ = (PJ - xg) @ su.H; assert np.isclose((eJ ** 2).mean(), o['a'], rtol=1e-3)
        rows.append({**o, 'bs': float((e ** 2).mean()), 'cs': float((eJ * e).mean()), 'rFs': (d[-m:] - loo(V, d, m)[0]).tolist(), 'bs_two': o['bs']})
    st['rows'] += rows; st['info'].append(info); json.dump(st, open(out, 'w')); q = lambda k: np.mean([r[k] for r in rows]); print(law, m, dseed, g, f"{time.time()-t0:.0f}s nfev {info['nfev']} {info['success']} Full {q('b'):.4f} two {q('bs_two'):.4f} joint {q('bs'):.4f} sd log c {np.std(info['logc']):.2f}", flush=True)
