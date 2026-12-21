"""SADF_stage19: simulations with the bias structure shared over replicates. Same data sets as stage7 (same seeds); replicates are grouped in consecutive sets of 20.
For each data set: J (calibration data alone), F (Full fitted to the data set), and Fs (Full with r_b, error SDs and B shared over the 20 data sets of the group:
mean of B and medians of the logs of the per-data-set estimates; (alpha, rX) re-estimated per data set).
Stored: centred grid errors moments a = mean(eJ^2), b = mean(eF^2), c = mean(eJ eF), bs = mean(eFs^2), cs = mean(eJ eFs); leave-one-out residuals of the calibration data:
rJ, rF (plug-in), rJx (exact: all parameters of J re-estimated), rFs (plug-in).
usage: python3 shared_sim.py LAW reps m design_seed   -> s{m}_{LAW}.json"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, json, sys, time
from scipy.optimize import minimize
sys.path.insert(0, ROOT + 'sim_core'); sys.path.insert(0, ROOT + 'sim_stacking'); sys.path.insert(0, ROOT + 'sim_outside')
import sadf, sadf_lmc as lm, sadf_free as sf, stage2, harm
from stack_sim import loo
G = 20; S3 = np.sqrt(3.)
def VJfun(D, x):
    a, rX, tJ = np.exp(x); z = S3 * D / rX; e = np.exp(-z); K = (1 + z) * e; return a * K + sadf.P_beta + sadf.P_a + tJ ** 2 * np.eye(len(D)), a * K, a * z * z * e, 2 * tJ ** 2 * np.eye(len(D))
def fitJ(D, y, x0):
    def f(x):
        V, d0, d1, d2 = VJfun(D, x)
        try: Lc = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(3)
        Vi = np.linalg.inv(V); al = Vi @ y; W = Vi - np.outer(al, al); return .5 * (y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * (W * d0).sum(), .5 * (W * d1).sum(), .5 * (W * d2).sum()])
    return minimize(f, x0, jac=True, method='L-BFGS-B', bounds=[(-6., 3.)] * 3, options={'maxiter': 150}).x
def run(law, reps, m, dseed):
    su = sadf.Setup(dseed, m); nch = max(2, reps // 25); ch = reps // nch; data = []
    for j in range(nch):                                             # same draws as stage7/pool_sim.py
        rng = np.random.default_rng(700000 + 100000 * dseed + 1000 * m + j)
        if law in stage2.LAWS:
            B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb); ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST)))
            for r in range(ch): z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:].copy(); d[250:] += 1.0; data.append((xg, d))
        else:
            Gn = harm.Gen(su, dseed, m, law)
            for r in range(ch): data.append(Gn.draw(rng))
    rows = []; iJ = su.idx(()); DJ = sadf.dist(su.sj, su.sj)
    for xg, d in data:
        thJ, _ = sadf.fit(su, iJ, False, d=d[iJ], free=sadf.FREE((), False)); VJ = su.V(thJ, False)[np.ix_(iJ, iJ)]; PJ = su.Cg(thJ)[:, iJ] @ np.linalg.solve(VJ, d[iJ]); LJ = loo(VJ, d[iJ], m); rJx = []
        for q in range(m):                                           # exact leave-one-out for J: (alpha, rX, tau_J) re-estimated without point q, directly on the m x m matrices
            kp = np.delete(np.arange(m), q); x = fitJ(DJ[np.ix_(kp, kp)], d[iJ][kp], thJ[[0, 1, 9]]); Q = np.linalg.inv(VJfun(DJ, x)[0]); rJx.append(float((Q @ d[iJ])[q] / Q[q, q]))
        thF, iF = lm.fit(su, d, eta=2.0, cal=True); VF = sf.V(su, thF)[np.ix_(iF, iF)]; PF = (np.exp(thF[0]) * su.kg(np.exp(thF[1])) + sadf.P_beta)[:, iF] @ np.linalg.solve(VF, d[iF]); LF = loo(VF, d[iF], m)
        eJ = (PJ - xg) @ su.H; eF = (PF - xg) @ su.H
        rows.append(dict(a=float((eJ ** 2).mean()), b=float((eF ** 2).mean()), c=float((eJ * eF).mean()), rJ=(d[-m:] - LJ[0]).tolist(), rF=(d[-m:] - LF[0]).tolist(), rJx=rJx, _th=thF, _i=iF, _eJ=eJ, _d=d, _xg=xg))
    for g in range(0, len(rows), G):
        grp = rows[g:g + G]; TH = np.array([r['_th'] for r in grp]); B = np.mean([sf.unpack(t) @ sf.unpack(t).T for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3)); sh = np.r_[np.median(TH[:, 2:7], 0), [np.log(L[i, j]) if i == j else L[i, j] for (i, j) in sf.LI]]
        for r in grp:
            d, i = r['_d'], r['_i']; th0 = np.r_[r['_th'][:2], sh]; ix = np.ix_(i, i); Vb = sf.V(su, th0)[ix] - np.exp(th0[0]) * su.kbar(np.exp(th0[1]))[ix]
            def f(x):
                a = np.exp(x[0]); KX, dKX = su.kbar(np.exp(x[1]), True); V = a * KX[ix] + Vb
                try: Lc = np.linalg.cholesky(V)
                except np.linalg.LinAlgError: return 1e12, np.zeros(2)
                Vi = np.linalg.inv(V); al = Vi @ d[i]; W = Vi - np.outer(al, al); return .5 * (d[i] @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * a * (W * KX[ix]).sum(), .5 * a * (W * dKX[ix]).sum()])
            x = minimize(f, th0[:2], jac=True, method='L-BFGS-B', bounds=list(zip(sf.LO[:2], sf.HI[:2])), options={'maxiter': 60}).x; th = np.r_[x, sh]; V = sf.V(su, th)[ix]
            P = (np.exp(th[0]) * su.kg(np.exp(th[1])) + sadf.P_beta)[:, i] @ np.linalg.solve(V, d[i]); e = (P - r['_xg']) @ su.H; Ls = loo(V, d[i], m); r.update(bs=float((e ** 2).mean()), cs=float((r['_eJ'] * e).mean()), rFs=(d[-m:] - Ls[0]).tolist())
    return [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]
if __name__ == '__main__':
    law, reps, m, dseed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); rows = run(law, reps, m, dseed)
    old = json.load(open(f'{ROOT}sim_shared/p{m}_{law}.json'))['rows']; ok = np.allclose([r['a'] for r in rows], [r['a'] for r in old[:len(rows)]]) and np.allclose([r['b'] for r in rows], [r['b'] for r in old[:len(rows)]])
    json.dump({'law': law, 'm': m, 'design_seed': dseed, 'same_as_stage7': bool(ok), 'rows': rows}, open(f'{ROOT}stage19/s{m}_{law}.json', 'w'))
    A = np.mean([r['a'] for r in rows]); print(law, m, len(rows), f'{time.time()-t0:.0f}s', 'matches stage7:', ok, '| Full/J %.3f  Fs/J %.3f' % (np.mean([r['b'] for r in rows]) / A, np.mean([r['bs'] for r in rows]) / A), flush=True)
