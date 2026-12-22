"""SADF_stage46: joint estimate of the shared bias structure (Section 5.2, first formula) against the two-step approximation (Full-S).
Same data sets as stage19 (layout 1, m = 20, 100 data sets in groups of 20). Joint: minimise sum_t nll_t(alpha_t, rX_t, phi) - (eta - 1) log det R(phi), eta = 2, analytic gradient, started at the two-step solution.
usage: python3 joint_vs_two.py LAW   -> j_LAW.json (one entry per group; resumes)"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, os, json, time, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, ROOT + 'stage19'); sys.path.insert(0, ROOT + 'sim_core')
import shared_sim as ss, sadf, sadf_free as sf, sadf_lmc as lm, stage2
law, m, dseed, G = sys.argv[1], 20, 1, 20; out = f'{ROOT}stage46/j_{law}.json'
su = sadf.Setup(dseed, m); data = []; B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb); ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); Lc0 = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST)))
for j in range(4):
    rng = np.random.default_rng(700000 + 100000 * dseed + 1000 * m + j)
    for r in range(25): z = Lc0 @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:].copy(); d[250:] += 1.0; data.append((xg, d))
def local(d, a, rX, Vb, deriv=True):
    KX, dKX = su.kbar(np.exp(rX), True); V = np.exp(a) * KX + Vb; L = np.linalg.cholesky(V); Vi = np.linalg.inv(V); al = Vi @ d; W = Vi - np.outer(al, al)
    return .5 * (d @ al) + np.log(np.diag(L)).sum(), .5 * np.exp(a) * (W * KX).sum(), .5 * np.exp(a) * (W * dKX).sum(), W
def shared(sh):
    th = np.r_[-40., np.log(.3), sh]; V, dV = sf.V(su, th, True); return V, dV[2:]          # alpha = exp(-40): the shared part only
def mse(ds, ar, sh):
    r = []
    for (xg, d), (a, x) in zip(ds, ar): th = np.r_[a, x, sh]; P = (np.exp(a) * su.kg(np.exp(x)) + sadf.P_beta) @ np.linalg.solve(sf.V(su, th), d); r.append(float((((P - xg) @ su.H) ** 2).mean()))
    return r
rows = json.load(open(out)) if os.path.exists(out) else []; old = json.load(open(f'{ROOT}stage19/s20_{law}.json'))['rows']
for g in range(len(rows), 5):
    t0 = time.time(); ds = data[g * G:(g + 1) * G]; TH = np.array([lm.fit(su, d, eta=2.0, cal=True)[0] for _, d in ds]); B = np.mean([sf.unpack(t) @ sf.unpack(t).T for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3))
    sh = np.r_[np.median(TH[:, 2:7], 0), [np.log(L[i, j]) if i == j else L[i, j] for (i, j) in sf.LI]]; Vb, _ = shared(sh); ar = []
    for (xg, d), t in zip(ds, TH):
        def f(x):
            try: v, g0, g1, _ = local(d, x[0], x[1], Vb)
            except np.linalg.LinAlgError: return 1e12, np.zeros(2)
            return v, np.array([g0, g1])
        ar.append(minimize(f, t[:2], jac=True, method='L-BFGS-B', bounds=list(zip(sf.LO[:2], sf.HI[:2])), options={'maxiter': 60}).x)
    ar = np.array(ar); two = mse(ds, ar, sh); chk = np.allclose(two, [r['bs'] for r in old[g * G:(g + 1) * G]], rtol=1e-3)
    def F(p):
        a, x, s = p[:G], p[G:2 * G], p[2 * G:]; Vb, dVb = shared(s); pv, pg = sf.pen(np.r_[0, 0, s], 2.0); v, ga, gx, SW = pv, np.zeros(G), np.zeros(G), 0
        try:
            for t, (_, d) in enumerate(ds): vt, ga[t], gx[t], W = local(d, a[t], x[t], Vb); v += vt; SW = SW + W
        except np.linalg.LinAlgError: return 1e12, np.zeros(len(p))
        return v, np.r_[ga, gx, [.5 * (SW * D).sum() for D in dVb] + pg[2:]]
    p0 = np.r_[ar[:, 0], ar[:, 1], sh]; f0, g0 = F(p0)
    if g == 0:                                                                            # gradient check
        e = np.random.default_rng(1).standard_normal(len(p0)); num = (F(p0 + 1e-5 * e)[0] - F(p0 - 1e-5 * e)[0]) / 2e-5; print('gradient check', num, g0 @ e, flush=True)
    bd = list(zip(np.r_[np.full(2 * G, -6.), sf.LO[2:]], np.r_[np.full(2 * G, 3.), sf.HI[2:]])); o = minimize(F, p0, jac=True, method='L-BFGS-B', bounds=bd, options={'maxiter': 400, 'maxfun': 500})
    jo = mse(ds, np.c_[o.x[:G], o.x[G:2 * G]], o.x[2 * G:]); Lb = lambda s: (lambda L: (L @ L.T).tolist())(sf.unpack(np.r_[0, 0, s]))
    rows.append(dict(two=two, joint=jo, f_two=float(f0), f_joint=float(o.fun), nfev=int(o.nfev), msg=str(o.message), B_two=Lb(sh), B_joint=Lb(o.x[2 * G:]), sh_two=sh.tolist(), sh_joint=o.x[2 * G:].tolist(), same_as_stage19=bool(chk))); json.dump(rows, open(out, 'w'))
    print(law, g, f'{time.time()-t0:.0f}s nfev {o.nfev}', 'same as stage19:', chk, 'two %.4f joint %.4f' % (np.mean(two), np.mean(jo)), 'obj gain %.1f' % (f0 - o.fun), o.message, flush=True)
