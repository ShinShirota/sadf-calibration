"""Rank-2 model without calibration data, estimated from several starts and compared with the single-start result.
Also checks whether the maximized likelihood reaches the log likelihood at the true parameter of the data generation model (optimization failures)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys as _sys; _sys.path.insert(0, ROOT + 'sim_core')
import numpy as np, json, sys
from scipy.optimize import minimize
import sadf, sadf_free as sf, sadf_lmc as lm, stage1c
def nll_of(V, d):
    L = np.linalg.cholesky(V); a = np.linalg.solve(L, d); return .5 * (a @ a) + np.log(np.diag(L)).sum()
def fit_from(su, d, th_start):
    i = np.arange(250); free = [j for j in range(13) if j not in (6, 12)]
    def f(x):
        th = th_start.copy(); th[free] = x; th[12] = -50.; Vm, dV = sf.V(su, th, True); Vm = Vm[np.ix_(i, i)]
        try: Lc = np.linalg.cholesky(Vm)
        except np.linalg.LinAlgError: return 1e12, np.zeros(len(free))
        Vi = np.linalg.inv(Vm); a = Vi @ d[i]; W = Vi - np.outer(a, a)
        return .5 * (d[i] @ a + 2 * np.log(np.diag(Lc)).sum()), np.array([.5 * (W * dV[j][np.ix_(i, i)]).sum() for j in free])
    o = minimize(f, th_start[free], jac=True, method='L-BFGS-B', bounds=list(zip(sf.LO[free], sf.HI[free])), options={'maxiter': 300})
    th = th_start.copy(); th[free] = o.x; th[12] = -50.; return th, float(o.fun)
def run(g, reps, nstart, seed):
    su = sadf.Setup(1, 20); B4 = stage1c.B4(stage1c.GEN[g]); V0, Cg0, Cgg = su.V0(B4)
    ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); rng = np.random.default_rng(seed)
    err = lambda p, x: float((((p - x) @ su.H) ** 2).mean()); out = []
    Kn = np.linalg.solve(V0[:250, :250], Cg0[:, :250].T).T
    for r in range(reps):
        z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:]; d[250:] += 1.0
        nll_true = nll_of(V0[:250, :250], d[:250]); fits = []
        for s in range(nstart):
            th0 = sf.TH0.copy()
            if s > 0:
                th0[:7] += rng.normal(0, .7, 7); th0[7:12] = rng.normal(0, .7, 5) + np.array([np.log(.7), 0, np.log(.7), 0, 0]) * (rng.random() < .5)
            th, f = fit_from(su, d, th0); fits.append((f, th))
        f1, th1 = fits[0]; fb, thb = min(fits, key=lambda x: x[0]); i = np.arange(250)
        row = {'nll_true': nll_true, 'nll_single': f1, 'nll_best': fb, 'alpha_single': float(np.exp(th1[0])), 'alpha_best': float(np.exp(thb[0])),
               'mse_single': err(lm.predict(su, th1, i, d), xg), 'mse_best': err(lm.predict(su, thb, i, d), xg), 'oracle_nc': err(Kn @ d[:250], xg),
               'alphas_all': [float(np.exp(t[0])) for _, t in fits], 'nlls_all': [f for f, _ in fits]}
        out.append(row)
    return out
if __name__ == '__main__':
    res = {}
    for g in sys.argv[2].split(','):
        res[g] = run(g, int(sys.argv[3]), int(sys.argv[4]), 4242 + list(stage1c.GEN).index(g)); json.dump(res, open(sys.argv[1], 'w'), indent=1)
        A = {k: np.array([r[k] for r in res[g]]) for k in ['nll_true', 'nll_single', 'nll_best', 'alpha_single', 'alpha_best', 'mse_single', 'mse_best', 'oracle_nc']}
        print(g, 'R', len(res[g]), 'mse single/best/oracle', round(A['mse_single'].mean(), 4), round(A['mse_best'].mean(), 4), round(A['oracle_nc'].mean(), 4),
              '| share best improves nll >0.5:', round(float(((A['nll_single'] - A['nll_best']) > .5).mean()), 2),
              '| share single above true nll by >0.5:', round(float(((A['nll_single'] - A['nll_true']) > .5).mean()), 2), 'best:', round(float(((A['nll_best'] - A['nll_true']) > .5).mean()), 2),
              '| alpha q10/50/90 single', np.round(np.quantile(A['alpha_single'], [.1, .5, .9]), 2), 'best', np.round(np.quantile(A['alpha_best'], [.1, .5, .9]), 2), flush=True)
