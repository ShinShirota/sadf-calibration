"""SADF_stage4_20261208_v1
(a) Are the failures of the model with unrestricted B (eta=2, with calibration data) local optima or ambiguity of the likelihood itself?
    Estimate from the default start and from several starts (4 random + the true parameter), and compare the penalized negative log likelihood with its value at the true parameter.
(b) Unrestricted B without calibration data (M4nc), under data generation models with equal or different ranges of the latent field and the bias."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys as _sys; _sys.path.insert(0, ROOT + 'sim_core')
import numpy as np, json, sys
from multiprocessing import Pool
from scipy.optimize import minimize
import sadf, sadf_free as sf, sadf_lmc as lm, stage2
def fit_start(su, d, th0, eta=2.0, cal=True):
    i = np.arange(su.n) if cal else np.arange(250); free = [j for j in range(13) if cal or j != 6]; di = d[i]
    def f(x):
        th = th0.copy(); th[free] = x; Vm, dV = sf.V(su, th, True); Vm = Vm[np.ix_(i, i)]
        try: Lc = np.linalg.cholesky(Vm)
        except np.linalg.LinAlgError: return 1e12, np.zeros(len(free))
        Vi = np.linalg.inv(Vm); a = Vi @ di; W = Vi - np.outer(a, a); pv, pg = sf.pen(th, eta)
        return .5 * (di @ a + 2 * np.log(np.diag(Lc)).sum()) + pv, np.array([.5 * (W * dV[j][np.ix_(i, i)]).sum() + pg[j] for j in free])
    x0 = np.clip(th0[free], sf.LO[free], sf.HI[free])
    o = minimize(f, x0, jac=True, method='L-BFGS-B', bounds=list(zip(sf.LO[free], sf.HI[free])), options={'maxiter': 300})
    th = th0.copy(); th[free] = o.x; return th, float(o.fun), f
def theta_true(B, rb, alpha=1., rX=.3, tau=.2, tauJ=.3):
    L = np.linalg.cholesky(B + 1e-10 * np.eye(3)); th = np.zeros(13)
    th[:7] = np.log([alpha, rX, rb, tau, tau, tau, tauJ]); th[7:] = [np.log(L[0, 0]), L[1, 0], np.log(L[1, 1]), L[2, 0], L[2, 1], np.log(L[2, 2])]
    return th
def work(args):
    law, seed, reps, mode = args; su = sadf.Setup(1, 20); B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb)
    ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); rng = np.random.default_rng(seed)
    err = lambda p, x: float((((p - x) @ su.H) ** 2).mean()); out = []; tht = theta_true(B0[:3, :3], rb)
    Kor = np.linalg.solve(V0, Cg0.T).T; Kn = np.linalg.solve(V0[:250, :250], Cg0[:, :250].T).T
    for r in range(reps):
        z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:]; d[250:] += 1.0; row = {'oracle': err(Kor @ d, xg)}
        if mode == 'ms':
            th, f0, fobj = fit_start(su, d, sf.TH0.copy()); i = np.arange(su.n); row['mse_default'] = err(lm.predict(su, th, i, d), xg)
            row['nll_default'] = f0; row['alpha_default'] = float(np.exp(th[0])); row['tJ_default'] = float(np.exp(th[6]))
            row['nll_at_truth'] = float(fobj(tht[[j for j in range(13)]])[0])
            fits = [(f0, th)]
            for s in range(4):
                t0 = sf.TH0.copy(); t0[:7] += rng.normal(0, .7, 7); t0[7:] = rng.normal(0, .8, 6); tt, ff, _ = fit_start(su, d, t0); fits.append((ff, tt))
            tt, ff, _ = fit_start(su, d, tht.copy()); fits.append((ff, tt))
            fb, thb = min(fits, key=lambda x: x[0]); row['nll_best'] = fb; row['mse_best'] = err(lm.predict(su, thb, i, d), xg)
            row['alpha_best'] = float(np.exp(thb[0])); row['tJ_best'] = float(np.exp(thb[6])); row['from_truth_start_is_best'] = bool(fits[-1][0] <= fb + 1e-6)
        else:
            th, f0, _ = fit_start(su, d, sf.TH0.copy(), cal=False); i = np.arange(250)
            row['M4nc'] = err(lm.predict(su, th, i, d), xg); row['alpha_M4nc'] = float(np.exp(th[0])); row['oracle_nc'] = err(Kn @ d[:250], xg)
        out.append(row)
    return law, out
if __name__ == '__main__':
    mode = sys.argv[2]; laws = sys.argv[3].split(','); reps = int(sys.argv[4]); nch = max(2, reps // 25)
    jobs = [(l, 880000 + 100 * k + j + (50 if mode == 'nc' else 0), reps // nch, mode) for k, l in enumerate(laws) for j in range(nch)]
    res = {l: [] for l in laws}
    with Pool(2) as p:
        for law, out in p.imap_unordered(work, jobs): res[law] += out; json.dump(res, open(sys.argv[1], 'w'), indent=1)
