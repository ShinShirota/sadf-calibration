"""Estimation of the intrinsic coregionalization model Cov(u_k(s),u_l(t)) = B_kl k(s-t; rb), with B = LL'.
rank2=True: L33 fixed at 0 (rank B <= 2). cal=False: calibration data not used. eta: penalty -(eta-1) log det R (only eta=1 with rank2)."""
import numpy as np
from scipy.optimize import minimize
import sadf_free as sf
from sadf import P_beta
def _th(th, rank2):
    if rank2: th = th.copy(); th[12] = -50.0   # exp(-50)=0
    return th
def fit(su, d, eta=1.0, rank2=False, cal=True, maxiter=200):
    i = np.arange(su.n) if cal else np.arange(250); free = [j for j in range(13) if not (rank2 and j == 12) and not ((not cal) and j == 6)]
    assert not (rank2 and eta != 1.0); di = d[i]
    def f(x):
        th = sf.TH0.copy(); th[free] = x; th = _th(th, rank2); Vm, dV = sf.V(su, th, True); Vm = Vm[np.ix_(i, i)]
        try: Lc = np.linalg.cholesky(Vm)
        except np.linalg.LinAlgError: return 1e12, np.zeros(len(free))
        Vi = np.linalg.inv(Vm); a = Vi @ di; W = Vi - np.outer(a, a); pv, pg = sf.pen(th, eta) if eta != 1.0 else (0.0, np.zeros(13))
        return .5 * (di @ a + 2 * np.log(np.diag(Lc)).sum()) + pv, np.array([.5 * (W * dV[j][np.ix_(i, i)]).sum() + pg[j] for j in free])
    o = minimize(f, sf.TH0[free], jac=True, method='L-BFGS-B', bounds=list(zip(sf.LO[free], sf.HI[free])), options={'maxiter': maxiter})
    th = sf.TH0.copy(); th[free] = o.x; return _th(th, rank2), i
def predict(su, th, i, d):
    return ((np.exp(th[0]) * su.kg(np.exp(th[1])) + P_beta)[:, i]) @ np.linalg.solve(sf.V(su, th)[np.ix_(i, i)], d[i])
def Bhat(th): L = sf.unpack(th); return L @ L.T
def dstar(B):
    w, U = np.linalg.eigh(B); one = np.ones(3)
    if w.min() < 1e-10 * w.max():
        null = U[:, w < 1e-10 * w.max()]; return 0.0 if np.abs(null.T @ one).max() > 1e-8 else float(1 / (one @ np.linalg.pinv(B) @ one))
    return float(1 / (one @ np.linalg.solve(B, one)))
