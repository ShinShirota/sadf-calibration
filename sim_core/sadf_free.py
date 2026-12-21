"""Estimation model with an unrestricted bias covariance B (3x3, positive semidefinite) and calibration data. B = LL'. Penalty: -(eta-1) log det R (R the correlation matrix; eta=1 no penalty, eta>1 shrinks towards independence).
Parameters: [log alpha, log rX, log rb, log t1, log t2, log t3, log tJ, l11, L21, l22, L31, L32, l33] (lkk = log Lkk)"""
import numpy as np
from scipy.optimize import minimize
from sadf import P_beta, P_a
LI = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
TH0 = np.r_[np.log([1., .3, .3, .3, .3, .3, .3]), np.log(np.sqrt(.5)), 0, np.log(np.sqrt(.5)), 0, 0, np.log(np.sqrt(.5))]
LO = np.r_[[-6.] * 7, -6, -5, -6, -5, -5, -6]; HI = np.r_[[3.] * 7, 2, 5, 2, 5, 5, 2]
def unpack(th):
    L = np.zeros((3, 3))
    for p, (i, j) in enumerate(LI): L[i, j] = np.exp(th[7 + p]) if i == j else th[7 + p]
    return L
def V(su, th, grad=False):
    a, rX, rb = np.exp(th[:3]); ts = np.exp(th[3:7]); L = unpack(th); B = L @ L.T; n = su.n
    KX, dKX = su.kbar(rX, True); Kb, dKb = su.kbar(rb, True); V = a * KX + P_beta; dV = [np.zeros((n, n)) for _ in range(13)] if grad else None
    for k in range(4):
        sl = su.sl[k]; V[sl, sl] += P_a; ii = np.arange(sl.start, sl.stop); V[ii, ii] += ts[k] ** 2
        if grad: dV[3 + k][ii, ii] = 2 * ts[k] ** 2
    for k in range(3):
        for l in range(3):
            V[su.sl[k], su.sl[l]] += B[k, l] * Kb[su.sl[k], su.sl[l]]
            if grad: dV[2][su.sl[k], su.sl[l]] += B[k, l] * dKb[su.sl[k], su.sl[l]]
    if grad:
        dV[0] = a * KX; dV[1] = a * dKX
        for p, (i, j) in enumerate(LI):
            dL = np.zeros((3, 3)); dL[i, j] = L[i, j] if i == j else 1.0; dB = dL @ L.T + L @ dL.T
            for k in range(3):
                for l in range(3):
                    if dB[k, l] != 0: dV[7 + p][su.sl[k], su.sl[l]] = dB[k, l] * Kb[su.sl[k], su.sl[l]]
    return (V, dV) if grad else V
def pen(th, eta):
    L = unpack(th); Bd = (L ** 2).sum(1); val = -(eta - 1) * (2 * th[[7, 9, 12]].sum() - np.log(Bd).sum()); g = np.zeros(13)
    for p, (i, j) in enumerate(LI): g[7 + p] = -(eta - 1) * ((2 - 2 * L[i, i] ** 2 / Bd[i]) if i == j else (-2 * L[i, j] / Bd[i]))
    return val, g
def fit(su, d, eta=1.0, maxiter=200):
    def f(th):
        Vm, dV = V(su, th, True)
        try: Lc = np.linalg.cholesky(Vm)
        except np.linalg.LinAlgError: return 1e12, np.zeros(13)
        Vi = np.linalg.inv(Vm); a = Vi @ d; W = Vi - np.outer(a, a); pv, pg = pen(th, eta)
        return .5 * (d @ a + 2 * np.log(np.diag(Lc)).sum()) + pv, np.array([.5 * (W * D).sum() for D in dV]) + pg
    o = minimize(f, TH0, jac=True, method='L-BFGS-B', bounds=list(zip(LO, HI)), options={'maxiter': maxiter}); return o.x
def predict(su, th, d):
    return (np.exp(th[0]) * su.kg(np.exp(th[1])) + P_beta) @ np.linalg.solve(V(su, th), d)
