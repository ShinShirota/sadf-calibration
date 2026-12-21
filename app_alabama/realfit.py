"""SADF real-data model: latent temperature field observed by K gridded products (cell averages) and calibration stations.
Y_{k,i} = a_k + mean over quadrature points of {X(s) + u_k(s)} + eps,  J_j = a_J + X(t_j) + eta_j,
X(s) = beta + gamma*elev(s) + xi(s),  Cov(u_k(s),u_l(t)) = B_kl k(s-t; r_b),  Matérn 3/2.
Offsets beta, gamma, a_k, a_J have independent normal priors and are integrated out.
theta = [log alpha, log rX, log rb, log tau_1..K, log tau_J, Cholesky entries of B (log on the diagonal)]; diag=True keeps only the diagonal."""
import numpy as np
from scipy.optimize import minimize
S3 = np.sqrt(3.0)
P_BETA, P_GAMMA, P_A = 100.0, 100.0, 25.0
P_TREND = 0.0   # prior variance of linear trend coefficients in the two projected coordinates; 0 = no trend (main specification)

def proj(lat, lon, lat0=32.75, lon0=-86.75):
    """equirectangular projection, units of 100 km"""
    return np.c_[(np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)) / 100, (np.asarray(lat) - lat0) * 110.57 / 100]

class Data:
    """obs: list of dicts with keys src (0..K-1 for products, K for calibration), pts (q x 2, projected), elev (km, support mean), y"""
    def __init__(self, obs, K, pred_pts=None, pred_elev=None):
        self.K = K; self.obs = obs; n = len(obs); self.n = n
        P = [o['pts'] for o in obs]; self.lat_pts = np.vstack(P); nl = len(self.lat_pts)
        A = np.zeros((n, nl)); c = 0
        for i, p in enumerate(P): A[i, c:c + len(p)] = 1 / len(p); c += len(p)
        self.A = A; self.src = np.array([o['src'] for o in obs]); self.y = np.array([o['y'] for o in obs], float)
        self.elev = np.array([o['elev'] for o in obs], float)
        src_l = np.repeat(self.src, [len(p) for p in P]); self.src_l = src_l
        D = np.sqrt(((self.lat_pts[:, None] - self.lat_pts[None]) ** 2).sum(-1)); self.D = D
        S = (self.src[:, None] == self.src[None, :]).astype(float)
        self.M = P_BETA + P_GAMMA * np.outer(self.elev, self.elev) + P_A * S
        self.cxy = np.array([p.mean(0) for p in P])
        if P_TREND > 0: self.M = self.M + P_TREND * self.cxy @ self.cxy.T
        if pred_pts is not None:
            self.Dp = np.sqrt(((pred_pts[:, None] - self.lat_pts[None]) ** 2).sum(-1)); self.pe = np.asarray(pred_elev, float); self.pxy = np.asarray(pred_pts)
    def npar(self, diag): return 3 + self.K + 1 + (self.K if diag else self.K * (self.K + 1) // 2)

def Lidx(K, diag): return [(i, i) for i in range(K)] if diag else [(i, j) for i in range(K) for j in range(i + 1)]

def unpackB(th, K, diag):
    L = np.zeros((K, K)); off = 4 + K
    for p, (i, j) in enumerate(Lidx(K, diag)): L[i, j] = np.exp(th[off + p]) if i == j else th[off + p]
    return L

def cov(d, th, diag, grad=False):
    K = d.K; a, rX, rb = np.exp(th[:3]); tau = np.exp(th[3:4 + K]); L = unpackB(th, K, diag); B = L @ L.T
    zX = S3 * d.D / rX; eX = np.exp(-zX); zb = S3 * d.D / rb; eb = np.exp(-zb)
    KX = (1 + zX) * eX; Kb = (1 + zb) * eb
    bias = np.zeros(4)  # placeholder
    sl = d.src_l; isb = sl < K
    Bfull = np.zeros((K + 1, K + 1)); Bfull[:K, :K] = B
    W = Bfull[sl][:, sl]                                    # latent bias weights (0 for calibration points)
    A = d.A
    V = A @ (a * KX + W * Kb) @ A.T + d.M + np.diag(tau[d.src] ** 2)
    if not grad: return V
    dV = []
    dV.append(a * A @ KX @ A.T)                                  # log alpha
    dV.append(a * A @ (zX * zX * eX) @ A.T)                      # log rX
    dV.append(A @ (W * zb * zb * eb) @ A.T)                      # log rb
    for k in range(K + 1): dV.append(np.diag(2 * tau[k] ** 2 * (d.src == k)))
    AKb = None
    for p, (i, j) in enumerate(Lidx(K, diag)):
        dL = np.zeros((K, K)); dL[i, j] = L[i, j] if i == j else 1.0; dB = dL @ L.T + L @ dL.T
        dBf = np.zeros((K + 1, K + 1)); dBf[:K, :K] = dB
        dV.append(A @ (dBf[sl][:, sl] * Kb) @ A.T)
    return V, dV

def pen(th, K, diag, eta):
    if diag or eta == 1.0: return 0.0
    L = unpackB(th, K, diag); B = L @ L.T; s = np.sqrt(np.diag(B)); R = B / np.outer(s, s)
    return -(eta - 1) * np.linalg.slogdet(R)[1]

def th_start(d, diag):
    K = d.K; v = np.var(d.y[d.src < K]) if (d.src < K).any() else np.var(d.y)
    th = np.r_[np.log(max(v, .1)), np.log(1.0), np.log(1.0), np.log(.3) * np.ones(K + 1)]
    Lp = [np.log(np.sqrt(.5)) if i == j else 0.0 for (i, j) in Lidx(K, diag)]
    return np.r_[th, Lp]

LO_R, HI_R = np.log(0.05), np.log(20.0)
def bounds(d, diag):
    K = d.K; b = [(-6, 5), (LO_R, HI_R), (LO_R, HI_R)] + [(-6, 2)] * (K + 1)
    b += [(-6, 3) if i == j else (-10, 10) for (i, j) in Lidx(K, diag)]
    return b

def fit(d, diag, eta=2.0, starts=None, maxiter=300):
    yc = d.y
    def f(th):
        V, dV = cov(d, th, diag, True)
        try: Lc = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(len(th))
        Vi = np.linalg.inv(V); al = Vi @ yc; Wm = Vi - np.outer(al, al)
        val = .5 * (yc @ al) + np.log(np.diag(Lc)).sum(); g = np.array([.5 * (Wm * D).sum() for D in dV])
        if not diag and eta != 1.0:
            p0 = pen(th, d.K, diag, eta); val += p0; off = 4 + d.K
            for q in range(off, len(th)):
                e = np.zeros(len(th)); e[q] = 1e-6; g[q] += (pen(th + e, d.K, diag, eta) - pen(th - e, d.K, diag, eta)) / 2e-6
        return val, g
    best = None
    for s0 in (starts or [th_start(d, diag)]):
        o = minimize(f, s0, jac=True, method='L-BFGS-B', bounds=bounds(d, diag), options={'maxiter': maxiter})
        if best is None or o.fun < best.fun: best = o
    return best.x, best.fun

def predict_cal(d, th, diag):
    """predict calibration-type observations (a_J + X) at d.Dp points"""
    K = d.K; a, rX = np.exp(th[:2]); z = S3 * d.Dp / rX; kp = (1 + z) * np.exp(-z)
    C = a * kp @ d.A.T + P_BETA + P_GAMMA * np.outer(d.pe, d.elev) + P_A * (d.src[None, :] == K)
    if P_TREND > 0: C = C + P_TREND * d.pxy @ d.cxy.T
    V = cov(d, th, diag); return C @ np.linalg.solve(V, d.y)

def Bhat(th, K, diag): L = unpackB(th, K, diag); return L @ L.T
