"""Population checks (no estimation) of the statements for the case without calibration data, common kernel:
(1) all (alpha', B') with B' + alpha' 11' = G give predictors of the latent field that are proportional;
(2) v* = G^{-1}1 / 1'G^{-1}1 minimises the bias variance v'Bv over 1'v = 1, with minimum delta* = alpha_max - alpha;
(3) d_k = G_kk - alpha_max = B_kk - delta* >= 0, and d_k = 0 iff row k of G is constant."""
import numpy as np
rng = np.random.default_rng(0); K, n = 3, 40; k = lambda d, r: (1 + np.sqrt(3) * d / r) * np.exp(-np.sqrt(3) * d / r)
X = rng.uniform(size=(K * n, 2)); src = np.repeat(np.arange(K), n); g = rng.uniform(size=(50, 2)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); Dg = np.sqrt(((g[:, None] - X[None]) ** 2).sum(-1))
s = np.sqrt([.5, 1., 2.]); B = .6 * np.outer(s, s); np.fill_diagonal(B, s ** 2); al, r, tau = 1., .3, .3; G = B + al; one = np.ones(K)
amax = 1 / (one @ np.linalg.solve(G, one)); vs = np.linalg.solve(G, one) * amax; dstar = amax - al; y = rng.standard_normal(K * n)
V = G[src][:, src] * k(D, r) + tau ** 2 * np.eye(K * n); P = {}
for a2 in (.2, .6, al, amax):
    B2 = G - a2; assert np.linalg.eigvalsh(B2).min() > -1e-10; V2 = (B2 + a2)[src][:, src] * k(D, r) + tau ** 2 * np.eye(K * n); assert np.allclose(V, V2); P[a2] = a2 * k(Dg, r) @ np.linalg.solve(V2, y)
print('(1) predictors proportional: max |Z_a/ a - Z_amax / amax| =', max(np.abs(P[a] / a - P[amax] / amax).max() for a in P))
print('    B\' at alpha_max has smallest eigenvalue', np.linalg.eigvalsh(G - amax).min(), '; alpha above alpha_max is not allowed:', np.linalg.eigvalsh(G - amax - .01).min())
W = rng.standard_normal((20000, K)); W /= W.sum(1, keepdims=True); q = np.einsum('ij,jk,ik->i', W, B, W)
print('(2) delta* =', dstar, ' v*\'Bv* =', vs @ B @ vs, ' min over 20000 random v with 1\'v=1:', q.min(), ' v* =', np.round(vs, 3))
print('(3) d =', np.diag(G) - amax, ' B_kk - delta* =', np.diag(B) - dstar)
B3 = B.copy(); B3[0] = 0; B3[:, 0] = 0; G3 = B3 + al; a3 = 1 / (one @ np.linalg.solve(G3, one)); print('    source 1 without bias: row of G', G3[0], 'alpha_max', a3, 'd', np.diag(G3) - a3, 'v*', np.round(np.linalg.solve(G3, one) * a3, 6))
