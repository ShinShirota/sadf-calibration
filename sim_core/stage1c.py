"""Unrestricted B with calibration data, against rank-2 B without calibration data (Table "nocal" of the paper)."""
import numpy as np, json, sys, time
from multiprocessing import Pool
import sadf, sadf_lmc as lm
def B4(B3): B = np.zeros((4, 4)); B[:3, :3] = B3; return B
def cor(bv, r12, r13, r23): R = np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1.]]); s = np.sqrt(np.array(bv, float)); return R * np.outer(s, s)
Lam = np.array([[.7, 0], [.7, .7], [0, 1.]])
GEN = {'G1': cor([0, 1, 1], 0, 0, .6), 'G2': cor([.05, 1, 1], 0, 0, .6), 'G3': Lam @ Lam.T, 'G4': cor([.5, 1, 1], .5, .7, .5), 'G5': cor([1, 2, 2], .9, .9, .9)}
DESC = {'G1': 'no bias field in source 1 (B11=0); sources 2, 3 variance 1, corr .6', 'G2': 'bias variance .05 in source 1; sources 2, 3 variance 1, corr .6', 'G3': 'rank 2 with bias in all sources (variances .49,.98,1)',
        'G4': 'rank 3, variances (.5,1,1), corr (.5,.7,.5)', 'G5': 'rank 3, variances (1,2,2), corr .9'}
METH = {'unrestricted, cal': dict(eta=2.0, rank2=False, cal=True), 'rank 2, no cal': dict(eta=1.0, rank2=True, cal=False),
        'rank 2, cal': dict(eta=1.0, rank2=True, cal=True), 'unrestricted, no cal': dict(eta=2.0, rank2=False, cal=False)}
def work(args):
    g, seed, reps, m, dseed = args; su = sadf.Setup(dseed, m); V0, Cg0, Cgg = su.V0(B4(GEN[g]))
    ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); rng = np.random.default_rng(seed)
    Kc = np.linalg.solve(V0, Cg0.T).T; Kn = np.linalg.solve(V0[:250, :250], Cg0[:, :250].T).T
    err = lambda p, x: float((((p - x) @ su.H) ** 2).mean()); out = []
    for r in range(reps):
        z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:]; d[250:] += 1.0; row = {}
        for nm, kw in METH.items():
            th, i = lm.fit(su, d, **kw); row[nm] = err(lm.predict(su, th, i, d), xg); row['alpha ' + nm] = float(np.exp(th[0]))
            if nm.startswith('(1)'): row['dstar_hat'] = lm.dstar(lm.Bhat(th))
        row['oracle (cal)'] = err(Kc @ d, xg); row['oracle (no cal)'] = err(Kn @ d[:250], xg); out.append(row)
    return g, out
if __name__ == '__main__':
    gs = sys.argv[2].split(','); reps = int(sys.argv[3]); m = int(sys.argv[4]); dseed = int(sys.argv[5]); chunk = reps // 2
    jobs = [(g, 9000 * dseed + 10 * k + j, chunk, m, dseed) for k, g in enumerate(gs) for j in range(2)]; res = {g: [] for g in gs}; t0 = time.time()
    with Pool(2) as p:
        for g, out in p.imap_unordered(work, jobs):
            res[g] += out; json.dump({'m': m, 'design_seed': dseed, 'rows': res}, open(sys.argv[1], 'w')); print(g, len(res[g]), round(time.time() - t0), flush=True)
