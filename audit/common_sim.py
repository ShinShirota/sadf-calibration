"""SADF_stage9: intermediate bias covariance B = diag(b) + sc * 11' (model "Common"), fitted to the same data sets as stage2 (same seeds).
Stores MSE of Common and the oracle MSE (to match rows with stage2 results).
usage: python3 common_sim.py out.json LAWS reps m design_seed [subset of LAWS to run]"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, json, sys, time
sys.path.insert(0, ROOT + 'sim_core')
from multiprocessing import Pool
import sadf, stage2
def work(args):
    law, seed, reps, m, dseed = args; su = sadf.Setup(dseed, m); B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb)
    ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); rng = np.random.default_rng(seed)
    Kor = np.linalg.solve(V0, Cg0.T).T; err = lambda p, x: float((((p - x) @ su.H) ** 2).mean()); out = []; i3 = su.idx((0, 1, 2))
    for r in range(reps):
        z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:]; d[250:] += 1.0
        th, _ = sadf.fit(su, i3, True, d=d, free=sadf.FREE((0, 1, 2), True))
        out.append({'M2': err(sadf.predict(su, th, i3, True, d)[0], xg), 'oracle': err(Kor @ d, xg), 'tJ_M2': float(np.exp(th[9])), 'sc_M2': float(np.exp(th[10])), 'seed': seed, 'r': r})
    return law, out
if __name__ == '__main__':
    laws = sys.argv[2].split(','); reps = int(sys.argv[3]); m = int(sys.argv[4]); dseed = int(sys.argv[5]); nchunk = max(2, reps // 25); chunk = reps // nchunk
    only = sys.argv[6].split(',') if len(sys.argv) > 6 else laws
    jobs = [(l, 100000 * dseed + 1000 * m + 10 * k + j, chunk, m, dseed) for k, l in enumerate(laws) for j in range(nchunk) if l in only]; res = {l: [] for l in only}; t0 = time.time()
    with Pool(2) as p:
        for law, out in p.imap_unordered(work, jobs):
            res[law] += out; json.dump({'m': m, 'design_seed': dseed, 'rows': res}, open(sys.argv[1], 'w'))
    print(m, dseed, round(time.time() - t0), flush=True)
