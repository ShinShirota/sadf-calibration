"""Main simulation: the estimation model with unrestricted B (eta=2, fixed in advance) under several data generation models.
Methods: M1 = diagonal B + cal, M4 = unrestricted B (eta=2) + cal, M4nc = unrestricted B (eta=2) without cal, 1+J = source 1 + cal (diagonal), oracle = data generation model known (Y + cal).
usage: python3 stage2.py out.json LAWS(comma separated) reps m design_seed METHODS(comma separated)"""
import numpy as np, json, sys, time
from multiprocessing import Pool
import sadf, sadf_lmc as lm
def cor4(bv, r12, r13, r23, bJ=0., rJ=0.):
    s = np.sqrt(np.r_[bv, bJ]); R = np.eye(4)
    R[0, 1] = R[1, 0] = r12; R[0, 2] = R[2, 0] = r13; R[1, 2] = R[2, 1] = r23
    R[3, :3] = R[:3, 3] = rJ; return R * np.outer(s, s)
# (B0 4x4 [index 3 = calibration data], rb)
LAWS = {'L1': (cor4([.25, .5, .5], 0, 0, 0), .3), 'L2b': (cor4([.25, 2, 2], 0, 0, .9), .3),
        'L4': (cor4([.5, 1, 1], .3, .3, .9), .3), 'L5': (cor4([.5, 1, 1], .5, .7, .5), .3),
        'L6': (cor4([.5, 1, 2], .6, .6, .6), .3), 'L3b': (cor4([1, 2, 2], .9, .9, .9), .3),
        'L6J': (cor4([.5, 1, 2], .6, .6, .6, .25, .6), .3), 'L4J': (cor4([.5, 1, 1], .3, .3, .9, .25, .6), .3),
        'L6rb.1': (cor4([.5, 1, 2], .6, .6, .6), .1), 'L6rb.6': (cor4([.5, 1, 2], .6, .6, .6), .6)}
DESC = {'L1': 'independent, variances (.25,.5,.5)', 'L2b': 'sources 2 and 3 only share, corr (0,0,.9), variances (.25,2,2)', 'L4': 'weak overall + strong 2-3, corr (.3,.3,.9), variances (.5,1,1)',
        'L5': 'uneven, corr (.5,.7,.5), variances (.5,1,1)', 'L6': 'moderate overall sharing, corr .6, variances (.5,1,2)', 'L3b': 'strong overall sharing, corr .9, variances (1,2,2)',
        'L6J': 'L6, and the calibration data have a bias field (variance .25, corr .6 with each source)', 'L4J': 'L4, and the calibration data have a bias field (variance .25, corr .6 with each source)',
        'L6rb.1': 'L6 with bias range r_b=.1 (latent field r_X=.3)', 'L6rb.6': 'L6 with bias range r_b=.6 (latent field r_X=.3)'}
def work(args):
    law, seed, reps, m, dseed, meths = args; su = sadf.Setup(dseed, m); B0, rb = LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb)
    ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST))); rng = np.random.default_rng(seed)
    Kor = np.linalg.solve(V0, Cg0.T).T; err = lambda p, x: float((((p - x) @ su.H) ** 2).mean()); out = []
    i3 = su.idx((0, 1, 2)); i1 = su.idx((0,))
    for r in range(reps):
        z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:]; d[250:] += 1.0; row = {}
        if 'M1' in meths:
            th, _ = sadf.fit(su, i3, False, d=d, free=sadf.FREE((0, 1, 2), False)); row['M1'] = err(sadf.predict(su, th, i3, False, d)[0], xg); row['tJ_M1'] = float(np.exp(th[9]))
        if 'M4' in meths:
            th, i = lm.fit(su, d, eta=2.0, cal=True); row['M4'] = err(lm.predict(su, th, i, d), xg); row['dstar_M4'] = lm.dstar(lm.Bhat(th)); row['alpha_M4'] = float(np.exp(th[0]))
        if 'M4nc' in meths:
            th, i = lm.fit(su, d, eta=2.0, cal=False); row['M4nc'] = err(lm.predict(su, th, i, d), xg); row['alpha_M4nc'] = float(np.exp(th[0]))
        if '1+J' in meths:
            th, _ = sadf.fit(su, i1, False, d=d[i1], free=sadf.FREE((0,), False)); row['1+J'] = err(sadf.predict(su, th, i1, False, d[i1])[0], xg)
        row['oracle'] = err(Kor @ d, xg); out.append(row)
    return law, out
if __name__ == '__main__':
    laws = sys.argv[2].split(','); reps = int(sys.argv[3]); m = int(sys.argv[4]); dseed = int(sys.argv[5]); meths = sys.argv[6].split(',')
    nchunk = max(2, reps // 25); chunk = reps // nchunk
    jobs = [(l, 100000 * dseed + 1000 * m + 10 * k + j, chunk, m, dseed, meths) for k, l in enumerate(laws) for j in range(nchunk)]
    res = {l: [] for l in laws}; t0 = time.time()
    with Pool(2) as p:
        for law, out in p.imap_unordered(work, jobs):
            res[law] += out; json.dump({'m': m, 'design_seed': dseed, 'methods': meths, 'rows': res}, open(sys.argv[1], 'w'))
            print(law, len(res[law]), round(time.time() - t0), flush=True)
