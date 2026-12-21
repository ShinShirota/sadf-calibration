"""SADF_stage9: local negative transfer. Same data sets as stage7 (same seeds), storing the centred grid errors of the calibration data alone (J) and Full
at each of the 121 grid points, and the plug-in leave-one-out residuals. usage: python3 local_sim.py out.json LAW reps m design_seed"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, json, sys, time
from multiprocessing import Pool
sys.path.insert(0, ROOT + 'sim_core'); sys.path.insert(0, ROOT + 'sim_stacking'); sys.path.insert(0, ROOT + 'sim_outside'); sys.path.insert(0, ROOT + 'sim_shared')
import sadf, stage2, harm, pool_sim
def work(args):
    law, seed, reps, m, dseed = args; su = sadf.Setup(dseed, m); rng = np.random.default_rng(seed); out = []; G = harm.Gen(su, dseed, m, law)
    for r in range(reps):
        xg, d = G.draw(rng); PJ, PF, LJ, LF = pool_sim.fit_JF(su, d, m); eJ = (PJ - xg) @ su.H; eF = (PF - xg) @ su.H
        out.append({'eJ': eJ.tolist(), 'eF': eF.tolist(), 'rJ': (d[-m:] - LJ[0]).tolist(), 'rF': (d[-m:] - LF[0]).tolist(), 'a': float((eJ ** 2).mean()), 'b': float((eF ** 2).mean())})
    return law, out
if __name__ == '__main__':
    law = sys.argv[2]; reps = int(sys.argv[3]); m = int(sys.argv[4]); dseed = int(sys.argv[5]); nch = max(2, reps // 25); ch = reps // nch
    jobs = [(law, 700000 + 100000 * dseed + 1000 * m + j, ch, m, dseed) for j in range(nch)]; res = []; t0 = time.time()
    with Pool(2) as p:
        for _, out in p.imap(work, jobs): res += out; json.dump({'law': law, 'm': m, 'design_seed': dseed, 'rows': res}, open(sys.argv[1], 'w'))
    print(law, m, len(res), round(time.time() - t0), flush=True)
