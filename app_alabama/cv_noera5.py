"""Sensitivity analysis without ERA5: Full with ERA5-Land and MERRA-2 only (K=2), all stations (k=0) or 5/8 stations (cvsub subsets).
Stores predictions and LOO terms (cvsub.job format). usage: python3 cv_noera5.py out.json K"""
import json, sys, os, time
from multiprocessing import Pool
import cvday, cvsub
cvday.METHODS['Full-noERA5'] = (['ERA5-Land', 'MERRA-2'], 'full')
_keep = cvsub.keep_ids
def job(args):
    day, fold, k = args
    if k == 0:
        import numpy as np
        cvsub.keep_ids = lambda meta, f, kk: set(meta.id[np.setdiff1d(np.arange(len(meta)), cvday.folds(meta)[f])])
        o = cvsub.job((day, fold, 'Full-noERA5', 99)); cvsub.keep_ids = _keep
        if o is not None: o['k'] = 0
        return o
    return cvsub.job((day, fold, 'Full-noERA5', k))
if __name__ == '__main__':
    k = int(sys.argv[2]); res = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
    done = {(o['day'], o['fold'], o['k']) for o in res}; jobs = [(d, f, k) for d in cvday.DAYS for f in range(5) if (d, f, k) not in done]
    t0 = time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            if o is not None: res.append(o)
            if i % 20 == 0: json.dump(res, open(sys.argv[1], 'w'))
            if time.time() - t0 > 540: break
    json.dump(res, open(sys.argv[1], 'w')); print(k, len([o for o in res if o['k'] == k]), 'of 365')
