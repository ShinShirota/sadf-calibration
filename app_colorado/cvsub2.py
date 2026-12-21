"""Additional random station subsets for the sparse-network experiment: subset replicate r = 1..R (r = 0 is the subset of cvsub.py).
In each fold, k of the training stations are kept, the same on every day; every second selected day (37 days); methods: calibration only, Full.
usage: python3 cvsub2.py out.json K R"""
import numpy as np, json, sys, os, time
from multiprocessing import Pool
import cvday, cvsub
def keep_ids_r(meta, fold, k, r):
    tr = meta.id[np.setdiff1d(np.arange(len(meta)), cvday.folds(meta)[fold])].tolist()
    g = np.random.default_rng(7000 + 100 * fold + k + 10000 * r); return set(g.choice(tr, size=k, replace=False))
def job(args):
    day, fold, meth, k, r = args
    cvsub.keep_ids = lambda meta, f, kk: keep_ids_r(meta, f, kk, r)
    o = cvsub.job((day, fold, meth, k))
    if o is not None: o['rep'] = r
    return o
DAYS2 = cvday.DAYS[::2]
if __name__ == '__main__':
    k = int(sys.argv[2]); R = int(sys.argv[3])
    res = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
    done = {(o['day'], o['fold'], o['method'], o['k'], o['rep']) for o in res}
    jobs = [(d, f, m, k, r) for r in range(1, R + 1) for d in DAYS2 for f in range(5) for m in ('Full', 'Calibration only') if (d, f, m, k, r) not in done]
    t0 = time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            if o is not None: res.append(o)
            if i % 20 == 0: json.dump(res, open(sys.argv[1], 'w'))
            if time.time() - t0 > 540: break
    json.dump(res, open(sys.argv[1], 'w')); print(k, len(res), 'of', len(res) + len(jobs) - i - 1 if jobs else len(res))
