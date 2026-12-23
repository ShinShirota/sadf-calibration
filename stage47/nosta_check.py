"""SADF_stage47: (i) no stations: three products only, separate ranges, B_t = c_t B, LKJ(2) (Section 7.5; after stage13); (ii) check of the stations (Section 7.2; after stages 14, 25): deviations from the 73-day means,
stations as calibration data (H0, K = 3) or as a fourth source (H1, K = 4), no penalty on R, common kernel (com) or separate ranges (sep), B_t = c_t B.
usage: python3 nosta_check.py REGION_DIR TAG nosta|H0com|H1com|H0sep|H1sep"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; [os.environ.setdefault(v, '1') for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')]
import sys, json, time, numpy as np
dd, tag, step = sys.argv[1:4]; HERE = ROOT + 'stage47/'; sys.path[:0] = [dd, HERE]; os.chdir(dd); import realfit as rf, joint; t0 = time.time()
if step == 'nosta':
    sys.argv = ['x', dd, tag, 'none']; sys.path.insert(0, ROOT + 'stage13'); import nocal_real as nr; st = json.load(open(f'{ROOT}stage13/shared_{tag}.json')); x = np.array(st['x']); T = len(st['days']); ds = [nr.build(d)[0] for d in st['days']]
    th0 = np.c_[x[:2 * T].reshape(T, 2), np.tile(x[2 * T:], (T, 1))]; TH, info = joint.fit_scaled(rf, ds, th0, check=True); json.dump({'days': st['days'], 'theta': TH.tolist(), 'fun_constantB': st['fun'], **info}, open(f'{HERE}ns_{tag}.json', 'w'))
    import pandas as pd; rows = []; old = pd.read_csv(f'{ROOT}stage13/pred_{tag}.csv')
    for day, th in zip(st['days'], TH):
        d, r, c = nr.build(day); p = nr.stack.loo_and_pred(d, th, False)[3] + c; rows += [{'day': day, 'id': s.id, 'new': float(v)} for s, v in zip(r.itertuples(), p)]
    N = old.merge(pd.DataFrame(rows), on=['day', 'id']); assert len(N) == len(old); N['shared_constB'] = N['shared']; N['shared'] = N['new']; N.drop(columns='new').to_csv(f'{HERE}pred_{tag}.csv', index=False)
else:
    H, kind = step[:2], step[2:]; sys.argv = ['x', dd, tag, H, '1', '-']; sys.path.insert(0, ROOT + 'stage25'); import unres_real as ur; D = ur.data(); st = json.load(open(f'{ROOT}stage25/{tag}_a1_all_{H}.json')); days = st['days']; T = len(days); ds = [D[d] for d in days]; x = np.array(st['x'])
    if kind == 'com': info = joint.fit_common(rf, ds, [np.r_[a, x[T], x[T], x[T + 1:]] for a in x[:T]]); info['fun_constantB'] = st['fun']
    else:
        s14 = json.load(open(f'{ROOT}stage14/{tag}_a1_all_{H}.json')); x = np.array(s14['x']); _, info = joint.fit_scaled(rf, ds, np.c_[x[:2 * T].reshape(T, 2), np.tile(x[2 * T:], (T, 1))], eta=1.0, maxfun=3000); info['fun_constantB'] = s14['fun']
    json.dump({'days': days, **info}, open(f'{HERE}chk_{tag}_{step}.json', 'w'))
print(tag, step, f'{time.time()-t0:.0f}s f {info["f"]:.1f} constant-B {st["fun"] if step=="nosta" else info["fun_constantB"]:.1f} nfev {info["nfev"]} {info["success"]}', flush=True)
