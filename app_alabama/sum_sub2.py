"""Variability over random station subsets (r = 0..R) for k = 5, 8 training stations per fold, on every second selected day.
For each subset: RMSE of calibration only, Full, and the combination with a weight shared over days within each fold (squared-error
criterion on LOO residuals) and with a weight per day."""
import json, numpy as np, pandas as pd, cvday
from cvsub2 import DAYS2
D2 = set(DAYS2)
def w_shared(R):
    rJ, rF = R[:, 0], R[:, 1]; den = ((rF - rJ) ** 2).sum(); return float(np.clip(-(rJ @ (rF - rJ)) / den, 0, 1)) if den > 0 else 0.5
recs = {}
for o in json.load(open('cvsub_2022.json')):
    if o['method'] in ('Calibration only', 'Full') and o['day'] in D2: recs[(o['k'], 0, o['day'], o['fold'], o['method'])] = o
for f in ('cvsub2_k5.json', 'cvsub2_k8.json'):
    try:
        for o in json.load(open(f)): recs[(o['k'], o['rep'], o['day'], o['fold'], o['method'])] = o
    except FileNotFoundError: pass
out = []; NUM = {}
for k in (5, 8):
    for r in sorted({kk[1] for kk in recs if kk[0] == k}):
        keys = [(d, f) for d in DAYS2 for f in range(5) if (k, r, d, f, 'Full') in recs and (k, r, d, f, 'Calibration only') in recs]
        if len(keys) < 37 * 5 * 0.95: continue
        res = lambda d, f: np.array([np.array(recs[(k, r, d, f, m)]['yj']) - np.array(recs[(k, r, d, f, m)]['mu']) for m in ('Calibration only', 'Full')]).T
        ws = {f: w_shared(np.vstack([res(d, ff) for d, ff in keys if ff == f])) for f in range(5)}
        se = {'cal': [], 'Full': [], 'per day': [], 'shared': []}; wsum = []
        for d, f in keys:
            c, F = recs[(k, r, d, f, 'Calibration only')], recs[(k, r, d, f, 'Full')]; y = np.array(F['obs']); pc, pf = np.array(c['pred']), np.array(F['pred'])
            wd = w_shared(res(d, f))
            for nm, p in [('cal', pc), ('Full', pf), ('per day', wd * pf + (1 - wd) * pc), ('shared', ws[f] * pf + (1 - ws[f]) * pc)]: se[nm] += list((p - y) ** 2)
        m = {nm: np.mean(v) for nm, v in se.items()}
        out.append((k, r, *[np.sqrt(m[x]) for x in ('cal', 'Full', 'per day', 'shared')], m['Full'] - m['cal'], m['shared'] - m['cal'], m['shared'] - m['Full'], np.mean(list(ws.values()))))
T = pd.DataFrame(out, columns=['k', 'subset', 'cal', 'Full', 'per day', 'shared', 'Full-cal', 'shared-cal', 'shared-Full', 'w_shared'])
pd.set_option('display.width', 200); print(T.round(3).to_string(index=False))
for k in (5, 8):
    g = T[T.k == k]
    if len(g): print(f'k={k}: subsets {len(g)}; shared better than cal in {int((g["shared-cal"]<0).sum())}, better than Full in {int((g["shared-Full"]<0).sum())}; '
                     f'shared-Full range [{g["shared-Full"].min():+.3f}, {g["shared-Full"].max():+.3f}], Full-cal range [{g["Full-cal"].min():+.3f}, {g["Full-cal"].max():+.3f}]')
T.to_json('sub2_numbers.json', orient='records', indent=1)
