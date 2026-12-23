"""New basic form (J exact residuals + Fs): weight chosen from days other than the one it is applied to (cf. stage9/time_split.py)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
wres = lambda R: float(np.clip(-(R[:, 0] @ (R[:, 1] - R[:, 0])) / max(((R[:, 1] - R[:, 0]) ** 2).sum(), 1e-300), 0, 1)); OUT = {}
for tag in ('AL', 'CO'):
    recs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb'))
    for k in (5, 8, 0):
        rc = {(r[1], r[2]): r for r in recs if r[0] == k}; F = {(o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage47/sc/f73_{tag}_k{k}.json'))}; days = sorted({d for d, f in F}); pos = {d: i for i, d in enumerate(days)}; rows = []
        R = {key: np.c_[o['J_exact'], o['Fs_res']] for key, o in F.items()}
        def wf(fold, keep): return wres(np.vstack([R[(d, fold)] for d in keep if (d, fold) in R]))
        for (day, fold), o in F.items():
            t = pos[day]; y = rc[(day, fold)][4]; pj = rc[(day, fold)][5][0]; pf = np.array(o['Fs_pred']); W = {'same': wf(fold, days), 'lodo': wf(fold, [d for d in days if d != day]), 'block': wf(fold, [d for d in days if abs(pos[d] - t) > 2]), 'half': wf(fold, days[:36]) if t >= 36 else wf(fold, days[36:])}
            if t >= 10: W['past'] = wf(fold, days[:t]); W['same11'] = W['same']
            for nm, w in W.items(): rows += [(nm, ((1 - w) * pj[i] + w * pf[i] - y[i]) ** 2) for i in range(len(y))]
        D = pd.DataFrame(rows, columns=['m', 'se']); r = D.groupby('m').se.mean() ** .5; OUT[f'{tag}_k{k}'] = r.to_dict()
        print(f"{tag} {('all' if k == 0 else k)!s:>3}: same {r['same']:.3f}  other days {r['lodo']:.3f}  outside 25-day window {r['block']:.3f}  other half-year {r['half']:.3f} | days 11-73: same {r['same11']:.3f}  past days only {r['past']:.3f}")
json.dump(OUT, open('time_split_new.json', 'w'), indent=1)
