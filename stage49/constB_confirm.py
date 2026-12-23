"""SADF_stage49: B_t = B (constant over days, joint) and the two-step version on the other 73 days, and all three on both sets of days -> versions.json (Table versions.tex)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
wres = lambda R: float(np.clip(-(R[:, 0] @ (R[:, 1] - R[:, 0])) / max(((R[:, 1] - R[:, 0]) ** 2).sum(), 1e-300), 0, 1)); OUT = {}
for t in ('AL', 'CO'):
    C1 = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage26/c1_{t}.json')) if o['method'] == 'Calibration only'}
    for k in (5, 8, 0):
        R = sum([json.load(open(f'{ROOT}stage47/parts/confirm_{t}_k{k}_f{f}.json'))['rows'] for f in range(5)], []); W = {f: wres(np.vstack([np.c_[o['J_exact'], o['Fs_res']] for o in R if o['fold'] == f])) for f in range(5)}; a, b = [], []
        for o in R: j = C1[k, o['day'], o['fold']]; y = np.array(j['obs']); p = np.array(o['Fs_pred']); w = W[o['fold']]; a += list(p - y); b += list(w * p + (1 - w) * np.array(j['pred']) - y)
        E = lambda p: (lambda e: (e['Fs'], e['J+Fs']))(json.load(open(p))[f'{t}_k{k}']['rmse']); r = lambda x: float(np.sqrt(np.mean(np.square(x))))
        OUT[f'{t}_k{k}'] = dict(main=dict(two=E(ROOT + 'stage18/eval73.json'), const=E(ROOT + 'stage47/eval73.json'), final=E(ROOT + 'stage47/sc/eval73.json')), confirm=dict(two=E(ROOT + 'stage26/confirm_eval.json'), const=(r(a), r(b)), final=E(ROOT + 'stage47/sc/confirm_eval.json')))
        print(t, k, {d: {v: tuple(round(z, 3) for z in q) for v, q in x.items()} for d, x in OUT[f'{t}_k{k}'].items()})
json.dump(OUT, open(ROOT + 'stage49/versions.json', 'w'), indent=1)
