"""a = MSE(cal only), b = MSE(Full), c = mean product of test errors, per region and network size; best fixed weight and its MSE; observed MSE of the shared combination."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
out = {}
for reg, dd in [('AL', ROOT + 'app_alabama/'), ('CO', ROOT + 'app_colorado/')]:
    num = json.load(open(dd + 'real_numbers.json'))
    src = {0: [(o, None) for o in json.load(open(dd + 'cvday_2022.json'))]}
    for o in json.load(open(dd + 'cvsub_2022.json')): src.setdefault(o['k'], []).append((o, None))
    for k in (0, 5, 8):
        E = {}
        for o, _ in src[k]:
            if o['method'] in ('Calibration only', 'Full'):
                for s, y, p in zip(o['test_ids'], o['obs'], o['pred']): E[(o['method'], o['day'], s)] = p - y
        keys = sorted(kk[1:] for kk in E if kk[0] == 'Full' and ('Calibration only',) + kk[1:] in E)
        eJ = np.array([E[('Calibration only',) + q] for q in keys]); eF = np.array([E[('Full',) + q] for q in keys])
        a, b, c = (eJ ** 2).mean(), (eF ** 2).mean(), (eJ * eF).mean(); D = a + b - 2 * c; w = float(np.clip((a - c) / D, 0, 1))
        best = (1 - w) ** 2 * a + w * w * b + 2 * w * (1 - w) * c
        sh = num[f'{k}|mean/pooled']; pd_ = num[f'{k}|mean/day']
        out[f'{reg}_{k}'] = dict(n=len(keys), a=a, b=b, c=c, corr=c / np.sqrt(a * b), w=w, best=best, shared=sh['rmse'] ** 2, perday=pd_['rmse'] ** 2, wshared=sh.get('wF'))
        print(f"{reg} k={k}: n={len(keys)} a={a:.3f} b={b:.3f} c={c:.3f} corr={c/np.sqrt(a*b):.2f} c<min(a,b): {c<min(a,b)}  w*={w:.2f} best fixed MSE={best:.3f} (RMSE {np.sqrt(best):.3f}) | shared MSE={sh['rmse']**2:.3f} (RMSE {sh['rmse']:.3f}, w {sh.get('wF')}) per day RMSE {pd_['rmse']:.3f} | cal {np.sqrt(a):.3f} Full {np.sqrt(b):.3f}")
json.dump(out, open('abc_real.json', 'w'), indent=1, default=float)
