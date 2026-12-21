"""Coverage of central predictive intervals at held-out stations: calibration only, Full, and the combination with a shared weight
(mixture of the two Gaussian predictive distributions with the shared weight from pooled_weights.json, squared-error criterion)."""
import json, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
W = json.load(open('pooled_weights.json'))
def mix_q(w, m, s, p):   # quantile of w N(m1,s1) + (1-w) N(m0,s0)
    f = lambda x: w * norm.cdf(x, m[1], s[1]) + (1 - w) * norm.cdf(x, m[0], s[0]) - p
    lo, hi = min(m) - 10 * max(s), max(m) + 10 * max(s); return brentq(f, lo, hi)
rows = []
St = json.load(open('stack_2022.json')); meths = St['methods']; i0, iF = meths.index('Calibration only'), meths.index('Full')
for o in St['res']:
    w = W[f"0_{o['fold']}"][1][1]
    for i, y in enumerate(o['obs']):
        m = [o['pm'][i0][i], o['pm'][iF][i]]; s = [np.sqrt(o['pv'][i0][i]), np.sqrt(o['pv'][iF][i])]; rows.append((0, m, s, w, y))
sub = {(o['day'], o['fold'], o['method'], o['k']): o for o in json.load(open('cvsub_2022.json'))}
for (day, fold, meth, k), o in sub.items():
    if meth != 'Full': continue
    c = sub[(day, fold, 'Calibration only', k)]; w = W[f'{k}_{fold}'][1][1]
    for i, y in enumerate(o['obs']): rows.append((k, [c['pred'][i], o['pred'][i]], [np.sqrt(c['pv'][i]), np.sqrt(o['pv'][i])], w, y))
out = []
for k, m, s, w, y in rows:
    r = {'k': k}
    for nm, ww in [('cal', 0.0), ('Full', 1.0), ('combination', w)]:
        for lev in (0.5, 0.9):
            if ww in (0.0, 1.0): j = int(ww); lo, hi = norm.ppf([(1 - lev) / 2, (1 + lev) / 2], m[j], s[j])
            else: lo, hi = mix_q(ww, m, s, (1 - lev) / 2), mix_q(ww, m, s, (1 + lev) / 2)
            r[f'{nm}_cov{int(lev*100)}'] = float(lo <= y <= hi); r[f'{nm}_w{int(lev*100)}'] = hi - lo
    out.append(r)
D = pd.DataFrame(out); res = {}
for k in (0, 5, 8):
    g = D[D.k == k]; print(f'\n== k={k if k else "all"} (n={len(g)})   coverage of 50% / 90% intervals, mean width of 90% interval (deg C)')
    for nm in ['cal', 'Full', 'combination']:
        print(f'{nm:12s} {g[nm+"_cov50"].mean():.3f}  {g[nm+"_cov90"].mean():.3f}   width {g[nm+"_w90"].mean():.2f}')
        res[f'{k}|{nm}'] = dict(cov50=float(g[nm+'_cov50'].mean()), cov90=float(g[nm+'_cov90'].mean()), w90=float(g[nm+'_w90'].mean()))
json.dump(res, open('coverage_numbers.json', 'w'), indent=1)
