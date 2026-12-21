"""Coverage of central predictive intervals with parameter uncertainty (Laplace draws, laplace_pi.py), compared with plug-in.
Combination: mixture of the two predictive mixtures with the shared weight (pooled_weights.json)."""
import json, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
W = json.load(open('pooled_weights.json')); R = json.load(open('laplace_2022.json'))
def q_mix(ws, ms, ss, p):
    f = lambda x: (ws * norm.cdf(x, ms, ss)).sum() - p; lo, hi = ms.min() - 10 * ss.max(), ms.max() + 10 * ss.max(); return brentq(f, lo, hi)
rows = []
for o in R:
    k, fold = o['k'], o['fold']; w = W[f'{k}_{fold}'][1][1]
    mJ, vJ, mF, vF = (np.array(o[x]) for x in ('mJ', 'vJ', 'mF', 'vF')); S = mJ.shape[0]
    for i, y in enumerate(o['obs']):
        for nm, ws, ms, ss in [('cal', np.full(S, 1 / S), mJ[:, i], np.sqrt(vJ[:, i])), ('Full', np.full(S, 1 / S), mF[:, i], np.sqrt(vF[:, i])),
                               ('combination', np.r_[np.full(S, (1 - w) / S), np.full(S, w / S)], np.r_[mJ[:, i], mF[:, i]], np.r_[np.sqrt(vJ[:, i]), np.sqrt(vF[:, i])])]:
            lo, hi = q_mix(ws, ms, ss, .05), q_mix(ws, ms, ss, .95); rows.append((k, nm, lo <= y <= hi, hi - lo))
D = pd.DataFrame(rows, columns=['k', 'm', 'cov90', 'w90'])
T = D.groupby(['k', 'm'])[['cov90', 'w90']].mean().round(3); print(T)
P = json.load(open('coverage_numbers.json')); print('\nplug-in for reference:'); print({kk: (round(v['cov90'], 3), round(v['w90'], 2)) for kk, v in P.items()})
json.dump({f'{k}|{m}': dict(cov90=float(r.cov90), w90=float(r.w90)) for (k, m), r in T.iterrows()}, open('coverage_laplace.json', 'w'), indent=1)
