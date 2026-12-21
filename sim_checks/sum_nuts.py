import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys as _sys; _sys.path.insert(0, ROOT + 'sim_core')
import json, glob, numpy as np
rows = []
for f in ['nuts_L1.json', 'nuts_rest.json', 'nuts_L6.json', 'nuts_L3b.json', 'nuts_L3b_1.json']:
    try: rows += json.load(open(f))
    except FileNotFoundError: pass
seen = set(); R = []
for r in rows:
    k = (r['law'], r['rep'])
    if k not in seen: seen.add(k); R.append(r)
print('law rep | MAP NUTS M1 oracle | t_NUTS div rhat_max ess_min')
for r in R:
    rh = max(v['rhat_max'] for v in r['diag'].values()); es = min(v['ess_min'] for v in r['diag'].values())
    print(r['law'], r['rep'], '|', *[round(r[k], 4) for k in ['MAP', 'NUTS', 'M1', 'oracle']], '|', r['t_NUTS'], r['divergences'], round(rh, 3), round(es))
A = {k: np.array([r[k] for r in R]) for k in ['MAP', 'NUTS', 'M1', 'oracle']}
d = A['NUTS'] - A['MAP']; print('N', len(R), 'mean MAP', round(A['MAP'].mean(), 4), 'NUTS', round(A['NUTS'].mean(), 4), 'oracle', round(A['oracle'].mean(), 4),
      'NUTS-MAP', round(d.mean(), 4), '±', round(d.std(ddof=1) / np.sqrt(len(d)), 4), 'NUTS<MAP in', int((d < 0).sum()), 'of', len(d))
print('excess over oracle: MAP', round((A['MAP'] - A['oracle']).mean(), 4), 'NUTS', round((A['NUTS'] - A['oracle']).mean(), 4))
json.dump(R, open('nuts_all.json', 'w'), indent=1)
