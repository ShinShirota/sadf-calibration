"""First-order constant v_g/D (interior w*) against T * excess, and the cost of the difference between the minimisers of L and R."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
o = json.load(open('oracle_numbers.json')); out = {}
for k, r in o.items():
    L, m = k.split('_m'); rows = json.load(open(f'{ROOT}sim_shared/p{m}_{L}.json'))['rows']
    rJ = np.array([np.array(x['dj']) - x['muJ'] for x in rows]); rF = np.array([np.array(x['dj']) - x['muF'] for x in rows]); d = rF - rJ
    be = (rJ * d).mean(1); de = (d ** 2).mean(1); g = be + r['wL'] * de
    Rf = lambda w: (1 - w) ** 2 * r['a'] + w * w * r['b'] + 2 * w * (1 - w) * r['c']
    out[k] = {'vg_over_D': float(g.var() / r['D']), 'gap_rel': float((Rf(r['wL']) - r['minR']) / min(r['a'], r['b'])), 'full_rel': r['b'] / min(r['a'], r['b']), 'cal_rel': r['a'] / min(r['a'], r['b'])}
    print(f"{k:10s} w*L={r['wL']:.2f} vg/D={out[k]['vg_over_D']:.4f}  T*exL(T=20)={20*r['T']['20']['exL']:.4f} (T=50) {50*r['T']['50']['exL']:.4f}  bound*T={r['T']['1']['bound']:.2f}  gap R(w*L)-minR: {100*out[k]['gap_rel']:.2f}%  exR T=1 {100*r['T']['1']['exR_rel']:.1f}% T=20 {100*r['T']['20']['exR_rel']:.1f}%")
json.dump(out, open('oracle_numbers2.json', 'w'), indent=1)
