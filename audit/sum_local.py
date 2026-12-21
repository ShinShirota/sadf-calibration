"""Local negative transfer: mean squared error by grid point and by subregion for the calibration data alone (J), Full and the combination with a weight shared over 20 data sets."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np
sys.path.insert(0, ROOT + 'sim_core'); import sadf
g = sadf.Setup(1, 20).grid; OUT = {}
REG = {'H3': [('bias SD 0.3 (s1<0.5)', g[:, 0] < .5), ('bias SD 1.5 (s1>0.5)', g[:, 0] >= .5)],
       'H4': [('no step', g[:, 0] + .3 * g[:, 1] <= .65), ('step', g[:, 0] + .3 * g[:, 1] > .65), ('within 0.1 of the line', np.abs(g[:, 0] + .3 * g[:, 1] - .65) / np.sqrt(1.09) < .1)],
       'H6': [('within 0.24 of the bump', np.sqrt(((g - [.6, .5]) ** 2).sum(1)) < .24), ('elsewhere', np.sqrt(((g - [.6, .5]) ** 2).sum(1)) >= .24)],
       'H5': [('all', np.ones(121, bool))], 'H2': [('all', np.ones(121, bool))]}
NAME = {'H3': 'bias SD varies', 'H4': 'step', 'H6': 'bumps', 'H5': 'lambda=0.3', 'H2': 'lambda=0.5'}
wres = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / ((rF - rJ) ** 2).sum(), 0, 1))
for f in ['20_H3', '50_H3', '20_H4', '50_H4', '20_H6', '50_H6', '20_H5', '20_H2']:
    m, L = f.split('_'); rows = json.load(open(f'loc_m{f}.json'))['rows']; EJ = np.array([r['eJ'] for r in rows]); EF = np.array([r['eF'] for r in rows]); EC = np.zeros_like(EJ); W = []
    for s in range(0, len(rows), 20):
        G = rows[s:s + 20]; w = wres(np.concatenate([r['rJ'] for r in G]), np.concatenate([r['rF'] for r in G])); EC[s:s + 20] = (1 - w) * EJ[s:s + 20] + w * EF[s:s + 20]; W.append(w)
    pj, pf, pc = (EJ ** 2).mean(0), (EF ** 2).mean(0), (EC ** 2).mean(0)
    o = {'w': W, 'overall': [float(pf.mean() / pj.mean()), float(pc.mean() / pj.mean())], 'pts_full_worse': int((pf > pj).sum()), 'pts_comb_worse': int((pc > pj).sum()),
         'max_full_ratio': float((pf / pj).max()), 'max_comb_ratio': float((pc / pj).max()), 'regions': {}}
    print(f"\n{NAME[L]} m={m}: weights {np.round(W, 2)}; overall Full/J {o['overall'][0]:.2f} comb/J {o['overall'][1]:.2f}; grid points (of 121) where Full worse than J: {o['pts_full_worse']}, combination worse: {o['pts_comb_worse']}; largest pointwise ratio Full/J {o['max_full_ratio']:.2f}, comb/J {o['max_comb_ratio']:.2f}")
    for nm, sel in REG[L]:
        o['regions'][nm] = dict(n=int(sel.sum()), J=float(pj[sel].mean()), full=float(pf[sel].mean() / pj[sel].mean()), comb=float(pc[sel].mean() / pj[sel].mean()), bestw=float(np.clip((pj[sel].mean() - (EJ * EF).mean(0)[sel].mean()) / ((EF - EJ) ** 2).mean(0)[sel].mean(), 0, 1)))
        r = o['regions'][nm]; print(f"   {nm:26s} n={r['n']:3d} MSE J {r['J']:.3f} | Full/J {r['full']:.2f} comb/J {r['comb']:.2f} | best fixed weight in region {r['bestw']:.2f}")
    OUT[f] = o
json.dump(OUT, open('local_numbers.json', 'w'), indent=1)
