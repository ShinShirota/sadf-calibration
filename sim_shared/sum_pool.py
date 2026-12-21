"""Stage7 summary: MSE of the combination w*Full + (1-w)*J for weights chosen per data set or shared over T replicates."""
import json, glob, numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
def w_dens(rows):
    dj = np.concatenate([r['dj'] for r in rows]); pJ = norm.pdf(dj, np.concatenate([r['muJ'] for r in rows]), np.sqrt(np.concatenate([r['s2J'] for r in rows])))
    pF = norm.pdf(dj, np.concatenate([r['muF'] for r in rows]), np.sqrt(np.concatenate([r['s2F'] for r in rows])))
    return minimize_scalar(lambda w: -np.log(w * pF + (1 - w) * pJ + 1e-300).sum(), bounds=(0, 1), method='bounded').x
def w_mean(rows):
    rJ = np.concatenate([np.array(r['dj']) - r['muJ'] for r in rows]); rF = np.concatenate([np.array(r['dj']) - r['muF'] for r in rows])
    den = ((rF - rJ) ** 2).sum(); return float(np.clip(-(rJ @ (rF - rJ)) / den, 0, 1)) if den > 0 else 0.5
mse = lambda r, w: w ** 2 * r['b'] + (1 - w) ** 2 * r['a'] + 2 * w * (1 - w) * r['c']
def evaluate(rows, T, crit):
    out = []
    for g in range(0, len(rows) - len(rows) % T if T > 1 else len(rows), T):
        G = rows[g:g + T]; w = crit(G); out += [(mse(r, w), w) for r in G]
    e, w = np.array(out).T; return e.mean(), w.mean(), e
LAB = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6', 'H5': 'lambda=0.3', 'H2': 'lambda=0.5', 'H3': 'bias SD varies', 'H4': 'step', 'H6': 'bumps'}
res = {}
for m in (10, 20, 50):
    print(f'\n== m={m}: MSE ratio to calibration only (J)   [mean weight on Full]')
    print(f'{"":14s}{"Full":>7s}{"best w":>14s}{"dens/1":>14s}{"mean/1":>14s}{"mean/5":>14s}{"mean/20":>14s}{"mean/all":>14s}{"dens/20":>14s}')
    for L in ['L1', 'L2b', 'L4', 'L5', 'L6', 'L3b', 'H5', 'H2', 'H3', 'H4', 'H6']:
        f = f'p{m}_{L}.json'
        try: rows = json.load(open(f))['rows']
        except FileNotFoundError: continue
        J = np.mean([r['a'] for r in rows]); F = np.mean([r['b'] for r in rows])
        best = minimize_scalar(lambda w: np.mean([mse(r, w) for r in rows]), bounds=(0, 1), method='bounded'); 
        cells = {'Full': (F, 1.0), 'best w': (best.fun, best.x)}
        for nm, T, cr in [('dens/1', 1, w_dens), ('mean/1', 1, w_mean), ('mean/5', 5, w_mean), ('mean/20', 20, w_mean), ('mean/all', len(rows), w_mean), ('dens/20', 20, w_dens)]:
            e, w, _ = evaluate(rows, T, cr); cells[nm] = (e, w)
        row = f'{LAB[L]:14s}' + f'{F/J:7.2f}' + ''.join(f'{cells[k][0]/J:7.2f} [{cells[k][1]:.2f}]' for k in ['best w', 'dens/1', 'mean/1', 'mean/5', 'mean/20', 'mean/all', 'dens/20'])
        if 'oracle' in rows[0]: row += f'   J/oracle {J/np.mean([r["oracle"] for r in rows]):.2f}'
        print(row); res[f'{L}_m{m}'] = {k: [float(v[0] / J), float(v[1])] for k, v in cells.items()} | {'J': float(J), 'n': len(rows)}
json.dump(res, open('pool_numbers.json', 'w'), indent=1)
