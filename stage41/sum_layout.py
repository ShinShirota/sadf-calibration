"""SADF_stage41: summary by layout (design seed 1 = stage19, 2 and 3 = this folder). Ratios of MSE to the calibration data alone; combination C+Fs with a weight shared within groups of 20."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
LAB = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6', 'H5': 'lambda=0.3', 'H2': 'lambda=0.5', 'H3': 'bias SD varies', 'H4': 'step', 'H6': 'bumps'}
w = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1)); cat = lambda G, k: np.concatenate([r[k] for r in G]); OUT = {}
def one(R):
    A = np.mean([r['a'] for r in R]); e2, W2 = [], []
    for g in range(0, len(R), 20):
        G = R[g:g + 20]; w2 = w(cat(G, 'rJx'), cat(G, 'rFs')); W2.append(w2); e2 += [w2 ** 2 * r['bs'] + (1 - w2) ** 2 * r['a'] + 2 * w2 * (1 - w2) * r['cs'] for r in G]
    b, bs, cs = [np.mean([r[k] for r in R]) for k in ('b', 'bs', 'cs')]; wb = float(np.clip((A - cs) / (A + bs - 2 * cs), 0, 1)); best = wb ** 2 * bs + (1 - wb) ** 2 * A + 2 * wb * (1 - wb) * cs
    return dict(F=b / A, Fs=bs / A, C=np.mean(e2) / A, w=float(np.mean(W2)), best=best / A, wins=float(np.mean([r['bs'] < r['b'] for r in R])))
for m in (10, 20, 50):
    print(f'\nm={m}   model            layout 1: F  Fs  C+Fs [w]      layout 2                    layout 3')
    for L in LAB:
        row = []
        for d in (1, 2, 3):
            try: R = json.load(open(f'{ROOT}stage19/s{m}_{L}.json' if d == 1 else f's{m}_{L}_d{d}.json'))['rows']
            except FileNotFoundError: row.append(None); continue
            o = one(R); OUT[f'{L}_m{m}_d{d}'] = o; row.append(o)
        if any(row): print(f"   {LAB[L]:15s} " + '   '.join('      ---             ' if o is None else f"{o['F']:.2f} {o['Fs']:.2f} {o['C']:.2f} [{o['w']:.2f}] b{o['best']:.2f}" for o in row))
json.dump(OUT, open('layout_numbers.json', 'w'), indent=1)
K = [k for k in OUT if not k.endswith('_d1')]; g = [1 - OUT[k]['Fs'] / OUT[k]['F'] for k in K]
print('\nlayouts 2 and 3:', len(K), 'settings; Fs better than F in', sum(x > 0 for x in g), '; gain', round(min(g), 3), 'to', round(max(g), 3), '; share of data sets with Fs better', round(min(OUT[k]['wins'] for k in K), 2), 'to', round(max(OUT[k]['wins'] for k in K), 2))
print('C+Fs minus best fixed weight: max', round(max(OUT[k]['C'] - OUT[k]['best'] for k in K), 3), '; C+Fs <= min(Fs, 1) + 0.01 in', sum(OUT[k]['C'] <= min(OUT[k]['Fs'], 1) + 0.01 for k in K), 'of', len(K), '; worst C+Fs', round(max(OUT[k]['C'] for k in K), 3))
