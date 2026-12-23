"""SADF_stage42: tables nocalT.tex and miscal.tex of paper A from the larger simulations in this folder, and the numbers quoted in Sections 6.3 and 6.5."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
T = ROOT + 'paper/tab/'; D = ROOT + 'stage42/'
G = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6'}
L = [r'\begin{tabular}{lccccccccccc}', r'\toprule', r' & & \multicolumn{3}{c}{median $\hat\alpha_{\max}$} & \multicolumn{3}{c}{MSE / oracle} & \multicolumn{3}{c}{after rescaling} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}', r'Model & $\alpha_{\max}$ & $T=1$ & 5 & 20 & $T=1$ & 5 & 20 & $T=1$ & 5 & 20 \\', r'\midrule']; Q = {}
for l in G:
    o = json.load(open(D + f'nc_{l}.json')); R = o['res']; med = lambda t: np.median([q['amax'] for q in R[str(t)]]); rat = lambda t, k: np.sum([q[k] for q in R[str(t)]]) / np.sum([q['den'] for q in R[str(t)]])
    L.append(f"{G[l]} & {o['true_amax']:.2f} & " + ' & '.join('%.2f' % med(t) for t in (1, 5, 20)) + ' & ' + ' & '.join('%.2f' % rat(t, 'num') for t in (1, 5, 20)) + ' & ' + ' & '.join('%.2f' % rat(t, 'num_scaled') for t in (1, 5, 20)) + r' \\')
    Q[l] = dict(true=o['true_amax'], med={t: med(t) for t in (1, 5, 20)}, rng={t: (min(q['amax'] for q in R[str(t)]), max(q['amax'] for q in R[str(t)])) for t in (1, 5, 20)}, mse={t: rat(t, 'num') for t in (1, 5, 20)}, sc={t: rat(t, 'num_scaled') for t in (1, 5, 20)}, n={t: len(R[str(t)]) for t in (1, 5, 20)})
open(T + 'nocalT.tex', 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
for t in (1, 5, 20): print(f"T={t}: groups {Q['L1']['n'][t]}; alpha_max range over models and groups {min(Q[l]['rng'][t][0] for l in G):.2f}-{max(Q[l]['rng'][t][1] for l in G):.2f}; |median/true - 1| max {max(abs(Q[l]['med'][t]/Q[l]['true']-1) for l in G):.3f}; MSE {min(Q[l]['mse'][t] for l in G):.2f}-{max(Q[l]['mse'][t] for l in G):.2f}; rescaled {min(Q[l]['sc'][t] for l in G):.2f}-{max(Q[l]['sc'][t] for l in G):.2f}")
G2 = {'L6': 'G5', 'L1': 'G1'}
L = [r'\begin{tabular}{lcccccccc}', r'\toprule', r' & & & \multicolumn{3}{c}{deviation is a bias of $J$} & \multicolumn{3}{c}{deviation is part of the truth} \\', r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}', r'Sources & $v$ & $d_J/(\alpha+v)$ & $J$ cal. & Comb. & $J$ source & $J$ cal. & Comb. & $J$ source \\', r'\midrule']
def r(f):
    o = json.load(open(f)); R = o['rows']; M = lambda k: np.mean([q[k] for q in R]); return o, [M(k) / M('oracle') for k in ('full', 'comb', 'nocal')], R
for l in G2:
    for i, v in enumerate((0.0, 0.1, 0.25, 0.5, 1.0)):
        o, a, R = r(D + f'mc_{l}_v{v}_r0.0.json'); b = a if v == 0 else r(D + f'mb_{l}_v{v}.json')[1]
        L.append(f"{G2[l] if i == 0 else ''} & {v:g} & {o['true_dJ'] / (1 + v):.2f} & " + ' & '.join('%.2f' % x for x in a + b) + r' \\')
        print(G2[l], v, 'groups', len(R), 'share %.2f' % (o['true_dJ'] / (1 + v)), 'bias:', ' '.join('%.2f' % x for x in a), '| truth:', ' '.join('%.2f' % x for x in b), '| keys', [k for k in R[0] if k.startswith('w')][:4], 'w', round(float(np.mean([q.get('w', np.nan) for q in R])), 2))
    if l == 'L6': L.append(r'\midrule')
open(T + 'miscal.tex', 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
