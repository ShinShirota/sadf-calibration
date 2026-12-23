"""SADF_stage50: Table clust.tex (Appendix B)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json
O = json.load(open(ROOT + 'stage50/clust_numbers.json')); LAB = [('L1', 'BC1'), ('L2b', 'BC2'), ('L4', 'BC3'), ('L5', 'BC4'), ('L6', 'BC5'), ('L3b', 'BC6'), ('H5', r'$\lambda=0.3$'), ('H2', r'$\lambda=0.5$'), ('H3', 'bias SD varies'), ('H4', 'step'), ('H6', 'bumps')]
L = [r'\begin{tabular}{lcccccccccc}', r'\toprule', r' & \multicolumn{5}{c}{left half} & \multicolumn{5}{c}{lower left quarter} \\', r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}', r' & \multicolumn{3}{c}{whole region} & \multicolumn{2}{c}{outside} & \multicolumn{3}{c}{whole region} & \multicolumn{2}{c}{outside} \\', 'Model' + r' & Fs & C+Fs & $w^*$ & Fs & C+Fs' * 2 + r' \\', r'\midrule']
for l, n in LAB:
    c = []
    for t in ('half', 'quarter'): o = O[f'{t}_{l}']; c += ['%.2f' % o['Fs'][2], '%.2f (%.2f)' % (o['C'][2], o['w']), '%.2f' % o['wbest'][2], '%.2f' % o['Fs'][1], '%.2f' % o['C'][1]]
    L.append(n + ' & ' + ' & '.join(c) + r' \\'); 
    if l == 'L3b': L.append(r'\midrule')
open(ROOT + 'paper/tab/clust.tex', 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
g = [l for l, _ in LAB if l not in ('H5', 'H2', 'H3')]; print('max C - min(Fs,1) in the other models', max(O[f'{t}_{l}']['C'][2] - min(1, O[f'{t}_{l}']['Fs'][2]) for t in ('half', 'quarter') for l in g), 'C-best', max(O[f'{t}_{l}']['C'][2] - O[f'{t}_{l}']['best'][2] for t in ('half', 'quarter') for l in g))
print('gain', {k: round(100 * (1 - o['Fs'][2] / o['F'][2])) for k, o in O.items()}); print('out/in J', min(o['J'][1] / o['J'][0] for o in O.values()), max(o['J'][1] / o['J'][0] for o in O.values()))
