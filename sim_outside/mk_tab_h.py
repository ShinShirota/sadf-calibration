import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json
H = json.load(open('h_numbers.json'))
LAB = [('H5', 'Multiplicative, $\\lambda=0.3$'), ('H2', 'Multiplicative, $\\lambda=0.5$'), ('H3', 'Bias SD varies in space'),
       ('H4', 'Source-specific step'), ('H6', 'Local bumps')]
L = [r'\begin{tabular}{lcccccc}', r'\toprule', r' & \multicolumn{3}{c}{$m=20$} & \multicolumn{3}{c}{$m=50$} \\',
     r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', r'Data generation model & Diag & Full & Stacking & Diag & Full & Stacking \\', r'\midrule']
for k, lab in LAB:
    c = []
    for m in (20, 50):
        h = H[f'{k}_m{m}']; c += [f'{h[x]/h["J"]:.2f}' for x in ('Diag', 'Full', 'Stack2')]
    L.append(lab + ' & ' + ' & '.join(c) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']; open(ROOT + 'paper/tab/harm.tex', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
