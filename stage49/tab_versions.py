"""SADF_stage49: Table versions.tex: two-step, joint with c_t = 1, and Full-S on both sets of days."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json
V = json.load(open(ROOT + 'stage49/versions.json')); L = [r'\begin{tabular}{llcccccc}', r'\toprule', r' & Training & \multicolumn{3}{c}{Fusion} & \multicolumn{3}{c}{Combination} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}', r'Region & stations & two-step & $c_t=1$ & Full-S & two-step & $c_t=1$ & Full-S \\', r'\midrule']
for d, h in (('main', 'Days used in developing the procedure'), ('confirm', 'Other days')):
    L.append(r'\multicolumn{8}{l}{\emph{%s}} \\' % h)
    for t, n in (('AL', 'Alabama'), ('CO', 'Colorado')):
        for i, k in enumerate('580'): x = V[f'{t}_k{k}'][d]; L.append(f"{n if i == 0 else ''} & {'all' if k == '0' else k} & " + ' & '.join('%.3f' % x[v][j] for j in (0, 1) for v in ('two', 'const', 'final')) + r' \\')
    if d == 'main': L.append(r'\midrule')
open(ROOT + 'paper/tab/versions.tex', 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
