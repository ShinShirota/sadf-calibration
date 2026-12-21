"""SADF_stage43: Table coverage.tex of paper A: plug-in and Laplace coverage (stage 20) and the mixture with rescaled standard deviations (this folder)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json
L = [r'\begin{tabular}{llcccccc}', r'\toprule', r' & & \multicolumn{3}{c}{plug-in} & \multicolumn{2}{c}{with parameter uncertainty} & rescaled \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}', r'Region & Stations & Cal. & Full-S & mixture & Full-S & mixture & mixture \\', r'\midrule']
for reg, nm in (('AL', 'Alabama'), ('CO', 'Colorado')):
    o = json.load(open(f'{ROOT}stage20/coverage_{reg}.json')); n = json.load(open(f'{ROOT}stage43/recal_{reg}.json'))
    for i, k in enumerate(('5', '8', '0')):
        assert abs(o[k]['0.9']['mix'] - n[k]['0.9']['mix']) < 1e-9
        L.append(f"{nm if i == 0 else ''} & {k if k != '0' else 'all'} & " + ' & '.join('%.1f (%.1f)' % (100 * o[k]['0.9'][a], 100 * o[k]['0.95'][a]) for a in ('J', 'Fs', 'mix', 'Fs_laplace', 'mix_laplace')) + ' & %.1f (%.1f)' % (100 * n[k]['0.9']['mix_ls'], 100 * n[k]['0.95']['mix_ls']) + r' \\')
    if reg == 'AL': L.append(r'\midrule')
open(ROOT + 'paper/tab/coverage.tex', 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
