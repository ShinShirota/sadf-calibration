import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
o = json.load(open(ROOT + 'theory/abc_real.json')); L = []
for reg, nm in [('AL', 'Alabama'), ('CO', 'Colorado')]:
    for k, lab in [(5, '5'), (8, '8'), (0, 'all')]:
        r = o[f'{reg}_{k}']; a, b = r['a'], r['b']; ratio = min(np.sqrt(a / b), np.sqrt(b / a)); gain = 100 * (1 - r['best'] / min(a, b))
        L.append(f"{nm if k == 5 else ''} & {lab} & {np.sqrt(a):.3f} & {np.sqrt(b):.3f} & {ratio:.2f} & {r['corr']:.2f} & {r['w']:.2f} & {np.sqrt(r['best']):.3f} & {gain:.1f} & {np.sqrt(r['shared']):.3f} \\\\")
        print(reg, k, 'ratio %.3f corr %.3f gain %.2f%% best %.3f shared %.3f diff %.3f' % (ratio, r['corr'], gain, np.sqrt(r['best']), np.sqrt(r['shared']), np.sqrt(r['shared']) - np.sqrt(r['best'])))
    if reg == 'AL': L.append('\\addlinespace')
open(ROOT + 'paper/tab/moments.tex', 'w').write("\\begin{tabular}{llcccccccc}\n\\toprule\n & & \\multicolumn{2}{c}{RMSE} & RMSE & error & \\multicolumn{3}{c}{best fixed weight} & shared \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){7-9}\nRegion & Stations & cal. & Full & ratio & corr. $\\kappa$ & $w^*$ & RMSE & gain (\\%) & RMSE \\\\\n\\midrule\n" + '\n'.join(L) + "\n\\bottomrule\n\\end{tabular}\n")
