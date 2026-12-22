"""SADF_stage45: tab/ranges.tex from rb_{0,1,2}.json (robust_ranges.py): the common-kernel model fitted to data whose biases have ranges other than that of the latent field."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
C = [('0.3, 0.5, 0.8', 0.1, 0.5, 0.6), ('0.5, 1.0, 2.0', 0.15, 0.15, 0.8), ('0.3, 0.5, 0.8', 0.6, 0.4, 0.1)]
L = [r'\begin{tabular}{cccccccc}', r'\toprule', r'\multicolumn{2}{c}{own bias} & \multicolumn{2}{c}{shared bias} & \multicolumn{2}{c}{$\hat\alpha_{\max}$} & \multicolumn{2}{c}{MSE / oracle} \\',
     r'\cmidrule(lr){1-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}', r'variances & range & variance & range & median [min, max] & $<\alpha$ (\%) & as predicted & rescaled \\', r'\midrule']
for i, (v, r1, c, r2) in enumerate(C):
    R = list(json.load(open(f'rb_{i}.json')).values())[0]['rows']; a = np.array([q['amax'] for q in R]); M = lambda k: np.mean([q[k] for q in R]); assert len(R) == 50
    L.append(f"{v} & {r1:g} & {c:g} & {r2:g} & {np.median(a):.2f} [{a.min():.2f}, {a.max():.2f}] & {100*(a<1).mean():.0f} & {M('mse')/M('oracle'):.2f} & {M('mse_scaled')/M('oracle'):.2f} \\\\")
L += [r'\bottomrule', r'\end{tabular}']; open(ROOT + 'paper/tab/ranges.tex', 'w').write('\n'.join(L)); print('\n'.join(L[6:9]))
