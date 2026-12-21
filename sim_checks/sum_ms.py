import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys as _sys; _sys.path.insert(0, ROOT + 'sim_core')
import json, numpy as np
d = json.load(open('ms.json'))
for l, rows in d.items():
    if not rows: continue
    A = {k: np.array([r[k] for r in rows]) for k in rows[0]}; R = len(rows)
    fail = A['mse_default'] > 2 * A['oracle']
    print(f'== {l} R={R}  MSE default {A["mse_default"].mean():.4f}  best {A["mse_best"].mean():.4f}  oracle {A["oracle"].mean():.4f}  diff {np.mean(A["mse_best"] - A["mse_default"]):+.4f}±{np.std(A["mse_best"] - A["mse_default"], ddof=1) / np.sqrt(R):.4f}')
    print(f'   failures (>2x oracle): default {fail.mean():.3f}  best {(A["mse_best"] > 2 * A["oracle"]).mean():.3f}')
    print(f'   multi-start improves pen.nll by >0.5: {((A["nll_default"] - A["nll_best"]) > .5).mean():.3f}; default above truth by >0.5: {((A["nll_default"] - A["nll_at_truth"]) > .5).mean():.3f}; best above truth by >0.5: {((A["nll_best"] - A["nll_at_truth"]) > .5).mean():.3f}')
    if fail.any():
        print('   failing reps: nll_default - nll_truth', np.round((A['nll_default'] - A['nll_at_truth'])[fail], 2), '| nll_best - nll_truth', np.round((A['nll_best'] - A['nll_at_truth'])[fail], 2))
        print('   failing reps: alpha default', np.round(A['alpha_default'][fail], 2), 'best', np.round(A['alpha_best'][fail], 2), '| tJ default', np.round(A['tJ_default'][fail], 2), 'best', np.round(A['tJ_best'][fail], 2))
        print('   failing reps: mse default/best/oracle', np.round(A['mse_default'][fail], 3), np.round(A['mse_best'][fail], 3), np.round(A['oracle'][fail], 3))
