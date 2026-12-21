"""Compare exact and plug-in leave-one-out residuals and the shared weights they give (every third analysed day)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np, pickle
w = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / ((rF - rJ) ** 2).sum(), 0, 1)); OUT = {}
for tag, k in [('AL', 5), ('AL', 8), ('CO', 5), ('CO', 8)]:
    R = json.load(open(f'{ROOT}audit/exact_loo_{tag}{k}.json')); recs = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb'))
    E = {(o['day'], o['fold'], o['j'], o['method']): o for o in R}; keys = sorted({q[:3] for q in E if q[:3] + ('Full',) in E and q[:3] + ('Calibration only',) in E})
    A = np.array([[E[q + (m,)][f] for m in ('Calibration only', 'Full') for f in ('res_exact', 'res_plug')] for q in keys]); fold = np.array([q[1] for q in keys]); days = sorted({q[0] for q in keys})
    rms = lambda x: float(np.sqrt((x ** 2).mean())); o = {'n': len(keys), 'days': len(days), 'rms': dict(cal_exact=rms(A[:, 0]), cal_plug=rms(A[:, 1]), full_exact=rms(A[:, 2]), full_plug=rms(A[:, 3])),
         'corr': [float(np.corrcoef(A[:, 0], A[:, 1])[0, 1]), float(np.corrcoef(A[:, 2], A[:, 3])[0, 1])], 'w_exact': [w(A[fold == f, 0], A[fold == f, 2]) for f in range(5)], 'w_plug': [w(A[fold == f, 1], A[fold == f, 3]) for f in range(5)]}
    se = {'exact': [], 'plug': [], 'cal': [], 'Full': []}
    for kk, day, fo, ids, y, P, Rr in recs:
        if kk != k or day not in days: continue
        for nm, ww in [('exact', o['w_exact'][fo]), ('plug', o['w_plug'][fo]), ('cal', 0.), ('Full', 1.)]: se[nm] += list(((1 - ww) * P[0] + ww * P[1] - y) ** 2)
    o['rmse'] = {a: float(np.sqrt(np.mean(v))) for a, v in se.items()}; o['ntest'] = len(se['cal']); OUT[f'{tag}{k}'] = o
    print(f"{tag} k={k}: n={o['n']} days={o['days']} | RMS cal exact {o['rms']['cal_exact']:.2f} plug {o['rms']['cal_plug']:.2f}; Full exact {o['rms']['full_exact']:.2f} plug {o['rms']['full_plug']:.2f}; corr {o['corr'][0]:.2f} {o['corr'][1]:.2f}")
    print('   w exact', np.round(o['w_exact'], 2), 'plug', np.round(o['w_plug'], 2), '| held-out RMSE', {a: round(v, 3) for a, v in o['rmse'].items()}, 'n', o['ntest'])
json.dump(OUT, open(ROOT + 'audit/exact_loo_numbers.json', 'w'), indent=1)
