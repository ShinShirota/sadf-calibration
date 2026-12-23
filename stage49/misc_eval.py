"""SADF_stage49: numbers quoted in the text of Section 7 and Appendix C with the final estimator."""
import json, pickle, numpy as np, pandas as pd
from scipy.optimize import minimize
wres = lambda R: float(np.clip(-(R[:, 0] @ (R[:, 1] - R[:, 0])) / max(((R[:, 1] - R[:, 0]) ** 2).sum(), 1e-300), 0, 1))
def sls(R): A = R.T @ R / len(R); M = len(A); o = minimize(lambda w: w @ A @ w, np.full(M, 1 / M), jac=lambda w: 2 * A @ w, method='SLSQP', bounds=[(0, 1)] * M, constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}]); return o.x
print('--- prior sd 2, all stations, fold 1')
for t in ('AL', 'CO'):
    a = json.load(open(f'../stage47/parts_sc2/main_{t}_k0_f0.json'))['rows']; b = {o['day']: o for o in json.load(open(f'../stage47/sc/f73_{t}_k0.json')) if o['fold'] == 0}; p = np.concatenate([o['Fs_pred'] for o in a]); q = np.concatenate([b[o['day']]['Fs_pred'] for o in a]); allr = {(r[1], r[2]): r for r in pickle.load(open(f'../stage9/recs_{t}.pkl', 'rb')) if r[0] == 0}; y = np.concatenate([allr[o['day'], 0][4] for o in a]); print(t, 'rms diff %.4f max %.3f' % (np.sqrt(((p - q) ** 2).mean()), abs(p - q).max()), 'RMSE sd1 %.4f sd2 %.4f' % (np.sqrt(((q - y) ** 2).mean()), np.sqrt(((p - y) ** 2).mean())))
print('--- c_t')
for t in ('AL', 'CO'):
    L = pd.DataFrame([dict(day=o['day'], f=o['fold'], c=o['logc']) for o in json.load(open(f'../stage47/sc/f73_{t}_k0.json'))]).groupby('day').c.mean(); print(t, 'sd %.2f' % L.std(), 'quantiles of c', np.round(np.exp(L.quantile([.05, .5, .95])).values, 2)); m = pd.to_datetime(L.index).month; print('   mean log c by season', {s: round(float(L[np.isin(m, v)].mean()), 2) for s, v in dict(DJF=(12, 1, 2), MAM=(3, 4, 5), JJA=(6, 7, 8), SON=(9, 10, 11)).items()})
print('--- station field as third candidate; mean part')
for t in ('AL', 'CO'):
    for k in (5, 8, 0):
        rc = {(r[1], r[2]): r for r in pickle.load(open(f'../stage9/recs_{t}.pkl', 'rb')) if r[0] == k}; F = {(o['day'], o['fold']): o for o in json.load(open(f'../stage47/sc/f73_{t}_k{k}.json'))}; V = {(o['day'], o['fold']): o for f in range(5) for o in json.load(open(f'parts/sf_{t}_k{k}_f{f}.json'))['rows']}
        W = {f: sls(np.vstack([np.c_[o['J_exact'], o['Fs_res'], V[d, g]['res']] for (d, g), o in F.items() if g == f])) for f in range(5)}; e3, e = [], []; W2 = {f: wres(np.vstack([np.c_[o['J_exact'], o['Fs_res']] for (d, g), o in F.items() if g == f])) for f in range(5)}
        for (d, f), o in F.items(): P = np.c_[rc[d, f][5][0], o['Fs_pred'], V[d, f]['pred']]; y = rc[d, f][4]; e3 += list(P @ W[f] - y); e += list(P[:, :2] @ [1 - W2[f], W2[f]] - y)
        wd = [wres(np.array([o['res'] for o in json.load(open(f'parts/dev_{t}_k{k}_f{f}.json'))['rows']][0:0]).reshape(0, 2)) if False else wres(np.vstack([np.c_[o['J_exact'], o['res']] for o in json.load(open(f'parts/dev_{t}_k{k}_f{f}.json'))['rows']])) for f in range(5)]
        print(t, k, 'J+Fs %.3f  J+Fs+sf %.3f' % (np.sqrt(np.mean(np.square(e))), np.sqrt(np.mean(np.square(e3)))), 'w', np.round(np.mean(list(W.values()), 0), 2), ' dev weights %.2f-%.2f' % (min(wd), max(wd)), 'Fs weights %.2f-%.2f' % (min(W2.values()), max(W2.values())))
print('--- time split'); print(json.dumps(json.load(open('time_split_new.json')))[:1500])
print('--- rescaling'); 
for t in ('AL', 'CO'):
    o = json.load(open(f'recal_{t}.json')); 
    for k in o: print(t, k, {a: v for a, v in o[k].items() if a not in ('0.9', '0.95')} , 'width ratio %.3f' % (o[k]['0.9']['width_mix_ls'] / o[k]['0.9']['width_mix']))
