"""SADF_stage40: day-to-day part of the Full-S prediction in Colorado. (a) whole days; (b) deviations, parameters fitted to deviations; (c) deviations, parameters of the whole-day fit of the same day and fold.
By linearity, whole-day prediction = (c) + [whole-day predictor applied to the 73-day mean field], so (a) - (c) isolates the second term. usage: daypart.py DIR TAG YEAR K"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, json, pickle, numpy as np, pandas as pd
K0 = int(sys.argv[4]); sys.argv = sys.argv[:4] + ['2']
import persist2 as ps
import stack
tag = ps.tag; W = {(o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage18/f73_{tag}_k{K0}.json'))}; C1 = {(o['k'], o['day'], o['fold'], o['method']): o for o in json.load(open(f'{ROOT}stage40/c1_{tag}.json'))}; C2 = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage40/c2_{tag}.json'))}
recs = {(r[1], r[2]): r for r in pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')) if r[0] == K0}; rows = []
for (day, fold), w in W.items():
    if (K0, day, fold) not in C2: continue
    te, tr, P = ps.split(day, fold, K0); assert te.id.tolist() == w['test_ids']
    d, c = ps.build(day, te, tr, P, ps.NAMES); pm = stack.loo_and_pred(d, np.array(w['Fs_theta']), False)[3] + c; o = C2[(K0, day, fold)]; y = recs[(day, fold)][4]
    # mean field with the whole-day parameters of the day
    tem, trm, Pm = ps.split('mean', fold, K0); trm = trm[trm.id.isin(tr.id)].reset_index(drop=True); dm, cm = ps.build('mean', te, trm, Pm, ps.NAMES); pmm = stack.loo_and_pred(dm, np.array(w['Fs_theta']), False)[3] + cm
    for i, q in enumerate(te.id): rows.append(dict(day=day, id=q, obs=y[i], whole=w['Fs_pred'][i], dev_fit=o['Fs_pred'][i], dev_wpar=pm[i], mean_wpar=pmm[i]))
D = pd.DataFrame(rows); D['recon'] = D.dev_wpar + D.mean_wpar
dp = lambda v, ref=None: float(np.sqrt((((v - v.groupby(D.id).transform('mean')) - (D.obs - D.obs.groupby(D.id).transform('mean'))) ** 2).mean()))
print(tag, K0, 'n', len(D), '| day-to-day part RMS: whole', round(dp(D.whole), 3), ' deviations, own parameters', round(dp(D.dev_fit), 3), ' deviations, whole-day parameters', round(dp(D.dev_wpar), 3), '| check of linearity: max |whole - (dev + mean with the same parameters)|', round(float((D.whole - D.recon).abs().max()), 4))
t = D.mean_wpar - D.mean_wpar.groupby(D.id).transform('mean'); e = (D.dev_wpar - D.dev_wpar.groupby(D.id).transform('mean')) - (D.obs - D.obs.groupby(D.id).transform('mean'))
print('   SD over days of the predicted mean field (whole-day predictor of each day applied to the mean field):', round(float(t.std()), 3), ' correlation with the error of the deviation prediction:', round(float(np.corrcoef(t, e)[0, 1]), 3))
D.to_pickle(f'{ROOT}stage40/daypart_{tag}_k{K0}.pkl')
