"""SADF_stage40: which parameters matter for the day-to-day part? Deviations predicted with mixtures of the whole-day and the deviation parameters. usage: daypart2.py DIR TAG YEAR K"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, json, pickle, numpy as np, pandas as pd
K0 = int(sys.argv[4]); sys.argv = sys.argv[:4] + ['2']
import persist2 as ps
import stack
tag = ps.tag; W = {(o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage18/f73_{tag}_k{K0}.json'))}; C2 = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage40/c2_{tag}.json'))}
recs = {(r[1], r[2]): r for r in pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')) if r[0] == K0}; rows = []
for (day, fold), w in W.items():
    te, tr, P = ps.split(day, fold, K0); d, c = ps.build(day, te, tr, P, ps.NAMES); tw, td = np.array(w['Fs_theta']), np.array(C2[(K0, day, fold)]['Fs_theta']); y = recs[(day, fold)][4]
    V = {'dev': td, 'whole': tw, 'latent whole, shared dev': np.r_[tw[:2], td[2:]], 'latent dev, shared whole': np.r_[td[:2], tw[2:]]}
    for j, nm in ((2, 'r_b'), (3, 'tau1'), (4, 'tau2'), (5, 'tau3'), (6, 'tauJ')): t = td.copy(); t[j] = tw[j]; V['dev but ' + nm + ' whole'] = t
    t = td.copy(); t[3:6] = tw[3:6]; V['dev but tau products whole'] = t; t = td.copy(); t[7:] = tw[7:]; V['dev but B whole'] = t
    P_ = {nm: stack.loo_and_pred(d, th, False)[3] + c for nm, th in V.items()}
    for i, q in enumerate(te.id): rows.append(dict(day=day, id=q, obs=y[i], **{nm: v[i] for nm, v in P_.items()}))
D = pd.DataFrame(rows); od = D.obs - D.obs.groupby(D.id).transform('mean')
for nm in D.columns[3:]: v = D[nm]; print(f"{tag} k={K0}  {nm:28s} day-to-day part RMS {np.sqrt((((v - v.groupby(D.id).transform('mean')) - od) ** 2).mean()):.3f}")
