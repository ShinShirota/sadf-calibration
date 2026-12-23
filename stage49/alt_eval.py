"""SADF_stage49: Full-S (final), station bias field (sf) and mean + deviations (dev): RMSE alone and combined with the calibration data alone (shared weights per fold)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
wres = lambda R: float(np.clip(-(R[:, 0] @ (R[:, 1] - R[:, 0])) / max(((R[:, 1] - R[:, 0]) ** 2).sum(), 1e-300), 0, 1)); OUT = {}
for tag in ('AL', 'CO'):
    allr = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')); C1 = {(o['k'], o['fold'], o['method']): o for o in json.load(open(f'{ROOT}stage40/c1_{tag}.json')) if o['day'] == 'mean'}; C2 = {(o['k'], o['fold']): o for o in json.load(open(f'{ROOT}stage40/c2_{tag}.json')) if o['day'] == 'mean'}
    for k in (5, 8, 0):
        rc = {(r[1], r[2]): r for r in allr if r[0] == k}; rows = []; W = {}; F = {(o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage47/sc/f73_{tag}_k{k}.json'))}; V = {m: {(o['day'], o['fold']): o for f in range(5) for o in json.load(open(f'parts/{m}_{tag}_k{k}_f{f}.json'))['rows']} for m in ('sf', 'dev')}
        for f in range(5):
            W['Fs', f] = wres(np.vstack([np.c_[o['J_exact'], o['Fs_res']] for (d, g), o in F.items() if g == f])); W['sf', f] = wres(np.vstack([np.c_[F[d, g]['J_exact'], o['res']] for (d, g), o in V['sf'].items() if g == f])); W['dev', f] = wres(np.vstack([np.c_[o['J_exact'], o['res']] for (d, g), o in V['dev'].items() if g == f]))
        CV = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage40/c1_{tag}.json')) if o['method'] == 'Calibration only'}
        for (d, f), o in F.items():
            y = rc[d, f][4]; pj = rc[d, f][5][0]; mids = C1[k, f, 'Full']['test_ids']; ix = [mids.index(q) for q in o['test_ids']]; mF = np.array(C1[k, f, 'Full']['pred'])[ix]; mJ = np.array(C1[k, f, 'Calibration only']['pred'])[ix]; m2 = C2[k, f]; wm = wres(np.c_[m2['J_exact'], m2['Fs_res']]); jd = np.array(CV[k, d, f]['pred'])
            for i, q in enumerate(o['test_ids']):
                dv = V['dev'][d, f]['pred'][i]; w = W['dev', f]; rows.append(dict(id=q, y=y[i], J=pj[i], Fs=o['Fs_pred'][i], sf=V['sf'][d, f]['pred'][i], cFs=W['Fs', f] * o['Fs_pred'][i] + (1 - W['Fs', f]) * pj[i], csf=W['sf', f] * V['sf'][d, f]['pred'][i] + (1 - W['sf', f]) * pj[i], dev=mF[i] + dv, cdev=wm * mF[i] + (1 - wm) * mJ[i] + w * dv + (1 - w) * jd[i]))
        D = pd.DataFrame(rows); ids = np.array(sorted(D.id.unique())); Bt = np.random.default_rng(1).integers(0, len(ids), (4000, len(ids)))
        def mse(c): g = ((D[c] - D.y) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s, n = g['sum'].values, g['count'].values; return s.sum() / n.sum(), s[Bt].sum(1) / n[Bt].sum(1)
        M = {c: mse(c) for c in ('J', 'Fs', 'sf', 'dev', 'cFs', 'csf', 'cdev')}; dif = lambda a, b: (M[a][0] - M[b][0], (M[a][1] - M[b][1]).std()); OUT[f'{tag}_k{k}'] = {c: float(np.sqrt(v[0])) for c, v in M.items()}
        print(tag, k or 'all', ' '.join(f'{c} {np.sqrt(v[0]):.3f}' for c, v in M.items()), '| csf-cFs %+.3f [%.3f]' % dif('csf', 'cFs'), 'cdev-cFs %+.3f [%.3f]' % dif('cdev', 'cFs'))
json.dump(OUT, open('alt_eval.json', 'w'), indent=1)
