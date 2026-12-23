"""SADF_stage52: evaluation of extra.py: the station-field model (sf) on both sets of days, Diag-S on the analysed days, equal scoring of the combinations (exact residuals of the calibration data alone),
bootstrap standard errors over stations, and the range of the differences when one station is left out of the evaluation."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, pickle, numpy as np, pandas as pd
D0 = ROOT + ''; wr = lambda a, b: float(np.clip(-(a @ (b - a)) / max(((b - a) ** 2).sum(), 1e-300), 0, 1)); OUT = {}
for SET in ('main', 'confirm'):
    for tag in ('AL', 'CO'):
        A = pickle.load(open(f'{ROOT}audit/recs_{tag}.pkl', 'rb')) if SET == 'main' else None
        if SET == 'confirm': C1 = {(o['k'], o['day'], o['fold'], o['method']): o for o in json.load(open(D0 + f'stage47/sc/c1_{tag}.json'))}; C2 = json.load(open(D0 + f'stage47/sc/c2_{tag}.json'))
        for k in (5, 8, 0):
            rd = lambda p: {(o['day'], o['fold']): o for f in range(5) for o in json.load(open(D0 + p.format(f)))['rows']}
            sf = rd(f'stage{49 if SET == "main" else 52}/parts/sf_{tag}_k{k}_f{{}}.json'); dg = rd(f'stage52/parts/diag_{tag}_k{k}_f{{}}.json') if SET == 'main' else None
            if SET == 'main': base = json.load(open(D0 + f'stage47/sc/f73_{tag}_k{k}.json')); rc = {(r[1], r[2]): r for r in A if r[0] == k}
            else: base = [o for o in C2 if o['k'] == k]
            rows, R = [], {f: [] for f in range(5)}
            for o in base:
                q = (o['day'], o['fold'])
                if SET == 'main': ids, y, pj, pf, rf_ = o['test_ids'], rc[q][4], rc[q][5][0], rc[q][5][1], np.asarray(rc[q][6])[:, 1]
                else: a, b = C1[(k, *q, 'Calibration only')], C1[(k, *q, 'Full')]; ids, y, pj, pf, rf_ = b['test_ids'], b['obs'], a['pred'], b['pred'], np.array(b['res'])
                assert sf[q]['test_ids'] == ids; R[q[1]].append(np.c_[o['J_exact'], rf_, o['Fs_res'], sf[q]['res'], dg[q]['res'] if dg else np.zeros(len(rf_))])
                rows += [dict(fold=q[1], id=s, y=y[i], J=pj[i], F=pf[i], Fs=o['Fs_pred'][i], sf=sf[q]['pred'][i], Ds=dg[q]['pred'][i] if dg else np.nan) for i, s in enumerate(ids)]
            D = pd.DataFrame(rows); W = {f: np.vstack(R[f]) for f in R}; wt = {}
            for j, m in enumerate(('F', 'Fs', 'sf', 'Ds'), 1): w = {f: wr(W[f][:, 0], W[f][:, j]) for f in W}; wt[m] = w; D['C' + m] = D.fold.map(w) * D[m] + (1 - D.fold.map(w)) * D.J
            ids = np.array(sorted(D.id.unique())); Bt = np.random.default_rng(1).integers(0, len(ids), (4000, len(ids))); S = {}
            for c in ('J', 'F', 'Fs', 'sf', 'Ds', 'CF', 'CFs', 'Csf', 'CDs'): g = ((D[c] - D.y) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); S[c] = (g['sum'].values, g['count'].values)
            m = lambda c, ix=slice(None): S[c][0][ix].sum(-1) / S[c][1][ix].sum(-1)
            def dif(a, b): lo = [m(a, np.arange(len(ids)) != i) - m(b, np.arange(len(ids)) != i) for i in range(len(ids))]; ps = S[a][0] / S[a][1] - S[b][0] / S[b][1]; return dict(d=m(a) - m(b), se=float((m(a, Bt) - m(b, Bt)).std()), loo=[min(lo), max(lo)], n0=0, better=int((ps < 0).sum()), n=len(ids))
            o = OUT[f'{SET}_{tag}_k{k}'] = dict(rmse={c: float(np.sqrt(m(c))) for c in S}, w={a: [min(b.values()), max(b.values())] for a, b in wt.items()}, d={f'{a}-{b}': dif(a, b) for a, b in (('CFs', 'J'), ('Fs', 'F'), ('CFs', 'CF'), ('sf', 'Fs'), ('Csf', 'CFs'), ('Csf', 'J'), ('Ds', 'Fs'), ('CDs', 'CFs'), ('Ds', 'F'))})
            print(SET, tag, k or 'all', len(D), ' '.join(f'{c} {v:.3f}' for c, v in o['rmse'].items()), '| w sf %.2f-%.2f' % tuple(o['w']['sf'])); [print('     ', a, f"{v['d']:+.3f} [{v['se']:.3f}] loo {v['loo'][0]:+.3f}..{v['loo'][1]:+.3f} better at {v['better']}/{v['n']}") for a, v in o['d'].items() if v['d'] == v['d']]
json.dump(OUT, open(D0 + 'stage52/extra_eval.json', 'w'), indent=1, default=float)
