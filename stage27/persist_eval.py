"""SADF_stage27: held-out RMSE of the mean-plus-deviation predictors on the 73 analysed days, with the numbers of stage 18 (no decomposition) for comparison.
m: mean field (single field per fold), a: deviations. Cal = Cal_m + Cal_a; Full-S = Full_m + FullS_a; Comb = (weighted mean field) + (weighted deviations), weights per fold:
deviations: shared over days, exact LOO for Cal, plug-in for Full-S; mean field: from the training stations of the fold (exact LOO for Cal, plug-in for Full)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, os, numpy as np, pandas as pd
wres = lambda rJ, rF: float(np.clip(-(rJ @ (rF - rJ)) / max(((rF - rJ) ** 2).sum(), 1e-300), 0, 1)); OUT = {}; OLD = json.load(open(ROOT + 'stage18/eval73.json'))
for tag in ('AL', 'CO'):
    if not os.path.exists(f'c2_{tag}.json'): continue
    C1 = {(o['k'], o['day'], o['fold'], o['method']): o for o in json.load(open(f'c1_{tag}.json'))}; C2 = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'c2_{tag}.json'))}
    for k in (5, 8, 0):
        rows = []; RN = {f: [] for f in range(5)}; WM = {}; MP = {}
        for f in range(5):
            jm, fm, o = C1[(k, 'mean', f, 'Calibration only')], C1[(k, 'mean', f, 'Full')], C2[(k, 'mean', f)]; WM[f] = wres(np.array(o['J_exact']), np.array(o['Fs_res']))
            for i, q in enumerate(fm['test_ids']): MP[(f, q)] = (jm['pred'][i], fm['pred'][i], fm['obs'][i])
        for (kk, day, fold), o in C2.items():
            if kk != k or day == 'mean': continue
            j, f_ = C1[(k, day, fold, 'Calibration only')], C1[(k, day, fold, 'Full')]; RN[fold].append(np.c_[o['J_exact'], o['Fs_res']])
            for i, q in enumerate(f_['test_ids']): rows.append(dict(fold=fold, id=q, obs=f_['obs'][i], Ja=j['pred'][i], Fa=f_['pred'][i], Fsa=o['Fs_pred'][i], Jm=MP[(fold, q)][0], Fm=MP[(fold, q)][1], om=MP[(fold, q)][2]))
        D = pd.DataFrame(rows); WA = {f: wres(*np.vstack(RN[f]).T) for f in range(5)}; wa, wm = D.fold.map(WA), D.fold.map(WM)
        D['Cal'] = D.Jm + D.Ja; D['Full'] = D.Fm + D.Fa; D['Full-S'] = D.Fm + D.Fsa; D['Comb'] = (wm * D.Fm + (1 - wm) * D.Jm) + (wa * D.Fsa + (1 - wa) * D.Ja); D['Calm+Comba'] = D.Jm + (wa * D.Fsa + (1 - wa) * D.Ja); D['Fm+Comba'] = D.Fm + (wa * D.Fsa + (1 - wa) * D.Ja)
        ids = np.array(sorted(D.id.unique())); Bt = np.random.default_rng(1).integers(0, len(ids), (4000, len(ids))); cols = ['Cal', 'Full', 'Full-S', 'Comb', 'Calm+Comba', 'Fm+Comba']
        def mse(v):
            g = ((v - D.obs) ** 2).groupby(D.id).agg(['sum', 'count']).reindex(ids); s_, n = g['sum'].values, g['count'].values; return s_.sum() / n.sum(), s_[Bt].sum(1) / n[Bt].sum(1)
        M = {c: mse(D[c]) for c in cols}; key = f'{tag}_k{k}'; o_ = OLD[key]['rmse']; G = D.groupby('id').first()
        rm = lambda c: float(np.sqrt(((G[c] - G.om) ** 2).mean())); da = D.obs - D.om    # mean field: one value per station; deviations: observation minus the station's own mean
        ra = lambda v: float(np.sqrt(((v - da) ** 2).mean()))
        OUT[key] = dict(n=len(D), rmse={c: float(np.sqrt(M[c][0])) for c in cols}, w_dev=list(WA.values()), w_mean=list(WM.values()), mean_rmse={'Cal': rm('Jm'), 'Full': rm('Fm')}, dev_rmse={'Cal': ra(D.Ja), 'Full': ra(D.Fa), 'Full-S': ra(D.Fsa), 'Comb': ra(wa * D.Fsa + (1 - wa) * D.Ja)})
        print(f"{tag} {('all' if k == 0 else k)!s:>3}: " + '  '.join(f"{c} {OUT[key]['rmse'][c]:.3f}" for c in cols) + f" | w dev {min(WA.values()):.2f}-{max(WA.values()):.2f}, w mean {min(WM.values()):.2f}-{max(WM.values()):.2f}")
        print(f"      without decomposition (stage 18): Cal {o_['J']:.3f}  Full {o_['F']:.3f}  Full-S {o_['Fs']:.3f}  Comb {o_['J+Fs']:.3f}")
        print('      mean field RMSE: ' + '  '.join(f"{a} {v:.3f}" for a, v in OUT[key]['mean_rmse'].items()) + ' | deviations RMSE: ' + '  '.join(f"{a} {v:.3f}" for a, v in OUT[key]['dev_rmse'].items()))
        e = (D['Comb'] - D.obs) ** 2; OUT[key]['d_vs_old'] = None
json.dump(OUT, open('persist_eval.json', 'w'), indent=1)
