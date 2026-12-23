"""SADF_stage47: Full-S by joint estimation. Drop-in replacement of the two-step results: same fields as stage18/f73_*.json (set=main) or stage26/c2_*.json (set=confirm).
The exact leave-one-out residuals of the calibration data alone do not depend on the shared structure and are copied. Start: the two-step estimate of the fold.
usage: python3 main73.py REGION_DIR TAG main|confirm K FOLD   -> parts/{set}_{TAG}_k{K}_f{FOLD}.json"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; [os.environ.setdefault(v, '1') for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')]
import sys, json, time, numpy as np
dd, tag, SET, KST, fold = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); sys.path.insert(0, dd); HERE = ROOT + 'stage47/'; sys.path.insert(0, HERE); os.chdir(dd)
import realfit as rf, cvday, stack, joint
NAMES = cvday.METHODS['Full'][0]; MODEL = os.environ.get('MODEL', 'joint'); SDC = float(os.environ.get('SDC', 1.0)); PD = 'parts' if MODEL == 'joint' else ('parts_sc' if SDC == 1.0 else 'parts_sc2'); rf.LO_R, rf.HI_R = np.log(.05), np.log(200.); _b = rf.bounds; rf.bounds = lambda d, g: [(-9, 9), (rf.LO_R, rf.HI_R), (np.log(.05), np.log(20.))] + _b(d, g)[3:]; out = f'{ROOT}stage52/wide/{SET}_{tag}_k{KST}_f{fold}.json'
if os.path.exists(out): sys.exit(0)
old = json.load(open(f'{ROOT}stage18/f73_{tag}_k{KST}.json')) if SET == 'main' else [o for o in json.load(open(f'{ROOT}stage26/c2_{tag}.json')) if o['k'] == KST]
if SET == 'confirm': ids = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage26/c1_{tag}.json')) if o['method'] == 'Full'}
old = sorted([o for o in old if o['fold'] == fold], key=lambda o: o['day']); ds, cs = [], []; ref, meta, P = cvday.load()
for o in old:
    q = o if SET == 'main' else ids[(KST, o['day'], fold)]; r = meta.merge(ref[ref.date == o['day']][['id', 'tmax']], on='id', how='inner').reset_index(drop=True); te = r[r.id.isin(q['test_ids'])]; tr = r[r.id.isin(q['train_ids'])]; assert te.id.tolist() == q['test_ids'] and tr.id.tolist() == q['train_ids']; obs = []
    for kk, nm in enumerate(NAMES):
        for p in P[(P['product'] == nm) & (P.date == o['day'])].itertuples():
            pts = np.array([[p.lat + a, p.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': p.dem / 1000, 'y': p.tmax})
    obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([z['y'] for z in obs]))
    for z in obs: z['y'] -= c
    ds.append(rf.Data(obs, 3, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000)); cs.append(c)
_, _, _, pm, _ = stack.loo_and_pred(ds[0], np.array(old[0]['Fs_theta']), False); assert np.allclose(pm + cs[0], old[0]['Fs_pred'], atol=1e-6)
t0 = time.time(); TH, info = (joint.fit_joint if MODEL == 'joint' else joint.fit_scaled)(rf, ds, [o['Fs_theta'] for o in old], check='check' in sys.argv, maxfun=int(os.environ.get('MAXFUN', 2000)), **({} if MODEL == 'joint' else {'sd': SDC})); res = []
for o, d, c, th in zip(old, ds, cs, TH):
    yj, mu, s2, pm, pv = stack.loo_and_pred(d, th, False); res.append({**o, 'Fs_pred': (pm + c).tolist(), 'Fs_res': (yj - mu).tolist(), 'Fs_theta': th.tolist()})
print(tag, SET, KST, fold, len(ds), f'{time.time()-t0:.0f}s', {k: v for k, v in info.items() if k not in ('logc', 'shared')}, flush=True); os.makedirs(HERE + PD, exist_ok=True); json.dump({'info': info, 'rows': res}, open(out, 'w'))
