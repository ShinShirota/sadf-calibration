"""SADF_stage49: two alternatives of Section 7.6 with the final estimator (joint, B_t = c_t B), all 73 days.
sf : stations as a fourth source with their own bias field (K = 4), prediction of a_J + X + u_J at the held-out stations;
dev: fields split into the mean over the 73 days and the deviations; the deviations are fitted here (data and mean part of stage40/persist2.py).
usage: python3 var73.py REGION_DIR TAG YEAR sf|dev K FOLD  -> parts/{mode}_{TAG}_k{K}_f{FOLD}.json"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, os, json, time, numpy as np
dd, tag, year, mode, k, fold = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]); HERE = ROOT + 'stage49/'; out = f'{HERE}parts/{mode}_{tag}_k{k}_f{fold}.json'; os.makedirs(HERE + 'parts', exist_ok=True)
if os.path.exists(out): sys.exit(0)
sys.path[:0] = [dd, ROOT + 'stage47']; os.chdir(dd); import realfit as rf, cvday, stack, joint; t0 = time.time(); S3 = np.sqrt(3.)
base = sorted([o for o in json.load(open(f'{ROOT}stage47/sc/f73_{tag}_k{k}.json')) if o['fold'] == fold], key=lambda o: o['day']); ds, cs, keep = [], [], []
if mode == 'dev': sys.argv = ['x', dd, tag, year, '2']; sys.path.insert(0, ROOT + 'stage40'); import persist2 as ps; C2 = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage40/c2_{tag}.json'))}
ref, meta, P = cvday.load()
for o in base:
    day = o['day']
    if mode == 'dev': te, tr, PP = ps.split(day, fold, k); d, c = ps.build(day, te, tr, PP, ps.NAMES); q = C2[(k, day, fold)]
    else:
        r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True); te = r[r.id.isin(o['test_ids'])]; tr = r[r.id.isin(o['train_ids'])]; obs = []
        for kk, nm in enumerate(cvday.METHODS['Full'][0]):
            for p in P[(P['product'] == nm) & (P.date == day)].itertuples(): pts = np.array([[p.lat + a, p.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': p.dem / 1000, 'y': p.tmax})
        obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([z['y'] for z in obs]))
        for z in obs: z['y'] -= c
        d = rf.Data(obs, 4, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000); q = o
    assert te.id.tolist() == o['test_ids'] and tr.id.tolist() == o['train_ids']; ds.append(d); cs.append(c); keep.append(q)
TH = np.array([q['Fs_theta'] for q in keep])
if mode == 'sf': sh = np.array(json.load(open(f'{ROOT}stage47/parts_sc/main_{tag}_k{k}_f{fold}.json'))['info']['shared']); TH = np.array([np.r_[t[:2], sh[0:4], sh[4], 0., sh[5:11], 0., 0., 0., np.log(.4)] for t in TH])
T1, info = joint.fit_scaled(rf, ds, TH); rows = []
for o, q, d, c, th in zip(base, keep, ds, cs, T1):
    if mode == 'dev': yj, mu, s2, pm, pv = stack.loo_and_pred(d, th, False); res = yj - mu
    else:
        V = rf.cov(d, th, False); Q = np.linalg.inv(V); Qy = Q @ d.y; j = np.where(d.src == 3)[0]; res = Qy[j] / Q[j, j]; a, rX, rb = np.exp(th[:3]); z = S3 * d.Dp / rX; zb = S3 * d.Dp / rb
        pm = ((a * (1 + z) * np.exp(-z) + rf.Bhat(th, 4, False)[3][d.src_l][None, :] * (1 + zb) * np.exp(-zb)) @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A * (d.src[None, :] == 3)) @ Qy
    rows.append({'day': o['day'], 'fold': fold, 'test_ids': o['test_ids'], 'train_ids': o['train_ids'], 'pred': (pm + c).tolist(), 'res': np.asarray(res).tolist(), 'J_exact': q['J_exact']})
json.dump({'info': info, 'rows': rows}, open(out, 'w')); print(mode, tag, k, fold, f'{time.time()-t0:.0f}s', round(info['f0']), round(info['f']), info['nfev'], info['success'], flush=True)
