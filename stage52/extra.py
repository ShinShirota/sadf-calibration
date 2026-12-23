"""SADF_stage52: two additions after the audit of 23 December 2026, with the final estimator (joint, B_t = c_t B).
sf   : the model with a field for the stations (as stage49/var73.py) on the 73 days not used in developing the procedure;
diag : Diag-S, the shared model with a diagonal B, on the 73 analysed days (set=main).
usage: python3 extra.py REGION_DIR TAG sf|diag K FOLD  -> parts/{mode}_{TAG}_k{K}_f{FOLD}.json"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; [os.environ.setdefault(v, '1') for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')]
import sys, os, json, time, numpy as np
dd, tag, mode, k, fold = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); HERE = ROOT + 'stage52/'; SET = 'confirm' if mode == 'sf' else 'main'; out = f'{HERE}parts/{mode}_{tag}_k{k}_f{fold}.json'; os.makedirs(HERE + 'parts', exist_ok=True)
if os.path.exists(out): sys.exit(0)
sys.path[:0] = [dd, ROOT + 'stage47']; os.chdir(dd); import realfit as rf, cvday, stack, joint; t0 = time.time(); S3 = np.sqrt(3.)
base = sorted([o for o in json.load(open(f'{ROOT}stage47/sc/' + (f'f73_{tag}_k{k}.json' if SET == 'main' else f'c2_{tag}.json'))) if o['fold'] == fold and o.get('k', k) == k], key=lambda o: o['day']); ds, cs, keep = [], [], []
if SET == 'confirm': ids = {(o['k'], o['day'], o['fold']): o for o in json.load(open(f'{ROOT}stage47/sc/c1_{tag}.json')) if o['method'] == 'Full'}; base = [{**o, **{q: ids[k, o['day'], fold][q] for q in ('test_ids', 'train_ids')}} for o in base]
ref, meta, P = cvday.load()
for o in base:
    day = o['day']
    if True:
        r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True); te = r[r.id.isin(o['test_ids'])]; tr = r[r.id.isin(o['train_ids'])]; obs = []
        for kk, nm in enumerate(cvday.METHODS['Full'][0]):
            for p in P[(P['product'] == nm) & (P.date == day)].itertuples(): pts = np.array([[p.lat + a, p.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': p.dem / 1000, 'y': p.tmax})
        obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]; c = float(np.mean([z['y'] for z in obs]))
        for z in obs: z['y'] -= c
        d = rf.Data(obs, 4 if mode == 'sf' else 3, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000); q = o
    assert te.id.tolist() == o['test_ids'] and tr.id.tolist() == o['train_ids']; ds.append(d); cs.append(c); keep.append(q)
TH = np.array([q['Fs_theta'] for q in keep])
if mode == 'sf': sh = np.array(json.load(open(f'{ROOT}stage47/parts_sc/confirm_{tag}_k{k}_f{fold}.json'))['info']['shared']); TH = np.array([np.r_[t[:2], sh[0:4], sh[4], 0., sh[5:11], 0., 0., 0., np.log(.4)] for t in TH])

if mode == 'diag':                                     # off-diagonal elements of the Cholesky factor fixed at zero
    LI = rf.Lidx(3, False); b0 = rf.bounds; rf.bounds = lambda d, g: [q if p < 7 or LI[p - 7][0] == LI[p - 7][1] else (0., 0.) for p, q in enumerate(b0(d, g))]; sh = np.array(json.load(open(f'{ROOT}stage47/parts_sc/main_{tag}_k{k}_f{fold}.json'))['info']['shared']); B = rf.Bhat(np.r_[0, 0, sh], 3, False)
    TH = np.array([np.r_[t[:2], sh[:5], [.5 * np.log(B[i, i]) if i == j else 0. for i, j in LI]] for t in TH])
T1, info = joint.fit_scaled(rf, ds, TH); rows = []
for o, q, d, c, th in zip(base, keep, ds, cs, T1):
    if mode == 'diag': yj, mu, s2, pm, pv = stack.loo_and_pred(d, th, False); res = yj - mu
    else:
        V = rf.cov(d, th, False); Q = np.linalg.inv(V); Qy = Q @ d.y; j = np.where(d.src == 3)[0]; res = Qy[j] / Q[j, j]; a, rX, rb = np.exp(th[:3]); z = S3 * d.Dp / rX; zb = S3 * d.Dp / rb
        pm = ((a * (1 + z) * np.exp(-z) + rf.Bhat(th, 4, False)[3][d.src_l][None, :] * (1 + zb) * np.exp(-zb)) @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A * (d.src[None, :] == 3)) @ Qy
    rows.append({'day': o['day'], 'fold': fold, 'test_ids': o['test_ids'], 'train_ids': o['train_ids'], 'pred': (pm + c).tolist(), 'res': np.asarray(res).tolist(), 'J_exact': q['J_exact']})
json.dump({'info': info, 'rows': rows}, open(out, 'w')); print(mode, tag, k, fold, f'{time.time()-t0:.0f}s', round(info['f0']), round(info['f']), info['nfev'], info['success'], flush=True)
