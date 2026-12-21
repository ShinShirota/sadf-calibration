"""SADF_stage9: exact leave-one-out for the calibration stations (parameters re-estimated without the station left out),
to compare with the plug-in leave-one-out residuals used for the weight. Alabama, k training stations per fold, every third analysed day.
Resumable. usage: python3 exact_loo.py REGION_DIR out.json K"""
import numpy as np, pandas as pd, json, sys, time, os
dd = sys.argv[1]; sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
import realfit as rf, cvday, stack, cvsub
K_ST = int(sys.argv[3]); TH = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvsub_2022.json')) if o['k'] == K_ST and o['method'] in ('Calibration only', 'Full')}
def job(args):
    day, fold, meth, j = args; ref, meta, P = cvday.load(); names, typ = cvday.METHODS[meth]; diag = typ == 'diag'; K = len(names); o0 = TH[(day, fold, meth)]
    r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    tr_all = r[r.id.isin(cvsub.keep_ids(meta, fold, K_ST))]; assert tr_all.id.tolist() == o0['train_ids']
    if j >= len(tr_all): return None
    te = tr_all.iloc[[j]]; tr = tr_all.drop(tr_all.index[j]); obs = []
    for kk, nm in enumerate(names):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': K, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]
    c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    d = rf.Data(obs, K, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000); t0 = time.time()
    th, fval = rf.fit(d, diag, eta=2.0, starts=[np.array(o0['theta'])]); _, _, _, pm, pv = stack.loo_and_pred(d, th, diag)
    return {'day': day, 'fold': fold, 'method': meth, 'j': j, 'id': te.id.iloc[0], 'res_exact': float(te.tmax.iloc[0] - (pm[0] + c)), 'res_plug': float(o0['yj'][j] - o0['mu'][j]), 'sec': round(time.time() - t0, 1)}
if __name__ == '__main__':
    out = sys.argv[2]; res = json.load(open(out)) if os.path.exists(out) else []; done = {(o['day'], o['fold'], o['method'], o['j']) for o in res}
    jobs = [(d_, f, me, j) for d_ in cvday.DAYS[::3] for f in range(5) for me in ('Calibration only', 'Full') for j in range(K_ST)]; jobs = [j for j in jobs if j not in done]; t0 = time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            if o is not None: res.append(o)
            if i % 20 == 0: json.dump(res, open(out, 'w'))
            if time.time() - t0 > 520: break
    json.dump(res, open(out, 'w')); print(len(res), 'done; remaining', len(jobs) - i - 1, round(time.time() - t0), flush=True)
