"""SADF_stage52: null distribution of the likelihood ratio of Section 7.2 (separate ranges) for the design of the application.
Data are simulated from the fitted model in which the stations are calibration data (chk_*_H0sep.json), with the observed pattern of missing station days;
the mean over days at each cell and station and the mean of the day are removed as in the application, and both models are refitted.
usage: python3 null_lr.py REGION_DIR TAG SEED0 NREP SECONDS [RHO]   (RHO: lag-one correlation between analysed days of the latent field and the biases)"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, json, time, numpy as np, os
dd, tag, s0, nrep, lim = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); rho = float(sys.argv[6]) if len(sys.argv) > 6 else 0.
sys.path[:0] = [dd, ROOT + 'stage47', ROOT + 'stage25']; sys.argv = ['x', dd, tag, 'H1', '1', '-']
import unres_real as ur, joint
rf = ur.rf; D4 = ur.data(); h0, h1 = (json.load(open(f'{ROOT}stage47/chk_{tag}_{s}.json')) for s in ('H0sep', 'H1sep')); days = h0['days']; T = len(days)
obs = [D4[d].obs for d in days]; mk = lambda O, K: rf.Data(O, K); F = f'{ROOT}stage52/h0_{tag}.json'
if not os.path.exists(F):
    s14 = json.load(open(f'{ROOT}stage14/{tag}_a1_all_H0.json')); x = np.array(s14['x']); assert s14['days'] == days
    TH, info = joint.fit_scaled(rf, [mk(o, 3) for o in obs], np.c_[x[:2 * T].reshape(T, 2), np.tile(x[2 * T:], (T, 1))], eta=1.0, maxfun=3000); print('refit H0', info['f'], 'stored', h0['f'], flush=True)
    json.dump({'TH': TH.tolist(), 'logc': info['logc'], 'shared': info['shared'], 'f': info['f']}, open(F, 'w'))
H = json.load(open(F)); TH = np.array(H['TH']); LI3, LI4 = rf.Lidx(3, False), rf.Lidx(4, False); base = [mk(o, 3) for o in obs]
key = [np.array([f"{o['src']}_{o['pts'][0][0]:.4f}_{o['pts'][0][1]:.4f}" for o in O]) for O in obs]; allk = sorted(set(np.concatenate(key))); ix = {k: i for i, k in enumerate(allk)}
fac = []
for t in range(T):                                          # spatial part and noise of the day, without the prior variances of the mean terms
    V = rf.cov(base[t], TH[t], False) - base[t].M; tau2 = np.exp(2 * TH[t][3:7])[base[t].src]; V[np.diag_indices(len(V))] -= tau2; w, U = np.linalg.eigh(V); fac.append((U * np.sqrt(np.clip(w, 0, None)) @ U.T, np.sqrt(tau2)))   # symmetric root: smooth in t, so that rho acts location by location
def sim(rng):
    Z = np.zeros((T, len(allk))); Z[0] = rng.standard_normal(len(allk))
    for t in range(1, T): Z[t] = rho * Z[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(allk))
    Y = np.full((T, len(allk)), np.nan)
    for t in range(T): i = [ix[k] for k in key[t]]; Y[t, i] = fac[t][0] @ Z[t, i] + fac[t][1] * rng.standard_normal(len(i))
    Y -= np.nanmean(Y, 0); out = []
    for t in range(T): y = Y[t, [ix[k] for k in key[t]]]; y = y - y.mean(); out.append([{**o, 'y': float(v)} for o, v in zip(obs[t], y)])
    return out
def start4(TH0, lc, sh, l33):                               # H0 estimate with a small bias field for the stations
    new = list(sh[:5]) + [0.]; L = {ij: v for ij, v in zip(LI3, sh[5:])}
    for i, j in LI4: new.append(L[(i, j)] if (i, j) in L else (l33 if i == j else 0.))
    return np.array([np.r_[TH0[t][:2], new] for t in range(T)])
t0 = time.time()
for s in range(s0, s0 + nrep):
    if time.time() - t0 > lim: break
    O = sim(np.random.default_rng(520000 + s)); d3 = [mk(o, 3) for o in O]; d4 = [mk(o, 4) for o in O]
    st = np.c_[TH[:, :2], np.tile(H['shared'], (T, 1))]; T0, i0 = joint.fit_scaled(rf, d3, st, eta=1.0, maxfun=3000)
    f1 = [joint.fit_scaled(rf, d4, start4(T0, i0['logc'], i0['shared'], l), eta=1.0, maxfun=3000)[1] for l in (-1.2,)]
    b = min(f1, key=lambda q: q['f']); r = dict(tag=tag, seed=s, rho=rho, lr=2 * (i0['f'] - b['f']), ok=[i0['success'], b['success']], vJ=float(np.exp(2 * b['shared'][-1]) + (np.array(b['shared'])[[6 + p for p, (i, j) in enumerate(LI4) if i == 3 and j < 3]] ** 2).sum()) * float(np.median(np.exp(b['logc']))))
    open(ROOT + 'stage52/null.jsonl', 'a').write(json.dumps(r) + '\n'); print(r, round(time.time() - t0), flush=True)
