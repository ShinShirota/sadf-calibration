"""SADF_stage50: simulation of Section 6.6 with calibration points confined to a part of the region (layout 1, m points).
TYPE half: calibration points in [0, 0.5] x [0, 1]; quarter: in [0, 0.5] x [0, 0.5]; uniform: whole region (check against stage48). The positions are the uniform ones of the layout, scaled into the part.
For each data set: J, Full, Full-S (joint, B_t = c_t B, groups of 20). Moments of the centred errors are stored for the grid points inside the part ('in') and outside ('out').
usage: python3 clust_sim.py TYPE LAW m [NGROUPS]  -> c_{TYPE}_m{m}_{LAW}.json (resumes by group)"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; [os.environ.setdefault(v, '1') for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')]
import sys, json, time, numpy as np
from types import SimpleNamespace as NS
for p in (ROOT + 'stage19', ROOT + 'sim_core', ROOT + 'stage47'): sys.path.insert(0, p)
import shared_sim as ss, sadf, sadf_free as sf, sadf_lmc as lm, stage2, harm, joint
from stack_sim import loo
import importlib.util; sp = importlib.util.spec_from_file_location('realfit', ROOT + 'app_alabama/realfit.py'); rf = importlib.util.module_from_spec(sp); sp.loader.exec_module(rf)
typ, law, m, NG = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 5; G = 20; out = f'{ROOT}stage50/c_{typ}_m{m}_{law}.json'
hi = {'half': [.5, 1.], 'quarter': [.5, .5], 'uniform': [1., 1.]}[typ]; su = sadf.Setup(1, m); Q0 = harm.locs(1, m).copy(); Q0[650:] = su.sj * hi; su.sj = Q0[650:]; su.D = sadf.dist(Q0, Q0); su.Dg = sadf.dist(su.grid, Q0); harm.locs = lambda d, mm: Q0
ins = (su.grid[:, 0] <= hi[0]) & (su.grid[:, 1] <= hi[1]); st = json.load(open(out)) if os.path.exists(out) else {'type': typ, 'law': law, 'm': m, 'n_in': int(ins.sum()), 'rows': []}
if law in stage2.LAWS: B0, rb = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb); ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); LL = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST)))
else: Gn = harm.Gen(su, 1, m, law)
src = np.repeat(np.arange(4), [100, 100, 50, m]); pts = [np.zeros((9 if s == 2 else 1, 2)) for s in src]; M = sadf.P_beta + sadf.P_a * (src[:, None] == src[None, :]); iJ = su.idx(()); DJ = sadf.dist(su.sj, su.sj)
D = lambda y: NS(n=su.n, K=3, src=src, lat_pts=np.zeros(1), elev=np.zeros(1), obs=[{'pts': p} for p in pts], D=su.D, M=M, y=y)
pred = lambda th, d: (np.exp(th[0]) * su.kg(np.exp(th[1])) + sadf.P_beta) @ np.linalg.solve(sf.V(su, th), d); mom = lambda x, y: [float((x * y)[ins].mean()), float((x * y)[~ins].mean()) if (~ins).any() else 0., float((x * y).mean())]
for g in range(len(st['rows']) // G, NG):
    t0 = time.time(); rng = np.random.default_rng(910000000 + 100000 * m + 1000 * g + 10 * ['uniform', 'half', 'quarter'].index(typ) + sum(map(ord, law))); data = []
    for _ in range(G):
        if law in stage2.LAWS: z = LL @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:].copy(); d[250:] += 1.; data.append((xg, d))
        else: data.append(Gn.draw(rng))
    TH = np.array([lm.fit(su, d, eta=2.0, cal=True)[0] for _, d in data]); B = np.mean([sf.unpack(t) @ sf.unpack(t).T for t in TH], 0); L = np.linalg.cholesky(B + 1e-10 * np.eye(3)); sh = np.r_[np.median(TH[:, 2:7], 0), [np.log(L[i, j]) if i == j else L[i, j] for (i, j) in sf.LI]]
    T1, info = joint.fit_scaled(rf, [D(d) for _, d in data], np.c_[TH[:, :2], np.tile(sh, (G, 1))])
    for (xg, d), tF, tS in zip(data, TH, T1):
        thJ, _ = sadf.fit(su, iJ, False, d=d[iJ], free=sadf.FREE((), False)); VJ = su.V(thJ, False)[np.ix_(iJ, iJ)]; eJ = (su.Cg(thJ)[:, iJ] @ np.linalg.solve(VJ, d[iJ]) - xg) @ su.H; rJx = []
        for q in range(m): kp = np.delete(np.arange(m), q); x = ss.fitJ(DJ[np.ix_(kp, kp)], d[iJ][kp], thJ[[0, 1, 9]]); Q = np.linalg.inv(ss.VJfun(DJ, x)[0]); rJx.append(float((Q @ d[iJ])[q] / Q[q, q]))
        eF, eS = (pred(tF, d) - xg) @ su.H, (pred(tS, d) - xg) @ su.H; st['rows'].append(dict(a=mom(eJ, eJ), b=mom(eF, eF), bs=mom(eS, eS), cs=mom(eJ, eS), rJx=rJx, rFs=(d[-m:] - loo(sf.V(su, tS), d, m)[0]).tolist()))
    json.dump(st, open(out, 'w')); q = lambda k, i: np.mean([r[k][i] for r in st['rows'][-G:]]); print(typ, law, m, g, f'{time.time()-t0:.0f}s', info['success'], 'Fs/J in %.2f out %.2f all %.2f' % tuple(q('bs', i) / q('a', i) for i in range(3)), flush=True)
