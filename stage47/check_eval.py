"""SADF_stage47: quantities of Section 7.2 with B_t = c_t B (chk_*.json): LR, d_J,t, share of the spatial variance of the stations, restricted against unrestricted amplitude, Delta^2 on the ERA5-Land cells."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, json, numpy as np
dd, tag = sys.argv[1:3]; sys.path[:0] = [dd]; sys.argv = ['x', dd, tag, 'H1', '1', '-']; sys.path.insert(0, ROOT + 'stage25'); import unres_real as ur
rf, cvday = ur.rf, ur.cvday; J = lambda s: json.load(open(f'{ROOT}stage47/chk_{tag}_{s}.json')); h0, h1, s0, s1 = J('H0com'), J('H1com'), J('H0sep'), J('H1sep'); days = h1['days']; T = len(days); one = np.ones(4); O = np.outer(one, one)
sh = np.array(h1['sh']); B = rf.Bhat(np.r_[0, 0, sh], 4, False); a, c = np.exp(h1['la']), np.exp(h1['lc']); r = np.exp(sh[0]); G = [ct * B + at * O for ct, at in zip(c, a)]; am = np.array([1 / (one @ np.linalg.solve(g, one)) for g in G]); d = np.array([np.diag(g) for g in G]) - am[:, None]
print(f"== {tag} LR common {2*(h0['f']-h1['f']):.0f} (const B {2*(h0['fun_constantB']-h1['fun_constantB']):.0f}); LR separate {2*(s0['f']-s1['f']):.0f} (const B {2*(s0['fun_constantB']-s1['fun_constantB']):.0f}); separate better than common by {h0['f']-s0['f']:.0f} (H0), {h1['f']-s1['f']:.0f} (H1)")
q = lambda x: f"{np.median(x):.2f} (IQR {np.percentile(x,25):.2f}-{np.percentile(x,75):.2f})"
print('   c_t 5-95%%: %.2f-%.2f, sd log c %.2f; common r %.2f' % (*np.percentile(c, [5, 95]), np.std(h1['lc']), r)); print('   d (ERA5, ERA5-Land, MERRA-2, stations) median over days', np.median(d, 0).round(3), '| alpha_max,t', q(am), '| d_J share', q(d[:, 3] / (d[:, 3] + am)), '| alpha H0/alpha_max', q(np.exp(h0['la']) / am))
ss = rf.Bhat(np.r_[0, 0, np.array(s1['shared'])], 4, False); sd = np.sqrt(np.diag(ss)); print('   separate ranges: station bias variance (at median c)', (ss[3, 3] * np.median(np.exp(s1['logc']))).round(2), 'correlations with products', (ss[3, :3] / sd[3] / sd[:3]).round(2), 'r_b %.2f' % np.exp(s1['shared'][0]))
D = ur.data(); ref, meta, P = cvday.load(); S3 = np.sqrt(3.); rows = []
for t, day in enumerate(days):
    dt = D[day]; st = sh.copy(); h = .5 * h1['lc'][t]
    for p, (i, j) in enumerate(rf.Lidx(4, False)): st[6 + p] = st[6 + p] + h if i == j else st[6 + p] * np.exp(h)
    V = rf.cov(dt, np.r_[h1['la'][t], sh[0], st], False); qq = P[(P['product'] == 'ERA5-Land') & (P.date == day)]; g = rf.proj(qq.lat.values, qq.lon.values); n = len(g); H = np.eye(n) - 1 / n
    z = S3 * np.sqrt(((g[:, None] - dt.lat_pts[None]) ** 2).sum(-1)) / r; Kp = ((1 + z) * np.exp(-z)) @ dt.A.T; Vi = np.linalg.inv(V); A1 = H @ Kp @ Vi; AJ = H @ (Kp * G[t][3, dt.src][None, :]) @ Vi; E = AJ - am[t] * A1
    rows.append(dict(delta2=float(np.trace(E @ V @ E.T) / n), varU=float(am[t] ** 2 * np.trace(A1 @ V @ A1.T) / n)))
R = lambda k: np.array([q_[k] for q_ in rows]); x = np.sqrt(R('delta2') / R('varU')); print(f"   Delta^2 mean {R('delta2').mean():.2f} (rms {np.sqrt(R('delta2').mean()):.2f}), var Z_U {R('varU').mean():.2f}, daily ratio median {np.median(x):.2f} (IQR {np.percentile(x,25):.2f}-{np.percentile(x,75):.2f})")
