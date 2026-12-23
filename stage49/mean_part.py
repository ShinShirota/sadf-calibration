"""SADF_stage49: station means and deviations from them, whole-day predictions against the separation into mean and deviations (all training stations)."""
import re; s = open('alt_eval.py').read(); s = s.split("D = pd.DataFrame(rows)")[0]; s = s.replace("for k in (5, 8, 0):", "for k in (0,):").replace("mF[i] + dv, cdev=", "mF[i] + dv, mF=mF[i], mJ=mJ[i], mC=wm * mF[i] + (1 - wm) * mJ[i], dC=w * dv + (1 - w) * jd[i], dF=dv, dJ=jd[i], wm=wm, cdev=")
s += '''D = pd.DataFrame(rows); nd = D.id.map(D.id.value_counts()); D = D[nd == 73].copy() if FULL else D; print('stations', D.id.nunique()); g = D.groupby('id'); M = g.mean(); n = g.size(); r = lambda e, w=None: float(np.sqrt(np.average(np.square(e), weights=w)))
        print(tag, 'station mean (weighted by days): J whole-day %.2f Fs %.2f comb %.2f | mean field J %.2f F %.2f comb %.2f | w mean %.2f-%.2f' % (r(M.J - M.y, n), r(M.Fs - M.y, n), r(M.cFs - M.y, n), r(M.mJ - M.y, n), r(M.mF - M.y, n), r(M.mC - M.y, n), D.wm.min(), D.wm.max()))
        c = lambda q: D[q] - g[q].transform('mean'); yy = c('y'); print('   deviations: whole-day J %.3f Fs %.3f comb %.3f | separated J %.3f Fs %.3f comb %.3f' % tuple(r(c(q) - yy) for q in ('J', 'Fs', 'cFs', 'dJ', 'dF', 'dC')))
'''
FULL = True; exec(s)
