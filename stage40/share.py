"""SADF_stage40: share of the product-minus-station difference that persists over the 73 days, before and after a daily regression on the elevation difference (and a daily constant)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, os, numpy as np, pandas as pd
for tag, dd in (('AL', ROOT + 'app_alabama'), ('CO', ROOT + 'app_colorado')):
    os.chdir(dd); sys.path.insert(0, dd)
    for m in ('cvday', 'realfit'): sys.modules.pop(m, None)
    import cvday
    ref, meta, P = cvday.load(); R = ref[ref.date.isin(cvday.DAYS)]; out = []
    for nm in P['product'].unique():
        E = P[(P['product'] == nm) & P.date.isin(cvday.DAYS)]; cells = E.drop_duplicates(['lat', 'lon']); rows = []
        for s in meta.itertuples():
            c = cells.assign(d=(cells.lat - s.lat) ** 2 + (cells.lon - s.lon) ** 2).sort_values('d').iloc[0]; cell = E[(E.lat == c.lat) & (E.lon == c.lon)].set_index('date').tmax; st = R[R.id == s.id].set_index('date').tmax
            for d_ in st.index: rows.append(dict(id=s.id, date=d_, diff=cell[d_] - st[d_], de=(c.dem - s.elev_m) / 1000))
        D = pd.DataFrame(rows); full = D.groupby('id').date.count() == len(cvday.DAYS); D = D[D.id.map(full)]
        def share(v):
            v = v - v.groupby(D.date).transform('mean'); m = v.groupby(D.id).transform('mean'); return float((m ** 2).mean() / (v ** 2).mean()), float((v ** 2).mean())
        res = D.groupby('date', group_keys=False).apply(lambda g: g['diff'] - np.polyval(np.polyfit(g.de, g['diff'], 1), g.de))
        g1 = np.polyfit(D.de, D['diff'] - D['diff'].groupby(D.date).transform('mean'), 1)[0]
        a, b = share(D['diff']), share(res.reindex(D.index)); out.append((nm, a, b, D.de.abs().mean(), g1))
    print(tag, 'stations with all days:', int(full.sum()))
    for nm, a, b, de, g1 in out: print(f"   {nm:10s} persistent share {a[0]:.2f} (variance of difference {a[1]:.2f}) -> after daily regression on elevation difference {b[0]:.2f} ({b[1]:.2f}); mean |elevation difference| {de*1000:.0f} m; pooled slope {g1:.1f} C/km")
    sys.path.remove(dd)
