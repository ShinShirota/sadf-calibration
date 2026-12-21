import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, os, numpy as np, pandas as pd
for tag, dd in (('AL', ROOT + 'app_alabama'), ('CO', ROOT + 'app_colorado')):
    os.chdir(dd); sys.path.insert(0, dd)
    for m in ('cvday', 'realfit'): sys.modules.pop(m, None)
    import cvday
    ref, meta, P = cvday.load(); R = ref[ref.date.isin(cvday.DAYS)]; n = R.groupby('id').tmax.count()
    E = P[(P['product'] == P['product'].unique()[1]) & P.date.isin(cvday.DAYS)]; print(tag, 'products', P['product'].unique(), 'days', len(cvday.DAYS))
    rows = []
    for s in meta.itertuples():
        c = E.assign(d=(E.lat - s.lat) ** 2 + (E.lon - s.lon) ** 2); key = c.sort_values('d').iloc[0][['lat', 'lon']]; cell = c[(c.lat == key.lat) & (c.lon == key.lon)].set_index('date').tmax
        have = R[R.id == s.id].date; rows.append(dict(id=s.id, n=int(n.get(s.id, 0)), shift=float(cell.reindex(have).mean() - cell.mean())))
    D = pd.DataFrame(rows); print(D.round(2).to_string()); print('rms shift', round(float(np.sqrt((D['shift'] ** 2).mean())), 3), 'stations with all days', int((D.n == len(cvday.DAYS)).sum()))
    sys.path.remove(dd)
