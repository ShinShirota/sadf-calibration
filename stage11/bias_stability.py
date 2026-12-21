"""How stable is the bias structure over days in the application data?
(a) Per-day Full estimates (all training stations, fold 0..4): bias SDs and correlations by season.
(b) Product minus station at the stations (nearest cell): share of the variance that is persistent over days (station means) vs. day-to-day."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np, pandas as pd
out = {}
for reg, dd, yr in [('AL', ROOT + 'app_alabama/', 2022), ('CO', ROOT + 'app_colorado/', 2013)]:
    sys.path.insert(0, dd)
    for m in ('realfit', 'cvday'): sys.modules.pop(m, None)
    import realfit as rf
    R = [o for o in json.load(open(dd + 'cvday_2022.json')) if o['method'] == 'Full']; rows = []
    for o in R:
        th = np.array(o['theta']); B = rf.Bhat(th, 3, False); s = np.sqrt(np.diag(B)); C = B / np.outer(s, s)
        rows.append(dict(day=o['day'], month=int(o['day'][5:7]), alpha=np.exp(th[0]), rX=np.exp(th[1]), rb=np.exp(th[2]), s1=s[0], s2=s[1], s3=s[2], c12=C[0, 1], c13=C[0, 2], c23=C[1, 2], tJ=np.exp(th[6])))
    D = pd.DataFrame(rows).groupby('day').median(numeric_only=True).reset_index(); D['season'] = D.month.map(lambda m: 'DJF' if m in (12, 1, 2) else 'MAM' if m in (3, 4, 5) else 'JJA' if m in (6, 7, 8) else 'SON')
    print(f'\n== {reg}: per-day Full estimates (median over folds), {len(D)} days. Order of sources:', getattr(sys.modules['cvday'] if 'cvday' in sys.modules else __import__('cvday'), 'METHODS')['Full'][0])
    q = D.groupby('season')[['alpha', 's1', 's2', 's3', 'c12', 'c13', 'c23', 'tJ']].median().round(2); print(q.to_string())
    print('   all days: median and IQR'); print(D[['alpha', 's1', 's2', 's3', 'c12', 'c13', 'c23']].quantile([.25, .5, .75]).round(2).to_string())
    out[reg] = {'season': q.to_dict(), 'iqr': D[['alpha', 's1', 's2', 's3', 'c12', 'c13', 'c23']].quantile([.25, .5, .75]).to_dict()}
    # (b) persistence of product - station
    meta = pd.read_csv(dd + f'data/ref_{yr}.csv'); ref = pd.read_csv(dd + f'data/ref_daily_{yr}.csv'); P = pd.concat([pd.read_csv(dd + f'data/era5_daily_{yr}.csv'), pd.read_csv(dd + f'data/merra2_daily_{yr}.csv')])
    print('   product - station at the nearest cell (all days in the files):')
    for nm, g in P.groupby('product'):
        cells = g[['lat', 'lon']].drop_duplicates().values; recs = []
        for st in meta.itertuples():
            j = np.argmin((cells[:, 0] - st.lat) ** 2 + ((cells[:, 1] - st.lon) * np.cos(np.radians(st.lat))) ** 2); c = g[(g.lat == cells[j, 0]) & (g.lon == cells[j, 1])][['date', 'tmax']].merge(ref[ref.id == st.id][['date', 'tmax']], on='date', suffixes=('_p', '_s'))
            recs.append(pd.DataFrame({'id': st.id, 'date': c.date, 'd': c.tmax_p - c.tmax_s}))
        E = pd.concat(recs); E['d'] -= E.groupby('date').d.transform('mean')            # remove the daily offset common to all stations
        mu = E.groupby('id').d.mean(); within = (E.d - E.id.map(mu)).var(); between = mu.var(); n = E.groupby('id').d.count().mean()
        between_adj = max(between - within / n, 0); share = between_adj / (between_adj + within)
        print(f'     {nm:10s} SD of station means {np.sqrt(between_adj):.2f}, day-to-day SD {np.sqrt(within):.2f}, persistent share of variance {share:.2f}'); out[reg][nm] = dict(persist_sd=float(np.sqrt(between_adj)), daily_sd=float(np.sqrt(within)), share=float(share))
    sys.path.remove(dd)
json.dump(out, open('bias_stability.json', 'w'), indent=1, default=float)
