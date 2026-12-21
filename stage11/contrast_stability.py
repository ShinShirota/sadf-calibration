"""What is observable about the biases without any calibration assumption: differences between products, Y_k - Y_l = (u_k - u_l) + noise.
Evaluated at the reference-station locations (nearest cell of each product; station observations are NOT used), daily mean over locations removed.
Reports the spatial SD of each difference by season, and the share of its variance that is persistent over days."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np, pandas as pd
out = {}
for reg, dd, yr in [('AL', ROOT + 'app_alabama/', 2022), ('CO', ROOT + 'app_colorado/', 2013)]:
    meta = pd.read_csv(dd + f'data/ref_{yr}.csv'); P = pd.concat([pd.read_csv(dd + f'data/era5_daily_{yr}.csv'), pd.read_csv(dd + f'data/merra2_daily_{yr}.csv')]); W = {}
    for nm, g in P.groupby('product'):
        cells = g[['lat', 'lon']].drop_duplicates().values; cols = {}
        for st in meta.itertuples():
            j = np.argmin((cells[:, 0] - st.lat) ** 2 + ((cells[:, 1] - st.lon) * np.cos(np.radians(st.lat))) ** 2); cols[st.id] = g[(g.lat == cells[j, 0]) & (g.lon == cells[j, 1])].set_index('date').tmax
        W[nm] = pd.DataFrame(cols)
    names = sorted(W); print(f'\n== {reg}: {len(meta)} locations, {len(W[names[0]])} days'); out[reg] = {}
    for a in range(3):
        for b in range(a + 1, 3):
            D = (W[names[a]] - W[names[b]]).dropna(); D = D.sub(D.mean(1), axis=0); mon = pd.to_datetime(D.index).month
            sea = np.select([np.isin(mon, (12, 1, 2)), np.isin(mon, (3, 4, 5)), np.isin(mon, (6, 7, 8))], ['DJF', 'MAM', 'JJA'], 'SON'); sd = D.std(1)
            mu = D.mean(0); within = (D - mu).values.var(); between = max(mu.var() - within / len(D), 0); s = {k: float(sd[sea == k].median()) for k in ('DJF', 'MAM', 'JJA', 'SON')}
            out[reg][f'{names[a]} - {names[b]}'] = dict(season=s, persist_sd=float(np.sqrt(between)), daily_sd=float(np.sqrt(within)), share=float(between / (between + within)), iqr=[float(sd.quantile(.25)), float(sd.quantile(.75))])
            print(f"  {names[a]:9s} - {names[b]:9s}: spatial SD by season DJF {s['DJF']:.2f} MAM {s['MAM']:.2f} JJA {s['JJA']:.2f} SON {s['SON']:.2f} (IQR over days {sd.quantile(.25):.2f}-{sd.quantile(.75):.2f}) | persistent SD {np.sqrt(between):.2f}, day-to-day SD {np.sqrt(within):.2f}, persistent share {between/(between+within):.2f}")
json.dump(out, open('contrast_stability.json', 'w'), indent=1)
