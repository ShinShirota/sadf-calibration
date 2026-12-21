"""Tables stack, harm (shared weights in the simulations) and real, sparse (application), from the saved summaries.
Run after sim_shared/sum_pool.py and, in each application folder, stack_variants.py and cmp_rk.py."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json
T = ROOT + 'paper/tab/'; P = json.load(open(ROOT + 'sim_shared/pool_numbers.json')); E = [r'\bottomrule', r'\end{tabular}']
# ---- stack.tex
G = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6'}
L = [r'\begin{tabular}{lccccccccc}', r'\toprule', r' & \multicolumn{3}{c}{$m=10$} & \multicolumn{3}{c}{$m=20$} & \multicolumn{3}{c}{$m=50$} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
     r'Model & Full & per set & shared & Full & per set & shared & Full & per set & shared \\', r'\midrule']
for k, g in G.items(): L.append(f'{g} & ' + ' & '.join(f"{P[f'{k}_m{m}'][c][0]:.2f}" for m in (10, 20, 50) for c in ('Full', 'mean/1', 'mean/20')) + r' \\')
open(T + 'stack.tex', 'w').write('\n'.join(L + E) + '\n')
# ---- harm.tex
H = {'H5': r'Multiplicative, $\lambda=0.3$', 'H2': r'Multiplicative, $\lambda=0.5$', 'H3': 'Bias SD varies in space', 'H4': 'Source-specific step', 'H6': 'Local bumps'}
L = [r'\begin{tabular}{lcccccc}', r'\toprule', r' & \multicolumn{3}{c}{$m=20$} & \multicolumn{3}{c}{$m=50$} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', r'Data generation model & Full & per set & shared & Full & per set & shared \\', r'\midrule']
for k, nm in H.items(): L.append(f'{nm} & ' + ' & '.join(f"{P[f'{k}_m{m}']['Full'][0]:.2f} & {P[f'{k}_m{m}']['mean/1'][0]:.2f} & {P[f'{k}_m{m}']['mean/20'][0]:.2f} [{P[f'{k}_m{m}']['mean/20'][1]:.2f}]" for m in (20, 50)) + r' \\')
open(T + 'harm.tex', 'w').write('\n'.join(L + E) + '\n')
# ---- application
N = {r: json.load(open(f'{ROOT}app_{r}/real_numbers.json')) for r in ('alabama', 'colorado')}; R = {r: json.load(open(f'{ROOT}app_{r}/rk_numbers.json')) for r in ('alabama', 'colorado')}
d = lambda o: f"${o['dcal']:+.3f}$ (${o['dcal_se']:.3f}$)"
rows = [('Calibration data only', 'N', '0|cal'), ('ERA5 + cal.', 'N', '0|ERA5 + cal'), ('ERA5-Land + cal.', 'N', '0|ERA5-Land + cal'), ('MERRA-2 + cal.', 'N', '0|MERRA-2 + cal'),
        ('Regression kriging, ERA5-Land', 'R', '0|RK-ERA5-Land'), ('Regression kriging, all three', 'R', '0|RK-all'), ('Diag', 'N', '0|Diag'), ('Full', 'N', '0|Full'), None,
        ('Combination, per day, densities', 'N', '0|dens/day'), ('Combination, per day', 'N', '0|mean/day'), ('Combination, shared over days', 'N', '0|mean/pooled')]
L = [r'\begin{tabular}{lcccc}', r'\toprule', r' & \multicolumn{2}{c}{Alabama, 2022} & \multicolumn{2}{c}{Colorado Plateau, 2013} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
     r' & RMSE ($^\circ$C) & $\Delta$MSE & RMSE ($^\circ$C) & $\Delta$MSE \\', r'\midrule']
for r in rows:
    if r is None: L.append(r'\midrule'); continue
    nm, src, key = r; c = []
    for reg in ('alabama', 'colorado'):
        o = (N if src == 'N' else R)[reg][key]; c += [f"{o['rmse']:.3f}", '---' if key == '0|cal' else d(o)]
    L.append(f'{nm} & ' + ' & '.join(c) + r' \\')
open(T + 'real.tex', 'w').write('\n'.join(L + E) + '\n')
L = [r'\begin{tabular}{llcccccc}', r'\toprule', r' & Training & Cal.\ only & \multicolumn{5}{c}{$\Delta$MSE vs calibration data only} \\', r'\cmidrule(lr){4-8}', r'Region & stations & RMSE & RK & Diag & Full & per day & shared \\', r'\midrule']
for reg, nm in (('alabama', 'Alabama'), ('colorado', 'Colorado')):
    for k, lab in ((5, '5'), (8, '8'), (0, 'all')):
        n = N[reg]; L.append(f"{nm if k == 5 else ''} & {lab} & {n[f'{k}|cal']['rmse']:.3f} & {d(R[reg][f'{k}|RK-ERA5-Land'])} & " + ' & '.join(d(n[f'{k}|{c}']) for c in ('Diag', 'Full', 'mean/day', 'mean/pooled')) + r' \\')
    if reg == 'alabama': L.append(r'\midrule')
open(T + 'sparse.tex', 'w').write('\n'.join(L + E) + '\n')
