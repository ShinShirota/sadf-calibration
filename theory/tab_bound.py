import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
o = json.load(open('oracle_numbers.json')); o2 = json.load(open('oracle_numbers2.json')); TS = ['1', '2', '5', '10', '20', '50']
lines = []; num = {}
for m in (10, 20, 50):
    ks = [k for k in o if k.endswith(f'_m{m}')]
    mx = [max(100 * o[k]['T'][T]['exR_rel'] for k in ks) for T in TS]; md = [np.median([100 * o[k]['T'][T]['exR_rel'] for k in ks]) for T in TS]
    lines.append(f"{m} & {len(ks)} & " + ' & '.join(f'{a:.1f} ({b:.1f})' for a, b in zip(mx, md)) + r' \\'); num[m] = {'max': mx, 'med': md, 'n': len(ks)}
open(ROOT + 'paper/tab/bound.tex', 'w').write("\\begin{tabular}{rrcccccc}\n\\toprule\n$m$ & settings & $T=1$ & 2 & 5 & 10 & 20 & 50 \\\\\n\\midrule\n" + '\n'.join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
print('\n'.join(lines))
ratio = {k: 50 * o[k]['T']['50']['exL'] / o2[k]['vg_over_D'] for k in o}; r20 = {k: 20 * o[k]['T']['20']['exL'] / o2[k]['vg_over_D'] for k in o}
inner = [k for k in o if 0.1 < o[k]['wL'] < 0.9]; edge = [k for k in o if k not in inner]
print('interior', len(inner), 'ratio T=50: min %.2f max %.2f | T=20: %.2f %.2f' % (min(ratio[k] for k in inner), max(ratio[k] for k in inner), min(r20[k] for k in inner), max(r20[k] for k in inner)))
print('edge', len(edge), 'ratio T=50: min %.2f max %.2f' % (min(ratio[k] for k in edge), max(ratio[k] for k in edge)))
bf = {k: o[k]['T']['50']['bound'] / o[k]['T']['50']['exL'] for k in o if o[k]['wL'] < 0.995}; print('bound/actual T=50 (excluding w*=1): min %.0f max %.0f' % (min(bf.values()), max(bf.values())))
bf1 = {k: o[k]['T']['1']['bound'] / o[k]['T']['1']['exL'] for k in o}; print('bound/actual T=1: min %.0f max %.0f' % (min(bf1.values()), max(bf1.values())))
print('all bounds hold:', all(o[k]['T'][T]['exL'] <= o[k]['T'][T]['bound'] for k in o for T in TS))
print('gap max %.2f%%' % max(100 * o2[k]['gap_rel'] for k in o), 'n settings', len(o))
num['inner'] = inner; json.dump(num, open('bound_numbers.json', 'w'), indent=1)
