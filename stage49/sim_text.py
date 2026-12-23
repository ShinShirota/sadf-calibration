"""SADF_stage49: numbers quoted in Section 6.6 and Appendix B (stage48 results)."""
import json, numpy as np
O = json.load(open('../stage48/layout_numbers.json')); 
for nm, f in (('layout 1', lambda k: k.endswith('d1')), ('layouts 2-3', lambda k: not k.endswith('d1'))):
    q = {k: o for k, o in O.items() if f(k)}; g = {k: 100 * (1 - o['Fs'] / o['F']) for k, o in q.items()}; print(nm, len(q), 'gain %.1f to %.1f' % (min(g.values()), max(g.values())), 'negative:', {k: round(v, 1) for k, v in g.items() if v < 0}, 'second smallest', sorted(g.values())[:3]); print('  wins %.2f-%.2f' % (min(o['wins'] for o in q.values()), max(o['wins'] for o in q.values())), 'C-best max %.4f' % max(o['C'] - o['best'] for o in q.values()), 'C-min(Fs,1) max %.4f' % max(o['C'] - min(o['Fs'], 1) for o in q.values()))
    print('  lambda .3', {k: (round(o['F'], 3), round(o['Fs'], 3), round(o['C'], 3), round(o['w'], 2)) for k, o in q.items() if k.startswith('H5')}, '\n  lambda .5', {k: (round(o['Fs'], 3), round(o['C'], 3)) for k, o in q.items() if k.startswith('H2')}); print('  biggest', sorted(g.items(), key=lambda z: -z[1])[:3])
S = json.load(open('../stage48/shared_sim_numbers.json')); print('C+Fs vs C+F, worse in', {k: round(o['comb_new'] - o['comb_paper'], 4) for k, o in S.items() if o['comb_new'] > o['comb_paper']}); print(S['L3b_m10'])
r = {}
for m in (10, 20, 50):
    for L in ('L1', 'L2b', 'L4', 'L5', 'L6', 'L3b', 'H5', 'H2', 'H3', 'H4', 'H6'):
        for d in (1, 2, 3):
            import glob, os
            fs = [f for f in (f'../stage48/s{m}_{L}_d{d}.json', f'../stage48/s{m}_{L}.json' if d == 1 else '') if f and os.path.exists(f)]
            if fs: R = json.load(open(fs[0]))['rows']; r[L, m, d] = np.mean([q['bs'] for q in R]) / np.mean([q['bs_two'] for q in R]) if 'bs_two' in R[0] else np.nan
x = 100 * (np.array(list(r.values())) - 1); print(len(x), 'final vs two-step: median %.1f%% range %.1f to %.1f, better in %d' % (np.median(x), min(x), max(x), (x < 0).sum())); 
for n, s in (('BC', [100 * (v - 1) for k, v in r.items() if k[0][0] == 'L']), ('outside', [100 * (v - 1) for k, v in r.items() if k[0][0] == 'H'])): print(n, len(s), 'median %.1f range %.1f to %.1f better %d' % (np.median(s), min(s), max(s), sum(np.array(s) < 0)))
print({k: round(100 * (v - 1), 1) for k, v in r.items() if k[0][0] == 'H'})
