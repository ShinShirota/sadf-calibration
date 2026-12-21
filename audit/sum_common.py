"""Match Common (M2) rows to the stage2 rows by oracle MSE (same seeds), and compare Diag (M1), Common (M2), Full (M4)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
LAB = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6'}; out = {}
src = {10: (['c_m10_d1.json'], ROOT + 'sim_core/s2_B_m10_d1.json'), 20: (['c_m20_d1a.json', 'c_m20_d1b.json'], ROOT + 'sim_core/s2_A_m20_d1.json'), 50: (['c_m50_d1.json'], ROOT + 'sim_core/s2_B_m50_d1.json')}
for m, (cf, sf) in src.items():
    C = {}; [C.update(json.load(open(f))['rows']) for f in cf]; S = json.load(open(sf))['rows']
    for L in LAB:
        s = {round(r['oracle'], 12): r for r in S[L]}; c = C[L]; hit = [(s[round(r['oracle'], 12)], r) for r in c if round(r['oracle'], 12) in s]
        assert len(hit) == len(c) == len(S[L]), (m, L, len(hit), len(c), len(S[L]))
        M1 = np.array([a['M1'] for a, b in hit]); M4 = np.array([a['M4'] for a, b in hit]); M2 = np.array([b['M2'] for a, b in hit]); O = np.array([a['oracle'] for a, b in hit])
        d = M4 - M2; fail = lambda x: 100 * np.mean(x > 2 * O)
        out[f'{L}_m{m}'] = dict(n=len(hit), M1=M1.mean(), M2=M2.mean(), M4=M4.mean(), oracle=O.mean(), d42=d.mean(), d42_se=d.std(ddof=1) / np.sqrt(len(d)), fail2=fail(M2), fail4=fail(M4), tJ2=float(np.median([b['tJ_M2'] for a, b in hit])))
        print(f"m={m:2d} {LAB[L]} n={len(hit)} /oracle: Diag {M1.mean()/O.mean():.2f} Common {M2.mean()/O.mean():.2f} Full {M4.mean()/O.mean():.2f} | Full-Common {d.mean():+.4f} ({out[f'{L}_m{m}']['d42_se']:.4f}) | >2x oracle %: Common {fail(M2):.1f} Full {fail(M4):.1f} | med tJ Common {out[f'{L}_m{m}']['tJ2']:.2f}")
json.dump(out, open('common_numbers.json', 'w'), indent=1)
