"""SADF_stage46: summary of j_*.json (joint estimate against the two-step approximation), quoted in Appendix B."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, numpy as np
for l, n in zip(['L1', 'L2b', 'L4', 'L5', 'L6', 'L3b'], range(1, 7)):
    R = json.load(open(f'j_{l}.json')); a = np.concatenate([r['two'] for r in R]); b = np.concatenate([r['joint'] for r in R]); full = np.mean([q['b'] for q in json.load(open(f'{ROOT}stage19/s20_{l}.json'))['rows']])
    print(f'BC{n}: MSE Full {full:.4f}, two-step {a.mean():.4f} ({100*(1-a.mean()/full):.1f}% below Full), joint {b.mean():.4f} ({100*(1-b.mean()/full):.1f}%); joint below two-step by {100*(1-b.mean()/a.mean()):.1f}%, better in {100*np.mean(b<a):.0f}% of data sets')
