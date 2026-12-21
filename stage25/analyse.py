"""SADF_stage25: identified quantities from the common-kernel fits (unrestricted H1: stations as 4th source; restricted H0: stations as calibration data)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np
sys.path.insert(0, ROOT + 'app_alabama'); import realfit as rf
for tag in ('AL', 'CO'):
    try: h1 = json.load(open(f'{tag}_a1_all_H1.json')); h0 = json.load(open(f'{tag}_a1_all_H0.json'))
    except FileNotFoundError: continue
    T = len(h1['days']); x1 = np.array(h1['x']); x0 = np.array(h0['x']); a1 = np.exp(x1[:T]); a0 = np.exp(x0[:T])
    B = rf.Bhat(np.r_[x1[0], x1[T], x1[T], x1[T + 1:]], 4, False); one = np.ones(4)
    amax = np.array([1 / (one @ np.linalg.solve(B + a * np.outer(one, one), one)) for a in a1]); dstar = amax - a1; G = B + a1.min() * np.outer(one, one); am0 = 1 / (one @ np.linalg.solve(G, one)); d = np.diag(G) - am0
    sd = np.sqrt(np.diag(B)); C = B / np.outer(sd, sd); lo = amax - amax.min()
    print(f"== {tag}: nll H0 {h0['fun']:.1f} (conv {h0['converged']}, nfev {h0['nfev']}), H1 {h1['fun']:.1f} (conv {h1['converged']}, nfev {h1['nfev']}), LR {2*(h0['fun']-h1['fun']):.1f} (3 df); stage-14 fits with separate ranges: " + ', '.join(f"{m} {json.load(open(f'{ROOT}stage14/{tag}_a1_all_{m}.json'))['fun']:.1f}" for m in ('H0', 'H1')))
    print(f"   r: H0 {np.exp(x0[T]):.2f}, H1 {np.exp(x1[T]):.2f} (x100 km); tau H1 {np.round(np.exp(x1[T+1:T+5]),2)}; tau_J H0 {np.exp(x0[T+4]):.2f}")
    print(f"   delta~* spread over days (should be constant): {dstar.min():.3f}..{dstar.max():.3f}; d_k (ERA5, ERA5-Land, MERRA-2, stations) = {np.round(d,3)}; contrasts: var(u1-u2) {B[0,0]+B[1,1]-2*B[0,1]:.3f}")
    print(f"   alpha_max,t: min {amax.min():.2f}, median {np.median(amax):.2f}, max {amax.max():.2f}; d_J / median alpha_max = {d[3]/np.median(amax):.3f}; d_J / (alpha_max + d_J) at median = {d[3]/(np.median(amax)+d[3]):.3f}")
    print(f"   interval of Prop. 3 for alpha_t: ({'alpha_max,t - min_s alpha_max,s'}, alpha_max,t]; relative width min/alpha_max,t: median {np.median(amax.min()/amax):.2f}, share of days with width < 25%: {np.mean(amax.min()/amax < .25):.2f}")
    print(f"   restricted alpha_t / alpha_max,t: median {np.median(a0/amax):.2f} (IQR {np.percentile(a0/amax,25):.2f}-{np.percentile(a0/amax,75):.2f}); restricted alpha_t - alpha_max,t: median {np.median(a0-amax):+.2f}")
    json.dump({'tag': tag, 'amax': amax.tolist(), 'alpha_H0': a0.tolist(), 'd': d.tolist(), 'B': B.tolist(), 'LR': 2 * (h0['fun'] - h1['fun'])}, open(f'ident_{tag}.json', 'w'))
