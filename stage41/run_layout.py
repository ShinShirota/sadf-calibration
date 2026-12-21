"""SADF_stage41: the simulation of Section 6.6 (shared structure and combination; stage19/shared_sim.py) repeated for other layouts (design seeds 2 and 3).
usage: python3 run_layout.py LAW reps m design_seed   -> s{m}_{LAW}_d{seed}.json in this folder. Skips if the file exists."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys, os, json, time, numpy as np
sys.path.insert(0, ROOT + 'stage19'); import shared_sim as ss
law, reps, m, dseed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); out = f'{ROOT}stage41/s{m}_{law}_d{dseed}.json'
if os.path.exists(out): sys.exit(0)
t0 = time.time(); rows = ss.run(law, reps, m, dseed); json.dump({'law': law, 'm': m, 'design_seed': dseed, 'rows': rows}, open(out, 'w'))
A = np.mean([r['a'] for r in rows]); print(law, m, dseed, len(rows), f'{time.time()-t0:.0f}s', '| Full/J %.3f  Fs/J %.3f' % (np.mean([r['b'] for r in rows]) / A, np.mean([r['bs'] for r in rows]) / A), flush=True)
