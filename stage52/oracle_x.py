"""SADF_stage52: oracle error for the target X on the data of jfield_sim.py (no refitting). -> oracle_x.json"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import os; os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=1'
import sys, json, numpy as np
sys.path.insert(0, ROOT + 'stage21'); sys.path.insert(0, ROOT + 'sim_core')
import joint_sim as js, sadf, stage2
su, S3 = js.su, js.S3; Dc = su.D[650:, 650:]; Dgc = su.Dg[:, 650:]; kern = lambda D, r: (1 + S3 * D / r) * np.exp(-S3 * D / r); out = {}
for law in ('L6', 'L1'):
    for v in (0., .1, .25, .5, 1.):
        B0 = stage2.LAWS[law][0].copy(); B0[3, :] = B0[:, 3] = 0.; n = 1200
        xg, d, B0, V0, Cg0 = js.draws(law, n, 940000 + sum(map(ord, law)) + int(1000 * v), B0); H = su.H; Dall = np.block([[su.Dgg, Dgc], [Dgc.T, Dc]]); c = np.linalg.cholesky(v * kern(Dall, .3) + 1e-9 * np.eye(141)) @ np.random.default_rng(950000 + int(1000 * v)).standard_normal((141, n))
        d = d.copy(); d[250:] += c[121:]; V = V0.copy(); V[250:, 250:] += v * kern(Dc, .3); e = H @ (Cg0 @ np.linalg.solve(V, d) - xg); C1 = Cg0.copy(); C1[:, 250:] += v * kern(Dgc, .3); e2 = H @ (C1 @ np.linalg.solve(V, d) - xg - c[:121]); m = np.mean([r['oracle'] for r in json.load(open(f'{ROOT}stage52/jf_{law}_v{v}.json'))['rows']])
        assert abs((e2 ** 2).mean() - m) < 1e-8; out[f'{law}_{v}'] = float((e ** 2).mean())
json.dump(out, open(ROOT + 'stage52/oracle_x.json', 'w'), indent=1); print(out)
for l in ('L6', 'L1'):
    for v in ('0.0', '0.1', '0.25', '0.5', '1.0'):
        a = json.load(open(f'{ROOT}stage52/jf_{l}_v{v}.json'))['rows']; b = json.load(open(f'{ROOT}stage42/mc_{l}_v{v}_r0.0.json'))['rows']; m = lambda k: np.mean([r[k] for r in a]) / out[f'{l}_{v}']; q = lambda k: np.mean([r[k] for r in b]) / np.mean([r['oracle'] for r in b]); print(l, v, 'here: full %.2f source %.2f jfield %.2f | Table 14: full %.2f source %.2f' % (m('full_X'), m('nocal_X'), m('jfield_X'), q('full'), q('nocal')))
