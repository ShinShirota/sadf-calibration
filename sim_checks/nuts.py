"""Full posterior (NumPyro NUTS) of the model with unrestricted B and calibration data, compared with the MAP plug-in predictor.
prior: log sqrt(alpha)~N(0,.8^2), log rX, log rb ~ N(log .3,.7^2), sd of B s_k~half-t3(1), correlation R~LKJ(2), log tau_k, log tau_J ~ N(log .3,.8^2).
The prior variance 4 of the means is integrated out. Point prediction is E[m_theta | Y,J] (mean of the conditional means over 200 posterior draws)."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import sys as _sys; _sys.path.insert(0, ROOT + 'sim_core')
import os, sys, json, time
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=2')
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import sadf, sadf_lmc as lm, stage2
S3 = np.sqrt(3.)
def setup_arrays(su):
    m = su.m; nl = 650 + m; n = su.n
    A = np.zeros((n, nl)); A[:200, :200] = np.eye(200)
    for c in range(50): A[200 + c, 200 + 9 * c:200 + 9 * c + 9] = 1 / 9
    A[250:, 650:] = np.eye(m)
    src_l = np.r_[[0] * 100, [1] * 100, [2] * 450, [3] * m]; src_o = np.r_[[0] * 100, [1] * 100, [2] * 50, [3] * m]
    Mmean = 4.0 + 4.0 * (src_o[:, None] == src_o[None, :])
    return dict(A=jnp.asarray(A), D=jnp.asarray(su.D), src_l=jnp.asarray(src_l), src_o=jnp.asarray(src_o), Mmean=jnp.asarray(Mmean))
def mat(D, r): z = S3 * D / r; return (1 + z) * jnp.exp(-z)
def agg(Vl):
    """A Vl A' without dense A: latent order = 200 points, 450 quad (50 cells x 9), m judge points."""
    P = jnp.r_[jnp.arange(200), jnp.arange(650, Vl.shape[0])]; Q = jnp.arange(200, 650)
    Vpp = Vl[P][:, P]; Vpq = Vl[P][:, Q].reshape(P.shape[0], 50, 9).mean(-1); Vqq = Vl[Q][:, Q].reshape(50, 9, 50, 9).mean((1, 3))
    top = jnp.concatenate([Vpp[:200, :200], Vpq[:200], Vpp[:200, 200:]], 1)
    mid = jnp.concatenate([Vpq[:200].T, Vqq, Vpq[200:].T], 1)
    bot = jnp.concatenate([Vpp[200:, :200], Vpq[200:], Vpp[200:, 200:]], 1)
    return jnp.concatenate([top, mid, bot], 0)
def model(d, A, D, src_l, src_o, Mmean):
    za = numpyro.sample('za', dist.Normal(0, .8)); alpha = numpyro.deterministic('alpha', jnp.exp(2 * za))
    rX = numpyro.sample('rX', dist.LogNormal(jnp.log(.3), .7)); rb = numpyro.sample('rb', dist.LogNormal(jnp.log(.3), .7))
    s = numpyro.sample('s', dist.FoldedDistribution(dist.StudentT(3., 0., 1.)).expand([3]).to_event(1))
    Lr = numpyro.sample('Lr', dist.LKJCholesky(3, 2.))
    tau = numpyro.sample('tau', dist.LogNormal(jnp.log(.3), .8).expand([4]).to_event(1))
    Ls = s[:, None] * Lr; B = Ls @ Ls.T; numpyro.deterministic('B', B)
    B4 = jnp.zeros((4, 4)).at[:3, :3].set(B)
    Vl = alpha * mat(D, rX) + B4[src_l][:, src_l] * mat(D, rb)
    V = agg(Vl) + Mmean + jnp.diag(tau[src_o] ** 2)
    numpyro.sample('y', dist.MultivariateNormal(jnp.zeros(d.shape[0]), covariance_matrix=V), obs=d)
def post_pred(su, smp, d, ndraw=200):
    """E[m_theta|D] with m_theta = Cg Sigma^{-1} d over thinned draws (numpy)."""
    A = np.zeros((su.n, 650 + su.m)); A[:200, :200] = np.eye(200)
    for c in range(50): A[200 + c, 200 + 9 * c:200 + 9 * c + 9] = 1 / 9
    A[250:, 650:] = np.eye(su.m)
    src_l = np.r_[[0] * 100, [1] * 100, [2] * 450, [3] * su.m]; src_o = np.r_[[0] * 100, [1] * 100, [2] * 50, [3] * su.m]
    Mmean = 4.0 + 4.0 * (src_o[:, None] == src_o[None, :]); Dl = su.D
    tot = len(smp['rX']); idx = np.linspace(0, tot - 1, ndraw).astype(int); preds = []
    zq = lambda D, r: (1 + S3 * D / r) * np.exp(-S3 * D / r)
    for i in idx:
        a, rX, rb, B, tau = float(smp['alpha'][i]), float(smp['rX'][i]), float(smp['rb'][i]), np.asarray(smp['B'][i]), np.asarray(smp['tau'][i])
        B4 = np.zeros((4, 4)); B4[:3, :3] = B
        Vl = a * zq(Dl, rX) + B4[src_l][:, src_l] * zq(Dl, rb); V = A @ Vl @ A.T + Mmean + np.diag(tau[src_o] ** 2)
        Cg = a * su.kg(rX) + 4.0
        preds.append(Cg @ np.linalg.solve(V, d))
    return np.mean(preds, 0)
def run_one(law, rep, m=20, dseed=1, warm=400, samp=400):
    su = sadf.Setup(dseed, m); B0, rb0 = stage2.LAWS[law]; V0, Cg0, Cgg = su.V0(B0, rb=rb0)
    ST = np.block([[Cgg, Cg0], [Cg0.T, V0]]); L = np.linalg.cholesky(ST + 1e-8 * np.eye(len(ST)))
    rng = np.random.default_rng(777000 + 100 * list(stage2.LAWS).index(law) + rep); z = L @ rng.standard_normal(len(ST)); xg, d = z[:121], z[121:]; d[250:] += 1.0
    err = lambda p: float((((p - xg) @ su.H) ** 2).mean()); out = {'law': law, 'rep': rep}
    t = time.time(); th, i = lm.fit(su, d, eta=2.0, cal=True); out['MAP'] = err(lm.predict(su, th, i, d)); out['t_MAP'] = round(time.time() - t, 1)
    i3 = su.idx((0, 1, 2)); th1, _ = sadf.fit(su, i3, False, d=d, free=sadf.FREE((0, 1, 2), False)); out['M1'] = err(sadf.predict(su, th1, i3, False, d)[0])
    out['oracle'] = err(np.linalg.solve(V0, Cg0.T).T @ d)
    ar = setup_arrays(su); t = time.time()
    mc = MCMC(NUTS(model, target_accept_prob=.9, dense_mass=True, max_tree_depth=8), num_warmup=warm, num_samples=samp, num_chains=2, chain_method='parallel', progress_bar=False)
    mc.run(jax.random.PRNGKey(rep + 31 * list(stage2.LAWS).index(law)), jnp.asarray(d), ar['A'], ar['D'], ar['src_l'], ar['src_o'], ar['Mmean'])
    smp = {k: np.asarray(v) for k, v in mc.get_samples().items()}; out['t_NUTS'] = round(time.time() - t, 1)
    ext = mc.get_extra_fields(); out['divergences'] = int(np.asarray(ext['diverging']).sum())
    import numpyro.diagnostics as nd
    gs = mc.get_samples(group_by_chain=True); summ = {}
    for k in ['alpha', 'rX', 'rb', 'tau', 'B']:
        x = np.asarray(gs[k]).reshape(2, samp, -1)
        summ[k] = {'rhat_max': float(np.max(nd.split_gelman_rubin(x))), 'ess_min': float(np.min(nd.effective_sample_size(x))), 'mean': np.round(x.mean((0, 1)), 3).tolist()}
    out['diag'] = summ; out['NUTS'] = err(post_pred(su, smp, d)); out['B_true'] = np.round(B0[:3, :3], 3).tolist()
    out['B_MAP'] = np.round(lm.Bhat(th), 3).tolist(); out['alpha_MAP'] = float(np.exp(th[0]))
    return out
if __name__ == '__main__':
    res = []; fn = sys.argv[1]; laws = sys.argv[2].split(','); reps = [int(x) for x in sys.argv[3].split(',')]
    warm, samp = int(sys.argv[4]), int(sys.argv[5])
    for law in laws:
        for r in reps:
            o = run_one(law, r, warm=warm, samp=samp); res.append(o); json.dump(res, open(fn, 'w'), indent=1)
            print(law, r, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k in ['MAP', 'NUTS', 'M1', 'oracle', 't_NUTS', 'divergences']},
                  'rhat', round(max(v['rhat_max'] for v in o['diag'].values()), 3), 'ess', round(min(v['ess_min'] for v in o['diag'].values())), flush=True)
