# SADF stage 23 (18 December 2026): a data set with its own spatial bias used as calibration data
Script: miscal_sim.py (uses stage21/joint_sim.py). Layout of the paper, m = 20 points of J, T = 20 replicates per group, 15 groups per setting, bias structure shared (joint ML, common kernel).
J has a bias field with variance v (latent variance 1) and correlation rho with each source bias. All errors are against the true centred latent field on the grid.
Predictors: cal = J alone; full = fusion with J as calibration data (shared structure); comb = cal + full with shared weight (exact LOO for cal, plug-in for full, scored on J); nocal = J as 4th source with unrestricted bias covariance, alpha' = alpha_max; oracle = true covariance.
See summary.txt for the table (ratios of MSE to the oracle, weights, paired differences with SE over groups).
Main findings: (1) full degrades with v (G5: 1.02, 1.05, 1.16, 1.49, 1.92 x oracle for v = 0, 0.1, 0.25, 0.5, 1); (2) comb equals full up to v = 0.5 and is worse at v = 1, because the weight is scored against J; (3) nocal stays within 1.05-1.39 x oracle and is better than full from v = 0.25; at v = 0 it costs 4-9%.
Not done: G1 with rho = 0.6 (covariance not positive semidefinite); two-step Full-S; per-replicate Full; other m and T.
