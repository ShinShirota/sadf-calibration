# SADF stage 42 (21 December 2026): larger simulations for Sections 6.3 and 6.5 of paper A

nocal_more.py: no calibration data, structure shared over T replicates (as stage 21, mode nocal), 2000 new draws per model: 300 groups for T = 1, 200 for T = 5, 100 for T = 20 (before: 30, 20, 5).
miscal_sim.py, readingb_sim.py: copies of stages 23 and 24 writing here, run with 60 groups of 20 replicates per row (before: 15).
tab42.py writes paper/tab/nocalT.tex and miscal.tex. In nocalT the ratios are now ratios of summed mean squared errors (before: means of per-group ratios), which matters only for T = 1.

Section 6.3: T = 1: alpha_max-hat 0 to 4.8, median 14-35% below the truth, rescaled error 1.06-1.56 times the oracle. T = 5: median within 5%, rescaled within 7% (within 3% except G1). T = 20: within 3% and 2%; error without rescaling 1.10-1.60.
Section 6.5 (ratios to the oracle; G5 / G1): deviation a bias of J, v = 1: restricted 1.87 / 2.84, combination 2.09 / 3.47, unrestricted 1.24 / 1.11; deviation part of the truth, v = 1: 1.15 / 1.24, 1.11 / 1.22, 1.95 / 2.33.
No conclusion changed; several quoted numbers moved in the second digit.
