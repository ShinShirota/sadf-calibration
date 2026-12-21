# SADF stage 20-21 note (17 December 2026)

## Stage 20: coverage of predictive intervals, new basic form (J + Fs), 73 days
Nominal 90% (95%). J: plug-in; Fs: plug-in; "+L": parameter uncertainty by Laplace (J: all parameters; Fs: (log alpha_t, log r_X,t) only).

| Region | Stations | J | Fs | Fs+L | mixture | mixture+L |
|---|---|---|---|---|---|---|
| AL | 5   | 71.3 | 81.9 (87.9) | 82.8 (88.9) | 83.3 (89.7) | 85.5 (91.7) |
| AL | 8   | 77.5 | 85.0 (90.4) | 85.8 (91.0) | 89.2 (93.7) | 92.4 (97.6) |
| AL | all | 82.1 | 86.5 (92.6) | 87.1 (92.7) | 91.0 (95.4) | 94.0 (98.0) |
| CO | 5   | 71.6 | 84.6 (90.5) | 85.5 (90.7) | 84.8 (90.6) | 85.9 (91.7) |
| CO | 8   | 76.1 | 83.9 (90.2) | 84.6 (90.6) | 85.1 (90.9) | 86.3 (91.6) |
| CO | all | 83.3 | 86.4 (91.2) | 86.4 (91.2) | 90.2 (94.9) | 91.4 (96.2) |

- With all stations the mixture is close to nominal (90.2-91.0 plug-in); with Laplace it over-covers in AL (94.0).
- With 5 or 8 stations coverage stays 4-5 points short (AL 5, CO 5, CO 8). The per-day Laplace for Fs adds under 1 point: the missing part is the uncertainty of the shared (r_b, tau, B), not of (alpha_t, r_X,t).

## Stage 21: simulations in the layout of the paper (2 point sources, 1 areal source, 20 calibration points; offsets integrated), structure shared over T replicates, joint ML, common kernel
### No calibration data (sources only); predictor with alpha' = alpha_max
MSE relative to the oracle that knows all parameters but has no calibration data. "rescaled": after the best scalar multiple (amplitude removed).

| Model | true alpha_max | T=1 median [range] | T=5 | T=20 | MSE ratio T=1 / 5 / 20 / 100 | rescaled T=1 / 5 / 20 / 100 |
|---|---|---|---|---|---|---|
| L1  | 1.12 | 1.01 [0.35, 2.00] | 1.04 | 1.07 | 1.73 / 1.17 / 1.11 / 1.07 | 1.54 / 1.08 / 1.03 / 1.00 |
| L2b | 1.22 | 0.84 [0.00, 2.47] | 1.13 | 1.22 | 1.84 / 1.19 / 1.16 / 1.14 | 1.38 / 1.05 / 1.02 / 1.00 |
| L4  | 1.42 | 0.91 [0.00, 2.53] | 1.45 | 1.41 | 1.56 / 1.31 / 1.29 / 1.29 | 1.26 / 1.02 / 1.02 / 1.01 |
| L5  | 1.47 | 1.28 [0.00, 5.04] | 1.39 | 1.41 | 1.89 / 1.48 / 1.46 / 1.45 | 1.25 / 1.02 / 1.00 / 1.00 |
| L6  | 1.47 | 1.03 [0.00, 2.42] | 1.33 | 1.36 | 1.70 / 1.42 / 1.39 / 1.40 | 1.20 / 1.01 / 0.99 / 1.00 |
| L3b | 1.79 | 1.34 [0.00, 4.96] | 1.71 | 1.79 | 1.78 / 1.68 / 1.66 / 1.63 | 1.12 / 1.02 / 1.00 / 1.01 |

(true alpha = 1 in all models; groups: 30 at T=1, 20 at T=5, 5 at T=20, 1 at T=100.)
- T=1: alpha_max is not usable (range from 0 to 5). T=5: within about 10% of its limit. The upper end of the interval is estimated, the amplitude is not: the MSE ratio stays at alpha_max-dependent levels (1.07-1.63 at T=100), while the rescaled ratio goes to 1.00-1.01. This is the statement "pattern identified, amplitude not" in the layout of the paper, with an areal source.

### Is J calibration data? LR test of "row J of G-tilde constant" (chi^2_3), 50 groups, same data for T=5 and T=20
| Model | truth | true d_J | reject T=5 | reject T=20 | median d_J-hat T=20 | alpha under H0 (T=20) |
|---|---|---|---|---|---|---|
| L1  | J is calibration data | 0 | 0.10 | 0.06 | 0.019 | 1.00 |
| L4  | J is calibration data | 0 | 0.12 | 0.14 | 0.017 | 1.02 |
| L6  | J is calibration data | 0 | 0.00 | 0.10 | 0.014 | 1.00 |
| L4J | J bias var 0.25, correlated with sources | 0.008 | 0.14 | 0.18 | 0.031 | 1.23 |
| L6J | J bias var 0.25, correlated with sources | 0.037 | 0.24 | 0.56 | 0.047 | 1.24 |
| L6Ji | J bias var 0.25, independent | 0.086 | 0.38 | 0.88 | 0.106 | 1.09 |

- Size at nominal 5%: 0.06-0.14 at T=20 (SE about 0.04 with 50 groups): somewhat liberal with 20 points for J. A parametric bootstrap for the null distribution is the safe choice in the paper.
- Power depends on d_J = G_JJ - alpha_max, not on the bias variance of J itself: in L4J the bias of J is 0.25 in variance but lies almost in the span common to the sources (d_J = 0.008), and the test cannot see it (0.18), while alpha is overestimated by 23%. This is the untestable part (bias common to all data) appearing in a partial form.
- d_J-hat is biased upward at T=5 (medians 0.07-0.08 under H0), small at T=20 (0.014-0.019).
