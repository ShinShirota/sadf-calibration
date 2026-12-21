# SADF stage 29 (19 December 2026): a predictor that hedges between the two readings of a deviation

## Derivation (common kernel, K+1 data sets, G~ = B~ + alpha 11' identified, V = Cov(D))
Target with a share pi in [0,1] of the J-specific field counted as truth: T_pi = X + pi u_J.
Cov(T_pi(g), D_{l,i}) = (alpha + pi B~_{Jl}) kbar(g, A_{l,i}) = ((1 - pi) alpha + pi G~_{Jl}) kbar(g, A_{l,i}).
Two identified predictors of the centred field:  P_1 = H sum_l kbar(g, A_l) V^{-1} D,   P_J = H sum_l G~_{Jl} kbar(g, A_l) V^{-1} D.
Best linear predictor:  Z*(pi, alpha) = pi P_J + (1 - pi) alpha P_1.     pi = 1: P_J (no amplitude ambiguity);  pi = 0: alpha P_1 (P_U = alpha_max P_1 at the upper end).
If J satisfies the calibration restriction (row J of G~ constant = alpha_max), P_J = alpha_max P_1 = P_U and the family collapses.
Regret of a predictor p P_J + a P_1 at (pi, alpha):  E|| (p - pi) P_J + (a - (1 - pi) alpha) P_1 ||^2, a quadratic form with the identified matrix M = E[(P_J, P_1)'(P_J, P_1)].
Set of states: {(pi, a): 0 <= pi <= 1, (1 - pi) alpha_L <= a <= (1 - pi) alpha_max} (alpha_L from Proposition 3 or 0): a triangle with vertices P_J, alpha_L P_1, alpha_max P_1.
Minimax regret = Chebyshev centre of the triangle in the M-metric. If alpha_L is close to alpha_max: midpoint (P_J + P_U)/2, worst regret Delta^2/4, Delta^2 = E||P_J - P_U||^2 (identified);
choosing the wrong one of the two costs Delta^2. Delta^2 is the identified "cost of the wrong reading" in units of mean squared error.

## Check (hedge_sim.py; layout of the paper, m = 20, T = 20, 15 groups; summary.txt)
- Delta^2 computed from the fit agrees with the empirical E||P_J - P_U||^2 (e.g. 0.345 vs 0.337; 0.416 vs 0.407).
- Excess of the hedge over the right predictor: reading 2 (part of the truth) equals Delta^2/4 (0.081 vs 0.086; 0.106 vs 0.104); reading 1 smaller (P_U is not exactly optimal there since alpha_max > alpha).
- P_J is within 1-2% of the oracle under reading 2 and better than Full from the restricted fit (1.02 vs 1.16; 1.02 vs 1.28 at v = 1).
- Worst case over the two readings, MSE/oracle at v = 1: G5 hedge 1.51 (Full 1.80, P_U 2.00, P_J 2.50); G1 hedge 1.92 (Full 2.90, P_U 2.44, P_J 4.56).

## Not done
Estimation error of G~ in the regret; the triangle with alpha_L < alpha_max; levels (P_U has no level); separate ranges; real data.
