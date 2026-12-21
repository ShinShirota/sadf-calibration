# SADF stage 43 (21 December 2026): predictive intervals rescaled with leave-one-out residuals; continued joint fits

## Intervals (recal.py, tab_cov.py)
Plug-in mixture intervals were 5-7 points short of nominal 90% with 5 stations. Three corrections were compared on the 73 days (coverage of 90% intervals, 5 / 8 / all stations):
- plug-in mixture:                         AL 83.3 / 89.2 / 91.0   CO 84.8 / 85.1 / 90.2
- Laplace for per-day parameters (stage 20): AL 85.5 / 92.4 / 94.0   CO 85.9 / 86.3 / 91.4
- each SD multiplied by the root mean square of its standardised leave-one-out residuals: AL 88.5 / 91.9 / 92.9   CO 91.9 / 92.3 / 94.9 (over-covers: the mixture is wider than its parts)
- two factors (c_J, c_F) maximising the leave-one-out log score of the mixture, per fold, shared over days: AL 86.9 / 88.9 / 88.3   CO 90.2 / 89.9 / 89.6;  95%: 92.7 / 93.7 / 94.0 and 94.5 / 93.5 / 94.5
The last is adopted in the draft (last column of Table coverage). Factors 0.8-1.5. Widths: +19% and +24% for CO with 5 and 8 stations, within 11% elsewhere. Only training stations enter.

## Joint fits of Section 7.5 continued (stage14/caltest_real.py, stage25/unres_real.py; both resume from the stored state)
Separate ranges: AL H0 -5153.255 (863 evaluations), H1 -5263.957 (converged); CO H0 5546.238 (1615), H1 5408.947 (773). LR 221.4 and 274.6 (before 203 and 280).
Common kernel: AL H0 -4711.597, H1 -4796.210; CO H0 6031.665, H1 5920.451. LR 169.2 and 222.4 (unchanged to the digit quoted, 170 -> 169).
Last rounds changed the objective by less than 0.3. Station bias variance 0.47 (AL), 2.46 (CO); correlations with product biases -0.39 to -0.09 and 0.10 to 0.40; restricted alpha_t a median of 5% and 9% below alpha_max,t.
