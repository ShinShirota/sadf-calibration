# SADF stage 40 (20 December 2026): why the mean-plus-deviation predictor was worse in Colorado

Question (paper A, Section 7.6): the difference between products and stations persists over days (63-70% of its variance in Colorado), yet separating the 73-day mean from the deviations (stage 27) made the predictions worse there (combination 1.691 against 1.590 with all stations) while it helped in Alabama.

## Findings
1. Defect in stage 27 (missing.py). Station means were taken over the days on which a station reported, product means over all 73 days. One Colorado station reported on 35 of the 73 analysed days; its mean differed by -2.5 C from a 73-day mean (estimated from the products at the nearest cells), another by +0.7 C. Alabama: at most 0.4 C.
   The training data of four folds therefore contained a station whose mean was 2.5 C too low and whose deviations were 2.5 C too high. Corrected in persist2.py (station mean adjusted by the difference computed from the products).
   Colorado, all stations, after correction: Cal 1.742 (was 1.799; whole days 1.743), Full-S 1.687 (1.714; 1.638), combination 1.664 (1.691; 1.590). The defect explains about a quarter of the loss of the combination and all of the loss of the calibration data alone.
2. The persistent difference in Colorado is mostly elevation mismatch, which the model already handles on every day (share.py; 12 stations present on all days, nearest cells):
   persistent share of the product-minus-station difference: Colorado 0.69-0.72 (variance 12.7-14.6), after a daily regression on the elevation difference 0.19-0.25 (variance 4.1-4.3); mean absolute elevation difference 260-330 m.
   Alabama 0.16-0.28 (variance 1.1-2.0), after the regression 0.06-0.13; elevation differences 24-40 m.
   Consistent with this, the shared parameters hardly change when the means are removed (Colorado, all stations: station noise SD 0.95-1.06 with and 0.93-1.06 without the means; bias variances of ERA5 and ERA5-Land 2.2 and 1.9 in both; bias range 0.75 and 0.79).
   So after the mean term gamma_t e(s), little persistent bias is left in Colorado for the separation to exploit.
3. Where the remaining loss comes from (paired.py; all stations, corrected; differences in MSE from the whole-day combination, station-cluster bootstrap SE):
   combination with separation +0.242 [0.092];  same with one weight for the mean field from all residuals +0.154 [0.087];  whole-day station mean + day-to-day part of the separated predictor +0.110 [0.050].
   - The 73-day mean is a single field. It is fitted once (T = 1) and its weight comes from at most 16 leave-one-out residuals (weights by fold 0.32-1.00); the average of 73 daily predictions predicts the station mean better
     (RMS of the station-mean error, whole days / separated: Cal 0.714 / 0.773, Full-S 0.662 / 0.703, combination 0.658 / 0.751).
   - The day-to-day part is slightly worse (1.448 -> 1.485; +0.110 [0.050]), about two standard errors; no mechanism identified, and the fitted structure is the same. Alabama: -0.017 [0.011].
4. Why Alabama gains: there the calibration data alone predict the station mean much better than fusion (RMS 0.23 against 0.39), while fusion is better for the day-to-day part; the separation lets the two parts have different weights (0.25-0.41 on fusion for the mean, 0.63-0.76 for the deviations; one weight 0.46-0.60 without separation). In Colorado neither predictor is better for the mean (0.71 against 0.66), so different weights gain nothing.

## Added later on 20 December: all cases rerun with the correction; the day-to-day part
Combination with separation, RMSE (5 / 8 / all stations) and difference in MSE from the whole-day combination [SE]:
Alabama 0.962 / 0.882 / 0.741 (whole days 0.995 / 0.925 / 0.769): -0.064 [0.020], -0.077 [0.038], -0.043 [0.019].   Colorado 1.902 / 1.877 / 1.664 (1.830 / 1.808 / 1.590): +0.270 [0.200], +0.257 [0.124], +0.242 [0.092].
(First Alabama run of phase 2 for 8 stations used an incomplete phase 1; it was deleted and rerun.)
Day-to-day part of Full-S, all stations (daypart.py, daypart2.py). The whole-day prediction equals exactly (deviation prediction with the same parameters) + (the day's predictor applied to the 73-day mean field).
Colorado: whole days 1.498; deviations with parameters fitted to deviations 1.534; deviations with the whole-day parameters 1.495. Of the difference, about half comes from (alpha_t, r_X,t) and half from B (1.518 and 1.513-1.515 when one group is replaced); the noise SDs and r_b do not matter.
Alabama: 0.736; 0.714; 0.736. There the parameters fitted to deviations predict better.
So the day-to-day difference is one of parameter estimation, in opposite directions in the two regions, and not of information.

## Status
All six cases are corrected (c1_*.json, c2_*.json here) and the paragraph in Section 7.6 of the draft has been rewritten (draft of 20 December (d)).
