# SADF stage 41 (21 December 2026): Section 6.6 of paper A on two further layouts

The simulation of shared structure and combination (stage 19) used one layout (design seed 1). run_layout.py repeats all 28 settings for design seeds 2 and 3 (points of sources 1 and 2 and calibration points drawn anew; 100 data sets per setting, groups of 20 as replicates). sum_layout.py prints the three layouts side by side; layout_numbers.json holds the numbers; tab_layouts.py writes paper/tab/layouts.tex.

Layouts 2 and 3 (56 settings): Full-S better than Full in 56 of 56, by 2-24%; share of data sets with Full-S better 48-83%.
Combination with Full-S: at most 0.012 above the best fixed weight; never more than 0.01 above the better of Full-S and the calibration data alone.
lambda = 0.3: Full-S 1.19-1.48 times the calibration data alone, combination 0.94-0.98.
The conclusions of Section 6.6 hold in all three layouts. Draft of 21 December (c): one paragraph in Section 6.6 and Table (appendix) added; the label of the restricted predictor in Section 6.5 changed from Full to Restr. (it uses a jointly estimated shared structure, which is not the definition of Full).
