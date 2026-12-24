# Code and data for "Calibration data in spatial data fusion with correlated source biases: checking, choosing the target, and combining"

Shinichiro Shirota (Graduate School of Social Data Science, Hitotsubashi University). arXiv:2612.39035 (stat.ME), version of 23 December 2026: https://arxiv.org/abs/2612.39035

This repository reproduces every table and figure of the paper. All results that the tables use are stored, so `./make_tables.sh` regenerates the 26 table files in `paper/tab/`
in about two minutes without refitting any model (23 are tables of the paper; `harm.tex` and `sparse.tex` are quoted in the text of the appendices, and `moments.tex` is no longer used). The commands that produced the stored results are listed below.

All paths are relative to the repository root, which every script finds from its own location. Scripts are run from the folder they are in. Scripts for the application take the
folder of the region as their first argument (`../app_alabama` or `../app_colorado`).

## Requirements

Python 3.13 with the packages in `requirements.txt` (numpy, scipy, pandas, matplotlib; numpyro and jax only for `sim_checks/nuts.py`).
All runs used two CPU cores, with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

## Folders

The first group has descriptive names; the second group keeps the names of the working folders in which the later analyses were done.

| Folder | Content |
|---|---|
| `sim_core/` | Simulation model and estimation (`sadf.py`, `sadf_free.py`, `sadf_lmc.py`), main simulations (`stage2.py`), rank-2 comparison (`stage1c.py`) |
| `sim_checks/` | Multiple starts (`failfix.py`, `rank2ms.py`), full posterior by NUTS (`nuts.py`) |
| `sim_stacking/`, `sim_outside/`, `sim_shared/` | Combination with the calibration data alone, Full fitted per data set: candidates and leave-one-out terms (`stack_sim.py`), data generation models outside the model family (`harm.py`), weights shared over replicates (`pool_sim.py`, `sum_pool.py`) |
| `theory/` | Numerical check of Theorem 1 (`oracle_check*.py`) and the error moments of Proposition 6 in the application (`abc_real.py`) |
| `audit/` | Intermediate model Common (`common_sim.py`), weights chosen from other days (`time_split.py`), exact leave-one-out (`exact_loo.py`), MERRA-2 only (`merra_only.py`), local errors (`local_sim.py`); `recs_{AL,CO}.pkl` hold the held-out predictions of the per-day fits |
| `app_alabama/`, `app_colorado/` | Application: data, model (`realfit.py`), cross-validation (`cvday.py`, `cvsub.py`, `cvsub2.py`), combination (`stack.py`, `stack_variants.py`), regression kriging (`rk.py`, `cmp_rk.py`), intervals (`coverage.py`, `laplace_pi.py`, `cov_laplace.py`) |
| `paper/` | Table and figure generators (`gen.py`, `mk_tables_extra.py`) and their output, `tab/` and `fig/`. The manuscript itself is not in this repository. |
| `stage10`-`stage12` | Earlier versions of the simulations with a shared structure and without calibration data (superseded by `stage19`, `stage21`, `stage42`; kept because later scripts read some of their results) |
| `stage13` | Application without stations (`nocal_real.py`, `eval_nocal.py`, `eval_sparse_centred.py`) |
| `stage14`-`stage17` | Check of the stations as calibration data with separate ranges (`stage14/caltest_real.py`); model with a field specific to the stations and combinations with more candidates |
| `stage18` | Application, two-step version of the shared structure (`full73.py`, `eval73.py`); comparison only, see `stage47` for Full-S |
| `stage19` | Simulation of shared structure and combination, layout 1, two-step version (superseded by `stage48`, which reads its data sets and starting values) |
| `stage20` | Two-step version (superseded by `stage49`): coverage of plug-in intervals and intervals with parameter uncertainty (`coverage_new.py`) |
| `stage21` | Simulations with the structure estimated jointly over replicates: without calibration data and the check of a candidate (`joint_sim.py`) |
| `stage22` | Table scripts (`tab_new.py`, `tab_extra.py`) |
| `stage23`, `stage24` | A deviating data set used as calibration data, two readings, 15 groups (superseded by `stage42`) |
| `stage25` | Check of the stations with a common kernel (`unres_real.py`, `analyse.py`) |
| `stage26` | The two-step version applied to 73 days not used in developing it (`confirm.py`, `confirm_eval.py`) |
| `stage27` | Mean-plus-deviation decomposition, first version (superseded by `stage40`) |
| `stage28` | Scoring of Full-S with re-estimated parameters; size of the check with 200 groups |
| `stage29` | The two predictors of Proposition 4 and their difference, simulation and application (`hedge_sim.py`, `hedge_real.py`) |
| `stage34` | Models with three fixed ranges: all spatial components scale together over days, or only the latent component varies (`loading_real.py`) |
| `stage40` | Mean-plus-deviation decomposition with station means adjusted for missing days, and the analysis of why it helps in one region only |
| `stage41` | The same on layouts 2 and 3, two-step version (`run_layout.py`); table script `tab_layouts.py` |
| `stage42` | Larger simulations without calibration data and with a deviating data set (`nocal_more.py`, `miscal_sim.py`, `readingb_sim.py`, `tab42.py`) |
| `stage43` | Two-step version: predictive intervals rescaled by leave-one-out residuals (superseded by `stage49`) |
| `stage44` | Figures 3 and 4 (`figs.py`) |
| `stage45` | Common-kernel model fitted to biases with other ranges (`robust_ranges.py`, `tab_ranges.py`) |
| `stage46` | Joint estimate with a constant bias covariance (c_t = 1) against the two-step approximation in simulations, quoted in Appendix B (`joint_vs_two.py`, `sum_joint.py`) |
| `stage47` | **Full-S of the paper**: joint estimate with bias covariance c_t B, equation (6) (`joint.py`, `fit_scaled`). `main73.py` fits the application (`MODEL=scaled`; without it, c_t = 1); final results in `sc/`, those with c_t = 1 in the folder itself. `nosta_check.py`, `eval_nocal.py`, `check_eval.py`: application without stations and check of the stations. `DECISION.md`: record of the choice of the method |
| `stage48` | Simulations of Section 6.6 with Full-S, three layouts (`sim_joint.py`, `sum_shared.py`, `sum_layout.py`) |
| `stage49` | Application with Full-S: intervals (`coverage_new.py`, `recal.py`, `tab_cov.py`), scoring (`fs_exact.py`, `fsx_eval.py`), weights from other days (`time_split_new.py`), station field and mean-plus-deviation decomposition (`var73.py`, `alt_eval.py`, `mean_part.py`), versions of the shared structure (`constB_confirm.py`, `tab_versions.py`), other numbers in the text (`misc_eval.py`, `sim_text.py`) |
| `stage50` | Section 6.6 with calibration points confined to a part of the region (`clust_sim.py {half,quarter} {L} 20`, `sum_clust.py`, `tab_clust.py`) |
| `stage51` | Section 6.6 with the positions of the application in Alabama (`layout_sim.py AL {L}`, `sum_layout_al.py`) |
| `stage52` | Final additions: predictor with a field for J in the simulation of Section 6.5 (`jfield_sim.py`, `oracle_x.py`); simulated reference values for the comparison of Section 7.2 (`null_lr.py`, results in `null.jsonl`; RHO is the lag-one correlation of the random numbers that drive the fields); predictor with a field for J on the days not used in developing the procedure and Diag-S (`extra.py`); wider limits of the optimiser (`bounds.py`); evaluation (`eval.py`) and tables (`tables.py`) |

The notes `SADF_*_note_*.md` in the stage folders record what was done and found at each step.

## Names in the code and in the paper

| Paper | Code |
|---|---|
| Bias covariances BC1, ..., BC6 of the simulations (G1, ..., G6 in the scripts and stored results; renamed in the tables by `paper/rename_models.py`) | `L1`, `L2b`, `L4`, `L5`, `L6`, `L3b` (`sim_core/stage2.py`) |
| Violated assumptions (Table 10) | `L6J`, `L4J` (calibration bias), `L6rb.1`, `L6rb.6` (bias range) |
| Models NC1, ..., NC5 without calibration data (Table 12) | `G1`, ..., `G5` in `sim_core/stage1c.py` |
| Outside the model family (Tables 4, 15): lambda = 0.3, lambda = 0.5, bias SD varies, step, bumps | `H5`, `H2`, `H3`, `H4`, `H6` (`sim_outside/harm.py`) |
| Diag, Common, Full, S1 + cal, Full without calibration data | `M1`, `M2`, `M4`, `1+J`, `M4nc` |
| Calibration data alone | `J`, `Calibration only`, `cal` |
| Combination per data set / per day; shared | `mean/1`, `mean/day`; `mean/20`, `mean/pooled` |

The result files in `app_colorado/` keep the file names of `app_alabama/` (`cvday_2022.json` etc.) although the Colorado data are for 2013.

## Tables and figures

| Item (arXiv version 1) | File in `paper/tab/` | Stored results | Produced by | Written by |
|---|---|---|---|---|
| Table 1 (what the sources determine), Figure 1 (workflow) | typed in the manuscript | | | |
| Table 7 (models) and Figure 5 (design), Appendix B | `models.tex` | none | | `paper/gen.py` |
| Table 2 (independent against unrestricted), Figure 2 | `main.tex` | `sim_core/s2_A_m20_d{1,2,3}.json` | `sim_core/run_all.sh` | `paper/gen.py` |
| Table 8 (number of calibration points, Common) | `mcal.tex` | `sim_core/s2_B_m{10,50}_d1.json`, `s2_A_m20_d1.json`, `audit/c_m*.json` | `sim_core/run_all.sh`, `audit/common_sim.py` | `audit/sum_common.py`, `audit/tab_mcal.py` |
| Table 16 (positions of the application) | `actual.tex` | `stage51/l_AL_*.json` | `stage51/layout_sim.py` | `stage51/sum_layout_al.py` |
| Table 17 (calibration points in a part of the region) | `clust.tex` | `stage50/c_*.json` | `stage50/clust_sim.py` | `stage50/sum_clust.py`, `tab_clust.py` |
| Table 10 (violated assumptions, Appendix B) | `violate.tex` | `sim_core/s2_C_m20_d1.json` | `sim_core/run_all.sh` | `paper/gen.py` |
| Table 11 (without calibration data, T replicates) | `nocalT.tex` | `stage42/nc_*.json` | `stage42/nocal_more.py` | `stage42/tab42.py` |
| Table 12 (without calibration data, single field) | `nocal.tex` | `sim_core/s1c_m20_d1.json`, `sim_checks/ms.json`, `nc.json` | `sim_core/stage1c.py`, `sim_checks/rank2ms.py`, `failfix.py` | `paper/gen.py` |
| Table 3 (check of a candidate) | `caltest.tex` | `stage21/ts_*.json` | `stage21/joint_sim.py test` | `stage22/tab_new.py` |
| Figure 3 and Table 14 (deviating data set); the correlated bias quoted in Section 6.5 is in `mc_{L4,L6}_v0.25_r0.6.json` | `fig/miscal.pdf`, `miscal.tex` | `stage42/mc_*.json`, `stage52/jf_*.json`, `oracle_x.json` | `stage42/miscal_sim.py`, `stage52/jfield_sim.py` | `stage52/tables.py`, `stage44/figs.py`, `stage42/tab42.py` |
| Figure 4 (the two regions) | `fig/regions.pdf` | `app_alabama/data`, `app_colorado/data` | | `stage44/figs.py` |
| Table 4 (shared structure and combination) | `simshared.tex` | `stage48/s{m}_{model}_d1.json` | `stage48/sim_joint.py` | `stage22/tab_new.py` |
| Tables 5, 20 (application, 73 days) | `new73.tex`, `new73d.tex` | `stage47/sc/f73_*.json`, `audit/recs_*.pkl`, `app_*/rk_2022.json` | `stage47/main73.py`, `stage49/var73.py sf`, `stage52/extra.py diag` | `stage52/eval.py`, `stage52/tables.py` |
| Table 21 (coverage) | `coverage.tex` | `stage49/coverage_*.json`, `stage49/recal_*.json` | `stage49/coverage_new.py`, `stage49/recal.py` | `stage49/tab_cov.py` |
| Table 6 (without stations) | `nostation.tex` | `stage13/`, `stage47/pred_*.csv` | `stage13/nocal_real.py`, `stage47/nosta_check.py` | `stage22/tab_new.py` (numbers from `stage47/eval_nocal.py`, `stage13/eval_sparse_centred.py`) |
| Table 22 (days not used in developing the procedure) | `confirm.tex` | `stage47/sc/c2_*.json`, `stage26/c1_*.json` | `stage47/main73.py`, `stage52/extra.py sf` | `stage52/eval.py`, `stage52/tables.py` |
| Table 23 (versions of the shared structure) | `versions.tex` | `stage18`, `stage26`, `stage47` | `stage49/constB_confirm.py` | `stage49/tab_versions.py` |
| Table 15 (layouts 2 and 3) | `layouts.tex` | `stage48/s{m}_{model}_d{2,3}.json` | `stage48/sim_joint.py` | `stage48/sum_layout.py`, `stage41/tab_layouts.py` |
| Table 13 (bias ranges other than that of the latent field) | `ranges.tex` | `stage45/rb_*.json` | `stage45/robust_ranges.py B 50 {0,1,2}` | `stage45/tab_ranges.py` |
| Table 9 (posterior mean) | `nuts.tex` | `sim_checks/nuts_all.json` | `sim_checks/nuts.py` | `paper/gen.py` |
| Table 18 (combination with Full per data set) | `stack.tex` (and `harm.tex`, quoted in the text of Appendix B) | `sim_shared/p{m}_{model}.json` | `sim_shared/pool_sim.py` | `sim_shared/sum_pool.py`, `paper/mk_tables_extra.py` |
| Table 19 (check of Theorem 1) | `bound.tex` | as Table 18 | | `theory/oracle_check.py`, `oracle_check2.py`, `tab_bound.py` |
| Table 24 (application, Full per day) | `real.tex` (and `sparse.tex`, quoted in the text of Appendix C) | `app_*/cvday_2022.json`, `cvsub_2022.json`, `rk_2022.json` | `cvday.py`, `cvsub.py`, `rk.py` | `stack_variants.py`, `cmp_rk.py`, `paper/mk_tables_extra.py` |
| Not in the paper: error moments of the two predictors | `moments.tex` | as Table 24 | | `theory/abc_real.py`, `tab_moments.py` |

Numbers quoted in the text only:

| Text | Scripts and results |
|---|---|
| Section 7.2, check of the stations | `stage47/nosta_check.py`, `check_eval.py` (starting values from `stage14`, `stage25`); `stage34/loading_real.py` (all components scaling together against a varying latent component only) |
| Section 7.6, model with a field specific to the stations, more candidates | `stage49/var73.py`, `alt_eval.py`, `misc_eval.py`; version fitted per day: `stage14/cv_stationfield.py`, `stage16` |
| Section 7.6, weights from other days; scoring of Full-S | `stage49/time_split_new.py`, `fs_exact.py`, `fsx_eval.py` |
| Section 7.6, persistent differences and the mean-plus-deviation decomposition | `stage49/var73.py`, `alt_eval.py`, `mean_part.py`; `stage40/share.py`, `missing.py`, `persist2.py`, `paired.py`, `where.py`, `daypart.py`, `daypart2.py` |
| Section 6.4, persistent bias and the check | `stage28/` |
| Section 6.5, estimate of the mean squared difference | `stage29/hedge_sim.py`, `hedge_sum.py` |
| Local errors, other station subsets, no ERA5, exact leave-one-out, MERRA-2 only (appendices) | `audit/`, `app_*/cvsub2_k{5,8}.json`, `app_alabama/noera5_2022.json` |

## Commands for the stored results

Simulations (each line is one run; the seeds are functions of the arguments, so the runs are reproducible):

```
sim_core/run_all.sh
cd sim_core;    python3 stage1c.py s1c_m20_d1.json G1,G2,G3,G4,G5 100 20 1
cd sim_shared;  python3 pool_sim.py p{m}_{L}.json {L} 100 {m} 1      # L in L1,L2b,L4,L5,L6,L3b (m = 10, 20, 50) and H5,H2,H3,H4,H6 (m = 20, 50); 200 for the L models at m = 20
cd audit;       python3 common_sim.py c_m10_d1.json L1,L2b,L4,L5,L6,L3b 100 10 1     # likewise 200 20 1 and 100 50 1
cd audit;       python3 local_sim.py loc_m20_H6.json H6 100 20 1                      # likewise H3, H4, H5, H2 and m = 50
```

Application (in `app_alabama/` and in `app_colorado/`):

```
python3 cvday.py cvday_2022.json 0-73                 # all training stations (73 analysed days): calibration only, single products, Diag, Full
python3 cvsub.py cvsub_2022.json 5,8                  # 5 and 8 training stations
python3 stack.py                                      # leave-one-out terms and plug-in intervals -> stack_2022.json
python3 rk.py rk_2022.json 0 ERA5-Land                # regression kriging; also K = 5, 8 and COVS = all
python3 laplace_pi.py laplace_2022.json 0             # intervals with parameter uncertainty; also K = 5, 8
python3 cvsub2.py cvsub2_k5.json 5 8                  # 8 further station subsets; also K = 8
cd ../audit
python3 time_split.py ../app_alabama/ AL              # also ../app_colorado/ CO; writes recs_{AL,CO}.pkl used by sum_exact.py
python3 exact_loo.py ../app_alabama/ exact_loo_AL5.json 5      # resumable; also 8 stations and Colorado
python3 merra_only.py ../app_alabama/ AL
```

A Full fit in the application takes about 8 seconds on one core; `cvsub.py` with 5 and 8 stations took about 50 minutes each per region on two cores.
The scripts with a long running time are resumable: they append to the output file and skip what is done.

Later analyses (run from the stage folder; `R` is `../app_alabama AL` or `../app_colorado CO`, with the year 2022 or 2013 where a script asks for it):

```
cd stage18;  python3 full73.py R {0,5,8}              # Full-S for the 73 days (0 = all training stations; resumable); then python3 eval73.py
cd stage19;  python3 shared_sim.py {L} 100 {m} 1      # as sim_shared/pool_sim.py, with the shared structure; then python3 sum_shared.py
cd stage41;  python3 run_layout.py {L} 100 {m} {2,3}  # the same for layouts 2 and 3; then python3 sum_layout.py; python3 tab_layouts.py
cd stage21;  python3 joint_sim.py test {L} 200        # check of a candidate (L1, L4, L6: calibration data; L4J, L6J, L6Ji: with a bias field, 50 groups)
cd stage42;  python3 nocal_more.py {L}                # without calibration data: 300, 200 and 100 groups for T = 1, 5, 20
cd stage42;  python3 miscal_sim.py {L1,L6} {v} 0.0 60 # deviation is a bias of J;  python3 readingb_sim.py {L1,L6} {v} 0.0 60  # deviation is part of the truth
cd stage20;  python3 coverage_new.py R                # plug-in and Laplace intervals
cd stage43;  python3 recal.py R                       # rescaled intervals
cd stage13;  python3 nocal_real.py R perday           # fusion of the products without stations; then `shared` and `pred`
cd stage14;  python3 caltest_real.py ../app_alabama AL H0 1 - 300   # also H1 and Colorado; resumes from the stored state until converged
cd stage25;  python3 unres_real.py ../app_alabama AL H0 1 - 300     # common kernel; likewise
cd stage26;  python3 confirm.py ../app_alabama AL 2022 1            # days not used in developing the procedure; phases 1 and 2, resumable; then python3 confirm_eval.py
cd stage47;  MODEL=scaled python3 main73.py ../app_alabama AL {main,confirm} {0,5,8} {0,...,4}   # Full-S for one fold, 73 days (-> parts_sc/); without MODEL: c_t = 1 (-> parts/); SDC=2: prior sd 2 (-> parts_sc2/)
cd stage47;  python3 nosta_check.py ../app_alabama AL {nosta,H0com,H1com,H0sep,H1sep}            # without stations; check of the stations
cd stage48;  python3 sim_joint.py {L} {m} {1,2,3}                                                # Section 6.6, one setting and layout
cd stage49;  python3 coverage_new.py ../app_alabama AL; python3 recal.py ../app_alabama AL; python3 fs_exact.py ../app_alabama AL 2
cd stage49;  python3 var73.py ../app_alabama AL 2022 {sf,dev} {0,5,8} {0,...,4}                    # station field; mean plus deviations
cd stage40;  python3 persist2.py ../app_alabama AL 2022 1 ; python3 persist2.py ../app_alabama AL 2022 2   # mean-plus-deviation decomposition (phase 1 resumable, about 90 minutes per region)
```

## Data

`app_alabama/data/` (2022) and `app_colorado/data/` (2013); daily maximum 2 m air temperature.

- ERA5 (0.25 degree) and ERA5-Land (0.1 degree) cell values from the Open-Meteo archive API (daily maximum in local time, elevation downscaling off). ERA5-Land: every cell with (i + 3j) mod 12 = 0 on the 0.1 degree grid; ERA5: checkerboard half of the 0.25 degree grid. Contains modified Copernicus Climate Change Service information (2013, 2022).
- MERRA-2 (0.5 x 0.625 degree), all cells, from the NASA POWER daily API (local solar time).
- Reference stations: U.S. Climate Reference Network and U.S. Regional Climate Reference Network stations in GHCN-Daily (CRN flag), TMAX without quality flags.

Files: `ref_*.csv` (station id, coordinates, elevation), `ref_daily_*.csv` (station, date, tmax), `era5_daily_*.csv` and `merra2_daily_*.csv` (product, cell centre, cell elevation, date, tmax).

## Citation

```
@misc{shirota2026calibration,
  author        = {Shirota, Shinichiro},
  title         = {Calibration data in spatial data fusion with correlated source biases: checking, choosing the target, and combining},
  year          = {2026},
  eprint        = {2612.39035},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  url           = {https://arxiv.org/abs/2612.39035}
}
```

## License

The code is released under the MIT license (`LICENSE`). The data files are redistributed under the terms of their sources: ERA5 and ERA5-Land values obtained through the Open-Meteo historical weather API (CC BY 4.0; contains modified Copernicus Climate Change Service information), MERRA-2 values from the NASA POWER project, and station data from GHCN-Daily (NOAA National Centers for Environmental Information).

## Verification

On 23 December 2026 the repository was copied to another location and `./make_tables.sh` was run there: the 26 table files were identical to those used in the paper.
From the same copy, one setting of `stage48/sim_joint.py` (L6 20 2) and one fold of `stage47/main73.py` (Colorado, 8 stations, fold 0) reproduced the stored results. The other scripts were not rerun after the paths were made relative.

The joint fits of `stage14` and `stage25` have about 160 parameters; they were continued until the objective changed by less than 0.3 over several hundred evaluations, and the result files record the number of evaluations and whether the optimizer reported convergence.
