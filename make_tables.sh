#!/bin/bash
# Regenerate every table of the paper from the stored results (about two minutes; no model is refitted).
set -e; cd "$(dirname "$0")"
(cd paper && python3 gen.py > /dev/null)            # tab/models, main, violate, nocal, nuts; fig/design, mechanism; numbers.json
(cd sim_shared && python3 sum_pool.py > /dev/null)  # pool_numbers.json
(cd app_alabama && python3 stack_variants.py > /dev/null && python3 cmp_rk.py > /dev/null)
(cd app_colorado && python3 stack_variants.py > /dev/null && python3 cmp_rk.py > /dev/null)
(cd paper && python3 mk_tables_extra.py)            # tab/stack, harm, real, sparse
(cd audit && python3 sum_common.py > /dev/null && python3 tab_mcal.py > /dev/null)   # tab/mcal
(cd theory && python3 oracle_check.py > /dev/null && python3 oracle_check2.py > /dev/null && python3 tab_bound.py > /dev/null && python3 abc_real.py > /dev/null && python3 tab_moments.py > /dev/null)   # tab/bound, moments
(cd stage47/sc && python3 eval73.py > /dev/null && python3 confirm_eval.py > /dev/null)   # results of the 73 analysed and the 73 other days
(cd stage48 && python3 sum_shared.py > /dev/null && python3 sum_layout.py > /dev/null)       # simulations of Section 6.6
(cd stage22 && python3 tab_new.py > /dev/null && python3 tab_extra.py > /dev/null)   # tab/caltest, simshared, new73, new73d, nostation, confirm
(cd stage41 && python3 tab_layouts.py)                                               # tab/layouts
(cd stage42 && python3 tab42.py > /dev/null)                                         # tab/nocalT, miscal
(cd stage49 && python3 tab_cov.py && python3 tab_versions.py)                        # tab/coverage, versions
(cd stage50 && python3 sum_clust.py > /dev/null && python3 tab_clust.py > /dev/null)          # tab/clust
(cd stage51 && python3 sum_layout_al.py > /dev/null)                                       # tab/actual
(cd stage45 && python3 tab_ranges.py > /dev/null)                                     # tab/ranges
(cd stage44 && python3 figs.py > /dev/null 2>&1)                                      # fig/miscal, regions
(cd paper && python3 rename_models.py)                                             # model names G1-G6 of the scripts -> BC1-BC6 of the paper
(cd stage52 && python3 eval.py > /dev/null 2>&1 && python3 tables.py)                              # tab/miscal, new73, new73d, confirm (final versions)
echo "tables written to paper/tab"
