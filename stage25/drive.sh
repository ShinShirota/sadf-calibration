#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for round in 1 2 3 4 5 6; do
 for spec in "$ROOT/app_alabama AL" "$ROOT/app_colorado CO"; do set -- $spec
  for m in H0 H1; do
    f=$ROOT/stage25/$2_a1_all_$m.json
    if [ -f $f ] && grep -q '"converged": true' $f; then continue; fi
    python3 unres_real.py $1 $2 $m 1 - 120 >> drive.log 2>&1
  done
 done
done
echo ALLDONE >> drive.log
