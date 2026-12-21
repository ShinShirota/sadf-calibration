#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $ROOT/stage21
for l in L1 L4 L6; do python3 joint_sim.py test $l 200 > $ROOT/stage28/size_$l.log 2>&1; cp ts_$l.json $ROOT/stage28/ts200_$l.json; done
echo DONE > $ROOT/stage28/size_done
