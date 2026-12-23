ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for D in 1 2 3; do for M in 20 10 50; do for L in L1 L2b L4 L5 L6 L3b H2 H3 H4 H5 H6; do if [ $D = 1 ]; then f=../stage19/s${M}_$L.json; else f=../stage41/s${M}_${L}_d$D.json; fi; [ -f $f ] && [ ! -f ok/s${M}_${L}_d$D ] && echo "$L $M $D"; done; done; done
