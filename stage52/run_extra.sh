#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# all fits of extra.py that are not done yet, two at a time, for at most $1 seconds
L=$1; export S=$(date +%s) L; cd $ROOT/
for M in sf diag; do for K in 0 5 8; do for F in 0 1 2 3 4; do for R in "$ROOT/app_alabama AL" "$ROOT/app_colorado CO"; do set -- $R; [ -f stage52/parts/${M}_$2_k${K}_f$F.json ] || echo "$1 $2 $M $K $F"; done; done; done; done > /tmp/jobs.txt
xargs -P 2 -L 1 bash -c '[ $(($(date +%s)-S)) -lt $L ] && python3 stage52/extra.py "$@" || true' _ < /tmp/jobs.txt
