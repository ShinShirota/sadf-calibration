ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for S in main confirm; do for K in 0 5 8; do for F in 0 1 2 3 4; do for R in "$ROOT/app_alabama AL" "$ROOT/app_colorado CO"; do set -- $R; [ -f parts_sc/${S}_$2_k${K}_f$F.json ] || echo "$1 $2 $S $K $F"; done; done; done; done
