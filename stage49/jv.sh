ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for M in sf dev; do for K in 0 5 8; do for F in 0 1 2 3 4; do for R in "$ROOT/app_alabama AL 2022" "$ROOT/app_colorado CO 2013"; do set -- $R; [ -f parts/${M}_$2_k${K}_f$F.json ] || echo "$1 $2 $3 $M $K $F"; done; done; done; done
