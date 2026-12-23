ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python3 sim_joint.py $1 $2 $3 && touch ok/s$2_$1_d$3
