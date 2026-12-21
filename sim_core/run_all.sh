#!/bin/bash
# Main simulations: one run per line
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
M=M1,M4,1+J
python3 stage2.py s2_A_m20_d1.json L1,L2b,L4,L5,L6,L3b 200 20 1 $M
python3 stage2.py s2_A_m20_d2.json L1,L2b,L4,L5,L6,L3b 200 20 2 $M
python3 stage2.py s2_A_m20_d3.json L1,L2b,L4,L5,L6,L3b 200 20 3 $M
python3 stage2.py s2_C_m20_d1.json L6J,L4J,L6rb.1,L6rb.6 100 20 1 $M
python3 stage2.py s2_B_m10_d1.json L1,L2b,L4,L5,L6,L3b 100 10 1 $M
python3 stage2.py s2_B_m50_d1.json L1,L2b,L4,L5,L6,L3b 100 50 1 $M
python3 stage2.py s2_D_nc_d1.json L1,L2b,L4,L5,L6,L3b 100 20 1 M4nc
