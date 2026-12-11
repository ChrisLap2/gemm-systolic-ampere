#!/usr/bin/env bash
# Nsight Compute, all kernels at N = 1024 and 4096 (needs access to GPU counters)
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL="${1:-gpu}"
mkdir -p results/new
ncu --set full -f -o "results/new/ncu_${LABEL}" ./bench_all "${LABEL}_ncu" results/new/ncu_dummy.csv 1024,4096 --profile \
  2>&1 | tee "results/new/ncu_${LABEL}.log"
ncu -i "results/new/ncu_${LABEL}.ncu-rep" --page raw --csv --print-units base > "results/new/ncu_${LABEL}_raw.csv"
