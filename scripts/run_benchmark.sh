#!/usr/bin/env bash
# usage: scripts/run_benchmark.sh <gpu_label> [N1,N2,...]
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL="${1:?usage: run_benchmark.sh <gpu_label> [N1,N2,...]}"
SIZES="${2:-128,256,384,512,768,1024,1536,2048,3072,4096,6144,8192}"
mkdir -p results/new
./bench_all "$LABEL" "results/new/${LABEL}.csv" "$SIZES" | tee "results/new/run_${LABEL}.log"
