#!/usr/bin/env bash
# builds bench_all
set -euo pipefail
cd "$(dirname "$0")/../src"
nvcc -O3 -arch=sm_86 -std=c++17 \
  bench_all.cu impl1_naive.cu impl2_tiled.cu impl3_systolic_os.cu impl4_systolic_wavefront.cu \
  impl5_systolic_advanced.cu impl6_cublas.cu impl7_strassen.cu \
  -lcublas -ldl -lpthread -o ../bench_all
echo "built: $(cd .. && pwd)/bench_all"
