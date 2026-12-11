#!/usr/bin/env bash
# builds each implementation as a standalone program
set -euo pipefail
cd "$(dirname "$0")/../src"
mkdir -p ../standalone
F="-O3 -arch=sm_86"
nvcc $F -DNAIVE_STANDALONE        impl1_naive.cu              -o ../standalone/naive
nvcc $F -DTILED_STANDALONE        impl2_tiled.cu              -o ../standalone/tiled
nvcc $F -DSYSTOLIC_OS_STANDALONE  impl3_systolic_os.cu        -o ../standalone/systolic_os
nvcc $F -DSYSTOLIC_WF_STANDALONE  impl4_systolic_wavefront.cu -o ../standalone/systolic_wf
nvcc $F -DSYSTOLIC_ADV_STANDALONE impl5_systolic_advanced.cu  -o ../standalone/systolic_adv
nvcc $F -DCUBLAS_STANDALONE       impl6_cublas.cu             -o ../standalone/cublas      -lcublas
nvcc $F -DCUBLAS_TF32_STANDALONE  impl6b_cublas_tf32.cu       -o ../standalone/cublas_tf32 -lcublas
nvcc $F -DSTRASSEN_STANDALONE     impl7_strassen.cu           -o ../standalone/strassen
echo "built into $(cd .. && pwd)/standalone"
