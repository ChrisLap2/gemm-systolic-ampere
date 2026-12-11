gemm-systolic-ampere
====================

Code and data for the paper "Emulating Systolic Dataflows on Consumer Ampere GPUs: A Comparative
Evaluation of Seven CUDA SGEMM Implementations, from Naive Kernels to Register Tiling, Strassen and
cuBLAS" (C. Lapidis, I. Spiliotis).


Files
-----

src/impl1_naive.cu                naive kernel
src/impl2_tiled.cu                shared-memory tiling, T = 8, 16, 32
src/impl3_systolic_os.cu          output-stationary systolic emulation
src/impl4_systolic_wavefront.cu   wavefront systolic emulation
src/impl5_systolic_advanced.cu    systolic kernel with 4x4 register tiling and double buffering
src/impl6_cublas.cu               cuBLAS SGEMM, CUBLAS_DEFAULT_MATH / CUBLAS_PEDANTIC_MATH
src/impl6b_cublas_tf32.cu         cuBLAS SGEMM, CUBLAS_TF32_TENSOR_OP_MATH
src/impl7_strassen.cu             one-level Strassen
src/common.h                      helpers
src/bench_all.cu                  benchmark program used for the measurements

scripts/                          build, run and Nsight Compute scripts

results/measurements/             measurements on both GPUs (CSV) with versions and kernel info (.meta.txt)
results/nsight_rtx3060/           Nsight Compute metrics (CSV)


Systems
-------

RTX 3080: MSI board, power limit 370 W, Intel Core i7-960, 8 GB RAM, Ubuntu 24.04.4 (Linux 6.8),
          driver 590.48.01, CUDA 12.0, cuBLAS 12.0, gcc 13.3
RTX 3060: desktop card, power limit 170 W, AMD Ryzen 7 2700, 16 GB RAM, Windows 10 Pro 22H2,
          driver 610.74, CUDA 13.1, cuBLAS 13.2, MSVC 2022

Compiler flags: -O3 -arch=sm_86 (no fast math).


Build and run
-------------

Linux:    scripts/build_linux.sh
          scripts/run_benchmark.sh rtx3080 [N1,N2,...]

Windows:  scripts\build_windows.bat          (from an x64 Native Tools Command Prompt for VS)
          scripts\run_benchmark.bat rtx3060 [N1,N2,...]

Default sizes: N = 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192 (wavefront up
to 1024). The output is <label>.csv plus <label>.csv.meta.txt with versions and kernel occupancy.
scripts/build_standalone.sh builds each implementation as a separate program.


Measurements
------------

- 5 warm-up launches (3 for N > 2048), then 20/15/10/8/5/3 timed launches depending on N, each
  timed with CUDA events.
- Every result is compared with cuBLAS in pedantic FP32 mode: max|C - C_ref| / max|C_ref|.
- Power, SM clock and temperature (N >= 512): the kernel runs repeatedly for 1.5 s, NVML is read
  every 10 ms and the mean of the last 60% of the readings is kept.
- cuBLAS with CUBLAS_DEFAULT_MATH runs the normal FP32 kernel; TF32 tensor cores are used only with
  CUBLAS_TF32_TENSOR_OP_MATH.


CSV columns (results/measurements)
----------------------------------

gpu, impl, N
warmup, runs
mean_ms, median_ms, min_ms, max_ms, std_ms, cv_pct
gflops_mean, gflops_median        2*N^3 / time
max_abs_err, max_rel_err          vs. cuBLAS pedantic FP32
nan_count                         unwritten outputs (0)
power_w, sm_clock_mhz, temp_c     -1 when not measured (N < 512)
power_samples


Notes
-----

The tables in the paper come from the original measurements, whose raw logs were not kept. The
measurements in results/measurements were taken later on the same machines and agree with the
original RTX 3080 values within 5%. In the original measurements the column labelled "TF32" was
measured with CUBLAS_DEFAULT_MATH (I6_cublas_default here).

Nsight Compute IDs in results/nsight_rtx3060/ncu_3060_raw.csv:
  N = 1024: 0 naive, 1-3 tiled T=8/16/32, 4 systolic OS, 5 wavefront, 6 systolic advanced,
            7 cuBLAS default, 8 cuBLAS TF32, 9 cuBLAS pedantic, 10-46 Strassen
  N = 4096: 47 naive, 48-50 tiled T=8/16/32, 51 systolic OS, 52 systolic advanced,
            53 cuBLAS default, 54 cuBLAS TF32, 55 cuBLAS pedantic, 56-69 Strassen (partial)

The full Nsight Compute report (.ncu-rep, about 570 MB, opens with Nsight Compute) is available at
https://drive.google.com/file/d/1AYuE-4B6a6kZiU0QX2rUflz_fTflOFE9/view
