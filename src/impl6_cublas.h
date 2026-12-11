#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>

float cublas_gemm(const float *h_A, const float *h_B, float *h_C,
                  int M, int N, int K, int warmup_runs, int timed_runs);

void cublas_init(void);
void cublas_cleanup(void);

void cublas_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K);

void cublas_fp32_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K);
