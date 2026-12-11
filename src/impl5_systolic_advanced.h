#pragma once
#include <cuda_runtime.h>

#define SA_ADV_TILE  32
#define SA_ADV_REG    4

#define SA_ADV_BSIZE (SA_ADV_TILE / SA_ADV_REG)

__global__ void systolic_advanced_kernel(const float * __restrict__ A,
                                          const float * __restrict__ B,
                                          float *       __restrict__ C,
                                          int M, int N, int K);

float systolic_advanced_gemm(const float *h_A, const float *h_B, float *h_C,
                              int M, int N, int K,
                              int warmup_runs, int timed_runs);

void systolic_advanced_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K);
