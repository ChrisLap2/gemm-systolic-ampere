#pragma once
#include <cuda_runtime.h>

#define SA_WF_SIZE 16

__global__ void systolic_wavefront_kernel(const float * __restrict__ A,
                                           const float * __restrict__ B,
                                           float *       __restrict__ C,
                                           int M, int N, int K);

float systolic_wavefront_gemm(const float *h_A, const float *h_B, float *h_C,
                               int M, int N, int K,
                               int warmup_runs, int timed_runs);

void systolic_wavefront_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K);
