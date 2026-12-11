#pragma once
#include <cuda_runtime.h>

#define TILE_SIZE 32

__global__ void tiled_gemm_kernel(const float * __restrict__ A,
                                   const float * __restrict__ B,
                                   float *       __restrict__ C,
                                   int M, int N, int K);

float tiled_gemm(const float *h_A, const float *h_B, float *h_C,
                 int M, int N, int K, int warmup_runs, int timed_runs);

void tiled_t8_launch (float *d_A, float *d_B, float *d_C, int M, int N, int K);
void tiled_t16_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K);
void tiled_t32_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K);
