#pragma once
#include <cuda_runtime.h>

void strassen_init(int max_N);

void strassen_cleanup(void);

void strassen_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K);
