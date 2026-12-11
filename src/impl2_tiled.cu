#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(err) _cuda_check((err), __FILE__, __LINE__)

static inline void _cuda_check(cudaError_t err, const char *file, int line)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] %s  at  %s:%d\n",
                cudaGetErrorString(err), file, line);
        exit(EXIT_FAILURE);
    }
}

typedef struct {
    cudaEvent_t start;
    cudaEvent_t stop;
} CudaTimer;

static inline void timer_create(CudaTimer *t)
{
    CUDA_CHECK(cudaEventCreate(&t->start));
    CUDA_CHECK(cudaEventCreate(&t->stop));
}

static inline void timer_start(CudaTimer *t)
{
    CUDA_CHECK(cudaEventRecord(t->start, 0));
}

static inline float timer_stop(CudaTimer *t)
{
    float ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(t->stop, 0));
    CUDA_CHECK(cudaEventSynchronize(t->stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, t->start, t->stop));
    return ms;
}

static inline void timer_destroy(CudaTimer *t)
{
    cudaEventDestroy(t->start);
    cudaEventDestroy(t->stop);
}

static inline double calc_gflops(long M, long N, long K, float ms)
{
    return (2.0 * (double)M * (double)N * (double)K) / (ms * 1.0e6);
}

static inline float *alloc_host(int rows, int cols)
{
    float *p = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!p) {
        fprintf(stderr, "[ERROR] malloc failed for %dx%d matrix\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    return p;
}

static inline void init_random(float *M, int size)
{
    for (int i = 0; i < size; i++)
        M[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
}

#include "impl2_tiled.h"

__global__ void tiled_gemm_kernel(const float * __restrict__ A,
                                   const float * __restrict__ B,
                                   float *       __restrict__ C,
                                   int M, int N, int K)
{
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + tx;
    int row = blockIdx.y * TILE_SIZE + ty;

    float sum = 0.0f;

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {

        int a_col = t * TILE_SIZE + tx;
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;

        int b_row = t * TILE_SIZE + ty;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++)
            sum += As[ty][k] * Bs[k][tx];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

float tiled_gemm(const float *h_A, const float *h_B, float *h_C,
                 int M, int N, int K, int warmup_runs, int timed_runs)
{
    size_t bytes_A = (size_t)M * K * sizeof(float);
    size_t bytes_B = (size_t)K * N * sizeof(float);
    size_t bytes_C = (size_t)M * N * sizeof(float);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE,
              (M + TILE_SIZE - 1) / TILE_SIZE);

    for (int i = 0; i < warmup_runs; i++)
        tiled_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer_create(&timer);
    timer_start(&timer);

    for (int i = 0; i < timed_runs; i++)
        tiled_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);

    float ms = timer_stop(&timer) / timed_runs;
    timer_destroy(&timer);

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return ms;
}

template<int TILE>
__global__ void tiled_gemm_kernel_T(const float * __restrict__ A,
                                     const float * __restrict__ B,
                                     float *       __restrict__ C,
                                     int M, int N, int K)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx  = threadIdx.x;
    int ty  = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;

    float sum = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE + tx;
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;

        int b_row = t * TILE + ty;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; k++)
            sum += As[ty][k] * Bs[k][tx];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

void tiled_t8_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{
    dim3 block(8, 8);
    dim3 grid((N + 7) / 8, (M + 7) / 8);
    tiled_gemm_kernel_T<8><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}

void tiled_t16_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    tiled_gemm_kernel_T<16><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}

void tiled_t32_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    tiled_gemm_kernel_T<32><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}

#ifdef TILED_STANDALONE
int main(void)
{
    int N = 512;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\n", prop.name);

    srand(42);

    size_t bytes = (size_t)N * N * sizeof(float);
    float *h_A = alloc_host(N, N);
    float *h_B = alloc_host(N, N);
    float *h_C = alloc_host(N, N);
    init_random(h_A, N * N);
    init_random(h_B, N * N);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    void (*launch[3])(float *, float *, float *, int, int, int) = {
        tiled_t8_launch, tiled_t16_launch, tiled_t32_launch
    };
    int tile[3] = {8, 16, 32};

    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 2; i++)
            launch[j](d_A, d_B, d_C, N, N, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        CudaTimer timer;
        timer_create(&timer);
        timer_start(&timer);
        for (int i = 0; i < 10; i++)
            launch[j](d_A, d_B, d_C, N, N, N);
        float ms = timer_stop(&timer) / 10.0f;
        timer_destroy(&timer);

        double gf = calc_gflops(N, N, N, ms);
        printf("tiled tile=%d N=%d  %.3f ms  %.2f GFLOPS\n", tile[j], N, ms, gf);
    }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
#endif
