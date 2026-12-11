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

#include "impl6_cublas.h"
#include <cublas_v2.h>

#define CUBLAS_CHECK(err) _cublas_check((err), __FILE__, __LINE__)
static inline void _cublas_check(cublasStatus_t status,
                                  const char *file, int line)
{
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[cuBLAS ERROR] status=%d at %s:%d\n",
                (int)status, file, line);
        exit(EXIT_FAILURE);
    }
}

float cublas_gemm(const float *h_A, const float *h_B, float *h_C,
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

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    for (int i = 0; i < warmup_runs; i++) {
        CUBLAS_CHECK(cublasSgemm(handle,
                                 CUBLAS_OP_N, CUBLAS_OP_N,
                                 N, M, K,
                                 &alpha,
                                 d_B, N,
                                 d_A, K,
                                 &beta,
                                 d_C, N));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer_create(&timer);
    timer_start(&timer);

    for (int i = 0; i < timed_runs; i++) {
        CUBLAS_CHECK(cublasSgemm(handle,
                                 CUBLAS_OP_N, CUBLAS_OP_N,
                                 N, M, K,
                                 &alpha,
                                 d_B, N,
                                 d_A, K,
                                 &beta,
                                 d_C, N));
    }

    float ms = timer_stop(&timer) / timed_runs;
    timer_destroy(&timer);

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    cublasDestroy(handle);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return ms;
}

static cublasHandle_t g_cublas_handle = NULL;

void cublas_init(void)
{
    CUBLAS_CHECK(cublasCreate(&g_cublas_handle));
}

void cublas_cleanup(void)
{
    if (g_cublas_handle) {
        cublasDestroy(g_cublas_handle);
        g_cublas_handle = NULL;
    }
}

void cublas_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{

    CUBLAS_CHECK(cublasSetMathMode(g_cublas_handle, CUBLAS_DEFAULT_MATH));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(g_cublas_handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha, d_B, N,
                             d_A, K,
                             &beta,  d_C, N));
}

void cublas_fp32_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{
    CUBLAS_CHECK(cublasSetMathMode(g_cublas_handle, CUBLAS_PEDANTIC_MATH));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(g_cublas_handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha, d_B, N,
                             d_A, K,
                             &beta,  d_C, N));
}

#ifdef CUBLAS_STANDALONE
int main(void)
{
    int N = 512;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\n", prop.name);

    srand(42);

    float *h_A = alloc_host(N, N);
    float *h_B = alloc_host(N, N);
    float *h_C = alloc_host(N, N);
    init_random(h_A, N * N);
    init_random(h_B, N * N);

    float ms = cublas_gemm(h_A, h_B, h_C, N, N, N, 3, 10);
    double gf = calc_gflops(N, N, N, ms);

    printf("cublas N=%d  %.3f ms  %.2f GFLOPS\n", N, ms, gf);

    free(h_A); free(h_B); free(h_C);
    return 0;
}
#endif
