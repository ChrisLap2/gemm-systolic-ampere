// cuBLAS SGEMM with TF32 tensor cores (CUBLAS_TF32_TENSOR_OP_MATH).
// nvcc -O3 -arch=sm_86 -DCUBLAS_TF32_STANDALONE impl6b_cublas_tf32.cu -o cublas_tf32 -lcublas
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

#include "impl6b_cublas_tf32.h"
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

static float gemm_with_mode(const float *h_A, const float *h_B, float *h_C,
                            int M, int N, int K, int warmup_runs, int timed_runs,
                            cublasMath_t mode)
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
    CUBLAS_CHECK(cublasSetMathMode(handle, mode));

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    for (int i = 0; i < warmup_runs; i++) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                 &alpha, d_B, N, d_A, K, &beta, d_C, N));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer_create(&timer);
    timer_start(&timer);
    for (int i = 0; i < timed_runs; i++) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                 &alpha, d_B, N, d_A, K, &beta, d_C, N));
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

float cublas_tf32_gemm(const float *h_A, const float *h_B, float *h_C,
                       int M, int N, int K, int warmup_runs, int timed_runs)
{
    return gemm_with_mode(h_A, h_B, h_C, M, N, K, warmup_runs, timed_runs,
                          CUBLAS_TF32_TENSOR_OP_MATH);
}

static cublasHandle_t g_tf32_handle = NULL;

void cublas_tf32_init(void)
{
    CUBLAS_CHECK(cublasCreate(&g_tf32_handle));
    CUBLAS_CHECK(cublasSetMathMode(g_tf32_handle, CUBLAS_TF32_TENSOR_OP_MATH));
}

void cublas_tf32_cleanup(void)
{
    if (g_tf32_handle) {
        cublasDestroy(g_tf32_handle);
        g_tf32_handle = NULL;
    }
}

void cublas_tf32_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(g_tf32_handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha, d_B, N,
                             d_A, K,
                             &beta,  d_C, N));
}

#ifdef CUBLAS_TF32_STANDALONE
int main(int argc, char **argv)
{
    int N = (argc > 1) ? atoi(argv[1]) : 4096;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\n", prop.name);

    srand(42);

    float *h_A  = alloc_host(N, N);
    float *h_B  = alloc_host(N, N);
    float *h_C1 = alloc_host(N, N);
    float *h_C2 = alloc_host(N, N);
    init_random(h_A, N * N);
    init_random(h_B, N * N);

    float ms_fp32 = gemm_with_mode(h_A, h_B, h_C1, N, N, N, 3, 10, CUBLAS_PEDANTIC_MATH);
    float ms_tf32 = cublas_tf32_gemm(h_A, h_B, h_C2, N, N, N, 3, 10);

    // max|C2 - C1| / max|C1|
    double maxdiff = 0.0, maxref = 0.0;
    for (long i = 0; i < (long)N * N; i++) {
        maxdiff = fmax(maxdiff, fabs((double)h_C2[i] - h_C1[i]));
        maxref  = fmax(maxref, fabs((double)h_C1[i]));
    }

    printf("cublas FP32 (PEDANTIC) N=%d  %.3f ms  %.2f GFLOPS\n", N, ms_fp32, calc_gflops(N, N, N, ms_fp32));
    printf("cublas TF32 (TF32_TENSOR_OP) N=%d  %.3f ms  %.2f GFLOPS\n", N, ms_tf32, calc_gflops(N, N, N, ms_tf32));
    printf("TF32 / FP32 speedup: %.2fx   rel. difference: %.2e\n", ms_fp32 / ms_tf32, maxdiff / maxref);

    free(h_A); free(h_B); free(h_C1); free(h_C2);
    return 0;
}
#endif
