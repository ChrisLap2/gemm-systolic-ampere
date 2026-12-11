/* common.h - helpers: timing, matrices, verification, GFLOPS */

#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

/* Error checking */

#define CUDA_CHECK(err) _cuda_check((err), __FILE__, __LINE__)

static inline void _cuda_check(cudaError_t err, const char *file, int line)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] %s  at  %s:%d\n",
                cudaGetErrorString(err), file, line);
        exit(EXIT_FAILURE);
    }
}

/* Timing with CUDA events */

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

/* returns ms */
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

/* GFLOPS */

/* 2*M*N*K operations */
static inline double calc_gflops(long M, long N, long K, float ms)
{
    return (2.0 * (double)M * (double)N * (double)K) / (ms * 1.0e6);
}

/* Host matrices */

static inline float *alloc_host(int rows, int cols)
{
    float *p = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!p) {
        fprintf(stderr, "[ERROR] malloc failed for %d×%d matrix\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    return p;
}

static inline void init_random(float *M, int size)
{
    for (int i = 0; i < size; i++)
        M[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
}

static inline void init_zeros(float *M, int size)
{
    memset(M, 0, (size_t)size * sizeof(float));
}

static inline void copy_matrix(float *dst, const float *src, int size)
{
    memcpy(dst, src, (size_t)size * sizeof(float));
}

/* CPU reference (naive O(N³)) */

static inline void cpu_gemm(const float *A, const float *B, float *C,
                             int M, int N, int K)
{
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

/* Result verification */

/* |ref - got| <= tol * (|ref| + eps), tol = 1e-3 */
static inline int verify_result(const float *ref, const float *got,
                                 int size, float tol)
{
    int errors = 0;
    for (int i = 0; i < size; i++) {
        float diff = fabsf(ref[i] - got[i]);
        float threshold = tol * (fabsf(ref[i]) + 1e-5f);
        if (diff > threshold) {
            if (errors < 5)
                fprintf(stderr,
                        "  MISMATCH [%d]: ref=%.6f  got=%.6f  diff=%.2e\n",
                        i, ref[i], got[i], diff);
            errors++;
        }
    }
    if (errors > 0)
        fprintf(stderr, "  Total errors: %d / %d\n", errors, size);
    return (errors == 0);
}

/* GPU info */

static inline void print_device_info(void)
{
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    printf("═══════════════════════════════════════════════════════════\n");
    printf("  GPU: %s\n", prop.name);
    printf("  Compute Capability : %d.%d\n",
           prop.major, prop.minor);
    printf("  SMs                : %d\n", prop.multiProcessorCount);
    printf("  CUDA Cores/SM      : ~128 (Ampere)\n");
    printf("  Max threads/block  : %d\n", prop.maxThreadsPerBlock);
    printf("  Shared mem/block   : %zu KB\n",
           prop.sharedMemPerBlock / 1024);
    printf("  L2 Cache           : %d MB\n",
           prop.l2CacheSize / (1024 * 1024));
    printf("  Global memory      : %zu MB\n",
           prop.totalGlobalMem / (1024 * 1024));
    printf("  Memory bus width   : %d-bit\n", prop.memoryBusWidth);
    printf("═══════════════════════════════════════════════════════════\n\n");
}

/* Print results */

static inline void print_result(const char *name, int N, float ms,
                                 double gflops, int correct)
{
    printf("  %-40s | N=%4d | %8.3f ms | %8.2f GFLOPS | %s\n",
           name, N, ms, gflops, correct ? "OK" : "FAIL");
}

static inline void print_header(void)
{
    printf("  %-40s | %6s | %11s | %14s | %s\n",
           "Implementation", "Size", "Time", "Performance", "Correct");
    printf("  %s\n",
           "─────────────────────────────────────────────────────────"
           "──────────────────────────");
}

/* Per-run statistics */

typedef struct {
    float  mean_ms;
    float  min_ms;
    float  max_ms;
    float  std_ms;
    double mean_gflops;
    float  power_w;          /* W, -1 if not measured */
    float  gflops_per_watt;  
} RunStats;

static inline RunStats compute_stats(float *times, int n, long M, long N, long K)
{
    RunStats s;
    float sum = 0.0f, mn = 1e30f, mx = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        sum += times[i];
        if (times[i] < mn) mn = times[i];
        if (times[i] > mx) mx = times[i];
    }
    s.mean_ms = sum / (float)n;
    s.min_ms  = mn;
    s.max_ms  = mx;
    float var = 0.0f;
    for (i = 0; i < n; i++) {
        float d = times[i] - s.mean_ms;
        var += d * d;
    }
    s.std_ms         = (n > 1) ? sqrtf(var / (float)(n - 1)) : 0.0f;
    s.mean_gflops    = calc_gflops(M, N, K, s.mean_ms);
    s.power_w        = -1.0f;
    s.gflops_per_watt = -1.0f;
    return s;
}

/* arithmetic intensity: 2MNK / ((MK + KN + MN) * 4) FLOP/byte */
static inline double calc_arith_intensity(long M, long N, long K)
{
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double bytes = ((double)(M * K) + (double)(K * N) + (double)(M * N))
                   * (double)sizeof(float);
    return flops / bytes;
}
