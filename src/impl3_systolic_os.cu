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

#include "impl3_systolic_os.h"

__global__ void systolic_os_kernel(const float * __restrict__ A,
                                    const float * __restrict__ B,
                                    float *       __restrict__ C,
                                    int M, int N, int K)
{

    __shared__ float a_pipe[SA_OS_SIZE][SA_OS_SIZE];
    __shared__ float b_pipe[SA_OS_SIZE][SA_OS_SIZE];

    int pe_row = threadIdx.y;
    int pe_col = threadIdx.x;

    int global_row = blockIdx.y * SA_OS_SIZE + pe_row;
    int global_col = blockIdx.x * SA_OS_SIZE + pe_col;

    float c_acc = 0.0f;

    int num_phases = (K + SA_OS_SIZE - 1) / SA_OS_SIZE;

    for (int phase = 0; phase < num_phases; phase++) {

        int a_col = phase * SA_OS_SIZE + pe_col;
        int b_row = phase * SA_OS_SIZE + pe_row;

        a_pipe[pe_row][pe_col] =
            (global_row < M && a_col < K) ? A[global_row * K + a_col] : 0.0f;

        b_pipe[pe_row][pe_col] =
            (b_row < K && global_col < N) ? B[b_row * N + global_col] : 0.0f;

        __syncthreads();

        for (int pulse = 0; pulse < SA_OS_SIZE; pulse++) {

            c_acc += a_pipe[pe_row][pulse] * b_pipe[pulse][pe_col];
        }

        __syncthreads();
    }

    if (global_row < M && global_col < N)
        C[global_row * N + global_col] = c_acc;
}

float systolic_os_gemm(const float *h_A, const float *h_B, float *h_C,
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

    dim3 block(SA_OS_SIZE, SA_OS_SIZE);
    dim3 grid((N + SA_OS_SIZE - 1) / SA_OS_SIZE,
              (M + SA_OS_SIZE - 1) / SA_OS_SIZE);

    for (int i = 0; i < warmup_runs; i++)
        systolic_os_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer_create(&timer);
    timer_start(&timer);

    for (int i = 0; i < timed_runs; i++)
        systolic_os_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);

    float ms = timer_stop(&timer) / timed_runs;
    timer_destroy(&timer);

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return ms;
}

void systolic_os_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{
    dim3 block(SA_OS_SIZE, SA_OS_SIZE);
    dim3 grid((N + SA_OS_SIZE - 1) / SA_OS_SIZE,
              (M + SA_OS_SIZE - 1) / SA_OS_SIZE);
    systolic_os_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}

#ifdef SYSTOLIC_OS_STANDALONE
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

    float ms = systolic_os_gemm(h_A, h_B, h_C, N, N, N, 2, 10);
    double gf = calc_gflops(N, N, N, ms);

    printf("systolic_os N=%d  %.3f ms  %.2f GFLOPS\n", N, ms, gf);

    free(h_A); free(h_B); free(h_C);
    return 0;
}
#endif
