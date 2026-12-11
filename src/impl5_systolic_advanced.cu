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

#include "impl5_systolic_advanced.h"

__global__ void systolic_advanced_kernel(const float * __restrict__ A,
                                          const float * __restrict__ B,
                                          float *       __restrict__ C,
                                          int M, int N, int K)
{

    __shared__ float As[2][SA_ADV_TILE][SA_ADV_TILE];
    __shared__ float Bs[2][SA_ADV_TILE][SA_ADV_TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int base_row = blockIdx.y * SA_ADV_TILE + ty * SA_ADV_REG;
    int base_col = blockIdx.x * SA_ADV_TILE + tx * SA_ADV_REG;

    float c_frag[SA_ADV_REG][SA_ADV_REG] = {{0.0f}};

    int num_tiles = (K + SA_ADV_TILE - 1) / SA_ADV_TILE;

    {
        int t = 0;

        #pragma unroll
        for (int r = 0; r < SA_ADV_REG; r++) {
            int a_row = base_row + r;
            int a_col = t * SA_ADV_TILE + tx * SA_ADV_REG;
            #pragma unroll
            for (int s = 0; s < SA_ADV_REG; s++) {
                int ac = a_col + s;
                As[0][ty * SA_ADV_REG + r][tx * SA_ADV_REG + s] =
                    (a_row < M && ac < K) ? A[a_row * K + ac] : 0.0f;
            }
        }
        #pragma unroll
        for (int r = 0; r < SA_ADV_REG; r++) {
            int b_row = t * SA_ADV_TILE + ty * SA_ADV_REG + r;
            int b_col = base_col;
            #pragma unroll
            for (int s = 0; s < SA_ADV_REG; s++) {
                int bc = b_col + s;
                Bs[0][ty * SA_ADV_REG + r][tx * SA_ADV_REG + s] =
                    (b_row < K && bc < N) ? B[b_row * N + bc] : 0.0f;
            }
        }
    }
    __syncthreads();

    int cur = 0;

    for (int t = 0; t < num_tiles; t++) {
        int nxt = 1 - cur;

        if (t + 1 < num_tiles) {
            #pragma unroll
            for (int r = 0; r < SA_ADV_REG; r++) {
                int a_row = base_row + r;
                int a_col = (t + 1) * SA_ADV_TILE + tx * SA_ADV_REG;
                #pragma unroll
                for (int s = 0; s < SA_ADV_REG; s++) {
                    int ac = a_col + s;
                    As[nxt][ty * SA_ADV_REG + r][tx * SA_ADV_REG + s] =
                        (a_row < M && ac < K) ? A[a_row * K + ac] : 0.0f;
                }
            }
            #pragma unroll
            for (int r = 0; r < SA_ADV_REG; r++) {
                int b_row = (t + 1) * SA_ADV_TILE + ty * SA_ADV_REG + r;
                int b_col = base_col;
                #pragma unroll
                for (int s = 0; s < SA_ADV_REG; s++) {
                    int bc = b_col + s;
                    Bs[nxt][ty * SA_ADV_REG + r][tx * SA_ADV_REG + s] =
                        (b_row < K && bc < N) ? B[b_row * N + bc] : 0.0f;
                }
            }
        }

        for (int k = 0; k < SA_ADV_TILE; k++) {

            float a_frag[SA_ADV_REG];
            #pragma unroll
            for (int r = 0; r < SA_ADV_REG; r++)
                a_frag[r] = As[cur][ty * SA_ADV_REG + r][k];

            float b_frag[SA_ADV_REG];
            #pragma unroll
            for (int s = 0; s < SA_ADV_REG; s++)
                b_frag[s] = Bs[cur][k][tx * SA_ADV_REG + s];

            #pragma unroll
            for (int r = 0; r < SA_ADV_REG; r++)
                #pragma unroll
                for (int s = 0; s < SA_ADV_REG; s++)
                    c_frag[r][s] += a_frag[r] * b_frag[s];
        }

        cur = nxt;
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < SA_ADV_REG; r++) {
        int out_row = base_row + r;
        if (out_row >= M) continue;
        #pragma unroll
        for (int s = 0; s < SA_ADV_REG; s++) {
            int out_col = base_col + s;
            if (out_col < N)
                C[out_row * N + out_col] = c_frag[r][s];
        }
    }
}

float systolic_advanced_gemm(const float *h_A, const float *h_B, float *h_C,
                              int M, int N, int K,
                              int warmup_runs, int timed_runs)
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

    dim3 block(SA_ADV_BSIZE, SA_ADV_BSIZE);
    dim3 grid((N + SA_ADV_TILE - 1) / SA_ADV_TILE,
              (M + SA_ADV_TILE - 1) / SA_ADV_TILE);

    for (int i = 0; i < warmup_runs; i++)
        systolic_advanced_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer_create(&timer);
    timer_start(&timer);

    for (int i = 0; i < timed_runs; i++)
        systolic_advanced_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);

    float ms = timer_stop(&timer) / timed_runs;
    timer_destroy(&timer);

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return ms;
}

void systolic_advanced_launch(float *d_A, float *d_B, float *d_C, int M, int N, int K)
{
    dim3 block(SA_ADV_BSIZE, SA_ADV_BSIZE);
    dim3 grid((N + SA_ADV_TILE - 1) / SA_ADV_TILE,
              (M + SA_ADV_TILE - 1) / SA_ADV_TILE);
    systolic_advanced_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}

#ifdef SYSTOLIC_ADV_STANDALONE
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

    float ms = systolic_advanced_gemm(h_A, h_B, h_C, N, N, N, 2, 10);
    double gf = calc_gflops(N, N, N, ms);

    printf("systolic_adv N=%d  %.3f ms  %.2f GFLOPS\n", N, ms, gf);

    free(h_A); free(h_B); free(h_C);
    return 0;
}
#endif
