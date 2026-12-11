#include "impl7_strassen.h"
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


#define STR_TILE  16

static float *g_ws   = NULL;

__global__ void str_extract(const float * __restrict__ src,
                             float       * __restrict__ dst,
                             int N, int M, int r0, int c0)
{
    int r = blockIdx.y * STR_TILE + threadIdx.y;
    int c = blockIdx.x * STR_TILE + threadIdx.x;
    if (r < M && c < M)
        dst[r * M + c] = src[(r + r0) * N + (c + c0)];
}

__global__ void str_write(const float * __restrict__ src,
                           float       * __restrict__ dst,
                           int N, int M, int r0, int c0)
{
    int r = blockIdx.y * STR_TILE + threadIdx.y;
    int c = blockIdx.x * STR_TILE + threadIdx.x;
    if (r < M && c < M)
        dst[(r + r0) * N + (c + c0)] = src[r * M + c];
}

__global__ void str_add(const float * __restrict__ A,
                        const float * __restrict__ B,
                        float       * __restrict__ dst,
                        int size)
{
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < size) dst[i] = A[i] + B[i];
}

__global__ void str_sub(const float * __restrict__ A,
                        const float * __restrict__ B,
                        float       * __restrict__ dst,
                        int size)
{
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < size) dst[i] = A[i] - B[i];
}

__global__ void str_gemm(const float * __restrict__ A,
                          const float * __restrict__ B,
                          float       * __restrict__ C,
                          int M)
{
    __shared__ float As[STR_TILE][STR_TILE];
    __shared__ float Bs[STR_TILE][STR_TILE];

    int row = blockIdx.y * STR_TILE + threadIdx.y;
    int col = blockIdx.x * STR_TILE + threadIdx.x;
    float acc = 0.0f;

    int ntiles = (M + STR_TILE - 1) / STR_TILE;
    for (int t = 0; t < ntiles; t++) {
        int ka = t * STR_TILE + threadIdx.x;
        int kb = t * STR_TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ka < M) ? A[row * M + ka] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (col < M && kb < M) ? B[kb  * M + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < STR_TILE; k++)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < M) C[row * M + col] = acc;
}

void strassen_init(int max_N)
{
    int    M     = max_N / 2;
    size_t total = (size_t)17 * M * M * sizeof(float);

    if (g_ws) CUDA_CHECK(cudaFree(g_ws));
    CUDA_CHECK(cudaMalloc(&g_ws, total));
    CUDA_CHECK(cudaMemset(g_ws, 0, total));

    printf("  [Strassen] workspace: %.1f MB  (max N=%d, M=%d)\n",
           (double)total / (1024.0 * 1024.0), max_N, M);
}

void strassen_cleanup(void)
{
    if (g_ws) { cudaFree(g_ws); g_ws = NULL; }
}

void strassen_launch(float *d_A, float *d_B, float *d_C,
                     int , int N, int )
{
    int M  = N / 2;
    int sz = M * M;

    float *A11 = g_ws +  0*sz,  *A12 = g_ws +  1*sz;
    float *A21 = g_ws +  2*sz,  *A22 = g_ws +  3*sz;
    float *B11 = g_ws +  4*sz,  *B12 = g_ws +  5*sz;
    float *B21 = g_ws +  6*sz,  *B22 = g_ws +  7*sz;
    float *P1  = g_ws +  8*sz,  *P2  = g_ws +  9*sz;
    float *P3  = g_ws + 10*sz,  *P4  = g_ws + 11*sz;
    float *P5  = g_ws + 12*sz,  *P6  = g_ws + 13*sz;
    float *P7  = g_ws + 14*sz;
    float *T1  = g_ws + 15*sz,  *T2  = g_ws + 16*sz;

    dim3 blk2d(STR_TILE, STR_TILE);
    dim3 grd2d((M + STR_TILE - 1) / STR_TILE,
               (M + STR_TILE - 1) / STR_TILE);
    int  grd1d = (sz + 255) / 256;

    str_extract<<<grd2d, blk2d>>>(d_A, A11, N, M,  0,  0);
    str_extract<<<grd2d, blk2d>>>(d_A, A12, N, M,  0,  M);
    str_extract<<<grd2d, blk2d>>>(d_A, A21, N, M,  M,  0);
    str_extract<<<grd2d, blk2d>>>(d_A, A22, N, M,  M,  M);
    str_extract<<<grd2d, blk2d>>>(d_B, B11, N, M,  0,  0);
    str_extract<<<grd2d, blk2d>>>(d_B, B12, N, M,  0,  M);
    str_extract<<<grd2d, blk2d>>>(d_B, B21, N, M,  M,  0);
    str_extract<<<grd2d, blk2d>>>(d_B, B22, N, M,  M,  M);

    str_add<<<grd1d, 256>>>(A11, A22, T1, sz);
    str_add<<<grd1d, 256>>>(B11, B22, T2, sz);
    str_gemm<<<grd2d, blk2d>>>(T1, T2, P1, M);

    str_add<<<grd1d, 256>>>(A21, A22, T1, sz);
    str_gemm<<<grd2d, blk2d>>>(T1, B11, P2, M);

    str_sub<<<grd1d, 256>>>(B12, B22, T1, sz);
    str_gemm<<<grd2d, blk2d>>>(A11, T1, P3, M);

    str_sub<<<grd1d, 256>>>(B21, B11, T1, sz);
    str_gemm<<<grd2d, blk2d>>>(A22, T1, P4, M);

    str_add<<<grd1d, 256>>>(A11, A12, T1, sz);
    str_gemm<<<grd2d, blk2d>>>(T1, B22, P5, M);

    str_sub<<<grd1d, 256>>>(A21, A11, T1, sz);
    str_add<<<grd1d, 256>>>(B11, B12, T2, sz);
    str_gemm<<<grd2d, blk2d>>>(T1, T2, P6, M);

    str_sub<<<grd1d, 256>>>(A12, A22, T1, sz);
    str_add<<<grd1d, 256>>>(B21, B22, T2, sz);
    str_gemm<<<grd2d, blk2d>>>(T1, T2, P7, M);

    str_add<<<grd1d, 256>>>(P1, P4, T1, sz);
    str_sub<<<grd1d, 256>>>(T1, P5, T2, sz);
    str_add<<<grd1d, 256>>>(T2, P7, T1, sz);
    str_write<<<grd2d, blk2d>>>(T1, d_C, N, M, 0, 0);

    str_add<<<grd1d, 256>>>(P3, P5, T1, sz);
    str_write<<<grd2d, blk2d>>>(T1, d_C, N, M, 0, M);

    str_add<<<grd1d, 256>>>(P2, P4, T1, sz);
    str_write<<<grd2d, blk2d>>>(T1, d_C, N, M, M, 0);

    str_sub<<<grd1d, 256>>>(P1, P2, T1, sz);
    str_add<<<grd1d, 256>>>(T1, P3, T2, sz);
    str_add<<<grd1d, 256>>>(T2, P6, T1, sz);
    str_write<<<grd2d, blk2d>>>(T1, d_C, N, M, M, M);

}

#ifdef STRASSEN_STANDALONE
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

    strassen_init(N);

    for (int i = 0; i < 2; i++)
        strassen_launch(d_A, d_B, d_C, N, N, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer_create(&timer);
    timer_start(&timer);
    for (int i = 0; i < 5; i++)
        strassen_launch(d_A, d_B, d_C, N, N, N);
    float ms = timer_stop(&timer) / 5.0f;
    timer_destroy(&timer);

    strassen_cleanup();

    double gf = calc_gflops(N, N, N, ms);
    printf("strassen N=%d  %.3f ms  %.2f GFLOPS\n", N, ms, gf);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
#endif
