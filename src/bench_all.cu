// Benchmark harness: times every implementation for each N, checks the result
// against cuBLAS (pedantic FP32) and samples power/clock through NVML.
// usage: bench_all <gpu_label> <out.csv> [N1,N2,...] [--profile]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "common.h"
#include "impl1_naive.h"
#include "impl2_tiled.h"
#include "impl3_systolic_os.h"
#include "impl4_systolic_wavefront.h"
#include "impl5_systolic_advanced.h"
#include "impl6_cublas.h"
#include "impl7_strassen.h"

#ifdef _WIN32
  #define NOMINMAX
  #include <windows.h>
#else
  #include <dlfcn.h>
#endif

// NVML is loaded at runtime
typedef int   nvmlReturn_t;
typedef void *nvmlDevice_t;
enum { NVML_CLOCK_SM = 1, NVML_TEMPERATURE_GPU = 0 };

struct Nvml {
    bool ok = false;
    nvmlDevice_t dev = nullptr;
    nvmlReturn_t (*init)(void) = nullptr;
    nvmlReturn_t (*shutdown)(void) = nullptr;
    nvmlReturn_t (*byPci)(const char *, nvmlDevice_t *) = nullptr;
    nvmlReturn_t (*power)(nvmlDevice_t, unsigned int *) = nullptr;
    nvmlReturn_t (*clock)(nvmlDevice_t, int, unsigned int *) = nullptr;
    nvmlReturn_t (*maxclock)(nvmlDevice_t, int, unsigned int *) = nullptr;
    nvmlReturn_t (*temp)(nvmlDevice_t, int, unsigned int *) = nullptr;
    nvmlReturn_t (*plimit)(nvmlDevice_t, unsigned int *) = nullptr;
    nvmlReturn_t (*drv)(char *, unsigned int) = nullptr;

    void load(int cudaDev) {
#ifdef _WIN32
        HMODULE h = LoadLibraryA("nvml.dll");
        auto sym = [&](const char *n) { return (void *)GetProcAddress(h, n); };
#else
        void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        auto sym = [&](const char *n) { return dlsym(h, n); };
#endif
        if (!h) { fprintf(stderr, "[NVML] library not found - power/clock disabled\n"); return; }
        init     = (decltype(init))    sym("nvmlInit_v2");
        shutdown = (decltype(shutdown))sym("nvmlShutdown");
        byPci    = (decltype(byPci))   sym("nvmlDeviceGetHandleByPciBusId_v2");
        power    = (decltype(power))   sym("nvmlDeviceGetPowerUsage");
        clock    = (decltype(clock))   sym("nvmlDeviceGetClockInfo");
        maxclock = (decltype(maxclock))sym("nvmlDeviceGetMaxClockInfo");
        temp     = (decltype(temp))    sym("nvmlDeviceGetTemperature");
        plimit   = (decltype(plimit))  sym("nvmlDeviceGetEnforcedPowerLimit");
        drv      = (decltype(drv))     sym("nvmlSystemGetDriverVersion");
        if (!init || !byPci || !power || !clock || init() != 0) {
            fprintf(stderr, "[NVML] init failed - power/clock disabled\n"); return;
        }
        char bus[32];
        CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof bus, cudaDev));
        if (byPci(bus, &dev) != 0) { fprintf(stderr, "[NVML] no handle for %s\n", bus); return; }
        ok = true;
    }
};

// power, SM clock and temperature every 10 ms
struct Sampler {
    Nvml *nv;
    std::atomic<bool> running{false};
    std::thread th;
    std::vector<float> p, clk, tmp;
    explicit Sampler(Nvml *n) : nv(n) {}
    void start() {
        p.clear(); clk.clear(); tmp.clear();
        if (!nv->ok) return;
        running = true;
        th = std::thread([this] {
            while (running) {
                unsigned int v = 0;
                if (nv->power(nv->dev, &v) == 0) p.push_back(v / 1000.0f);
                if (nv->clock(nv->dev, NVML_CLOCK_SM, &v) == 0) clk.push_back((float)v);
                if (nv->temp && nv->temp(nv->dev, NVML_TEMPERATURE_GPU, &v) == 0) tmp.push_back((float)v);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
    }
    void stop() { running = false; if (th.joinable()) th.join(); }
    // mean of the last 60% of the samples
    static float tailMean(const std::vector<float> &v) {
        if (v.empty()) return -1.0f;
        size_t s = v.size() * 2 / 5;
        double acc = 0; size_t n = 0;
        for (size_t i = s; i < v.size(); i++) { acc += v[i]; n++; }
        return n ? (float)(acc / n) : -1.0f;
    }
};

// cuBLAS with TF32 tensor cores
static cublasHandle_t g_tf32 = nullptr;
static void cublas_tf32_launch(float *A, float *B, float *C, int M, int N, int K) {
    const float a = 1.0f, b = 0.0f;
    cublasSetMathMode(g_tf32, CUBLAS_TF32_TENSOR_OP_MATH);
    cublasSgemm(g_tf32, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &a, B, N, A, K, &b, C, N);
}

typedef void (*LaunchFn)(float *, float *, float *, int, int, int);
struct Impl { const char *id; LaunchFn fn; int maxN; };

static const Impl IMPLS[] = {
    {"I1_naive",               naive_launch,              1 << 30},
    {"I2_tiled_T8",            tiled_t8_launch,           1 << 30},
    {"I2_tiled_T16",           tiled_t16_launch,          1 << 30},
    {"I2_tiled_T32",           tiled_t32_launch,          1 << 30},
    {"I3_systolic_os",         systolic_os_launch,        1 << 30},
    {"I4_systolic_wavefront",  systolic_wavefront_launch, 1024},
    {"I5_systolic_advanced",   systolic_advanced_launch,  1 << 30},
    {"I6_cublas_default",      cublas_launch,             1 << 30},
    {"I6_cublas_tf32",         cublas_tf32_launch,        1 << 30},
    {"I6_cublas_pedantic",     cublas_fp32_launch,        1 << 30},
    {"I7_strassen_1level",     strassen_launch,           1 << 30},
};

static int warmups(int N) { return N <= 2048 ? 5 : 3; }
static int timedRuns(int N) {
    if (N <= 256)  return 20;
    if (N <= 512)  return 15;
    if (N <= 1024) return 10;
    if (N <= 2048) return 8;
    if (N <= 4096) return 5;
    return 3;
}

static void kernel_info(FILE *meta, const char *name, const void *fn, int threads) {
    cudaFuncAttributes a;
    int blocks = 0;
    if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) { cudaGetLastError(); return; }
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, 0);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    double occ = 100.0 * blocks * threads / p.maxThreadsPerMultiProcessor;
    fprintf(meta, "kernel %-28s threads/block=%4d regs/thread=%3d static_smem=%6zu B "
                  "local(spill)=%zu B  max_blocks/SM=%2d  theor_occupancy=%.1f%%\n",
            name, threads, a.numRegs, a.sharedSizeBytes, a.localSizeBytes, blocks, occ);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <gpu_label> <out.csv> [N,...]\n", argv[0]); return 1; }
    const char *label = argv[1];
    std::string csvPath = argv[2];
    std::vector<int> sizes = {128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192};
    if (argc >= 4) {
        sizes.clear();
        for (char *t = strtok(argv[3], ","); t; t = strtok(nullptr, ",")) sizes.push_back(atoi(t));
    }
    const int maxN = *std::max_element(sizes.begin(), sizes.end());
    // --profile: one launch per kernel and size (for ncu)
    const bool profile = (argc >= 5 && strcmp(argv[4], "--profile") == 0);

    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    Nvml nv; nv.load(0);

    // metadata
    std::string metaPath = csvPath + ".meta.txt";
    FILE *meta = fopen(metaPath.c_str(), "w");
    int drvV = 0, rtV = 0, cublasV = 0;
    cudaDriverGetVersion(&drvV); cudaRuntimeGetVersion(&rtV);
    cublas_init();
    {
        cublasHandle_t h; cublasCreate(&h); cublasGetVersion(h, &cublasV); cublasDestroy(h);
    }
    char drvStr[96] = "n/a"; if (nv.ok && nv.drv) nv.drv(drvStr, sizeof drvStr);
    unsigned int pl = 0, mclk = 0;
    if (nv.ok && nv.plimit) nv.plimit(nv.dev, &pl);
    if (nv.ok && nv.maxclock) nv.maxclock(nv.dev, NVML_CLOCK_SM, &mclk);
    fprintf(meta, "gpu_label        %s\n", label);
    fprintf(meta, "device           %s  (CC %d.%d, %d SMs, %.0f MiB, L2 %d KiB)\n", prop.name, prop.major,
            prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1048576.0, prop.l2CacheSize / 1024);
    fprintf(meta, "driver           %s  (CUDA driver API %d)\n", drvStr, drvV);
    fprintf(meta, "cuda runtime     %d   cuBLAS %d   nvcc %d.%d\n", rtV, cublasV, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
    fprintf(meta, "power limit      %.1f W   max SM clock %u MHz\n", pl / 1000.0, mclk);
#ifdef BUILD_FLAGS
    fprintf(meta, "build flags      %s\n", BUILD_FLAGS);
#endif
    fprintf(meta, "sizes           ");
    for (int n : sizes) fprintf(meta, " %d", n);
    fprintf(meta, "\n\n");
    kernel_info(meta, "naive_gemm_kernel",          (const void *)naive_gemm_kernel,          32 * 32);
    kernel_info(meta, "tiled_gemm_kernel (T=32)",   (const void *)tiled_gemm_kernel,          32 * 32);
    kernel_info(meta, "systolic_os_kernel",         (const void *)systolic_os_kernel,         16 * 16);
    kernel_info(meta, "systolic_wavefront_kernel",  (const void *)systolic_wavefront_kernel,  16 * 16);
    kernel_info(meta, "systolic_advanced_kernel",   (const void *)systolic_advanced_kernel,
                SA_ADV_BSIZE * SA_ADV_BSIZE);
    fflush(meta);

    // buffers
    const size_t maxElems = (size_t)maxN * maxN;
    float *hA = alloc_host(maxN, maxN), *hB = alloc_host(maxN, maxN);
    float *hC = alloc_host(maxN, maxN), *hRef = alloc_host(maxN, maxN);
    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, maxElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, maxElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, maxElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, maxElems * sizeof(float)));
    cublasCreate(&g_tf32);
    strassen_init(maxN);

    FILE *csv = fopen(csvPath.c_str(), "w");
    fprintf(csv, "gpu,impl,N,warmup,runs,mean_ms,median_ms,min_ms,max_ms,std_ms,cv_pct,"
                 "gflops_mean,gflops_median,max_abs_err,max_rel_err,nan_count,"
                 "power_w,sm_clock_mhz,temp_c,power_samples\n");

    Sampler smp(&nv);
    printf("%-24s %6s %10s %10s %7s %10s %9s %7s %6s\n", "impl", "N", "mean_ms", "GFLOPS", "CV%",
           "rel_err", "power_W", "SM_MHz", "temp");

    for (int N : sizes) {
        const size_t n2 = (size_t)N * N, bytes = n2 * sizeof(float);
        srand(42);
        init_random(hA, (int)n2);
        init_random(hB, (int)n2);
        CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

        if (profile) {
            for (const Impl &im : IMPLS) {
                if (N > im.maxN) continue;
                printf("PROFILE %s N=%d\n", im.id, N); fflush(stdout);
                im.fn(dA, dB, dC, N, N, N);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            continue;
        }

        // reference: cuBLAS pedantic
        cublas_fp32_launch(dA, dB, dRef, N, N, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hRef, dRef, bytes, cudaMemcpyDeviceToHost));
        double refMax = 0;
        for (size_t i = 0; i < n2; i++) refMax = std::max(refMax, (double)fabsf(hRef[i]));

        if (N <= 512) {   // reference vs CPU
            cpu_gemm(hA, hB, hC, N, N, N);
            double e = 0;
            for (size_t i = 0; i < n2; i++) e = std::max(e, (double)fabsf(hC[i] - hRef[i]));
            fprintf(meta, "N=%d  cuBLAS pedantic vs CPU reference: max_rel_err = %.3e\n", N, e / refMax);
            fflush(meta);
        }

        const int W = warmups(N), R = timedRuns(N);
        for (const Impl &im : IMPLS) {
            if (N > im.maxN) continue;
            CUDA_CHECK(cudaMemset(dC, 0xFF, bytes));   // NaN fill

            for (int w = 0; w < W; w++) im.fn(dA, dB, dC, N, N, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<cudaEvent_t> e0(R), e1(R);
            for (int r = 0; r < R; r++) { cudaEventCreate(&e0[r]); cudaEventCreate(&e1[r]); }
            for (int r = 0; r < R; r++) {
                cudaEventRecord(e0[r]);
                im.fn(dA, dB, dC, N, N, N);
                cudaEventRecord(e1[r]);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> t(R);
            for (int r = 0; r < R; r++) {
                cudaEventElapsedTime(&t[r], e0[r], e1[r]);
                cudaEventDestroy(e0[r]); cudaEventDestroy(e1[r]);
            }
            double mean = 0; for (float v : t) mean += v; mean /= R;
            double var = 0;  for (float v : t) var += (v - mean) * (v - mean);
            double sd = R > 1 ? sqrt(var / (R - 1)) : 0;
            std::vector<float> s = t; std::sort(s.begin(), s.end());
            double med = (R % 2) ? s[R / 2] : 0.5 * (s[R / 2 - 1] + s[R / 2]);

            CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
            double maxAbs = 0; long nans = 0;
            for (size_t i = 0; i < n2; i++) {
                if (!std::isfinite(hC[i])) { nans++; continue; }
                maxAbs = std::max(maxAbs, (double)fabsf(hC[i] - hRef[i]));
            }
            double rel = maxAbs / refMax;

            // power / clock: ~1.5 s back-to-back
            float pw = -1, clk = -1, tc = -1; size_t ns = 0;
            if (nv.ok && N >= 512) {
                smp.start();
                auto t0 = std::chrono::steady_clock::now();
                int launched = 0;
                while (true) {
                    im.fn(dA, dB, dC, N, N, N);
                    launched++;
                    if (launched % 4 == 0 || mean > 50.0) CUDA_CHECK(cudaDeviceSynchronize());
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (el > 1.5 && launched >= 2) break;
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                smp.stop();
                pw = Sampler::tailMean(smp.p); clk = Sampler::tailMean(smp.clk); tc = Sampler::tailMean(smp.tmp);
                ns = smp.p.size();
            }

            double gfMean = 2.0 * N * (double)N * N / (mean * 1e6);
            double gfMed  = 2.0 * N * (double)N * N / (med * 1e6);
            fprintf(csv, "%s,%s,%d,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.3f,%.1f,%.1f,%.4e,%.4e,%ld,%.1f,%.0f,%.0f,%zu\n",
                    label, im.id, N, W, R, mean, med, s.front(), s.back(), sd, 100.0 * sd / mean,
                    gfMean, gfMed, maxAbs, rel, nans, pw, clk, tc, ns);
            fflush(csv);
            printf("%-24s %6d %10.4f %10.1f %7.2f %10.2e %9.1f %7.0f %6.0f%s\n", im.id, N, mean, gfMean,
                   100.0 * sd / mean, rel, pw, clk, tc, nans ? "  <-- NaN/unwritten!" : "");
            fflush(stdout);
        }
    }

    fclose(csv); fclose(meta);
    strassen_cleanup(); cublas_cleanup(); cublasDestroy(g_tf32);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dRef);
    free(hA); free(hB); free(hC); free(hRef);
    if (nv.ok && nv.shutdown) nv.shutdown();
    printf("done -> %s\n", csvPath.c_str());
    return 0;
}
