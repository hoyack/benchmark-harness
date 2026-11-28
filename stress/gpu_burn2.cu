// Deeper GPU burn: tensor-core FP16 GEMM, with optional burst (di/dt) mode.
//
// Why this exists, after a 30-minute FP32 saturation test at 448W survived:
//
//  * The FP32 SGEMM burner never touches the tensor cores. Every workload that
//    actually crashes this machine -- LLM inference, ComfyUI/diffusion, video
//    ML -- is FP16/BF16 tensor-core work, which has markedly higher power
//    density per clock than FP32 on Ampere.
//
//  * Those workloads are also BURSTY. PSU over-current protection trips on
//    current slew rate (di/dt), not on average watts, so a rock-steady 448W
//    can be safe while a load oscillating between idle and full produces
//    transients far above its own average. Burst mode exercises that.
//
//  * Each of the four observed crash conditions involves TWO INDEPENDENT
//    workloads, one per GPU, rather than one workload split across both. Run
//    one instance per GPU with CUDA_VISIBLE_DEVICES to match that.
//
// Modes:
//   steady          continuous tensor-core GEMM
//   burst <hz>      alternate full-load / idle at <hz>, 50% duty
//   mixed           alternate compute-bound GEMM and bandwidth-bound copy
//                   phases, mimicking LLM prefill/decode alternation
//
// Build:
//   nvcc -O3 -arch=sm_86 -o gpu_burn2.exe gpu_burn2.cu -lcublas
// Run:
//   CUDA_VISIBLE_DEVICES=0 ./gpu_burn2.exe <seconds> <dim> <vram_mib> <mode> [hz]

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <chrono>
#include <thread>
#include <vector>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t _e = (call);                                           \
        if (_e != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at line %d\n",                  \
                    cudaGetErrorString(_e), __LINE__);                     \
            return 2;                                                      \
        }                                                                  \
    } while (0)

static double now_ms()
{
    using namespace std::chrono;
    return duration<double, std::milli>(
               steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    int seconds     = (argc > 1) ? atoi(argv[1]) : 60;
    int n           = (argc > 2) ? atoi(argv[2]) : 8192;
    long targetMiB  = (argc > 3) ? atol(argv[3]) : 20000;
    const char* mode = (argc > 4) ? argv[4] : "steady";
    double hz       = (argc > 5) ? atof(argv[5]) : 10.0;

    int dev = 0;
    CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, dev));

    size_t freeB = 0, totalB = 0;
    CHECK(cudaMemGetInfo(&freeB, &totalB));

    // FP16 operands: 2 bytes per element.
    size_t bufBytes = (size_t)n * n * sizeof(__half);
    size_t targetBytes = (size_t)targetMiB * 1024ULL * 1024ULL;
    size_t margin = 1200ULL * 1024ULL * 1024ULL;
    if (targetBytes + margin > freeB)
        targetBytes = (freeB > margin) ? (freeB - margin) : (freeB / 2);
    int nbuf = (int)(targetBytes / bufBytes);
    if (nbuf < 3) nbuf = 3;

    printf("burn2: %s sm_%d%d  %dx%d FP16 tensor GEMM  mode=%s",
           prop.name, prop.major, prop.minor, n, n, mode);
    if (strcmp(mode, "burst") == 0) printf(" %.1fHz", hz);
    printf("  %ds\n", seconds);
    fflush(stdout);

    std::vector<__half*> buf(nbuf, NULL);
    __half* host = (__half*)malloc(bufBytes);
    if (!host) { fprintf(stderr, "host alloc failed\n"); return 2; }
    for (size_t i = 0; i < (size_t)n * n; i++)
        host[i] = __float2half((float)((i % 997) + 1) * 0.001f);

    int made = 0;
    for (int i = 0; i < nbuf; i++) {
        if (cudaMalloc(&buf[i], bufBytes) != cudaSuccess) break;
        if (i < 3) CHECK(cudaMemcpy(buf[i], host, bufBytes, cudaMemcpyHostToDevice));
        else       CHECK(cudaMemcpy(buf[i], buf[i % 3], bufBytes, cudaMemcpyDeviceToDevice));
        made = i + 1;
    }
    free(host);
    if (made < 3) { fprintf(stderr, "could not allocate 3 buffers\n"); return 2; }
    nbuf = made;

    size_t afterFree = 0;
    CHECK(cudaMemGetInfo(&afterFree, &totalB));
    printf("  %d buffers x %.0f MiB; VRAM %.1f of %.1f GiB used\n",
           nbuf, bufBytes / 1048576.0,
           (totalB - afterFree) / 1073741824.0, totalB / 1073741824.0);
    fflush(stdout);

    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate failed\n"); return 2;
    }
    // Tensor-core math is the point of this burner.
    cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);

    const float alpha = 1.0f, beta = 0.0f;
    time_t start = time(NULL);
    unsigned long long iters = 0, bursts = 0, copies = 0;
    const int batch = 8;
    int a = 0, b = 1, c = 2;
    double period_ms = (hz > 0.0) ? (1000.0 / hz) : 100.0;
    bool burst = (strcmp(mode, "burst") == 0);
    bool mixed = (strcmp(mode, "mixed") == 0);
    int phase = 0;

    while (difftime(time(NULL), start) < seconds) {
        if (mixed && (phase++ % 2)) {
            // Bandwidth-bound phase: stream the whole working set.
            for (int i = 0; i < nbuf - 1; i++) {
                CHECK(cudaMemcpyAsync(buf[(i + 1) % nbuf], buf[i], bufBytes,
                                      cudaMemcpyDeviceToDevice));
                copies++;
            }
            CHECK(cudaDeviceSynchronize());
            continue;
        }

        double t0 = now_ms();
        int reps = burst ? 1000000 : batch;       // burst: run until the window closes
        for (int i = 0; i < reps; i++) {
            if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                             &alpha,
                             buf[a], CUDA_R_16F, n,
                             buf[b], CUDA_R_16F, n,
                             &beta,
                             buf[c], CUDA_R_16F, n,
                             CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP)
                != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "GemmEx failed at iter %llu\n", iters);
                return 2;
            }
            iters++;
            a = (a + 1) % nbuf;
            b = (b + 2) % nbuf;
            c = (c + 3) % nbuf;
            if (a == b) b = (b + 1) % nbuf;
            if (c == a || c == b) c = (c + 1) % nbuf;
            if (burst && (now_ms() - t0) >= period_ms * 0.5) break;
        }
        CHECK(cudaDeviceSynchronize());

        if (burst) {
            // Idle for the rest of the period. The abrupt drop from full draw
            // to near-idle, repeated, is the di/dt the PSU has to absorb.
            bursts++;
            double spent = now_ms() - t0;
            double rest = period_ms - spent;
            if (rest > 0.5) {
                std::this_thread::sleep_for(
                    std::chrono::microseconds((long long)(rest * 1000.0)));
            }
        }
    }

    double elapsed = difftime(time(NULL), start);
    if (elapsed < 1) elapsed = 1;
    double tflops = (2.0 * n * n * n * (double)iters) / (elapsed * 1e12);
    printf("burn2 done: %llu GEMMs", iters);
    if (burst) printf(", %llu burst cycles", bursts);
    if (mixed) printf(", %llu stream copies", copies);
    printf(" in %.0fs = %.1f TFLOP/s (FP16 tensor)\n", elapsed, tflops);

    cublasDestroy(h);
    for (int i = 0; i < nbuf; i++) if (buf[i]) cudaFree(buf[i]);
    return 0;
}
