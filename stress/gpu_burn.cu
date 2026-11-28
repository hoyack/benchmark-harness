// Sustained-maximum GPU load: compute AND memory, via back-to-back cuBLAS
// SGEMM cycled across buffers that fill most of VRAM.
//
// Two reasons it is built this way:
//
//  1. LLM inference cannot saturate two GPUs at once on this box -- ollama
//     uses layer-split pipeline parallelism, so the cards take turns and each
//     sits at 40-50% utilisation. One process per GPU (pin with
//     CUDA_VISIBLE_DEVICES) drives both independently to ~100%.
//
//  2. A small working set would sit in L2 and leave the memory subsystem idle.
//     GDDR6X is a large share of a 3090's board power, so the operand buffers
//     are allocated to fill a target amount of VRAM and the GEMM rotates
//     through them. That holds capacity AND forces continuous off-chip
//     traffic, which is what makes this a true worst-case draw.
//
// Build:
//   nvcc -O3 -arch=sm_86 -o gpu_burn.exe gpu_burn.cu -lcublas
// Run:
//   CUDA_VISIBLE_DEVICES=0 ./gpu_burn.exe <seconds> [dim] [target_vram_mib]

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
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

int main(int argc, char** argv)
{
    int seconds   = (argc > 1) ? atoi(argv[1]) : 60;
    int n         = (argc > 2) ? atoi(argv[2]) : 8192;
    long targetMiB = (argc > 3) ? atol(argv[3]) : 20000;

    int dev = 0;
    CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, dev));

    size_t freeB = 0, totalB = 0;
    CHECK(cudaMemGetInfo(&freeB, &totalB));

    size_t bufBytes = (size_t)n * n * sizeof(float);
    size_t targetBytes = (size_t)targetMiB * 1024ULL * 1024ULL;
    // Never ask for more than is actually free, less a margin for the cuBLAS
    // workspace and driver overhead.
    size_t margin = 1024ULL * 1024ULL * 1024ULL;
    if (targetBytes + margin > freeB) {
        targetBytes = (freeB > margin) ? (freeB - margin) : (freeB / 2);
    }
    int nbuf = (int)(targetBytes / bufBytes);
    if (nbuf < 3) nbuf = 3;   // need at least A, B, C

    printf("burn: %s sm_%d%d  %dx%d SGEMM  %ds\n",
           prop.name, prop.major, prop.minor, n, n, seconds);
    printf("  VRAM %.1f GiB free of %.1f; allocating %d buffers x %.0f MiB = %.1f GiB\n",
           freeB / 1073741824.0, totalB / 1073741824.0,
           nbuf, bufBytes / 1048576.0, (nbuf * bufBytes) / 1073741824.0);
    fflush(stdout);

    std::vector<float*> buf(nbuf, NULL);
    float* host = (float*)malloc(bufBytes);
    if (!host) { fprintf(stderr, "host alloc failed\n"); return 2; }
    // Non-trivial values: all-zero operands can let the hardware shortcut and
    // under-draw.
    for (size_t i = 0; i < (size_t)n * n; i++)
        host[i] = (float)((i % 1000) + 1) * 0.001f;

    for (int i = 0; i < nbuf; i++) {
        if (cudaMalloc(&buf[i], bufBytes) != cudaSuccess) {
            printf("  stopped allocating at buffer %d (out of VRAM)\n", i);
            nbuf = (i >= 3) ? i : 3;
            break;
        }
        // Seeding every buffer would take a long time at this size; seed the
        // first few and copy-on-device for the rest.
        if (i < 3) CHECK(cudaMemcpy(buf[i], host, bufBytes, cudaMemcpyHostToDevice));
        else       CHECK(cudaMemcpy(buf[i], buf[i % 3], bufBytes, cudaMemcpyDeviceToDevice));
    }
    free(host);

    size_t afterFree = 0;
    CHECK(cudaMemGetInfo(&afterFree, &totalB));
    printf("  allocated: VRAM now %.1f GiB used of %.1f\n",
           (totalB - afterFree) / 1073741824.0, totalB / 1073741824.0);
    fflush(stdout);

    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate failed\n");
        return 2;
    }

    const float alpha = 1.0f, beta = 0.0f;
    time_t start = time(NULL);
    unsigned long long iters = 0;
    const int batch = 8;      // queue several GEMMs per sync so the GPU never idles
    int a = 0, b = 1, c = 2;

    while (difftime(time(NULL), start) < seconds) {
        for (int i = 0; i < batch; i++) {
            if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                            &alpha, buf[a], n, buf[b], n, &beta, buf[c], n)
                != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "sgemm failed at iter %llu\n", iters);
                return 2;
            }
            iters++;
            // Rotate operands so the working set sweeps all of VRAM rather
            // than staying resident in L2.
            a = (a + 1) % nbuf;
            b = (b + 2) % nbuf;
            c = (c + 3) % nbuf;
            if (a == b) b = (b + 1) % nbuf;
            if (c == a || c == b) c = (c + 1) % nbuf;
        }
        CHECK(cudaDeviceSynchronize());
    }

    double elapsed = difftime(time(NULL), start);
    if (elapsed < 1) elapsed = 1;
    double tflops = (2.0 * n * n * n * (double)iters) / (elapsed * 1e12);
    printf("burn done: %llu GEMMs in %.0fs = %.1f TFLOP/s, %d buffers cycled\n",
           iters, elapsed, tflops, nbuf);

    cublasDestroy(h);
    for (int i = 0; i < nbuf; i++) if (buf[i]) cudaFree(buf[i]);
    return 0;
}
