// GEMM 优化实验：C[M,K] = A[M,N] * B[N,K]（行优先）
// 每个优化版本一个 kernel，main() 做正确性自测，--bench 做多版本交替计时。
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n",              \
                         cudaGetErrorString(err), __FILE__, __LINE__);     \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

constexpr int TILE = 16;

// ---- V0: 朴素实现 ------------------------------------------------------
// 每个线程负责 C 的一个元素，沿归约维 N 每次都直接读全局内存的 A、B。
__global__ void gemm_base(const float* A, const float* B, float* C,
                          int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= K) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += A[row * N + i] * B[i * K + col];
    }
    C[row * K + col] = sum;
}

// ---- V1: 共享内存分块（TILE x TILE） ------------------------------------
// 一个 block 算 C 的一个 TILE x TILE 块；沿 N 分块循环，
// 每块的 A 块与 B 块先搬进共享内存，供每个乘加复用 TILE 次。
__global__ void gemm_v1(const float* A, const float* B, float* C,
                        int M, int N, int K) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    const int ntiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < ntiles; ++t) {
        const int aCol = t * TILE + threadIdx.x;   // A 的列，沿 N
        const int bRow = t * TILE + threadIdx.y;   // B 的行，沿 N
        tileA[threadIdx.y][threadIdx.x] =
            (row < M && aCol < N) ? A[row * N + aCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] =
            (bRow < N && col < K) ? B[bRow * K + col] : 0.0f;
        __syncthreads();

        for (int i = 0; i < TILE; ++i) {
            sum += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < K) C[row * K + col] = sum;
}

// ---- 版本调度 -----------------------------------------------------------
static const char* const VARIANT_NAMES[] = {"gemm_base", "gemm_v1"};
constexpr int NUM_VARIANTS = 2;

static void launchGemm(int variant, const float* A, const float* B, float* C,
                       int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid((K + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    if (variant == 0) {
        gemm_base<<<grid, block>>>(A, B, C, M, N, K);
    } else {
        gemm_v1<<<grid, block>>>(A, B, C, M, N, K);
    }
}

// 当前最优版本；后续每加一版优化在这里切换。
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    launchGemm(1, A, B, C, M, N, K);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}

static unsigned int rng_state = 12345u;

static float randFloat() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return static_cast<float>((rng_state >> 8) % 2001) / 1000.0f - 1.0f;
}

static bool test(int M, int N, int K, int variant) {
    const size_t sizeC = static_cast<size_t>(M) * K;
    std::vector<float> hA(static_cast<size_t>(M) * N);
    std::vector<float> hB(static_cast<size_t>(N) * K);
    std::vector<float> hC(sizeC);
    std::vector<float> ref(sizeC);

    rng_state = 12345u;
    for (float& x : hA) x = randFloat();
    for (float& x : hB) x = randFloat();

    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < K; ++c) {
            double sum = 0.0;
            for (int i = 0; i < N; ++i) {
                sum += static_cast<double>(hA[static_cast<size_t>(r) * N + i]) *
                       static_cast<double>(hB[static_cast<size_t>(i) * K + c]);
            }
            ref[static_cast<size_t>(r) * K + c] = static_cast<float>(sum);
        }
    }

    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
    CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
    CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
    CHECK(cudaMalloc(&dC, sizeC * sizeof(float)));
    CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

    launchGemm(variant, dA, dB, dC, M, N, K);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(hC.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (size_t i = 0; i < sizeC; ++i) {
        max_diff = std::fmax(max_diff, std::fabs(hC[i] - ref[i]));
    }
    const bool ok = max_diff < 1e-3f;
    std::printf("%-10s M=%-5d N=%-5d K=%-5d max_diff=%-12.4g %s\n",
                VARIANT_NAMES[variant], M, N, K, max_diff, ok ? "PASS" : "FAIL");

    CHECK(cudaFree(dA));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dC));
    return ok;
}

// ---- 性能测量：只统计 kernel 单次耗时，多版本交替测，排除 malloc/H2D ----
static void runBench() {
    const int sizes[][3] = {{256, 256, 256}, {512, 512, 512}, {1024, 1024, 1024}};
    std::printf("--- kernel time only (single launch, excludes malloc/H2D), round-robin ---\n");
    for (const auto& s : sizes) {
        const int M = s[0], N = s[1], K = s[2];
        rng_state = 12345u;
        std::vector<float> hA(static_cast<size_t>(M) * N);
        std::vector<float> hB(static_cast<size_t>(N) * K);
        for (float& x : hA) x = randFloat();
        for (float& x : hB) x = randFloat();

        float* dA = nullptr;
        float* dB = nullptr;
        CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
        CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
        CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

        float* dC[NUM_VARIANTS];
        for (int v = 0; v < NUM_VARIANTS; ++v) {
            dC[v] = nullptr;
            CHECK(cudaMalloc(&dC[v], static_cast<size_t>(M) * K * sizeof(float)));
        }

        // 预热：让时钟进入稳定状态
        for (int r = 0; r < 5; ++r) {
            for (int v = 0; v < NUM_VARIANTS; ++v) {
                launchGemm(v, dA, dB, dC[v], M, N, K);
            }
        }
        CHECK(cudaDeviceSynchronize());

        const int reps = (M >= 1024) ? 30 : (M >= 512 ? 60 : 120);
        cudaEvent_t begin, end;
        CHECK(cudaEventCreate(&begin));
        CHECK(cudaEventCreate(&end));

        std::vector<double> samples[NUM_VARIANTS];
        for (int r = 0; r < reps; ++r) {
            for (int v = 0; v < NUM_VARIANTS; ++v) {
                CHECK(cudaEventRecord(begin));
                launchGemm(v, dA, dB, dC[v], M, N, K);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms = 0.0f;
                CHECK(cudaEventElapsedTime(&ms, begin, end));
                samples[v].push_back(ms);
            }
        }
        CHECK(cudaEventDestroy(begin));
        CHECK(cudaEventDestroy(end));

        std::printf("M=%d N=%d K=%d flops=%.2fG\n", M, N, K,
                    2.0 * M * N * K / 1e9);
        for (int v = 0; v < NUM_VARIANTS; ++v) {
            std::sort(samples[v].begin(), samples[v].end());
            const double p50 = samples[v][reps / 2];
            const double gflops = 2.0 * M * N * K / (p50 * 1e6);
            std::printf("  %-10s reps=%-4d kernel_ms p10=%-8.4f p50=%-8.4f p90=%-8.4f  GFLOPS=%7.1f\n",
                        VARIANT_NAMES[v], reps, samples[v][reps / 10], p50,
                        samples[v][(reps * 9) / 10], gflops);
        }

        // 交叉检查：各版本结果应与 base 一致
        std::vector<float> baseC(static_cast<size_t>(M) * K);
        std::vector<float> curC(static_cast<size_t>(M) * K);
        CHECK(cudaMemcpy(baseC.data(), dC[0],
                         static_cast<size_t>(M) * K * sizeof(float), cudaMemcpyDeviceToHost));
        double max_diff = 0.0;
        for (int v = 1; v < NUM_VARIANTS; ++v) {
            CHECK(cudaMemcpy(curC.data(), dC[v],
                             static_cast<size_t>(M) * K * sizeof(float),
                             cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < baseC.size(); ++i) {
                max_diff = std::fmax(max_diff,
                                     std::fabs(static_cast<double>(baseC[i]) - curC[i]));
            }
        }
        std::printf("  cross_check max_diff=%.4g %s\n", max_diff,
                    max_diff < 1e-2 ? "OK" : "DIFF");

        for (int v = 0; v < NUM_VARIANTS; ++v) CHECK(cudaFree(dC[v]));
        CHECK(cudaFree(dA));
        CHECK(cudaFree(dB));
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        runBench();
        return EXIT_SUCCESS;
    }

    int device = 0;
    cudaDeviceProp prop{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU: %s | sm_%d%d | TILE=%d\n", prop.name, prop.major, prop.minor, TILE);

    const int sizes[][3] = {{16, 16, 16}, {17, 23, 31}, {100, 200, 300}, {256, 128, 512}};
    bool ok = true;
    for (const auto& s : sizes) {
        for (int v = 0; v < NUM_VARIANTS; ++v) {
            ok = test(s[0], s[1], s[2], v) && ok;
        }
    }
    std::printf("Overall: %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
