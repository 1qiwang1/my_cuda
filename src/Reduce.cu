#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <vector>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n",               \
                         cudaGetErrorString(err), __FILE__, __LINE__);      \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

// Halving the stride requires a power-of-two block size.
constexpr int BLOCK_SIZE = 256;
static_assert((BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0, "Use a power of two");

// V0: 朴素的树形规约（步长从小到大，交错索引）
// 参与线程由 tid % (2*step) == 0 选出，活跃线程在 warp 内不连续，
// 造成分支发散；且相邻活跃线程访问的 smem 地址间隔为 step，存在 bank conflict。
__global__ void reduce_base(const float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // 将全局内存数据加载到共享内存（越界线程填 0，仍参与同步）
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();

    // 树形规约：步长从 1 开始逐步翻倍
    for (int step = 1; step < blockDim.x; step *= 2) {
        if (tid % (2 * step) == 0) {
            smem[tid] += smem[tid + step];
        }
        __syncthreads();
    }

    // 每个 Block 的结果写回全局内存
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

// V1: strided index 方式，减少 Warp Divergence
__global__ void reduce_v1(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();

    // 步长从 1 开始逐步翻倍，但用 strided index 映射活跃线程
    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        int index = threadIdx.x * 2 * s;
        if (index < blockDim.x) {
            smem[index] += smem[index + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

// V2: 步长从大到小，同时消除 Warp Divergence 与 Bank Conflict
__global__ void reduce_v2(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();

    // 步长从 blockDim.x/2 开始，每轮减半
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

// V3: 每线程处理 2 个元素，减少空闲线程
// 每个 block 负责 2*blockDim.x 个元素，两次加载各自都是连续地址，保持合并访问。
__global__ void reduce_v3(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    // 每个线程加载 2 个相距 blockDim.x 的元素并求和
    float val = 0.0f;
    if (gid < n)              val += input[gid];
    if (gid + blockDim.x < n) val += input[gid + blockDim.x];
    smem[tid] = val;
    __syncthreads();

    // 步长从大到小的规约（同 V2）
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

// 辅助函数：展开最后 32 个线程的规约
// volatile 阻止编译器把 smem 缓存进寄存器，保证每一步读到的是其他 lane 刚写回的值。
// 依赖 warp 内 32 个 lane 同步执行，故不写 __syncthreads()。
__device__ void warpReduce(volatile float* smem, int tid) {
    smem[tid] += smem[tid + 32];
    smem[tid] += smem[tid + 16];
    smem[tid] += smem[tid +  8];
    smem[tid] += smem[tid +  4];
    smem[tid] += smem[tid +  2];
    smem[tid] += smem[tid +  1];
}

// V4: 展开最后一个 Warp（在 V3 基础上）
__global__ void reduce_v4(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    // 每线程处理 2 个元素（继承自 V3）
    float val = 0.0f;
    if (gid < n)              val += input[gid];
    if (gid + blockDim.x < n) val += input[gid + blockDim.x];
    smem[tid] = val;
    __syncthreads();

    // 规约循环仅执行到 step > 32
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    // 最后一个 Warp 内的规约，无需 __syncthreads()
    if (tid < 32) {
        warpReduce(smem, tid);
    }

    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

// V5: 完全循环展开（模板参数）
// BLOCK_SIZE 在编译期已知，所有 if (BLOCK_SIZE >= x) 都会被常量折叠，
// 不满足的分支连同其中的 __syncthreads() 一起被编译器删除，循环结构彻底消失。
template <int BLOCK_SIZE>
__global__ void reduce_v5(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * (BLOCK_SIZE * 2) + threadIdx.x;

    // 每线程处理 2 个元素
    float val = 0.0f;
    if (gid < n)              val += input[gid];
    if (gid + BLOCK_SIZE < n) val += input[gid + BLOCK_SIZE];
    smem[tid] = val;
    __syncthreads();

    // 编译期展开：BLOCK_SIZE 已知，不满足的分支会被编译器直接删除
    if (BLOCK_SIZE >= 512) { if (tid < 256) smem[tid] += smem[tid + 256]; __syncthreads(); }
    if (BLOCK_SIZE >= 256) { if (tid < 128) smem[tid] += smem[tid + 128]; __syncthreads(); }
    if (BLOCK_SIZE >= 128) { if (tid <  64) smem[tid] += smem[tid +  64]; __syncthreads(); }

    // 最后 Warp 内展开
    if (tid < 32) {
        volatile float* vsmem = smem;
        if (BLOCK_SIZE >= 64) vsmem[tid] += vsmem[tid + 32];
        vsmem[tid] += vsmem[tid + 16];
        vsmem[tid] += vsmem[tid +  8];
        vsmem[tid] += vsmem[tid +  4];
        vsmem[tid] += vsmem[tid +  2];
        vsmem[tid] += vsmem[tid +  1];
    }

    if (tid == 0) output[blockIdx.x] = smem[0];
}

// Warp 内规约辅助函数：5 步 shfl 把 32 条 lane 归约到 lane 0
__device__ float warpReduceSum(float val) {
    // 每次将右半边的值加到左半边
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;  // lane 0 持有最终结果
}

// V6: Warp Shuffle + 两级规约
// 第一级在寄存器里用 shfl 做 warp 内归约，只剩 8 个部分和落到共享内存，
// 全 block 只需 1 次 __syncthreads()（v4/v5 需要 3 次）。
// 注意：warp_results 是静态共享内存，启动时应传 0 字节动态共享内存。
__global__ void reduce_v6(float* input, float* output, int n) {
    int tid  = threadIdx.x;
    int gid  = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    int lane = tid % 32;      // 线程在 Warp 内的编号（0~31）
    int wid  = tid / 32;      // 该线程属于哪个 Warp

    // 每线程处理 2 个元素
    float val = 0.0f;
    if (gid < n)              val += input[gid];
    if (gid + blockDim.x < n) val += input[gid + blockDim.x];

    // 第一级：Warp 内规约
    val = warpReduceSum(val);

    // 将每个 Warp 的结果（仅 lane 0 有效）存入 Shared Memory
    __shared__ float warp_results[32];  // 最多 32 个 Warp（1024/32）
    if (lane == 0) {
        warp_results[wid] = val;
    }
    __syncthreads();

    // 第二级：Warp 间规约（用 Warp 0 处理）
    int num_warps = blockDim.x / 32;
    if (wid == 0) {
        val = (lane < num_warps) ? warp_results[lane] : 0.0f;
        val = warpReduceSum(val);
    }

    if (tid == 0) output[blockIdx.x] = val;
}

// Device pointers: input holds n floats; output holds one float.
// input and output must not overlap. An empty input has sum zero.
extern "C" void solve(const float* input, float* output, int n) {
    if (n < 0) {
        std::fprintf(stderr, "n must be nonnegative\n");
        std::exit(EXIT_FAILURE);
    }
    if (n == 0) {
        CHECK(cudaMemset(output, 0, sizeof(float)));
        CHECK(cudaDeviceSynchronize());
        return;
    }

    float* scratchA = nullptr;
    float* scratchB = nullptr;
    if (n > BLOCK_SIZE) {
        size_t capacity = (static_cast<size_t>(n) + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CHECK(cudaMalloc(&scratchA, capacity * sizeof(float)));
        CHECK(cudaMalloc(&scratchB, capacity * sizeof(float)));
    }

    // Reduce the partial sums again until exactly one value remains.
    const float* current = input;
    int remaining = n;
    do {
        int blocks = (remaining - 1) / BLOCK_SIZE + 1;
        float* next = (blocks == 1) ? output
                     : (current == scratchA ? scratchB : scratchA);
        reduce_base<<<blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)>>>(
            current, next, remaining);
        CHECK(cudaGetLastError());
        current = next;
        remaining = blocks;
    } while (remaining > 1);

    CHECK(cudaDeviceSynchronize());
    if (scratchA) CHECK(cudaFree(scratchA));
    if (scratchB) CHECK(cudaFree(scratchB));
}

// mode: 0 = deterministic random input; 1 = all ones; 2 = negative values.
static bool test(int n, int mode = 0) {
    std::vector<float> input(n);
    unsigned int state = 12345u;
    double reference = 0.0;
    for (int i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        float value = static_cast<float>(static_cast<int>((state >> 8) % 2001) - 1000)
                      / 1000.0f;
        if (mode == 1) value = 1.0f;
        if (mode == 2) value = -std::fabs(value);
        input[i] = value;
        reference += static_cast<double>(value);
    }

    float* deviceInput = nullptr;
    float* deviceOutput = nullptr;
    if (n > 0) {
        CHECK(cudaMalloc(&deviceInput, static_cast<size_t>(n) * sizeof(float)));
        CHECK(cudaMemcpy(deviceInput, input.data(),
                         static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
    }
    CHECK(cudaMalloc(&deviceOutput, sizeof(float)));
    // Poison the output so the empty-input case must actually write zero.
    CHECK(cudaMemset(deviceOutput, 0xff, sizeof(float)));
    solve(deviceInput, deviceOutput, n);
    float result = 0.0f;
    CHECK(cudaMemcpy(&result, deviceOutput, sizeof(float), cudaMemcpyDeviceToHost));

    double error = std::fabs(static_cast<double>(result) - reference);
    double tolerance = 1e-3 + 1e-5 * std::fabs(reference);
    bool ok = std::isfinite(result) && error <= tolerance;
    // Ones are exactly representable at the sizes used here.
    if (mode == 1) ok = ok && (result == static_cast<float>(n));
    std::printf("n=%-8d mode=%d CPU=%-14.8g GPU=%-14.8g abs_error=%.3g %s\n",
                n, mode, reference, static_cast<double>(result), error,
                ok ? "PASS" : "FAIL");

    if (deviceInput) CHECK(cudaFree(deviceInput));
    CHECK(cudaFree(deviceOutput));
    return ok;
}

// ---- 性能测量：仅统计单次 kernel 耗时（./build/Reduce --bench）----
// variant: 0 = reduce_base 1 = v1 2 = v2 3 = v3 4 = v4 5 = v5
static const char* const VARIANT_NAMES[] = {
    "reduce_base", "reduce_v1", "reduce_v2", "reduce_v3", "reduce_v4", "reduce_v5",
    "reduce_v6"};
constexpr int NUM_VARIANTS = 7;

// v3/v4 每个 block 吃 2 个 blockDim.x 的元素，grid 规模要相应减半
static int blocksFor(int variant, int n) {
    const int elemsPerBlock = (variant >= 3) ? (2 * BLOCK_SIZE) : BLOCK_SIZE;
    return (n + elemsPerBlock - 1) / elemsPerBlock;
}

static void launchReduce(int variant, int blocks, float* input, float* out, int n) {
    const size_t shmem = static_cast<size_t>(BLOCK_SIZE) * sizeof(float);
    switch (variant) {
        case 0: reduce_base<<<blocks, BLOCK_SIZE, shmem>>>(input, out, n); break;
        case 1: reduce_v1<<<blocks, BLOCK_SIZE, shmem>>>(input, out, n); break;
        case 2: reduce_v2<<<blocks, BLOCK_SIZE, shmem>>>(input, out, n); break;
        case 3: reduce_v3<<<blocks, BLOCK_SIZE, shmem>>>(input, out, n); break;
        case 4: reduce_v4<<<blocks, BLOCK_SIZE, shmem>>>(input, out, n); break;
        case 5: reduce_v5<BLOCK_SIZE><<<blocks, BLOCK_SIZE, shmem>>>(input, out, n); break;
        // v6 用静态 __shared__，不需要动态共享内存
        default: reduce_v6<<<blocks, BLOCK_SIZE, 0>>>(input, out, n); break;
    }
}

// 交替（round-robin）测量：每个 rep 内依次跑完所有变体再进下一轮。
// 目的是消除「固定顺序 + 功耗墙降频」造成的系统偏差：先测的占便宜、后测的吃亏。
static void benchAll(float* input, int n, int reps) {
    float* outs[NUM_VARIANTS];
    int blocks[NUM_VARIANTS];
    for (int v = 0; v < NUM_VARIANTS; ++v) {
        blocks[v] = blocksFor(v, n);
        outs[v] = nullptr;
        CHECK(cudaMalloc(&outs[v], static_cast<size_t>(blocks[v]) * sizeof(float)));
    }

    // 预热：让时钟进入稳定状态，避免把冷启动计入
    for (int i = 0; i < 10; ++i) {
        for (int v = 0; v < NUM_VARIANTS; ++v) {
            launchReduce(v, blocks[v], input, outs[v], n);
        }
    }
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    std::vector<double> samples[NUM_VARIANTS];

    for (int r = 0; r < reps; ++r) {
        for (int v = 0; v < NUM_VARIANTS; ++v) {
            CHECK(cudaEventRecord(begin));
            launchReduce(v, blocks[v], input, outs[v], n);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms = 0.0f;
            CHECK(cudaEventElapsedTime(&ms, begin, end));
            samples[v].push_back(ms);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    for (int v = 0; v < NUM_VARIANTS; ++v) CHECK(cudaFree(outs[v]));

    double p50[NUM_VARIANTS];
    for (int v = 0; v < NUM_VARIANTS; ++v) {
        std::sort(samples[v].begin(), samples[v].end());
        p50[v] = samples[v][reps / 2];
        std::printf("  %-12s reps=%-4d kernel_ms p10=%-9.4f p50=%-9.4f p90=%-9.4f\n",
                    VARIANT_NAMES[v], reps, samples[v][reps / 10], p50[v],
                    samples[v][(reps * 9) / 10]);
    }
    std::printf("  speedup vs base:");
    for (int v = 1; v < NUM_VARIANTS; ++v) {
        std::printf("  %s=%.2fx", VARIANT_NAMES[v], p50[0] / p50[v]);
    }
    std::printf("\n");
}

// 冒烟检查：各变体的 block 数不同，故比较「所有部分和的加总」而非逐 block 对照。
// 浮点求和顺序不同，留相对容差。
static bool crossCheck(float* input, int n) {
    std::vector<double> totals(NUM_VARIANTS, 0.0);
    for (int v = 0; v < NUM_VARIANTS; ++v) {
        const int blocks = blocksFor(v, n);
        const size_t bytes = static_cast<size_t>(blocks) * sizeof(float);
        float* out = nullptr;
        CHECK(cudaMalloc(&out, bytes));
        launchReduce(v, blocks, input, out, n);
        CHECK(cudaDeviceSynchronize());
        std::vector<float> host(static_cast<size_t>(blocks));
        CHECK(cudaMemcpy(host.data(), out, bytes, cudaMemcpyDeviceToHost));
        for (float x : host) totals[v] += static_cast<double>(x);
        CHECK(cudaFree(out));
    }

    bool ok = true;
    for (int v = 1; v < NUM_VARIANTS; ++v) {
        const double diff = std::fabs(totals[v] - totals[0]);
        const double tol = 1e-4 * (1.0 + std::fabs(totals[0]));
        if (!(diff <= tol)) ok = false;
    }
    return ok;
}

static void runBench() {
    const int sizes[] = {10000, 100000, 1000000, 10000000, 100000000};
    std::printf("--- kernel time only (single launch, excludes malloc/H2D) ---\n");
    for (int n : sizes) {
        std::vector<float> host(static_cast<size_t>(n), 1.0f);
        float* dev = nullptr;
        CHECK(cudaMalloc(&dev, static_cast<size_t>(n) * sizeof(float)));
        CHECK(cudaMemcpy(dev, host.data(), static_cast<size_t>(n) * sizeof(float),
                         cudaMemcpyHostToDevice));
        const int reps = (n >= 10000000) ? 50 : (n >= 1000000 ? 100 : 300);
        std::printf("n=%-9d blocks: base/v1/v2=%-7d v3~v6=%-7d cross_check=%s\n", n,
                    blocksFor(0, n), blocksFor(3, n), crossCheck(dev, n) ? "OK" : "DIFF");
        benchAll(dev, n, reps);
        CHECK(cudaFree(dev));
    }
}

int main(int argc, char** argv) {
    int device = 0;
    cudaDeviceProp prop{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU: %s | sm_%d%d | block_size=%d\n",
                prop.name, prop.major, prop.minor, BLOCK_SIZE);

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        runBench();
        return EXIT_SUCCESS;
    }

    const int sizes[] = {0, 1, 31, 255, 256, 257, 1000, 65536, 65537,
                         1048576, 1048699};
    bool ok = true;
    for (int n : sizes) ok = test(n) && ok;
    ok = test(1048699, 1) && ok;
    ok = test(1003, 2) && ok;
    std::printf("Overall: %s (13 cases)\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
