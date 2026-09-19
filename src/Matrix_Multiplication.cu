#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

constexpr int TILE = 16;

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N,
                                             int K) {
    __shared__ float sharedA[TILE][TILE];
    __shared__ float sharedB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;
    int tile_num = (N + TILE - 1) / TILE;

    for (int t = 0; t < tile_num; ++t) {
        if (row < M && t * TILE + threadIdx.x < N) {
            sharedA[threadIdx.y][threadIdx.x] = A[row * N + t * TILE + threadIdx.x];
        } else {
            sharedA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < K && t * TILE + threadIdx.y < N) {
            sharedB[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * K + col];
        } else {
            sharedB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int i = 0; i < TILE; ++i) {
            sum += sharedA[threadIdx.y][i] * sharedB[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < K) {
        C[row * K + col] = sum;
    }

}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}

#define CHECK(call)                                               \
    do {                                                          \
        cudaError_t err = (call);                                 \
        if (err != cudaSuccess) {                                 \
            fprintf(stderr, "CUDA error %s at %s:%d\n",           \
                    cudaGetErrorString(err), __FILE__, __LINE__); \
            exit(1);                                              \
        }                                                         \
    } while (0)

static unsigned int seed = 12345u;

static float rand_float() {
    seed = seed * 1103515245u + 12345u;
    return (float)((seed >> 8) % 1000) / 500.0f - 1.0f;
}

static bool test(int M, int N, int K) {
    size_t sizeA = (size_t)M * N * sizeof(float);
    size_t sizeB = (size_t)N * K * sizeof(float);
    size_t sizeC = (size_t)M * K * sizeof(float);

    float* hA = (float*)malloc(sizeA);
    float* hB = (float*)malloc(sizeB);
    float* hC = (float*)malloc(sizeC);
    float* ref = (float*)malloc(sizeC);

    for (size_t i = 0; i < (size_t)M * N; ++i) hA[i] = rand_float();
    for (size_t i = 0; i < (size_t)N * K; ++i) hB[i] = rand_float();

    for (int r = 0; r < M; ++r)
        for (int c = 0; c < K; ++c) {
            float sum = 0.0f;
            for (int i = 0; i < N; ++i)
                sum += hA[(size_t)r * N + i] * hB[(size_t)i * K + c];
            ref[(size_t)r * K + c] = sum;
        }

    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, sizeA));
    CHECK(cudaMalloc(&dB, sizeB));
    CHECK(cudaMalloc(&dC, sizeC));
    CHECK(cudaMemcpy(dA, hA, sizeA, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, hB, sizeB, cudaMemcpyHostToDevice));

    solve(dA, dB, dC, M, N, K);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(hC, dC, sizeC, cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (size_t i = 0; i < (size_t)M * K; ++i) {
        float diff = fabsf(hC[i] - ref[i]);
        if (diff > max_diff) max_diff = diff;
    }

    bool ok = max_diff < 1e-3f;
    printf("M=%d N=%d K=%d  max_diff=%g  %s\n", M, N, K, max_diff,
           ok ? "PASS" : "FAIL");

    free(hA);
    free(hB);
    free(hC);
    free(ref);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return ok;
}

int main() {
    bool ok = true;
    ok = test(16, 16, 16) && ok;
    ok = test(100, 200, 300) && ok;
    ok = test(256, 128, 512) && ok;
    return ok ? 0 : 1;
}
