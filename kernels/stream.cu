#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void copy_k(const float4* __restrict__ a, float4* __restrict__ c, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    c[i] = a[i];
}

__global__ void triad_k(const float4* __restrict__ b, const float4* __restrict__ c,
                        float4* __restrict__ a, float s, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float4 x = b[i], y = c[i];
    a[i] = make_float4(x.x + s * y.x, x.y + s * y.y, x.z + s * y.z, x.w + s * y.w);
  }
}

int main(int argc, char** argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 20;
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  int block = 256, grid = sms * 32;
  cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  printf("kernel,bytes_per_array,gbps_best,gbps_mean\n");

  for (size_t mb = 1; mb <= 1024; mb *= 2) {
    size_t bytes = mb << 20, n = bytes / sizeof(float4);
    float4 *a, *b, *c;
    CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes)); CK(cudaMalloc(&c, bytes));
    CK(cudaMemset(a, 0, bytes)); CK(cudaMemset(b, 0, bytes)); CK(cudaMemset(c, 0, bytes));

    for (int k = 0; k < 2; k++) {
      auto launch = [&] {
        if (k == 0) copy_k<<<grid, block>>>(a, c, n);
        else        triad_k<<<grid, block>>>(b, c, a, 3.0f, n);
      };
      launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());  // warmup
      float best = 1e30f, sum = 0.f;
      for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(t0)); launch(); CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        float ms; CK(cudaEventElapsedTime(&ms, t0, t1));
        best = ms < best ? ms : best; sum += ms;
      }
      double moved = (k == 0 ? 2.0 : 3.0) * bytes;
      printf("%s,%zu,%.2f,%.2f\n", k == 0 ? "copy" : "triad", bytes,
             moved / best / 1e6, moved / (sum / reps) / 1e6);
    }
    CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(c));
  }
  return 0;
}
