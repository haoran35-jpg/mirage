// Load/Compute split, assignment 1,1,0,0,0. Compare consumer wait_full
// (the mbarrier the math group waits on) at pipeline depth 2 and 3.
//
// Workload: M=16, N=256, K=4096. One K tile moves 4KB of A and 16KB of B
// through a single load group, while the math group does one 16x64 bf16 MMA
// tile. A cold 16KB copy is longer than that MMA, so depth 2 leaves the math
// group waiting; depth 3 issues the tile one step earlier and the wait drops.
//
// nvcc -O2 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr -DLIN_AB_MODE=2 \
//   -I$INC -I$INC/mirage/persistent_kernel -DMIRAGE_BACKEND_USE_CUDA \
//   -DMPK_TARGET_CC=120 -DMPK_GROUPS_PER_CTA=1 -DMPK_WSEL=0 \
//   bench_lc_barsync.cu -o /tmp/bench_lc_bar
#define LIN_AB_A_PER_PASS 1
#include "tasks/ampere/linear.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#ifndef M_DIM
#define M_DIM 16
#endif
#ifndef N_DIM
#define N_DIM 2048
#endif
#ifndef KDIM
#define KDIM 512
#endif
constexpr int M = M_DIM;
constexpr int N = N_DIM;
constexpr int K = KDIM;
constexpr int KT = K / 128;
constexpr int PASSES = (N + 63) / 64;
constexpr int NSAMP = PASSES * KT;

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t _st = (expr);                                                  \
    if (_st != cudaSuccess) {                                                  \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,                   \
                   cudaGetErrorString(_st));                                   \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void fill_bf(type::bfloat16_t *p, int n, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  unsigned x = seed * 1664525u + (unsigned)i * 1013904223u;
  x ^= x >> 16;
  float u = (float)(x & 0xffffff) / 16777215.f;
  p[i] = type::bfloat16_t(u * 0.5f - 0.25f);
}

__global__ void ref_gemm(type::bfloat16_t const *A, type::bfloat16_t const *W,
                         type::bfloat16_t *C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) {
    return;
  }
  int row = idx / N;
  int col = idx - row * N;
  int pass = col / 64;
  type::bfloat16_t const *Ap = A + (size_t)pass * M * K;
  float acc = 0.f;
  for (int t = 0; t < K; ++t) {
    acc += float(Ap[row * K + t]) * float(W[col * K + t]);
  }
  C[idx] = type::bfloat16_t(acc);
}

template <int DEP>
__global__ void __launch_bounds__(256)
    lc_kernel(type::bfloat16_t const *A, type::bfloat16_t const *W,
              type::bfloat16_t *C, unsigned long long *cycles) {
  extern __shared__ char smem[];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
    smem[i] = 0;
  }
  __syncthreads();
  unsigned long long t0 = clock64();
  kernel::linear_kernel_impl<type::bfloat16_t, M, N, K, N, DEP, 1, 1, 0, 0, 0,
                             false, false>(A, W, nullptr, C, M, false);
  __syncthreads();
  if (threadIdx.x == 0) {
    *cycles = clock64() - t0;
  }
}

template <int DEP> struct Lc {
  using Plan = kernel::LinearPlan<DEP, 1, 1, 0, 0, 0>;
  static constexpr int need =
      kernel::LinearSmem<type::bfloat16_t, M, Plan>::bytes;
  static constexpr int smem = (need + MPK_META_BYTES + 127) & ~127;
  static auto *fn() { return lc_kernel<DEP>; }
};

static void stats_line(const char *tag, const char *what,
                       const std::vector<unsigned> &v) {
  std::vector<unsigned> s = v;
  std::sort(s.begin(), s.end());
  double sum = 0;
  for (unsigned x : v) {
    sum += x;
  }
  double mean = sum / (double)v.size();
  double var = 0;
  for (unsigned x : v) {
    double d = (double)x - mean;
    var += d * d;
  }
  var /= (double)v.size();
  double cov = mean > 0 ? std::sqrt(var) / mean : 0;
  std::printf("%s %s n=%zu med %u min %u max %u mean %.1f CoV %.3f\n", tag, what,
              v.size(), s[v.size() / 2], s.front(), s.back(), mean, cov);
  std::printf("%s %s raw", tag, what);
  int show = (int)v.size() < 64 ? (int)v.size() : 64;
  for (int i = 0; i < show; ++i) {
    std::printf(" %u", v[i]);
  }
  std::printf("\n");
}

// Tiles [4, KT-3) of every pass. Drops the prologue and the drain.
static void report(const char *tag, const unsigned *bar, const unsigned *mma,
                   int n) {
  std::vector<unsigned> sb, sm;
  int lo = 4;
  int hi = KT - 3;
  for (int i = 0; i < n; ++i) {
    int k = i % KT;
    if (k >= lo && k < hi) {
      sb.push_back(bar[i]);
      sm.push_back(mma[i]);
    }
  }
  if (sb.empty()) {
    std::printf("%s stable window empty\n", tag);
    return;
  }
  std::printf("%s stable k=[%d,%d) of each pass\n", tag, lo, hi);
  stats_line(tag, "bar", sb);
  stats_line(tag, "mma", sm);
}

template <int DEP>
static int run_one(type::bfloat16_t *A, type::bfloat16_t *W,
                   type::bfloat16_t *C, unsigned long long *dcyc) {
  using L = Lc<DEP>;
  std::vector<unsigned> zero(256, 0);
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_bar_cyc, zero.data(),
                                zero.size() * sizeof(unsigned)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_mma_cyc, zero.data(),
                                zero.size() * sizeof(unsigned)));
  int one = 1, z = 0;
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_lat_print, &one, sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_smem_init, &z, sizeof(int)));
  cudaEvent_t ea, eb;
  CUDA_CHECK(cudaEventCreate(&ea));
  CUDA_CHECK(cudaEventCreate(&eb));
  CUDA_CHECK(cudaEventRecord(ea));
  L::fn()<<<1, 256, L::smem>>>(A, W, C, dcyc);
  CUDA_CHECK(cudaEventRecord(eb));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(eb));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
  unsigned long long cyc = 0;
  CUDA_CHECK(cudaMemcpy(&cyc, dcyc, sizeof(cyc), cudaMemcpyDeviceToHost));
  unsigned host[256];
  unsigned mma[256];
  CUDA_CHECK(cudaMemcpyFromSymbol(host, kernel::ws_bar_cyc, sizeof(host)));
  CUDA_CHECK(cudaMemcpyFromSymbol(mma, kernel::ws_mma_cyc, sizeof(mma)));
  cudaEventDestroy(ea);
  cudaEventDestroy(eb);
  char tag[64];
  std::snprintf(tag, sizeof(tag), "D%d", DEP);
  std::printf("%s wall %.0f ns  task_cycles %llu\n", tag, ms * 1e6,
              (unsigned long long)cyc);
  std::printf("%s bar all %d", tag, NSAMP);
  for (int i = 0; i < NSAMP; ++i) {
    std::printf(" %u", host[i]);
  }
  std::printf("\n");
  report(tag, host, mma, NSAMP);
  return 0;
}

static int check_depth(int dep, type::bfloat16_t *A, type::bfloat16_t *W,
                       type::bfloat16_t *C, type::bfloat16_t *Ref,
                       unsigned long long *dcyc) {
  ref_gemm<<<(M * N + 255) / 256, 256>>>(A, W, Ref);
  CUDA_CHECK(cudaDeviceSynchronize());
  int one = 1, z = 0;
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_lat_print, &one, sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_smem_init, &z, sizeof(int)));
  if (dep == 1) {
    Lc<1>::fn()<<<1, 256, Lc<1>::smem>>>(A, W, C, dcyc);
  } else if (dep == 2) {
    Lc<2>::fn()<<<1, 256, Lc<2>::smem>>>(A, W, C, dcyc);
  } else {
    Lc<3>::fn()<<<1, 256, Lc<3>::smem>>>(A, W, C, dcyc);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<type::bfloat16_t> got(M * N), ref(M * N);
  CUDA_CHECK(cudaMemcpy(got.data(), C, got.size() * sizeof(got[0]),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ref.data(), Ref, ref.size() * sizeof(ref[0]),
                        cudaMemcpyDeviceToHost));
  int n_bad = 0;
  float max_abs = 0.f;
  for (int i = 0; i < M * N; ++i) {
    float d = std::fabs(float(got[i]) - float(ref[i]));
    if (d > max_abs) {
      max_abs = d;
    }
    float scale = std::fabs(float(got[i]));
    float ref_a = std::fabs(float(ref[i]));
    if (ref_a > scale) {
      scale = ref_a;
    }
    int exp = scale > 0.f ? (int)std::floor(std::log2((double)scale)) : -7;
    float ulp = std::ldexp(1.f, exp - 7);
    if (d > ulp * 1.5f) {
      ++n_bad;
    }
  }
  std::printf("check D%d max_abs %.5f n_gt_1ulp %d\n", dep, max_abs, n_bad);
  return n_bad == 0 ? 0 : 2;
}

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device %s  Load/Compute WA WB WLdA WLdB WMma = 1 1 0 0 0\n",
              prop.name);
  std::printf("shape M=%d N=%d K=%d  Ktiles=%d passes=%d samples=%d\n", M, N, K,
              KT, PASSES, NSAMP);
  if (NSAMP > 256 || KT < 1 || PASSES < 1) {
    std::printf("sample count does not fit ws_bar_cyc[256]\n");
    return 1;
  }
  std::printf("smem D1 data=%d launch=%d  D2 data=%d launch=%d  D3 data=%d launch=%d\n",
              Lc<1>::need, Lc<1>::smem, Lc<2>::need, Lc<2>::smem, Lc<3>::need,
              Lc<3>::smem);
  if (Lc<1>::smem > 101376 || Lc<2>::smem > 101376 || Lc<3>::smem > 101376) {
    std::printf("smem exceeds opt-in\n");
    return 1;
  }
  CUDA_CHECK(cudaFuncSetAttribute(
      Lc<1>::fn(), cudaFuncAttributeMaxDynamicSharedMemorySize, Lc<1>::smem));
  CUDA_CHECK(cudaFuncSetAttribute(
      Lc<2>::fn(), cudaFuncAttributeMaxDynamicSharedMemorySize, Lc<2>::smem));
  CUDA_CHECK(cudaFuncSetAttribute(
      Lc<3>::fn(), cudaFuncAttributeMaxDynamicSharedMemorySize, Lc<3>::smem));

  size_t a_bytes = (size_t)M * K * PASSES * sizeof(type::bfloat16_t);
  size_t b_bytes = (size_t)N * K * sizeof(type::bfloat16_t);
  size_t c_bytes = (size_t)M * N * sizeof(type::bfloat16_t);
  type::bfloat16_t *A = nullptr, *W = nullptr, *C = nullptr, *Ref = nullptr;
  unsigned long long *dcyc = nullptr;
  CUDA_CHECK(cudaMalloc(&A, a_bytes));
  CUDA_CHECK(cudaMalloc(&W, b_bytes));
  CUDA_CHECK(cudaMalloc(&C, c_bytes));
  CUDA_CHECK(cudaMalloc(&Ref, c_bytes));
  CUDA_CHECK(cudaMalloc(&dcyc, sizeof(unsigned long long)));
  fill_bf<<<(int)((a_bytes / 2 + 255) / 256), 256>>>(A, (int)(a_bytes / 2), 1u);
  fill_bf<<<(int)((b_bytes / 2 + 255) / 256), 256>>>(W, (int)(b_bytes / 2), 2u);
  CUDA_CHECK(cudaDeviceSynchronize());

  if (check_depth(1, A, W, C, Ref, dcyc) ||
      check_depth(2, A, W, C, Ref, dcyc) ||
      check_depth(3, A, W, C, Ref, dcyc)) {
    std::printf("correctness failed\n");
    return 2;
  }

  std::printf("cache setup off\n");
  for (int rep = 0; rep < 3; ++rep) {
    std::printf("-- rep %d\n", rep);
    if (run_one<1>(A, W, C, dcyc)) {
      return 1;
    }
    if (run_one<2>(A, W, C, dcyc)) {
      return 1;
    }
    if (run_one<3>(A, W, C, dcyc)) {
      return 1;
    }
  }
  return 0;
}
