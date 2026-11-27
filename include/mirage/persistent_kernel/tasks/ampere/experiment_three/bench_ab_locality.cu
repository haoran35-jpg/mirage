// A/B locality vs warp assignment.
//
// S1 load/compute: group 0 loads A and B, group 1 does ldmatrix + MMA.
// S2 A/B split:    group 0 loads and ldmatrix A (fragment spills),
//                  group 1 loads B, ldmatrix B, and MMA.
// Depth is fixed at 2. LIN_AB_MODE=0 is the uninstrumented latency binary.
// LIN_AB_MODE=1 records per-tile clocks and is not used for the latency table.
//
//   nvcc -O2 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr -DLIN_AB_MODE=0 \
//     -I$INC -I$INC/mirage/persistent_kernel -DMIRAGE_BACKEND_USE_CUDA \
//     -DMPK_TARGET_CC=120 -DMPK_GROUPS_PER_CTA=1 -DMPK_WSEL=0 \
//     bench_ab_locality.cu -o bench_ab_lat
#define LIN_AB_A_PER_PASS 1
#define LIN_AB_NO_SPILL 1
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
#define KDIM 4096
#endif
constexpr int M = M_DIM;
constexpr int N = N_DIM;
constexpr int K = KDIM;
#ifndef DEPTH_DIM
#define DEPTH_DIM 3
#endif
constexpr int DEPTH = DEPTH_DIM;
constexpr int TRIALS = 8;

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t _st = (expr);                                                  \
    if (_st != cudaSuccess) {                                                  \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,                   \
                   cudaGetErrorString(_st));                                   \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void stream_span(char const *base, size_t span, size_t stride,
                           int reps, unsigned long long *cyc) {
  unsigned long long t0 = clock64();
  unsigned acc = 0;
  for (int r = 0; r < reps; ++r) {
    char const *p = base + (size_t)r * stride;
    size_t n16 = span / 16;
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
      unsigned x0, x1, x2, x3;
      asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                   : "l"(p + i * 16));
      acc += x0;
    }
  }
  if (threadIdx.x == 0) {
    *cyc = clock64() - t0;
    if (acc == 0xFFFFFFFFu) {
      printf("%u\n", acc);
    }
  }
}

__global__ void fill_bf(type::bfloat16_t *p, int n, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  // Mix the full word. A 16-bit LCG repeats every 65536 elements, which is
  // exactly 16 weight rows when K is 4096, and those copies share one dot
  // product that can sit on a bf16 rounding boundary.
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

// Streaming load. policy 0 is ca (keep), 1 is cs (evict-first).
__global__ void stream_ld(char const *p, size_t bytes, int policy,
                          unsigned long long *cyc, int reps) {
  size_t n16 = bytes / 16;
  unsigned long long t0 = clock64();
  unsigned acc = 0;
  for (int r = 0; r < reps; ++r) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16;
         i += (size_t)gridDim.x * blockDim.x) {
      unsigned x0, x1, x2, x3;
      char const *addr = p + i * 16;
      if (policy == 0) {
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                     : "l"(addr));
      } else {
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                     : "l"(addr));
      }
      acc += x0;
    }
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (cyc) {
      *cyc = clock64() - t0;
    }
    if (acc == 0xFFFFFFFFu) {
      printf("%u\n", acc);
    }
  }
}

template <int DEP, int WA, int WB, int WLdA, int WLdB, int WMma, bool AWARE>
__global__ void __launch_bounds__(256)
    bench_kernel(type::bfloat16_t const *A, type::bfloat16_t const *W,
                 type::bfloat16_t *C, unsigned long long *cycles) {
  extern __shared__ char smem[];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
    smem[i] = 0;
  }
  __syncthreads();
  unsigned long long t0 = clock64();
  kernel::linear_kernel_impl<type::bfloat16_t, M, N, K, N, DEP, WA, WB, WLdA,
                             WLdB, WMma, false, AWARE>(A, W, nullptr, C, M,
                                                      false);
  __syncthreads();
  if (threadIdx.x == 0) {
    *cycles = clock64() - t0;
  }
}

// S1 keeps a short copy pipeline. S2 prefetches the heavier operand across
// more stages, so a one-sided miss can sit under MMA.
template <int DEP, int WA, int WB, int WLdA, int WLdB, int WMma, bool AWARE>
struct Launch {
  using Plan = kernel::LinearPlan<DEP, WA, WB, WLdA, WLdB, WMma>;
  using Hot = kernel::LinearPlan<2, 0, 0, 0, 0, 0>;
  static constexpr int pipe =
      kernel::LinearSmem<type::bfloat16_t, M, Plan>::bytes;
  // Aware hit path runs two independent depth-2 pipelines side by side.
  static constexpr int hot_one =
      (kernel::LinearSmem<type::bfloat16_t, M, Hot>::bytes + 127) & ~127;
  static constexpr int need =
      (AWARE && hot_one * 2 > pipe) ? hot_one * 2 : pipe;
  static constexpr int smem = (need + MPK_META_BYTES + 127) & ~127;
  static auto *fn() {
    return bench_kernel<DEP, WA, WB, WLdA, WLdB, WMma, AWARE>;
  }
};

static int reset_symbols() {
  int one = 1, zero = 0;
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_lat_print, &one, sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_smem_init, &zero, sizeof(int)));
  return 0;
}

static int prep_attr() {
  using STD = Launch<3, 0, 1, 0, 1, 1, false>;
  using AW = Launch<3, 0, 1, 0, 1, 1, true>;
  if (STD::smem > 101376 || AW::smem > 101376) {
    std::printf("smem STD %d AW %d exceeds opt-in\n", STD::smem, AW::smem);
    return 1;
  }
  CUDA_CHECK(cudaFuncSetAttribute(
      STD::fn(), cudaFuncAttributeMaxDynamicSharedMemorySize, STD::smem));
  CUDA_CHECK(cudaFuncSetAttribute(
      AW::fn(), cudaFuncAttributeMaxDynamicSharedMemorySize, AW::smem));
  std::printf("smem STD data=%d launch=%d  AW data=%d launch=%d\n", STD::need,
              STD::smem, AW::need, AW::smem);
  return 0;
}

static int launch_gemm(int which, type::bfloat16_t *A, type::bfloat16_t *W,
                       type::bfloat16_t *C, unsigned long long *cycles,
                       float *ms, unsigned long long *cyc) {
  if (reset_symbols()) {
    return 1;
  }
  using STD = Launch<3, 0, 1, 0, 1, 1, false>;
  using AW = Launch<3, 0, 1, 0, 1, 1, true>;
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a));
  if (which == 0) {
    STD::fn()<<<1, 256, STD::smem>>>(A, W, C, cycles);
  } else {
    AW::fn()<<<1, 256, AW::smem>>>(A, W, C, cycles);
  }
  CUDA_CHECK(cudaEventRecord(b));
  CUDA_CHECK(cudaEventSynchronize(b));
  CUDA_CHECK(cudaEventElapsedTime(ms, a, b));
  CUDA_CHECK(cudaMemcpy(cyc, cycles, sizeof(*cyc), cudaMemcpyDeviceToHost));
  if (which == 1) {
    int cold = -1;
    unsigned long long dt = 0;
    CUDA_CHECK(cudaMemcpyFromSymbol(&cold, kernel::lin_aw_cold, sizeof(cold)));
    CUDA_CHECK(cudaMemcpyFromSymbol(&dt, kernel::lin_aw_dt, sizeof(dt)));
    std::printf(" aware_probe cold=%d dtB=%llu dtA=%llu\n", cold,
                (unsigned long long)(dt & 0xffffffffull),
                (unsigned long long)(dt >> 32));
  }
  {
    int eff = -1;
    unsigned bar = 0, bwait = 0, mma = 0;
    CUDA_CHECK(cudaMemcpyFromSymbol(&eff, kernel::lin_pipe_eff, sizeof(eff)));
    CUDA_CHECK(cudaMemcpyFromSymbol(&bar, kernel::lin_pipe_bar, sizeof(bar)));
    CUDA_CHECK(
        cudaMemcpyFromSymbol(&bwait, kernel::lin_pipe_bwait, sizeof(bwait)));
    CUDA_CHECK(cudaMemcpyFromSymbol(&mma, kernel::lin_pipe_mma, sizeof(mma)));
    std::printf(" pipe_pick eff=%d bar=%u bwait=%u mma=%u\n", eff, bar, bwait,
                mma);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return 0;
}

static int check_one(int which, const char *name, type::bfloat16_t *A,
                     type::bfloat16_t *W, type::bfloat16_t *C,
                     type::bfloat16_t *Ref, unsigned long long *cycles) {
  ref_gemm<<<(M * N + 255) / 256, 256>>>(A, W, Ref);
  CUDA_CHECK(cudaDeviceSynchronize());
  float ms = 0.f;
  unsigned long long cyc = 0;
  int st = launch_gemm(which, A, W, C, cycles, &ms, &cyc);
  if (st) {
    return st;
  }
  std::vector<type::bfloat16_t> got(M * N), ref(M * N);
  CUDA_CHECK(cudaMemcpy(got.data(), C, got.size() * sizeof(got[0]),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ref.data(), Ref, ref.size() * sizeof(ref[0]),
                        cudaMemcpyDeviceToHost));
  float max_abs = 0.f;
  int n_bad = 0;
  float row_max[M] = {};
  for (int i = 0; i < M * N; ++i) {
    float d = std::fabs(float(got[i]) - float(ref[i]));
    int row = i / N;
    if (d > row_max[row]) {
      row_max[row] = d;
    }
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
      if (n_bad < 6) {
        std::printf("  mismatch r=%d c=%d got %.4f ref %.4f\n", row, i - row * N,
                    float(got[i]), float(ref[i]));
      }
      ++n_bad;
    }
  }
  if (which == 0) {
    type::bfloat16_t hs[8];
    CUDA_CHECK(cudaMemcpy(hs, W + 9 * K, 4 * sizeof(hs[0]),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs + 4, W + 25 * K, 4 * sizeof(hs[0]),
                          cudaMemcpyDeviceToHost));
    std::printf("  W9[0..3]");
    for (int i = 0; i < 4; ++i) {
      std::printf(" %.4f", float(hs[i]));
    }
    std::printf("  W25[0..3]");
    for (int i = 4; i < 8; ++i) {
      std::printf(" %.4f", float(hs[i]));
    }
    std::vector<type::bfloat16_t> arow(K), wrow(K);
    CUDA_CHECK(cudaMemcpy(arow.data(), A + 12 * K, arow.size() * sizeof(arow[0]),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wrow.data(), W + 9 * K, wrow.size() * sizeof(wrow[0]),
                          cudaMemcpyDeviceToHost));
    double acc = 0.0;
    for (int t = 0; t < K; ++t) {
      acc += (double)float(arow[t]) * (double)float(wrow[t]);
    }
    std::printf("  host_dot(12,9)=%.4f\n", acc);
  }
  std::printf("check %s max_abs %.5f n_gt_1ulp %d row_max", name, max_abs, n_bad);
  for (int r = 0; r < M; ++r) {
    std::printf(" %.3f", row_max[r]);
  }
  std::printf("\n");
  std::fflush(stdout);
  return n_bad == 0 ? 0 : 2;
}

static int wipe(char *scratch, size_t bytes) {
  // .ca allocates in L2. .cs is evict-first for its own lines and left the
  // GEMM operands resident, so every scenario looked the same.
  int blocks = 512;
  stream_ld<<<blocks, 256>>>(scratch, bytes, 0, nullptr, 1);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  return 0;
}

static int warm(void *p, size_t bytes) {
  int blocks = 128;
  stream_ld<<<blocks, 256>>>(reinterpret_cast<char *>(p), bytes, 0, nullptr, 1);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  return 0;
}

// One CTA, cache-all. Returns seconds from cuda events (whole launch).
static int time_read(void *p, size_t bytes, int reps, double *sec,
                     unsigned long long *cyc) {
  unsigned long long *dc = nullptr;
  CUDA_CHECK(cudaMalloc(&dc, sizeof(unsigned long long)));
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a));
  stream_ld<<<1, 256>>>(reinterpret_cast<char *>(p), bytes, 0, dc, reps);
  CUDA_CHECK(cudaEventRecord(b));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  CUDA_CHECK(cudaMemcpy(cyc, dc, sizeof(*cyc), cudaMemcpyDeviceToHost));
  *sec = (double)ms * 1e-3;
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  cudaFree(dc);
  return 0;
}

static double gbps(size_t bytes, int reps, double sec) {
  return (double)bytes * (double)reps / sec / 1e9;
}

static void sort_d(double *v, int n) {
  std::sort(v, v + n);
}

int main(int argc, char **argv) {
  char const *csv_path = argc > 1 ? argv[1] : "/tmp/ab_locality.csv";
  FILE *csv = std::fopen(csv_path, "w");
  if (!csv) {
    std::perror(csv_path);
    return 1;
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device %s sm %d.%d l2 %d MB\n", prop.name, prop.major,
              prop.minor, (int)(prop.l2CacheSize / (1024 * 1024)));
  std::printf("shape M=%d N=%d K=%d STD=S2_depth3 AWARE=dual_on_hit mode=%d\n", M, N, K,
              LIN_AB_MODE);
  std::fflush(stdout);

  size_t a_bytes = (size_t)M * K * (N / 64) * sizeof(type::bfloat16_t);
  size_t b_bytes = (size_t)N * K * sizeof(type::bfloat16_t);
  size_t c_bytes = (size_t)M * N * sizeof(type::bfloat16_t);
  size_t evict_bytes = (size_t)prop.l2CacheSize * 2;
  if (evict_bytes < b_bytes * 2) {
    evict_bytes = b_bytes * 2;
  }

  type::bfloat16_t *A = nullptr, *W = nullptr, *C = nullptr, *Ref = nullptr;
  char *scratch = nullptr;
  unsigned long long *cycles = nullptr;
  CUDA_CHECK(cudaMalloc(&A, a_bytes));
  CUDA_CHECK(cudaMalloc(&W, b_bytes));
  CUDA_CHECK(cudaMalloc(&C, c_bytes));
  CUDA_CHECK(cudaMalloc(&Ref, c_bytes));
  CUDA_CHECK(cudaMalloc(&scratch, evict_bytes));
  CUDA_CHECK(cudaMalloc(&cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(scratch, 1, evict_bytes));
  fill_bf<<<(int)((a_bytes / 2 + 255) / 256), 256>>>(A, (int)(a_bytes / 2), 1u);
  fill_bf<<<(int)((b_bytes / 2 + 255) / 256), 256>>>(W, (int)(b_bytes / 2), 2u);
  CUDA_CHECK(cudaDeviceSynchronize());

  if (prep_attr()) {
    return 1;
  }

#if LIN_AB_MODE == 0
  int bad = 0;
  bad |= check_one(0, "STD", A, W, C, Ref, cycles);
  bad |= check_one(1, "AWARE", A, W, C, Ref, cycles);
  if (bad) {
    std::printf("correctness failed\n");
    return 2;
  }
#endif

  auto probe = [&](const char *tag, void *p, size_t bytes, int reps) -> int {
    if (wipe(scratch, evict_bytes)) {
      return 1;
    }
    double sec_c = 0, sec_h = 0;
    unsigned long long cyc_c = 0, cyc_h = 0;
    if (time_read(p, bytes, reps, &sec_c, &cyc_c)) {
      return 1;
    }
    if (time_read(p, bytes, reps, &sec_h, &cyc_h)) {
      return 1;
    }
    double gc = gbps(bytes, reps, sec_c);
    double gh = gbps(bytes, reps, sec_h);
    std::printf("cache_probe %s bytes=%zu cold %.2f GB/s %llu cyc  hot %.2f GB/s %llu cyc  ratio %.2f\n",
                tag, bytes, gc, cyc_c, gh, cyc_h, gh / gc);
    std::fprintf(csv,
                 "probe,%s,0,%.0f,,,,,,,,,,,%d,,,,%.2f,%.2f,%llu,%llu,,,,,\n",
                 tag, (double)bytes, 0, gc, gh, cyc_c, cyc_h);
    std::fflush(stdout);
    return 0;
  };
  std::fprintf(csv,
               "scenario,assignment,depth,latency_ns,loadA_issue_cycles,loadB_issue_cycles,"
               "cp_async_wait_cycles,wait_full_cycles,wait_empty_cycles,ldsmA_cycles,ldsmB_cycles,"
               "mma_region_cycles,tile_cycles,rep,pass,tile,cold_GBps,hot_GBps,cold_cyc,hot_cyc,"
               "cp_wait_a,cp_wait_b,frag_spill,frag_fill,task_cycles\n");
  if (probe("A_cta", A, a_bytes, 40)) {
    return 1;
  }
  if (probe("B_cta", W, b_bytes, 2)) {
    return 1;
  }
  auto probe_grid = [&](const char *tag, void *p, size_t bytes) -> int {
    auto once = [&](double *sec) -> int {
      cudaEvent_t a, b;
      CUDA_CHECK(cudaEventCreate(&a));
      CUDA_CHECK(cudaEventCreate(&b));
      CUDA_CHECK(cudaEventRecord(a));
      stream_ld<<<512, 256>>>(reinterpret_cast<char *>(p), bytes, 0, nullptr, 1);
      CUDA_CHECK(cudaEventRecord(b));
      CUDA_CHECK(cudaEventSynchronize(b));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      *sec = (double)ms * 1e-3;
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      return 0;
    };
    if (wipe(scratch, evict_bytes)) {
      return 1;
    }
    double sec_c = 0, sec_h = 0;
    if (once(&sec_c)) {
      return 1;
    }
    if (once(&sec_h)) {
      return 1;
    }
    double gc = gbps(bytes, 1, sec_c);
    double gh = gbps(bytes, 1, sec_h);
    std::printf("cache_probe %s grid512 bytes=%zu cold %.1f GB/s hot %.1f GB/s ratio %.2f\n",
                tag, bytes, gc, gh, gh / gc);
    std::fprintf(csv,
                 "probe,%s,0,%.0f,,,,,,,,,,,%d,,,,%.2f,%.2f,,,,,,\n", tag,
                 (double)bytes, 0, gc, gh);
    std::fflush(stdout);
    return 0;
  };
  if (probe_grid("B_grid", W, b_bytes)) {
    return 1;
  }
  if (b_bytes * 8 <= evict_bytes) {
    // Same operand eight times versus eight distinct slices. Skip when eight
    // slices do not fit in the wipe buffer.
    unsigned long long *dc = nullptr;
    CUDA_CHECK(cudaMalloc(&dc, sizeof(unsigned long long)));
    auto span = [&](void *base, size_t stride, unsigned long long *out) -> int {
      stream_span<<<1, 256>>>(reinterpret_cast<char *>(base), b_bytes, stride, 8,
                              dc);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(out, dc, sizeof(*out), cudaMemcpyDeviceToHost));
      return 0;
    };
    if (wipe(scratch, evict_bytes)) {
      return 1;
    }
    unsigned long long cyc_reuse = 0, cyc_cold = 0;
    if (span(W, 0, &cyc_reuse)) {
      return 1;
    }
    if (wipe(scratch, evict_bytes)) {
      return 1;
    }
    if (span(scratch, b_bytes, &cyc_cold)) {
      return 1;
    }
    std::printf("cache_probe reuse8 %llu cyc  cold8 %llu cyc  cold/reuse %.2f\n",
                cyc_reuse, cyc_cold, (double)cyc_cold / (double)cyc_reuse);
    std::fprintf(csv, "probe,reuse8,0,0,,,,,,,,,,,%d,,,,0,0,%llu,%llu,,,,,\n", 0,
                 cyc_cold, cyc_reuse);
    cudaFree(dc);
    std::fflush(stdout);
  }

  char const *scenarios[] = {"B0_both_hot", "B1_Ahot_Bcold", "B2_Acold_Bhot",
                             "B3_both_cold"};
  auto prepare = [&](int s) -> int {
    if (wipe(scratch, evict_bytes)) {
      return 1;
    }
    if (s == 0 || s == 2) {
      if (warm(W, b_bytes)) {
        return 1;
      }
    }
    if (s == 0 || s == 1) {
      if (warm(A, a_bytes)) {
        return 1;
      }
    }
    return 0;
  };

#if LIN_AB_MODE == 1
  kernel::LinAbSample *prof = nullptr;
  CUDA_CHECK(cudaMalloc(&prof, 32 * sizeof(kernel::LinAbSample)));
#endif

  for (int s = 0; s < 4; ++s) {
    double lat[2][TRIALS];
    unsigned long long tcyc[2][TRIALS];
    int nrep = TRIALS;
#if LIN_AB_MODE == 1
    nrep = 2;
#endif
    for (int t = 0; t < nrep; ++t) {
      int order[2] = {0, 1};
      if (t & 1) {
        order[0] = 1;
        order[1] = 0;
      }
      for (int k = 0; k < 2; ++k) {
        int which = order[k];
        if (prepare(s)) {
          return 1;
        }
#if LIN_AB_MODE == 1
        CUDA_CHECK(cudaMemset(prof, 0, 32 * sizeof(kernel::LinAbSample)));
        CUDA_CHECK(cudaMemcpyToSymbol(kernel::lin_ab_buf, &prof, sizeof(prof)));
#endif
        float ms = 0.f;
        unsigned long long cyc = 0;
        if (launch_gemm(which, A, W, C, cycles, &ms, &cyc)) {
          return 1;
        }
        lat[which][t] = (double)ms * 1e6;
        tcyc[which][t] = cyc;
#if LIN_AB_MODE == 1
        kernel::LinAbSample host[32];
        CUDA_CHECK(cudaMemcpy(host, prof, sizeof(host), cudaMemcpyDeviceToHost));
        char const *asg = which == 0 ? "STD" : "AWARE";
        for (int i = 0; i < 32; ++i) {
          unsigned cpw = host[i].cp_wait_a > host[i].cp_wait_b ? host[i].cp_wait_a
                                                              : host[i].cp_wait_b;
          std::fprintf(csv,
                       "%s,%s,%d,%.0f,%u,%u,%u,%u,%u,%u,%u,%u,%u,%d,%d,%d,,,,,%u,%u,%u,%u,%llu\n",
                       scenarios[s], asg, DEPTH, lat[which][t],
                       host[i].loadA_issue, host[i].loadB_issue, cpw,
                       host[i].wait_full, host[i].wait_empty, host[i].ldsmA,
                       host[i].ldsmB, host[i].mma, host[i].tile, t, i / 16,
                       i % 16, host[i].cp_wait_a, host[i].cp_wait_b,
                       host[i].frag_spill, host[i].frag_fill, cyc);
        }
#endif
      }
    }
#if LIN_AB_MODE == 0
    for (int which = 0; which < 2; ++which) {
      double tmp[TRIALS];
      for (int t = 0; t < TRIALS; ++t) {
        tmp[t] = lat[which][t];
      }
      sort_d(tmp, TRIALS);
      double med = tmp[TRIALS / 2];
      char const *asg = which == 0 ? "STD" : "AWARE";
      std::printf("%s %s median %.0f ns  min %.0f  max %.0f  trials",
                  scenarios[s], asg, med, tmp[0], tmp[TRIALS - 1]);
      for (int t = 0; t < TRIALS; ++t) {
        std::printf(" %.0f", lat[which][t]);
        std::fprintf(csv,
                     "%s,%s,%d,%.0f,,,,,,,,,,%d,,,,,,,,,,,%llu\n",
                     scenarios[s], asg, DEPTH, lat[which][t], t,
                     tcyc[which][t]);
      }
      std::printf("\n");
      std::printf("%s %s cycles", scenarios[s], asg);
      for (int t = 0; t < TRIALS; ++t) {
        std::printf(" %llu", tcyc[which][t]);
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    double s1[TRIALS], s2[TRIALS];
    for (int t = 0; t < TRIALS; ++t) {
      s1[t] = lat[0][t];
      s2[t] = lat[1][t];
    }
    sort_d(s1, TRIALS);
    sort_d(s2, TRIALS);
    std::printf("%s speedup_aware %.3f (median STD/AWARE, >1 means aware faster)\n",
                scenarios[s], s1[TRIALS / 2] / s2[TRIALS / 2]);
#endif
    std::fflush(stdout);
  }
  std::fclose(csv);
  std::printf("wrote %s\n", csv_path);
  return 0;
}
