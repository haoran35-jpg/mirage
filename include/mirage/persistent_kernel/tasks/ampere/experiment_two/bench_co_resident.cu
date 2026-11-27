// Two logical workers in one CTA, the co-residency path in worker_group.cuh.
// Each worker is 256 threads so the warp-specialized linear (8 warps) fits in
// one worker. Depth is fixed at 2, the depth whose solo bar_sync is ~430.
//
//   mode 0: one linear worker
//   mode 1: two copies of that linear
//   mode 2: that linear plus one paged-attention worker
//
// nvcc -O2 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr -DLIN_AB_MODE=2 \
//   -I$INC -I$INC/mirage/persistent_kernel -DMIRAGE_BACKEND_USE_CUDA \
//   -DMPK_TARGET_CC=120 -DMPK_WSEL=0 bench_co_resident.cu -o /tmp/bench_co
#define MPK_NUM_THREADS 256
#define MPK_GROUPS_PER_CTA 2
#define MPK_ACTIVE_GROUPS 2
#define LIN_AB_A_PER_PASS 1
#ifndef CO_ONLY_PAIR
#define CO_ONLY_PAIR 0
#endif
#include "tasks/ampere/linear.cuh"
#include "tasks/ampere/multitoken_paged_attention_4_16.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int M = 16;
#ifndef N_DIM
#define N_DIM 2048
#endif
#ifndef KDIM
#define KDIM 4096
#endif
constexpr int N = N_DIM;
constexpr int K = KDIM;
constexpr int KT = K / 128;
constexpr int PASSES = (N + 63) / 64;
#ifndef CO_DEPTH
#define CO_DEPTH 2
#endif
constexpr int DEPTH = CO_DEPTH;
constexpr int HD = 64;
constexpr int QO = 4;
constexpr int KVH = 4;
constexpr int PAGE = 64;
constexpr int SEQ = 8192;
constexpr int PAGES = SEQ / PAGE;
constexpr int QKV_STRIDE = 1024;
constexpr int KV_STRIDE = KVH * HD;
constexpr int O_STRIDE = QO * HD;

using Plan = kernel::LinearPlan<DEPTH, 1, 1, 0, 0, 0>;
constexpr int LIN_BYTES =
    kernel::LinearSmem<type::bfloat16_t, M, Plan>::bytes;
constexpr int DYN_SMEM = mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE;

__device__ int co_off[2];
__device__ int co_len[2];
__device__ int co_sel[2];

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

template <int MODE>
__global__ void __launch_bounds__(512)
    co_kernel(type::bfloat16_t const *A, type::bfloat16_t const *W,
              type::bfloat16_t *C, type::bfloat16_t const *qkv,
              type::bfloat16_t *kcache, type::bfloat16_t *vcache,
              type::bfloat16_t *attn_o, int const *qo_indptr,
              int const *kv_indptr, int const *kv_indices, int const *last_page,
              unsigned long long *cycles) {
  extern __shared__ char smem[];
  if (threadIdx.x == 0) {
    mpk_alloc_init(smem, MODE == 0 ? 1 : 2);
  }
  __syncthreads();
  int const g = mpk_group_id();
  if (g == 0 || (MODE == 1 && g == 1)) {
    if (mpk_tid() == 0) {
      int const padded = (LIN_BYTES + 127) & ~127;
      int need[3] = {0, padded, 0};
      mpk_claim(smem, need, 1);
      co_off[g] = mpk_off_arr(smem)[g];
      co_len[g] = mpk_len_arr(smem)[g];
      co_sel[g] = mpk_sel_arr(smem)[g];
    }
    mpk_group_sync();
    unsigned long long t0 = clock64();
    kernel::linear_kernel_impl<type::bfloat16_t, M, N, K, N, DEPTH, 1, 1, 0, 0,
                               0, false, false>(A + (size_t)g * PASSES * M * K, W +
                                                (size_t)g * N * K,
                                                nullptr, C + (size_t)g * M * N,
                                                M, false);
    if (g == 0 && mpk_tid() == 0) {
      *cycles = clock64() - t0;
    }
  } else if (MODE == 2 && g == 1) {
    kernel::multitoken_paged_attention_task_impl_4_16<
        type::bfloat16_t, QO, KVH, KV_STRIDE, QKV_STRIDE, O_STRIDE, HD, SEQ,
        PAGE, 1>(qkv, kcache, vcache, attn_o, qo_indptr, kv_indptr, kv_indices,
                 last_page, 0, false, false, nullptr, nullptr, nullptr, nullptr,
                 1e-6f, 1e-6f);
    if (mpk_tid() == 0) {
      co_off[1] = mpk_off_arr(smem)[1];
      co_len[1] = mpk_len_arr(smem)[1];
      co_sel[1] = mpk_sel_arr(smem)[1];
    }
  }
}

static void stats_line(const char *tag, const unsigned *v, int n) {
  std::vector<unsigned> s(v, v + n);
  std::sort(s.begin(), s.end());
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    sum += v[i];
  }
  double mean = sum / (double)n;
  double var = 0;
  for (int i = 0; i < n; ++i) {
    double d = (double)v[i] - mean;
    var += d * d;
  }
  var /= (double)n;
  double cov = mean > 0 ? std::sqrt(var) / mean : 0;
  std::printf("%s bar n=%d med %u min %u max %u mean %.1f CoV %.3f\n", tag, n,
              s[n / 2], s.front(), s.back(), mean, cov);
  std::printf("%s bar raw", tag);
  for (int i = 0; i < n; ++i) {
    std::printf(" %u", v[i]);
  }
  std::printf("\n");
}

static int check_linear(type::bfloat16_t *A, type::bfloat16_t *W,
                        type::bfloat16_t *C, type::bfloat16_t *Ref) {
  ref_gemm<<<(M * N + 255) / 256, 256>>>(A, W, Ref);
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
  std::printf("check max_abs %.5f n_gt_1ulp %d\n", max_abs, n_bad);
  return n_bad == 0 ? 0 : 1;
}

template <int MODE>
static int launch_one(type::bfloat16_t *A, type::bfloat16_t *W,
                      type::bfloat16_t *C, type::bfloat16_t *qkv,
                      type::bfloat16_t *kcache, type::bfloat16_t *vcache,
                      type::bfloat16_t *attn_o, int *qo, int *kvi, int *idx,
                      int *last, unsigned long long *dcyc, const char *tag) {
  std::vector<unsigned> zero(256, 0);
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_bar_cyc, zero.data(),
                                zero.size() * sizeof(unsigned)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_mma_cyc, zero.data(),
                                zero.size() * sizeof(unsigned)));
  int one = 1, z = 0;
  int zoff[2] = {0, 0};
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_lat_print, &one, sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::ws_smem_init, &z, sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(co_off, zoff, sizeof(zoff)));
  CUDA_CHECK(cudaMemcpyToSymbol(co_len, zoff, sizeof(zoff)));
  CUDA_CHECK(cudaMemcpyToSymbol(co_sel, zoff, sizeof(zoff)));
  int zeff[2] = {0, 0};
  unsigned zsum[2] = {0, 0};
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::lin_adapt_eff, zeff, sizeof(zeff)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::lin_adapt_bar, zsum, sizeof(zsum)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::lin_adapt_mma, zsum, sizeof(zsum)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::lin_adapt_mid, zsum, sizeof(zsum)));
  CUDA_CHECK(cudaMemcpyToSymbol(kernel::lin_adapt_last, zsum, sizeof(zsum)));
  int threads = MODE == 0 ? 256 : 512;
  co_kernel<MODE><<<1, threads, DYN_SMEM>>>(A, W, C, qkv, kcache, vcache,
                                            attn_o, qo, kvi, idx, last, dcyc);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  unsigned long long cyc = 0;
  CUDA_CHECK(cudaMemcpy(&cyc, dcyc, sizeof(cyc), cudaMemcpyDeviceToHost));
  int off[2], len[2], sel[2];
  CUDA_CHECK(cudaMemcpyFromSymbol(off, co_off, sizeof(off)));
  CUDA_CHECK(cudaMemcpyFromSymbol(len, co_len, sizeof(len)));
  CUDA_CHECK(cudaMemcpyFromSymbol(sel, co_sel, sizeof(sel)));
  unsigned bar[256];
  CUDA_CHECK(cudaMemcpyFromSymbol(bar, kernel::ws_bar_cyc, sizeof(bar)));
  int aeff[2] = {0, 0};
  unsigned abar[2] = {0, 0}, amma[2] = {0, 0}, amid[2] = {0, 0},
           alast[2] = {0, 0};
  CUDA_CHECK(cudaMemcpyFromSymbol(aeff, kernel::lin_adapt_eff, sizeof(aeff)));
  CUDA_CHECK(cudaMemcpyFromSymbol(abar, kernel::lin_adapt_bar, sizeof(abar)));
  CUDA_CHECK(cudaMemcpyFromSymbol(amma, kernel::lin_adapt_mma, sizeof(amma)));
  CUDA_CHECK(cudaMemcpyFromSymbol(amid, kernel::lin_adapt_mid, sizeof(amid)));
  CUDA_CHECK(cudaMemcpyFromSymbol(alast, kernel::lin_adapt_last, sizeof(alast)));
  std::printf("%s threads=%d cycles %llu  off %d,%d len %d,%d sel %d,%d\n", tag,
              threads, (unsigned long long)cyc, off[0], off[1], len[0], len[1],
              sel[0], sel[1]);
  std::printf("%s adapt eff %d,%d  barsum %u,%u  mma %u,%u  mid %u,%u  last %u,%u\n",
              tag, aeff[0], aeff[1], abar[0], abar[1], amma[0], amma[1],
              amid[0], amid[1], alast[0], alast[1]);
  char p0[64], p1[64];
  std::snprintf(p0, sizeof(p0), "%s pass0", tag);
  std::snprintf(p1, sizeof(p1), "%s pass1", tag);
  stats_line(p0, bar, KT);
  stats_line(p1, bar + KT, KT);
  return 0;
}

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device %s  workers/CTA=%d threads/worker=%d dyn_smem=%d lin_bytes=%d\n",
              prop.name, MPK_GROUPS_PER_CTA, MPK_NUM_THREADS, DYN_SMEM,
              LIN_BYTES);
  std::printf("linear M=%d N=%d K=%d depth=%d  attn heads=%d/%d hd=%d seq=%d\n",
              M, N, K, DEPTH, QO, KVH, HD, SEQ);
  CUDA_CHECK(cudaFuncSetAttribute(co_kernel<0>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 DYN_SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(co_kernel<1>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 DYN_SMEM));
  CUDA_CHECK(cudaFuncSetAttribute(co_kernel<2>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 DYN_SMEM));

  type::bfloat16_t *A, *W, *C, *Ref, *qkv, *kc, *vc, *ao;
  int *qo, *kvi, *idx, *last;
  unsigned long long *dcyc;
  CUDA_CHECK(cudaMalloc(&A, (size_t)2 * PASSES * M * K *
                                 sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&W, (size_t)2 * N * K * sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&C, (size_t)2 * M * N * sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&Ref, (size_t)M * N * sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&qkv, (size_t)QKV_STRIDE * sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&kc, (size_t)PAGES * PAGE * KV_STRIDE *
                                 sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&vc, (size_t)PAGES * PAGE * KV_STRIDE *
                                 sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&ao, (size_t)O_STRIDE * sizeof(type::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&qo, 2 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&kvi, 2 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&idx, PAGES * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&last, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dcyc, sizeof(unsigned long long)));
  fill_bf<<<(2 * PASSES * M * K + 255) / 256, 256>>>(A, 2 * PASSES * M * K,
                                                    1u);
  fill_bf<<<(2 * N * K + 255) / 256, 256>>>(W, 2 * N * K, 2u);
  fill_bf<<<(QKV_STRIDE + 255) / 256, 256>>>(qkv, QKV_STRIDE, 3u);
  fill_bf<<<(PAGES * PAGE * KV_STRIDE + 255) / 256, 256>>>(
      kc, PAGES * PAGE * KV_STRIDE, 4u);
  fill_bf<<<(PAGES * PAGE * KV_STRIDE + 255) / 256, 256>>>(
      vc, PAGES * PAGE * KV_STRIDE, 5u);
  int h_qo[2] = {0, 1};
  int h_kvi[2] = {0, PAGES};
  std::vector<int> h_idx(PAGES);
  for (int i = 0; i < PAGES; ++i) {
    h_idx[i] = i;
  }
  int h_last = PAGE;
  CUDA_CHECK(cudaMemcpy(qo, h_qo, sizeof(h_qo), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(kvi, h_kvi, sizeof(h_kvi), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(idx, h_idx.data(), PAGES * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last, &h_last, sizeof(h_last), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());

  const char *names[3] = {"solo", "lin+lin", "lin+attn"};
  std::printf("passes=%d ktiles=%d adapt=%d\n", (N + 63) / 64, KT,
              LIN_PIPE_ADAPT);
#if CO_ONLY_PAIR
  for (int mode = 1; mode < 2; ++mode) {
#else
  for (int mode = 0; mode < 3; ++mode) {
#endif
    std::printf("-- %s\n", names[mode]);
    int rc = 0;
    if (mode == 0) {
      rc = launch_one<0>(A, W, C, qkv, kc, vc, ao, qo, kvi, idx, last, dcyc,
                         "check");
    } else if (mode == 1) {
      rc = launch_one<1>(A, W, C, qkv, kc, vc, ao, qo, kvi, idx, last, dcyc,
                         "check");
    } else {
      rc = launch_one<2>(A, W, C, qkv, kc, vc, ao, qo, kvi, idx, last, dcyc,
                         "check");
    }
    if (rc || check_linear(A, W, C, Ref)) {
      std::printf("correctness failed\n");
      return 2;
    }
    for (int rep = 0; rep < 3; ++rep) {
      char tag[32];
      std::snprintf(tag, sizeof(tag), "%s rep%d", names[mode], rep);
      if (mode == 0) {
        rc = launch_one<0>(A, W, C, qkv, kc, vc, ao, qo, kvi, idx, last, dcyc,
                           tag);
      } else if (mode == 1) {
        rc = launch_one<1>(A, W, C, qkv, kc, vc, ao, qo, kvi, idx, last, dcyc,
                           tag);
      } else {
        rc = launch_one<2>(A, W, C, qkv, kc, vc, ao, qo, kvi, idx, last, dcyc,
                           tag);
      }
      if (rc) {
        return 1;
      }
    }
  }
  return 0;
}
