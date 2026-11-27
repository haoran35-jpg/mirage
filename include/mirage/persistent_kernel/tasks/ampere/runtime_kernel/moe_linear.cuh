#pragma once
// #include "element_binary.cuh"
// #include "element_unary.cuh"
// #include "reduction.cuh"
// #include "smem_layout.cuh"
// #include "tasks/common/common_header.cuh"

#include "mma.cuh"
#include "moe_ws_select.h"
#include "smem_layout.cuh"
#include "tasks/common/common_header.cuh"
#include "tasks/common/copy_sm80.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <type_traits>

// One expert records the first prefill step and the first decode step.
// qo_indptr[MPK_MAX_NUM_BATCHED_REQUESTS] is the step's token count: 8 while
// both requests are in prefill, 1 on the last request's decode.
__device__ int moe_batch_tokens;
constexpr int MOE_PROF_N = 64;
__device__ int moe_prof_lock[2];
__device__ int moe_prof_tokens[2];
__device__ int moe_prof_mul_n[2];
__device__ int moe_prof_mul_active[2][MOE_PROF_N];
__device__ unsigned moe_prof_la[2][MOE_PROF_N];
__device__ unsigned moe_prof_lb[2][MOE_PROF_N];
__device__ unsigned moe_prof_mma[2][MOE_PROF_N];
__device__ unsigned moe_prof_silu[2][MOE_PROF_N];
__device__ unsigned moe_prof_mul[2][MOE_PROF_N];

__device__ __forceinline__ unsigned long long moe_clock() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory");
  return t;
}

#ifndef MPK_MOE_FUSED
#define MPK_MOE_FUSED 0
#endif
#ifndef MPK_MOE_PROF
#define MPK_MOE_PROF 0
#endif
#ifndef MPK_MOE_WS_ADAPT
#define MPK_MOE_WS_ADAPT 0
#endif
#ifndef MPK_MOE_WS_DEBUG
#define MPK_MOE_WS_DEBUG 0
#endif
// 0 LoadCompute, 1 ABSeparation, 2 PathSeparation. Adaptive selection starts
// from this value and may change it only between experts.
#ifndef MPK_MOE_WS_STATIC
#define MPK_MOE_WS_STATIC 0
#endif
// 0 LoadCompute, 1 ElementwiseGemm. Adaptive lower selection starts here.
#ifndef MPK_MOE_WS_LOWER_STATIC
#define MPK_MOE_WS_LOWER_STATIC 0
#endif
// Defaults to the upper adapt flag. Set it alone to switch only the lower region.
#ifndef MPK_MOE_WS_ADAPT_LOWER
#define MPK_MOE_WS_ADAPT_LOWER MPK_MOE_WS_ADAPT
#endif

__device__ int moe_ws_upper_cur = MPK_MOE_WS_STATIC;
__device__ int moe_ws_upper_pending = MPK_MOE_WS_STATIC;
__device__ int moe_ws_upper_ran = MPK_MOE_WS_STATIC;
__device__ int moe_ws_ran_n[3];
// Summed over workers. Parallel workers both add, so this is worker time,
// not the host wall clock.
__device__ unsigned long long moe_cat_cycles[4];
__device__ unsigned long long moe_cat_n[4];
__device__ unsigned long long moe_type_cycles[320];
__device__ int moe_type_n[320];

__device__ int moe_cat_of(int task_type) {
  if (task_type == 122 || task_type == 123 || task_type == 118 ||
      task_type == 260 || task_type == 261 || task_type == 254 ||
      task_type == 255 || task_type == 161 || task_type == 162) {
    return 0;
  }
  if (task_type == 120 || task_type == 108 || task_type == 102 ||
      task_type == 151 || task_type == 152 || task_type == 155 ||
      task_type == 156 || task_type == 252 || task_type == 253) {
    return 1;
  }
  if (task_type == 103 || task_type == 104 || task_type == 115 ||
      task_type == 116 || task_type == 117 || task_type == 153 ||
      task_type == 164 || task_type == 257 || task_type == 263 ||
      task_type == 264) {
    return 2;
  }
  return 3;
}

__device__ void moe_cat_add(int task_type, unsigned long long dt) {
  int const cat = moe_cat_of(task_type);
  atomicAdd(&moe_cat_cycles[cat], dt);
  atomicAdd(&moe_cat_n[cat], 1ull);
  if ((unsigned)task_type < 320u) {
    atomicAdd(&moe_type_cycles[task_type], dt);
    atomicAdd(&moe_type_n[task_type], 1);
  }
}
__device__ int moe_ws_upper_streak = 0;
__device__ int moe_ws_lower_cur = MPK_MOE_WS_LOWER_STATIC;
__device__ int moe_ws_lower_pending = MPK_MOE_WS_LOWER_STATIC;
__device__ int moe_ws_lower_streak = 0;
__device__ int moe_ws_lower_ran = MPK_MOE_WS_LOWER_STATIC;
__device__ int moe_ws_lower_ran_n[2];
__device__ int moe_ws_lower_per_expert = 0;
__device__ int moe_ws_upper_want = MPK_MOE_WS_STATIC;
__device__ int moe_ws_lower_want = MPK_MOE_WS_LOWER_STATIC;
__device__ int moe_ws_upper_reason = UR_COLD;
__device__ int moe_ws_lower_reason = LR_COLD;
__device__ int moe_ws_upper_fallback = 0;
__device__ int moe_ws_lower_fallback = 0;
__device__ int moe_ws_skipped = 0;
__device__ unsigned moe_prof_la_issue[2][MOE_PROF_N];
__device__ unsigned moe_prof_la_wait[2][MOE_PROF_N];
__device__ unsigned moe_prof_lb_issue[2][MOE_PROF_N];
__device__ unsigned moe_prof_lb_wait[2][MOE_PROF_N];
__device__ unsigned moe_prof_bar[2][MOE_PROF_N];
__device__ unsigned moe_prof_up_epi[2][MOE_PROF_N];
// LoadCompute's up GEMM, first 64 K-steps. Path separation leaves these 0.
__device__ unsigned moe_prof_up_la[2][MOE_PROF_N];
__device__ unsigned moe_prof_up_lb[2][MOE_PROF_N];
__device__ unsigned moe_prof_up_mma[2][MOE_PROF_N];
// Path separation's gate LoadB and gate MMA. LoadA stays in moe_prof_la.
__device__ unsigned moe_prof_gate_lb[2][MOE_PROF_N];
__device__ unsigned moe_prof_gate_mma[2][MOE_PROF_N];
__device__ int moe_prof_active[2];
// Lower region, one expert per phase. MulTile is one K=128 slice of the
// activation. DownN is one N=64 output tile. The K-step arrays are the first
// 64 down steps (LoadA, LoadB, consumer wait, producer idle, consumer idle).
__device__ int moe_prof_lower_lock[2];
__device__ unsigned moe_prof_mul_tile[2][16];
__device__ unsigned moe_prof_down_n[2][32];
__device__ unsigned moe_prof_dla[2][MOE_PROF_N];
__device__ unsigned moe_prof_dlb[2][MOE_PROF_N];
__device__ unsigned moe_prof_wait_a[2][MOE_PROF_N];
__device__ unsigned moe_prof_idle_p[2][MOE_PROF_N];
__device__ unsigned moe_prof_idle_c[2][MOE_PROF_N];

__device__ void moe_prof_dump() {
  printf("MOE_WS ran_upper=%d ran_n=%d,%d,%d ran_lower=%d ran_ln=%d,%d "
         "per_expert=%d want_upper=%d want_lower=%d reason_upper=%d "
         "reason_lower=%d upper_fallback=%d lower_fallback=%d skipped=%d "
         "adapt=%d adapt_lower=%d prof=%d static=%d lower_static=%d\n",
         moe_ws_upper_ran, moe_ws_ran_n[0], moe_ws_ran_n[1], moe_ws_ran_n[2],
         moe_ws_lower_ran, moe_ws_lower_ran_n[0], moe_ws_lower_ran_n[1],
         moe_ws_lower_per_expert, moe_ws_upper_want, moe_ws_lower_want,
         moe_ws_upper_reason, moe_ws_lower_reason, moe_ws_upper_fallback,
         moe_ws_lower_fallback, moe_ws_skipped, MPK_MOE_WS_ADAPT,
         MPK_MOE_WS_ADAPT_LOWER, MPK_MOE_PROF, MPK_MOE_WS_STATIC,
         MPK_MOE_WS_LOWER_STATIC);
  char const *cat_name[4] = {"MoE", "Linear", "Attention", "Other"};
  unsigned long long cat_sum = 0;
  for (int c = 0; c < 4; ++c) {
    cat_sum += moe_cat_cycles[c];
  }
  for (int c = 0; c < 4; ++c) {
    unsigned long long pct = cat_sum == 0 ? 0 : moe_cat_cycles[c] * 100 / cat_sum;
    printf("MOE_CAT %s n=%llu cycles=%llu pct=%llu\n", cat_name[c], moe_cat_n[c],
           moe_cat_cycles[c], pct);
  }
  for (int t = 0; t < 320; ++t) {
    if (moe_type_n[t] != 0) {
      printf("MOE_TYPE id=%d n=%d cycles=%llu\n", t, moe_type_n[t],
             moe_type_cycles[t]);
    }
  }
  char const *phase_name[2] = {"prefill", "decode"};
  char const *reg_name[5] = {"LoadA", "LoadB", "MMA", "SiLU", "Mul"};
  unsigned *regs[5] = {&moe_prof_la[0][0], &moe_prof_lb[0][0],
                       &moe_prof_mma[0][0], &moe_prof_silu[0][0],
                       &moe_prof_mul[0][0]};
  int const counts[5] = {MOE_PROF_N, MOE_PROF_N, MOE_PROF_N, 22, MOE_PROF_N};
  for (int p = 0; p < 2; ++p) {
    printf("MOE_CLK phase=%s tokens=%d mul_n=%d\n", phase_name[p],
           moe_prof_tokens[p], moe_prof_mul_n[p]);
    for (int r = 0; r < 5; ++r) {
      unsigned *row = regs[r] + p * MOE_PROF_N;
      int n = counts[r];
      if (r == 4) {
        n = moe_prof_mul_n[p] < MOE_PROF_N ? moe_prof_mul_n[p] : MOE_PROF_N;
      }
      unsigned lo = 0xffffffffu, hi = 0;
      unsigned long long sum = 0;
      printf("MOE_CLK %s %s n=%d", phase_name[p], reg_name[r], n);
      for (int i = 0; i < n; ++i) {
        unsigned v = row[i];
        printf(" %u", v);
        if (v < lo) {
          lo = v;
        }
        if (v > hi) {
          hi = v;
        }
        sum += v;
      }
      printf("\n");
      if (n > 0) {
        printf("MOE_CLK %s %s min=%u max=%u sum=%llu\n", phase_name[p],
               reg_name[r], lo, hi, sum);
      }
    }
    if (moe_prof_mul_n[p] > 0) {
      int n = moe_prof_mul_n[p] < MOE_PROF_N ? moe_prof_mul_n[p] : MOE_PROF_N;
      printf("MOE_CLK %s MulActive n=%d", phase_name[p], n);
      for (int i = 0; i < n; ++i) {
        printf(" %d", moe_prof_mul_active[p][i]);
      }
      printf("\n");
    }
    unsigned *extra[5] = {moe_prof_la_issue[p], moe_prof_la_wait[p],
                          moe_prof_lb_issue[p], moe_prof_lb_wait[p],
                          moe_prof_bar[p]};
    char const *extra_name[5] = {"LoadAIssue", "LoadAWait", "LoadBIssue",
                                 "LoadBWait", "Bar"};
    for (int r = 0; r < 5; ++r) {
      printf("MOE_CLK %s %s n=%d", phase_name[p], extra_name[r], MOE_PROF_N);
      for (int i = 0; i < MOE_PROF_N; ++i) {
        printf(" %u", extra[r][i]);
      }
      printf("\n");
    }
    printf("MOE_CLK %s UpEpi n=22", phase_name[p]);
    for (int i = 0; i < 22; ++i) {
      printf(" %u", moe_prof_up_epi[p][i]);
    }
    printf("\n");
    unsigned *upath[3] = {moe_prof_up_la[p], moe_prof_up_lb[p],
                          moe_prof_up_mma[p]};
    char const *upath_name[3] = {"UpLoadA", "UpLoadB", "UpMMA"};
    unsigned *gpath[2] = {moe_prof_gate_lb[p], moe_prof_gate_mma[p]};
    char const *gpath_name[2] = {"GateLoadB", "GateMMA"};
    for (int r = 0; r < 3; ++r) {
      printf("MOE_CLK %s %s n=%d", phase_name[p], upath_name[r], MOE_PROF_N);
      for (int i = 0; i < MOE_PROF_N; ++i) {
        printf(" %u", upath[r][i]);
      }
      printf("\n");
    }
    for (int r = 0; r < 2; ++r) {
      printf("MOE_CLK %s %s n=%d", phase_name[p], gpath_name[r], MOE_PROF_N);
      for (int i = 0; i < MOE_PROF_N; ++i) {
        printf(" %u", gpath[r][i]);
      }
      printf("\n");
    }
    printf("MOE_CLK %s MulTile n=11", phase_name[p]);
    for (int i = 0; i < 11; ++i) {
      printf(" %u", moe_prof_mul_tile[p][i]);
    }
    printf("\n");
    printf("MOE_CLK %s DownN n=32", phase_name[p]);
    for (int i = 0; i < 32; ++i) {
      printf(" %u", moe_prof_down_n[p][i]);
    }
    printf("\n");
    unsigned *ldown[5] = {moe_prof_dla[p], moe_prof_dlb[p], moe_prof_wait_a[p],
                          moe_prof_idle_p[p], moe_prof_idle_c[p]};
    char const *lname[5] = {"DownLA", "DownLB", "WaitA", "IdleP", "IdleC"};
    for (int r = 0; r < 5; ++r) {
      printf("MOE_CLK %s %s n=%d", phase_name[p], lname[r], MOE_PROF_N);
      for (int i = 0; i < MOE_PROF_N; ++i) {
        printf(" %u", ldown[r][i]);
      }
      printf("\n");
    }
  }
}

#define MOE_NUM_THREADS 128
#define DEBUG_LOG 0
// Upper kernels, selected per expert before any copy or MMA:
//   PathSeparation: warps 0-1 gate+SiLU, warps 2-3 up, shared A.
//   LoadCompute:    warps 0-1 load A and one B, warps 2-3 ldsm+MMA+SiLU.
//                   Gate then up, so one B tile is enough. Two stages of
//                   A+B are 40960 bytes, inside the N=64 pipe-2 claim.
//   ABSeparation:   warps 0-1 load A and ldsm A into a shared fragment
//                   buffer. Warps 2-3 load B, read that buffer, ldsm B, MMA.
// Lower kernels, selected per expert before any lower copy or MMA. Both fit
// in the same N=64 pipe-2 claim (two stages of 16*128 + 128*64 bf16 = 40960):
//   LoadCompute:      all threads write scratch, warps 0-1 load A/B,
//                     warps 2-3 ldsm+MMA. W2 of the first tile is prefetched
//                     during the multiply.
//   ElementwiseGemm:  warps 0-1 produce SiLU(gate)*up tiles, warps 2-3 load
//                     W2 and run the down MMA. The activation is kept in
//                     scratch and reused for every output N tile.

__device__ __forceinline__ unsigned moe_prof_avg(unsigned *row, int n) {
  unsigned long long sum = 0;
  int c = 0;
  for (int i = 0; i < n; ++i) {
    if (row[i] != 0) {
      sum += row[i];
      c += 1;
    }
  }
  return c == 0 ? 0 : (unsigned)(sum / (unsigned)c);
}

__device__ void moe_ws_publish_upper(int phase, int active) {
#if MPK_MOE_PROF && MPK_MOE_WS_ADAPT
  UpperProfile p{};
  p.load_a = moe_prof_avg(moe_prof_la[phase], MOE_PROF_N);
  p.load_b = moe_prof_avg(moe_prof_lb[phase], MOE_PROF_N);
  p.load_a_issue = moe_prof_avg(moe_prof_la_issue[phase], MOE_PROF_N);
  p.load_a_wait = moe_prof_avg(moe_prof_la_wait[phase], MOE_PROF_N);
  p.load_b_issue = moe_prof_avg(moe_prof_lb_issue[phase], MOE_PROF_N);
  p.load_b_wait = moe_prof_avg(moe_prof_lb_wait[phase], MOE_PROF_N);
  p.mma = moe_prof_avg(moe_prof_mma[phase], MOE_PROF_N);
  p.silu = moe_prof_avg(moe_prof_silu[phase], 22);
  p.gate_epi = p.silu;
  p.up_epi = moe_prof_avg(moe_prof_up_epi[phase], 22);
  p.bar_wait = moe_prof_avg(moe_prof_bar[phase], MOE_PROF_N);
  p.active_tokens = active;
  p.valid = 1;
  moe_prof_active[phase] = active;
  WsThresholds th = moe_ws_thresholds();
  int reason = UR_COLD;
  UpperWS want = select_upper_ws(p, th, &reason);
  int const before = moe_ws_upper_cur;
  // The arrays are already an average over the phase. One publish is the
  // decision for every expert that has not started a tile yet.
  int applied = moe_ws_hysteresis(before, &moe_ws_upper_pending,
                                  &moe_ws_upper_streak, (int)want, 1);
  moe_ws_upper_cur = applied;
  moe_ws_upper_want = (int)want;
  moe_ws_upper_reason = reason;
  printf("MOE_WS switch phase=%d from=%d to=%d want=%d reason=%d "
         "la=%u lb=%u mma=%u gate=%u up=%u\n",
         phase, before, applied, (int)want, reason, p.load_a, p.load_b, p.mma,
         p.gate_epi, p.up_epi);
#if MPK_MOE_WS_DEBUG
  printf("MOE_WS upper want=%d applied=%d reason=%d "
         "la=%u lb=%u mma=%u silu=%u up=%u active=%d\n",
         (int)want, applied, reason, p.load_a, p.load_b, p.mma, p.silu,
         p.up_epi, active);
#endif
#else
  (void)phase;
  (void)active;
#endif
}

__device__ __forceinline__ int moe_ws_phase() {
  int const tokens = moe_batch_tokens;
  if (tokens >= 4) {
    return 0;
  }
  if (tokens > 0 && tokens <= 2) {
    return 1;
  }
  return -1;
}

__device__ void moe_ws_note_mul(unsigned cycles, int active) {
#if MPK_MOE_PROF
  int const phase = moe_ws_phase();
  if (mpk_tid() == 0 && phase >= 0) {
    int const slot = atomicAdd(&moe_prof_mul_n[phase], 1);
    if (slot < MOE_PROF_N) {
      moe_prof_mul[phase][slot] = cycles;
      moe_prof_mul_active[phase][slot] = active;
    }
  }
#else
  (void)cycles;
  (void)active;
#endif
}

__device__ void moe_ws_publish_lower(int phase, int active) {
#if MPK_MOE_PROF && MPK_MOE_WS_ADAPT_LOWER
  LowerProfile p{};
  unsigned mul_sum = 0;
  int mul_c = 0;
  for (int i = 0; i < 11; ++i) {
    unsigned const v = moe_prof_mul_tile[phase][i];
    if (v != 0) {
      mul_sum += v;
      mul_c += 1;
    }
  }
  p.mul = mul_c == 0 ? 0
                     : (mul_c == 11 ? mul_sum
                                    : (unsigned)((mul_sum / (unsigned)mul_c) * 11u));
  p.down = moe_prof_avg(moe_prof_down_n[phase], 32);
  unsigned const la = moe_prof_avg(moe_prof_dla[phase], MOE_PROF_N);
  unsigned const lb = moe_prof_avg(moe_prof_dlb[phase], MOE_PROF_N);
  unsigned const wa = moe_prof_avg(moe_prof_wait_a[phase], MOE_PROF_N);
  // Scale K-step means up to one N tile so they compare with `down`.
  p.down_la = la * 11u;
  p.down_lb = lb * 11u;
  p.wait_a = wa * 11u;
  p.active_tokens = active;
  int lo = 100;
  int hi = 0;
  int seen = 0;
  int const nact =
      moe_prof_mul_n[phase] < MOE_PROF_N ? moe_prof_mul_n[phase] : MOE_PROF_N;
  for (int i = 0; i < nact; ++i) {
    int const a = moe_prof_mul_active[phase][i];
    if (a < lo) {
      lo = a;
    }
    if (a > hi) {
      hi = a;
    }
    seen += 1;
  }
  p.active_spread = seen >= 2 ? hi - lo : 0;
  p.valid = 1;
  WsThresholds th = moe_ws_thresholds();
  int reason = LR_COLD;
  LowerWS want = select_lower_ws(p, th, &reason);
  int const before = moe_ws_lower_cur;
  // One completed expert is the sample for this phase. A hysteresis of 4
  // would ignore it, because only one expert records.
  int applied = moe_ws_hysteresis(before, &moe_ws_lower_pending,
                                  &moe_ws_lower_streak, (int)want, 1);
  moe_ws_lower_cur = applied;
  moe_ws_lower_want = (int)want;
  moe_ws_lower_reason = reason;
  moe_ws_lower_per_expert = reason == LR_SPARSE ? 1 : 0;
  printf("MOE_WS lower phase=%d from=%d to=%d want=%d reason=%d per=%d "
         "mul=%u down=%u dla=%u dlb=%u wa=%u active=%d spread=%d\n",
         phase, before, applied, (int)want, reason, moe_ws_lower_per_expert,
         p.mul, p.down, p.down_la, p.down_lb, p.wait_a, active,
         p.active_spread);
#else
  (void)phase;
  (void)active;
#endif
}

#define PRINT(x)                                                               \
  do {                                                                         \
    if (thread0()) {                                                           \
      printf("%s:", #x);                                                       \
      cute::print(x);                                                          \
      printf("\n");                                                            \
    }                                                                          \
  } while (0)

#define PRINT_LAYOUT(x)                                                        \
  do {                                                                         \
    if (thread0()) {                                                           \
      printf("%s:", #x);                                                       \
      cute::print_layout(x);                                                   \
      printf("\n");                                                            \
    }                                                                          \
  } while (0)

#define WARM_UP 0

#define DEBUG_EXPERT_IDX 95

constexpr int log2_constexpr(int n, int p = 0) {
  return (n <= 1) ? p : log2_constexpr(n >> 1, p + 1);
}

namespace moe_config {

using namespace cute;

template <typename T_,
          int BATCH_SIZE_,
          int OUTPUT_SIZE_,
          int REDUCTION_SIZE_,
          int kTileM_,
          int kTileN_,
          int kTileK_,
          int kStage_,
          int kSmemLayoutCBatch_ = 1,
          typename ComputeType = float>
struct GemmConfig {
  using T = T_;

  static constexpr int BATCH_SIZE = BATCH_SIZE_;
  static constexpr int OUTPUT_SIZE = OUTPUT_SIZE_;
  static constexpr int REDUCTION_SIZE = REDUCTION_SIZE_;
  static constexpr int kTileM = kTileM_;
  static constexpr int kTileN = kTileN_ < OUTPUT_SIZE_ ? kTileN_ : OUTPUT_SIZE_;
  static constexpr int LoopN = (OUTPUT_SIZE_ + kTileN - 1) / kTileN;
  static constexpr int LoopM = (BATCH_SIZE_ + kTileM - 1) / kTileM;
  static constexpr int kTileK = kTileK_;
  static constexpr int kStage = kStage_;
  // TODO: add better way to determine PIPE_DEPTH
  // static constexpr int kStage = OUTPUT_SIZE_ < 128 ? 5 : 3;
  static constexpr int kSmemLayoutCBatch = kSmemLayoutCBatch_;
  static constexpr int BankMaxElemNum = 128 / sizeof(T);

  static constexpr int kShmLoadSwizzleM = 3;
  static constexpr int kShmLoadSwizzleS = 3;
  static constexpr int kShmLoadSwizzleB = 3;

  using SmemLayoutAtom = decltype(composition(
      Swizzle<kShmLoadSwizzleB, kShmLoadSwizzleM, kShmLoadSwizzleS>{},
      make_layout(make_shape(Int<BATCH_SIZE>{}, Int<BankMaxElemNum>{}),
                  make_stride(Int<BankMaxElemNum>{}, Int<1>{}))));
  // The atom tiles a target whose M extent is kTileM, so its own M extent has
  // to divide kTileM. Taking it from BATCH_SIZE only satisfies that while the
  // batch is no wider than the tile; past that the atom is the tile.
  static constexpr int kAtomM = BATCH_SIZE < kTileM ? BATCH_SIZE : kTileM;
  static_assert(kTileM % kAtomM == 0, "A atom does not tile kTileM");
  using SmemLayoutAtomA = decltype(composition(
      Swizzle<kShmLoadSwizzleB, kShmLoadSwizzleM, kShmLoadSwizzleS>{},
      make_layout(make_shape(Int<kAtomM>{}, Int<BankMaxElemNum>{}),
                  make_stride(Int<BankMaxElemNum>{}, Int<1>{}))));
  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(Int<kTileM>{}, Int<kTileK>{}, Int<kStage>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtom{},
      make_shape(Int<kTileN>{}, Int<kTileK>{}, Int<kStage>{})));

  using mma_op = SM80_16x8x16_F32BF16BF16F32_TN;
  using mma_traits = MMA_Traits<mma_op>;
  using mma_atom = MMA_Atom<mma_traits>;

  static constexpr int kMmaEURepeatM = 1;
  static constexpr int kMmaEURepeatN = 4;
  static constexpr int kMmaEURepeatK = 1;
  static constexpr int N_REG_REPEAT =
      kTileN / (kMmaEURepeatN *
                8); // 8 means 8 in m16n8k16, we just process 8 cols in n dim.
  using mma_atom_shape = mma_traits::Shape_MNK;
  static constexpr int kMmaPM = 1 * kMmaEURepeatM * get<0>(mma_atom_shape{});
  static constexpr int kMmaPN =
      N_REG_REPEAT * kMmaEURepeatN * get<1>(mma_atom_shape{});
  static constexpr int kMmaPK = 1 * kMmaEURepeatK * get<2>(mma_atom_shape{});
  using MMA_EU_RepeatT = decltype(make_layout(make_shape(
      Int<kMmaEURepeatM>{}, Int<kMmaEURepeatN>{}, Int<kMmaEURepeatK>{})));
  using MMA_P_T = Tile<Int<kMmaPM>, Int<kMmaPN>, Int<kMmaPK>>;
  using MMA = decltype(make_tiled_mma(mma_atom{}, MMA_EU_RepeatT{}, MMA_P_T{}));
  // For MMA:
  // TiledMMA
  //   ThrLayoutVMNK:  (_32,_1,_4,_1):(_1,_0,_32,_0)
  //   PermutationMNK: (_16,_64,_16)
  // MMA_Atom
  //   ThrID:      _32:_1
  //   Shape_MNK:  (_16,_8,_16)
  //   LayoutA_TV: ((_4,_8),(_2,_2,_2)):((_32,_1),(_16,_8,_128))
  //   LayoutB_TV: ((_4,_8),(_2,_2)):((_16,_1),(_8,_64))
  //   LayoutC_TV: ((_4,_8),(_2,_2)):((_32,_1),(_16,_8))
  // The shape a stride for TV(thread value) is the offset/address in register,
  // not in shared memory, all of them are col-majority.

  using g2s_copy_op = SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>;
  using g2s_copy_traits = Copy_Traits<g2s_copy_op>;
  using g2s_copy_atom = Copy_Atom<g2s_copy_traits, T>;
  using G2SCopyA =
      decltype(make_tiled_copy(g2s_copy_atom{},
                               make_layout(make_shape(Int<8>{}, Int<16>{}),
                                           make_stride(Int<16>{}, Int<1>{})),
                               // TODO(Wenqin): maybe we can not use 'Int<8>`
                               // below? it should be related to BATCH_SIZE?
                               make_layout(make_shape(Int<1>{}, Int<8>{}))));
  using G2SCopyB = G2SCopyA;

  using s2r_copy_op = SM75_U32x4_LDSM_N;
  using s2r_copy_traits = Copy_Traits<s2r_copy_op>;
  using s2r_copy_atom = Copy_Atom<s2r_copy_traits, T>;
  using S2RCopyAtomA = s2r_copy_atom;
  using S2RCopyAtomB = s2r_copy_atom;

  using SmemLayoutAtomC = decltype(composition(
      Swizzle<3, 3, 3>{},
      make_layout(make_shape(Int<kMmaPM>{}, Int<BankMaxElemNum>{}),
                  make_stride(Int<BankMaxElemNum>{}, Int<1>{}))));
  using SmemLayoutC = decltype(tile_to_shape(
      SmemLayoutAtomC{},
      make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}, Int<kSmemLayoutCBatch>{})));
  // We will use a stage in A for C, so we should keep it not small than C
  // usage.
  static_assert(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) >=
                    size(SmemLayoutC{}),
                "C shared memory request is large than A's one pipe");

  using R2SCopyAtomC = Copy_Atom<UniversalCopy<int>, T>;
  using S2GCopyAtomC = Copy_Atom<UniversalCopy<cute::uint128_t>, T>;
  using S2GCopyC =
      decltype(make_tiled_copy(S2GCopyAtomC{},
                               make_layout(make_shape(Int<16>{}, Int<8>{}),
                                           make_stride(Int<8>{}, Int<1>{})),
                               make_layout(make_shape(Int<1>{}, Int<8>{}))));

  using G2SCopyR =
      decltype(make_tiled_copy(S2GCopyAtomC{},
                               make_layout(make_shape(Int<16>{}, Int<8>{}),
                                           make_stride(Int<8>{}, Int<1>{})),
                               make_layout(make_shape(Int<1>{}, Int<8>{}))));

  static constexpr int kThreadNum = size(MMA{});
  static_assert(kThreadNum == 128,
                "This config should use 4 warps (128 threads)");

  static constexpr int shm_size_AB =
      cute::cosize(SmemLayoutA{}) + cute::cosize(SmemLayoutB{});
  static constexpr int shm_size_C = cute::cosize(SmemLayoutC{});
  static constexpr int kShmSize =
      cute::max(shm_size_AB, shm_size_C) * sizeof(T);
};

} // namespace moe_config

namespace kernel {

template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int OUTPUT_STRIDE,
          int REDUCTION_SIZE,
          int NUM_EXPERTS,
          int NUM_TOPK,
          int EXPERT_STRIDE,
          bool NOBIAS,
          int PIPE_MAX = 3,
          int TILE_N = 128>
__device__ __forceinline__ void
    moe_linear_kernel_impl(void const *input_ptr,
                      void const *weight_ptr,
                      void const *residual_ptr,
                      void const *expert_routing_ptr,
                      void const *expert_mask_ptr,
                      void *output_ptr,
                      int expert_offset) {
  // TODO(Wenqin): We don't use pBtB for this kernel right now, so we should
  // make the OUTPUT_STRIDE is multiple of OUTPUT_SIZE.
  static_assert(OUTPUT_STRIDE % OUTPUT_SIZE == 0);
  constexpr int TILE_SIZE = 128;
  constexpr int kSmemLayoutCBatch = 1;
  constexpr int PIPE_RUN = PIPE_MAX < 2 ? 2 : PIPE_MAX;

  using Config = moe_config::GemmConfig<T,
                                        BATCH_SIZE,
                                        OUTPUT_SIZE,
                                        REDUCTION_SIZE,
                                        16,
                                        TILE_N,
                                        TILE_SIZE,
                                        PIPE_RUN,
                                        kSmemLayoutCBatch,
                                        float>;

  using namespace cute;

  using SmemLayoutA = typename Config::SmemLayoutA;
  using SmemLayoutB = typename Config::SmemLayoutB;
  using SmemLayoutC = typename Config::SmemLayoutC;
  using TiledMMA = typename Config::MMA;

  using S2RCopyAtomA = typename Config::S2RCopyAtomA;
  using S2RCopyAtomB = typename Config::S2RCopyAtomB;
  using G2SCopyA = typename Config::G2SCopyA;
  using G2SCopyB = typename Config::G2SCopyB;
  using R2SCopyAtomC = typename Config::R2SCopyAtomC;
  using S2GCopyAtomC = typename Config::S2GCopyAtomC;
  using S2GCopyC = typename Config::S2GCopyC;
  using G2SCopyR = typename Config::G2SCopyR;

  constexpr int kTileM = Config::kTileM; // 16
  constexpr int kTileN = Config::kTileN; // 64
  constexpr int LoopM = Config::LoopM;   // 1
  constexpr int LoopN = Config::LoopN;   // 1
  constexpr int kTileK = Config::kTileK; // 128
  constexpr int kStage = Config::kStage; // 8

  extern __shared__ char smem_cta[];
  // Claimed and released by the wrapper below, which is where the depth this
  // instantiation was chosen for is known.
  mpk_group_sync();
  char *smem = mpk_smem(smem_cta);

  // To make the start of shared memory aligned.
  T *shm_data = (T *)((reinterpret_cast<uintptr_t>(smem) + 127) / 128 * 128);

  T *Ashm = shm_data;
  T *Bshm = shm_data + cute::cosize(SmemLayoutA{});

  T const *__restrict__ d_input = static_cast<T const *>(input_ptr);
  T const *__restrict__ d_weight = static_cast<T const *>(weight_ptr);
  T const *__restrict__ d_residual = static_cast<T const *>(residual_ptr);
  T *__restrict__ d_output = static_cast<T *>(output_ptr);

  int const *__restrict__ d_expert_routing =
      static_cast<int const *>(expert_routing_ptr);
  int const *__restrict__ d_expert_mask =
      static_cast<int const *>(expert_mask_ptr);

#ifdef MIRAGE_UNIT_TEST
  // Below advance don't need in real MPK.
  int expert_offset_bid = blockIdx.y; // blockIdx.y is the real block id for
                                      // offset inside an expert weight
  d_weight += OUTPUT_SIZE * REDUCTION_SIZE * expert_offset_bid;
  d_residual += OUTPUT_SIZE * expert_offset_bid;
  d_output += OUTPUT_SIZE * expert_offset_bid;
#endif

  // (8,2048):(2048,_1)
  Tensor A = make_tensor(make_gmem_ptr((T *)d_input),
                         make_shape(BATCH_SIZE, REDUCTION_SIZE),
                         make_stride(REDUCTION_SIZE, Int<1>{}));
  // (128,64,2048):(3145728,2048,_1)
  Tensor B = make_tensor(
      make_gmem_ptr((T *)d_weight),
      make_shape(NUM_EXPERTS, OUTPUT_SIZE, REDUCTION_SIZE),
      make_stride(OUTPUT_STRIDE * REDUCTION_SIZE, REDUCTION_SIZE, Int<1>{}));
  // (8,8,64):(12288,1536,_1)
  Tensor D = make_tensor(
      make_gmem_ptr((T *)d_output),
      make_shape(BATCH_SIZE, NUM_TOPK, OUTPUT_SIZE),
      make_stride(NUM_TOPK * OUTPUT_STRIDE, OUTPUT_STRIDE, Int<1>{}));
  // (128,8,64):(12288,1536,_1)
  Tensor R = make_tensor(
      make_gmem_ptr((T *)d_residual),
      make_shape(NUM_EXPERTS, BATCH_SIZE, OUTPUT_SIZE),
      make_stride(BATCH_SIZE * OUTPUT_STRIDE, OUTPUT_STRIDE, Int<1>{}));

  // (128,8):(8,_1)
  Tensor mRoutingIndices = make_tensor(make_gmem_ptr((int *)d_expert_routing),
                                       make_shape(NUM_EXPERTS, BATCH_SIZE),
                                       make_stride(BATCH_SIZE, Int<1>{}));

  // (129):(_1)
  Tensor mMask = make_tensor(make_gmem_ptr((int *)d_expert_mask),
                             make_shape(NUM_EXPERTS + 1),
                             make_stride(Int<1>{}));

#if DEBUG_LOG
  PRINT(A);
  PRINT(B);
  PRINT(D);
  PRINT(R);

  PRINT(mRoutingIndices);
  PRINT(mMask);
#endif // DEBUG_LOG

  // create identity tensors for predicate
  auto cA = make_identity_tensor(shape(A)); // (m,k) -> (m,k)
  auto cB =
      make_identity_tensor(shape(B)); // (num_experts,n,k) -> (num_experts,n,k)
  auto cC = make_identity_tensor(shape(D)); // (m,num_topk,n) -> (m,num_topk,n)

  int const num_activated_experts =
      mMask(NUM_EXPERTS); // last element stores num activated experts

#pragma unroll 1
  for (int activated_expert_offset = expert_offset;
       activated_expert_offset < num_activated_experts;
       activated_expert_offset += EXPERT_STRIDE) {
    int32_t expert_idx = mMask[activated_expert_offset];
    cute::Tensor tRoutingIndex = mRoutingIndices(expert_idx, cute::_);
#pragma unroll
    for (int m_iter = 0; m_iter < LoopM; ++m_iter) {
      // slice the tensor to small one which is used for current thread block.
      Tensor gA = local_tile(
          A,
          make_tile(Int<kTileM>{}, Int<kTileK>{}),
          make_coord(m_iter,
                     _)); // (kTileM, kTileK, m, k) (_16,_128,16):(2048,_1,_128)
      auto cta_cA = local_tile( // (_16,_128,16):(_1@0,_1@1,_128@1)
          cA,
          make_tile(Int<kTileM>{}, Int<kTileK>{}),
          make_coord(m_iter, _));
#if DEBUG_LOG
      if (activated_expert_offset == expert_offset && m_iter == 0) {
        PRINT(gA);
        PRINT(cta_cA);
      }
#endif // DEBUG_LOG
#pragma unroll
      for (int n_iter = 0; n_iter < LoopN; ++n_iter) {
        Tensor gB =
            local_tile(B(expert_idx, _, _),
                       make_tile(Int<kTileN>{}, Int<kTileK>{}),
                       make_coord(n_iter, _)); // (kTileN, kTileK, n, k)
                                               // (_64,_128,16):(2048,_1,_128)
        Tensor gD = local_tile(
            // TODO(Wenqin): the gD at here is not what the real D we would
            // like to store data, it's just a logical tensor for us to get the
            // layout, we will use D to store the final data, maybe try to fix
            // it later.
            D(_, 0, _),
            make_tile(Int<kTileM>{}, Int<kTileN>{}),
            make_coord(m_iter, n_iter)); // (kTileM, kTileN, m, n)
                                         // (_16,_64):(12288,_1)
        Tensor gR =
            local_tile(R(expert_idx, _, _),
                       make_tile(Int<kTileM>{}, Int<kTileN>{}),
                       make_coord(m_iter, n_iter)); // (kTileM, kTileN, m, n)
                                                    // (_16,_64):(1536,_1)
#if DEBUG_LOG
        if (activated_expert_offset == expert_offset && m_iter == 0 &&
            n_iter == 0) {
          PRINT(gB);
          PRINT(gD);
          PRINT(gR);
        }
#endif
        // shared memory
        // ((_8,_2),(_64,_2),(_1,_3)):((_64,_512),(_1,_1024),(_0,_2048))
        auto sA = make_tensor(
            make_smem_ptr(Ashm),
            SmemLayoutA{}); // (kTileM, kTileK, kStage) (_16,_128,_3)
        // ((_8,_8),(_64,_2),(_1,_3)):((_64,_512),(_1,_4096),(_0,_8192))
        auto sB = make_tensor(
            make_smem_ptr(Bshm),
            SmemLayoutB{}); // (kTileN, kTileK, kStage) (_64,_128,_3)

        auto cta_coord = make_coord(
            n_iter, m_iter, _); // make_coord(m_iter,_) / make_coord(n_iter,_)
        // ArithTuple(42,0,_0) o (_64,_128,16):(_1@1,_1@2,_128@2)
        // NOTE: it should be keep same shape as gB
        auto cta_cB = local_tile(cB(expert_idx, _, _),
                                 make_tile(Int<kTileN>{}, Int<kTileK>{}),
                                 make_coord(n_iter, _)); // same as gB
        // ArithTuple(42,0,0) o (_16,_64):(_1@1,_1@2)
        auto cta_cC = local_tile(cC(expert_idx, _, _),
                                 make_tile(Int<kTileM>{}, Int<kTileN>{}),
                                 make_coord(m_iter, n_iter)); // same as gD

#if DEBUG_LOG
        if (activated_expert_offset == expert_offset && m_iter == 0 &&
            n_iter == 0) {
          PRINT(sA);
          PRINT(sB);
          PRINT(cta_cB);
          PRINT(cta_cC);
        }
#endif
        // Linear runs two warp groups in this 256-thread worker. The tiled
        // MMA below is 128 threads. The upper half follows the same branches
        // and barriers and does not issue copies or stores.
        int const idx = mpk_tid() < MOE_NUM_THREADS ? mpk_tid() : 0;
        bool const moe_live = mpk_tid() < MOE_NUM_THREADS;

        TiledMMA tiled_mma;
        auto thr_mma = tiled_mma.get_slice(idx);
        // ((_2,_2,_2),_1,_8):((_1,_2,_4),_0,_8)
        auto tCrA = thr_mma.partition_fragment_A(
            gA(_, _, 0)); // (MMA, MMA_M, MMA_K)  ((_2,_2,_2),_1,_8)
        // ((_2,_2),_2,_8):((_1,_2),_32,_4)
        auto tCrB = thr_mma.partition_fragment_B(
            gB(_, _, 0)); // (MMA, MMA_N, MMA_K) ((_2,_2),_2,_8)
        // ((_2,_2),_1,_2):((_1,_2),_0,_4)
        auto tCrD = thr_mma.partition_fragment_C(
            gD); // (MMA, MMA_M, MMA_N) ((_2,_2),_1,_2):((_1,_2),_0,_4)

#if DEBUG_LOG
        if (activated_expert_offset == expert_offset && m_iter == 0 &&
            n_iter == 0) {
          // PRINT(tiled_mma);
          PRINT(thr_mma);
          PRINT(tCrA);
          PRINT(tCrB);
          PRINT(tCrD);
        }
#endif

        auto r2s_tiled_copy_c = make_tiled_copy_C(R2SCopyAtomC{}, tiled_mma);
        auto r2s_thr_copy_c = r2s_tiled_copy_c.get_slice(idx);

        using SmemLayoutAtomC = typename Config::SmemLayoutAtomC;
        // (_16,_64):(_64,_1)
        auto sR_init = make_tensor(sA.data(), SmemLayoutAtomC{});

        S2GCopyC s2g_tiled_copy_c;
        auto s2g_thr_copy_c = s2g_tiled_copy_c.get_thread_slice(idx);
        // ((_8,_1),_1,_1):((_1,_0),_0,_0)
        auto tCgR_s2g = s2g_thr_copy_c.partition_D(gR); // gR in global memory
        // ((_8,_1),_1,_1):((_1,_0),_0,_0)
        auto tCsR_s2g =
            s2g_thr_copy_c.partition_S(sR_init); // sR_init in shared memory
        // ArithTuple(42,0,0) o ((_8,_1),_1,_1):((_1@2,_0),_0,_0)
        auto tCcC = s2g_thr_copy_c.partition_S(cta_cC);

        G2SCopyR g2s_tiled_copy_r;

        //  (_8,_1):(_1,_0)
        auto tCpC = make_tensor<bool>(make_shape(size<0>(tCcC), Int<1>{}),
                                      make_stride(Int<1>{}, Int<0>{}));

#if DEBUG_LOG
        if (activated_expert_offset == expert_offset && m_iter == 0 &&
            n_iter == 0) {
          // PRINT(tiled_mma);
          PRINT(R2SCopyAtomC{});
          PRINT(r2s_tiled_copy_c);
          PRINT(r2s_thr_copy_c);
          PRINT(SmemLayoutAtomC{});
          PRINT(sR_init);
          PRINT(s2g_tiled_copy_c);
          PRINT(s2g_thr_copy_c);
          PRINT(g2s_tiled_copy_r);
          PRINT(tCgR_s2g);
          PRINT(tCsR_s2g);
          PRINT(tCcC);
          PRINT(tCpC);
        }
#endif

        CUTE_UNROLL
        for (int i = 0; i < size<0>(tCpC); ++i) {
          // TODO(Wenqin): the predicate just works for a group for 8(each
          // thread load 8 elements) * 128 (threads) = 1024 elements? because
          // there is not fine-granularity control?
          tCpC(i, 0) =
              elem_less(tCcC(i, 0, 0),
                        shape(D(_, 0, _))); // Remove first dim for experts in D
                                            // became (BATCH_SIZE, OUTPUT_SIZE)
        }

        if (!NOBIAS) {
          // TODO(Wenqin): The variable named with "s2g", but what we actually
          // do here is "g2s", maybe we should rename it for reusing code.
          if (moe_live) {
            cute::copy_if(g2s_tiled_copy_r, tCpC, tCgR_s2g, tCsR_s2g);
          }
          mpk_group_sync();
          // load residual to accumulator registers
          // SMEM to register
          auto tCrD_r2s_view = r2s_thr_copy_c.retile_D(tCrD); // view of tCrD
          auto tCsR_r2s_view =
              r2s_thr_copy_c.partition_S(sR_init); // view of sR_init
          if (moe_live) {
            cute::copy(tCsR_r2s_view, tCrD_r2s_view);
          }
          mpk_group_sync();
        } else {
          clear(tCrD);
        }

        auto s2r_tiled_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
        auto s2r_thr_copy_a = s2r_tiled_copy_a.get_slice(idx);
        // ((_8,_1),_1,((_2,_2),_2),(_1,_3)):((_1,_0),_0,((16,32),_1024),(_0,_2048))
        // To partition the physical layout for the shared memory to make it
        // match what each thread want.
        auto tAsA =
            s2r_thr_copy_a.partition_S(sA); // ? (CPY, CPY_M, CPY_K, kStage)
                                            // ((_8,_1),_1,((_2,_2),_2),(_1,_3))
        // ((_8,_1),_1,_8):((_1,_0),_0,_8)
        // A logical for registers, retile_D make it match the shared memory
        // source layout.
        auto tCrA_view = s2r_thr_copy_a.retile_D(
            tCrA); // ? (CPY, CPY_M, CPY_K) ((_8,_1),_1,_8)

        auto s2r_tiled_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma);
        auto s2r_thr_copy_b = s2r_tiled_copy_b.get_slice(idx);
        // ((_8,_1),_1,((_2,_2),_2),(_1,_3)):((_1,_0),_0,((16,32),_4096),(_0,_8192))
        auto tBsB =
            s2r_thr_copy_b.partition_S(sB); // ? (CPY, CPY_N, CPY_K, kStage)
                                            // ((_8,_1),_1,((_2,_2),_2),(_1,_3))
        // (((_4,_2),_1),_1,_8):(((_1,_32),_0),_0,_4)
        auto tCrB_view = s2r_thr_copy_b.retile_D(
            tCrB); // ? (CPY, CPY_N, CPY_K) (((_4,_2),_1),_1,_8)

#if DEBUG_LOG
        if (activated_expert_offset == expert_offset && m_iter == 0 &&
            n_iter == 0) {
          PRINT(s2r_tiled_copy_a);
          PRINT(s2r_thr_copy_a);
          PRINT(tAsA);
          PRINT(tCrA_view);
          PRINT(s2r_tiled_copy_b);
          PRINT(s2r_thr_copy_b);
          PRINT(tBsB);
          PRINT(tCrB_view);
        }
#endif

        G2SCopyA g2s_tiled_copy_a;
        auto g2s_thr_copy_a = g2s_tiled_copy_a.get_slice(idx);
        // ((_8,_1),_2,_1,16):((_1,_0),16384,_0,_128)
        // partition gA with tile for (16, 128), so CPY is 8 for each thread,
        // CPY_M is 2 (2*8=16, we need to copy 16 rows, but 128 threads could
        // juts copy 8 row in one iteration) CPY_K is 1, because we don't need
        // to repeat in K dim k is 16 because 16*128=2048, so there is 16 tiles.
        auto tAgA_copy = g2s_thr_copy_a.partition_S(
            gA); // (CPY, CPY_M, CPY_K, k) ((_8,_1),_2,_1,16)
        // ((_8,_1),_2,_1,(_1,_3)):((_1,_0),_512,_0,(_0,_2048))
        auto tAsA_copy = g2s_thr_copy_a.partition_D(
            sA); // (CPY, CPY_M, CPY_K, kStage) ((_8,_1),_2,_1,(_1,_3))
        // ((_8,_1),_2,_1,16):((_1@1,_0),_8@0,_0,_128@1)
        auto tAcA = g2s_thr_copy_a.partition_S(
            cta_cA); // (CPY, CPY_M, CPY_K, k) ((_8,_1),_2,_1,16)

        G2SCopyB g2s_tiled_copy_b;
        auto g2s_thr_copy_b = g2s_tiled_copy_b.get_slice(idx);
        // ((_8,_1),_8,_1,16):((_1,_0),16384,_0,_128)
        auto tBgB_copy = g2s_thr_copy_b.partition_S(
            gB); // (CPY, CPY_N, CPY_K, k) ((_8,_1),_8,_1,16)
        // ((_8,_1),_8,_1,(_1,_3)):((_1,_0),_512,_0,(_0,_8192))
        auto tBsB_copy = g2s_thr_copy_b.partition_D(
            sB); // (CPY, CPY_N, CPY_K, kStage) ((_8,_1),_8,_1,(_1,_3))
        // ((_8,_1),_8,_1,16):((_1@2,_0),_8@1,_0,_128@2)
        // each thread load (_8,_1) elements
        // In N dim, it will repeat 8 times
        // In K dim, it will not repeat
        // In k stage, it have 16 stages
        auto tBcB = g2s_thr_copy_b.partition_S(
            cta_cB); // (CPY, CPY_N, CPY_K, k) ((_8,_1),_8,_1,16)
        // only do predicate on m / n dimension, k dimension use stride-0
        // broadcast
        // (_2,_1):(_1,_0)
        auto tApA = make_tensor<bool>(
            make_shape(size<1>(tAcA),
                       Int<1>{}), // size: M sub-dimension per thread, K
                                  // dimension use 1, placeholder
            make_stride(Int<1>{}, Int<0>{}) // broadcast to K
        );

        // TODO(Wenqin): we don't use tBpB anymore, we need to add some
        // static_assert for this, or introduce tBpB again which could help us
        // to make the kernel works in more cases (OUTPUT_STRIDE % OUTPUT_SIZE
        // != 0)?
        // (_8,_1):(_1,_0)
        auto tBpB = make_tensor<bool>(make_shape(size<1>(tBcB), Int<1>{}),
                                      make_stride(Int<1>{}, Int<0>{}));

        // fill predicate: compare if the coordinate is in shape(A)/shape(B)
        CUTE_UNROLL
        for (int im = 0; im < size<0>(tApA); ++im) {
          // tAcA's coordinate is (CPY, CPY_M, CPY_K, tile_k) -> (m,k)
          tApA(im, 0) =
              elem_less(get<0>(tAcA(0, im, 0, 0)), shape<0>(A)); // m < M ?
        }
        CUTE_UNROLL
        for (int in = 0; in < size<0>(tBpB); ++in) {
          tBpB(in, 0) = elem_less(get<0>(tBcB(0, in, 0, 0)),
                                  shape<0>(B(0, _, _))); // n < N ?
        }

        // N=64 keeps the expert at ~41KB so a second copy fits in the arena.
        // One K round loads both N tiles (the two B stages) and does both
        // MMAs, so the exposed cp.async round count matches the N=128 kernel
        // instead of doubling with LoopN.
        constexpr bool kPairN =
            (kTileN == 64) && (LoopN % 2 == 0) && NOBIAS;
        if constexpr (kPairN) {
          Tensor gB1 =
              local_tile(B(expert_idx, _, _),
                         make_tile(Int<kTileN>{}, Int<kTileK>{}),
                         make_coord(n_iter + 1, _));
          auto tBgB1 = g2s_thr_copy_b.partition_S(gB1);
          auto tCrD1 = thr_mma.partition_fragment_C(gD);
          clear(tCrD1);

          constexpr int ntile_pair = REDUCTION_SIZE / kTileK;
          constexpr int nk_pair = size<2>(tCrA);

#pragma unroll 1
          for (int itile = 0; itile < ntile_pair; ++itile) {
            if (moe_live) {
              cute::copy_if(g2s_tiled_copy_a,
                            tApA,
                            tAgA_copy(_, _, _, itile),
                            tAsA_copy(_, _, _, 0));
              cute::copy(g2s_tiled_copy_b,
                         tBgB_copy(_, _, _, itile),
                         tBsB_copy(_, _, _, 0));
              cute::copy(g2s_tiled_copy_b,
                         tBgB1(_, _, _, itile),
                         tBsB_copy(_, _, _, 1));
            }
            cp_async_fence();
            cp_async_wait<0>();
            mpk_group_sync();

#pragma unroll
            for (int ik = 0; ik < nk_pair; ++ik) {
              if (moe_live) {
                cute::copy(s2r_tiled_copy_a,
                           tAsA(_, _, ik, 0),
                           tCrA_view(_, _, ik));
                cute::copy(s2r_tiled_copy_b,
                           tBsB(_, _, ik, 0),
                           tCrB_view(_, _, ik));
                cute::gemm(
                    tiled_mma, tCrD, tCrA(_, _, ik), tCrB(_, _, ik), tCrD);
                cute::copy(s2r_tiled_copy_b,
                           tBsB(_, _, ik, 1),
                           tCrB_view(_, _, ik));
                cute::gemm(tiled_mma,
                           tCrD1,
                           tCrA(_, _, ik),
                           tCrB(_, _, ik),
                           tCrD1);
              }
            }
          }

          auto sCpair = make_tensor(sA(_, _, 0).data(), SmemLayoutC{});
          auto tCrC_pair = r2s_thr_copy_c.retile_S(tCrD);
          auto tCsC_pair = r2s_thr_copy_c.partition_D(sCpair);
          auto tC_pair = make_tensor_like<T>(tCrC_pair);
          constexpr int wb_pair =
              kTileM < BATCH_SIZE ? kTileM : BATCH_SIZE;
          for (int half = 0; half < 2; ++half) {
            if (moe_live) {
              if (half == 0) {
                auto src = r2s_thr_copy_c.retile_S(tCrD);
                cute::copy(src, tC_pair);
              } else {
                auto src = r2s_thr_copy_c.retile_S(tCrD1);
                cute::copy(src, tC_pair);
              }
              cute::copy(
                  r2s_tiled_copy_c, tC_pair, tCsC_pair(_, _, _, 0));
            }
            mpk_group_sync();
            int const col0 = (n_iter + half) * kTileN;
            for (int i = mpk_tid();
                 moe_live && i < wb_pair * kTileN;
                 i += MOE_NUM_THREADS) {
              int const t = i / kTileN;
              int const o = i % kTileN;
              int const go = col0 + o;
              if (go < OUTPUT_SIZE && tRoutingIndex(t) != 0) {
                D(t, tRoutingIndex(t) - 1, go) = sCpair(t, o, 0);
              }
            }
            mpk_group_sync();
          }
          ++n_iter;
          continue;
        }

#if DEBUG_LOG
        if (activated_expert_offset == expert_offset && m_iter == 0 &&
            n_iter == 0) {
          PRINT(g2s_tiled_copy_a);
          PRINT(g2s_thr_copy_a);
          PRINT(tAgA_copy);
          PRINT(tAsA_copy);
          PRINT(tAcA);
          PRINT(g2s_tiled_copy_b);
          PRINT(g2s_thr_copy_b);
          PRINT(tBgB_copy);
          PRINT(tBsB_copy);
          PRINT(tBcB);
          PRINT(tApA);
          PRINT(tBpB);
        }
#endif

        int itile_to_read = 0;
        int ismem_read_stage = 0;
        int ismem_write_stage = 0;

        // warm up
#pragma unroll
        for (int istage = 0; istage < kStage - 1; ++istage) {
          // TODO(Wenqin): we don't use mRoutingIndices here, because we will
          // use it as predicate later when we store the content back to GMEM,
          // but is it a better solution if we just load valid data at here? it
          // may reduce the total data we load, but we may need some branches
          // here, that's a trade-off.
          if (moe_live) {
            cute::copy_if(g2s_tiled_copy_a,
                          tApA,
                          tAgA_copy(_, _, _, istage),
                          tAsA_copy(_, _, _, istage));
            cute::copy(g2s_tiled_copy_b,
                       tBgB_copy(_, _, _, istage),
                       tBsB_copy(_, _, _, istage));
          }
          cp_async_fence();

          ++itile_to_read;
          ++ismem_write_stage;
        }

        cp_async_wait<kStage - 2>();
        mpk_group_sync();

        int ik = 0;
        if (moe_live) {
          cute::copy(s2r_tiled_copy_a,
                     tAsA(_, _, ik, ismem_read_stage),
                     tCrA_view(_, _, ik));
          cute::copy(s2r_tiled_copy_b,
                     tBsB(_, _, ik, ismem_read_stage),
                     tCrB_view(_, _, ik));
        }

        constexpr int ntile =
            REDUCTION_SIZE /
            kTileK; // 2048 / 128 = 16 tiles for the whole K dim reduction
        constexpr int nk = size<2>(tCrA); // 8 iteartions inside a tile

#pragma unroll 1
        for (int itile = 0; itile < ntile; ++itile) {
#pragma unroll
          for (int ik = 0; ik < nk; ++ik) {
            int ik_next = (ik + 1) % nk;

            if (ik == 0) {
              if (itile_to_read < ntile) {
                if (moe_live) {
                  cute::copy_if(g2s_tiled_copy_a,
                                tApA,
                                tAgA_copy(_, _, _, itile_to_read),
                                tAsA_copy(_, _, _, ismem_write_stage));
                  cute::copy(g2s_tiled_copy_b,
                             tBgB_copy(_, _, _, itile_to_read),
                             tBsB_copy(_, _, _, ismem_write_stage));
                }

                ++itile_to_read;
                ismem_write_stage = (ismem_write_stage + 1) % kStage;
              }

              cp_async_fence();
            }

            if (ik == nk - 1) {
              if (ntile - itile > 2) {
                cp_async_wait<kStage - 2>();
              } else {
                cp_async_wait<0>();
              }
              mpk_group_sync();

              ismem_read_stage = (ismem_read_stage + 1) % kStage;
            }

            if (moe_live) {
              cute::copy(s2r_tiled_copy_a,
                         tAsA(_, _, ik_next, ismem_read_stage),
                         tCrA_view(_, _, ik_next));
              cute::copy(s2r_tiled_copy_b,
                         tBsB(_, _, ik_next, ismem_read_stage),
                         tCrB_view(_, _, ik_next));
              cute::gemm(tiled_mma, tCrD, tCrA(_, _, ik), tCrB(_, _, ik), tCrD);
            }
          } // ik
        }   // itile

        // NOTE: We don't need data in SMEM for A and B anymore, so we could
        // just reuse them for C.
        // ((_16,_1),(_64,_1),(_1,_1)):((_64,_0),(_1,_0),(_0,_0))
        auto sC = make_tensor(
            sA(_, _, ismem_read_stage).data(),
            SmemLayoutC{}); // ((_16,_1),(_64,_1),(_1,_1)):((_64,_0),(_1,_0),(_0,_0))

        // [32b] ((_2,_4),_1,_1):((_1,_2),_0,_0)
        auto tCrC_r2s = r2s_thr_copy_c.retile_S(
            tCrD); // (CPY, CPY_M, CPY_N) ((_2,_4),_1,_1):((_1,_2),_0,_0)
        // ((_2,(_2,_2)),_1,_1,(_1,_1)):((_1,(_512,32)),_0,_0,(_0,_0))
        // That's not a TV layout, but a tensor layout to describe where the
        // register should be stored in, it seems like a row-major tensor.
        auto tCsC_r2s = r2s_thr_copy_c.partition_D(
            sC); // (CPY, _1, _1, pipe)
                 // ((_2,(_2,_2)),_1,_1,(_1,_1)):((_1,(_512,32)),_0,_0,(_0,_0))`

        // ((_8,_1),_1,_1,(_1,_1)):((_1,_0),_0,_0,(_0,_0))
        auto tCsC_s2g = s2g_thr_copy_c.partition_S(
            sC); // (CPY, _1, _1, pipe)
                 // ((_8,_1),_1,_1,(_1,_1)):((_1,_0),_0,_0,(_0,_0))
        // ((_8,_1),_1,_1):((_1,_0),_0,_0)
        auto tCgC_s2g = s2g_thr_copy_c.partition_D(
            gD); // (CPY, CPY_M, CPY_N) ((_8,_1),_1,_1):((_1,_0),_0,_0)

        // (_8,_1):(_1,_0)
        auto tCpC_ep = make_tensor<bool>(make_shape(size<0>(tCcC), Int<1>{}),
                                         make_stride(Int<1>{}, Int<0>{}));
        CUTE_UNROLL
        for (int i = 0; i < size<0>(tCpC_ep); ++i) {
          tCpC_ep(i, 0) = elem_less(tCcC(i, 0, 0), shape(D));
        }

        // [16b] ((_2,_4),_1,_1):((_1,_2),_0,_0)
        auto tC_tmp =
            make_tensor_like<T>(tCrC_r2s); // ((_2,_8),_1,_1):((_1,_2),_0,_0)

#if DEBUG_LOG
        if (activated_expert_offset == expert_offset && m_iter == 0 &&
            n_iter == 0) {
          PRINT(sC);
          PRINT(tCrC_r2s);
          PRINT(tCsC_r2s);
          PRINT(tCsC_s2g);
          PRINT(tCgC_s2g);
          PRINT(tCpC_ep);
          PRINT(tC_tmp);
        }
#endif

        // NOTE: That's not a real copy, just convert data type from fp32 to
        // bf16 in registers.
        if (moe_live) {
          cute::copy(tCrC_r2s, tC_tmp);
          cute::copy(r2s_tiled_copy_c, tC_tmp, tCsC_r2s(_, _, _, 0));
        }
        // ((_2,_4),_1,_1) -> ((_2,(_2,_2)),_1,_1)
        mpk_group_sync();

        // We couldn't use s2g_tiled_copy_c copy here, because its granularity
        // is too big for use to use the predicate, try to find a suitable way
        // later. cute::copy_if(s2g_tiled_copy_c, tCpC_ep, tCsC_s2g(_, _, _, 0),
        // tCgC_s2g);
        constexpr int write_back_batch_size =
            kTileM < BATCH_SIZE ? kTileM : BATCH_SIZE;
        // sC is this N tile. A full-row walk rewrites every column once per
        // tile and reads past the tile.
        int const col0 = n_iter * kTileN;
        for (int i = mpk_tid();
             moe_live && i < write_back_batch_size * kTileN;
             i += MOE_NUM_THREADS) {
          int const t = i / kTileN;
          int const o = i % kTileN;
          int const go = col0 + o;

          if (go < OUTPUT_SIZE && tRoutingIndex(t) != 0) {
            D(t, tRoutingIndex(t) - 1, go) = sC(t, o, 0);
          }
        }
        // TODO: Given we will reuse the (last stage + 1) shared memory of A for
        // C, under such a scenario, if the (last stage + 1) of A is the first
        // pipeline, we should add a sync when LoopN > 1 or LoopM > 1, maybe we
        // could remove the sync by selecting a suitable pipe slot to reuse for
        // C later.
        constexpr bool need_sync_after_writeback =
            (LoopN > 1 || LoopM > 1) && ((ntile + 1) % PIPE_RUN == 0);
        if (need_sync_after_writeback) {
          mpk_group_sync();
        }
      } // n_iter
    }   // m_iter
  }
  mpk_group_sync();
}

// 16-byte cp.async. sm_120 rejects evict hints; .cg keeps the line out of L1
// so the other worker on this SM is left alone.
template <typename T>
__device__ __forceinline__ void moe_cp16(T *smem_ptr, T const *gmem_ptr) {
  uint32_t smem_int_ptr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(
                   smem_int_ptr),
               "l"(gmem_ptr),
               "n"(16),
               "r"(16));
}

// Gate on warps 0-1, up on warps 2-3, one N=64 column tile at a time.
// Both halves share A. Each owns a B tile. SiLU(gate) runs on the gate
// warps after that tile's MMA, while the up warps store their tile.
// Smem is one K stage: 16*128 + 2*(128*64) bf16 = 36864 bytes, inside the
// N=64 pipe-2 claim (~41088) so two experts still fit the arena.
template <typename T, int BATCH, int K, int TOPK, int ROW_STRIDE, int WN>
__device__ __forceinline__ void moe_ws_gate_up(T const *input,
                                               T const *weight,
                                               int const *route,
                                               T *mid,
                                               int expert,
                                               int expert_offset) {
  static_assert(BATCH <= 8, "one m16 tile, lower 8 rows are the batch");
  static_assert(K % 128 == 0, "K walks in 128-wide tiles");
  constexpr int TILE_K = 128;
  constexpr int TILE_N = 64;
  constexpr int SMEM_M = 16;
  constexpr int CHUNK = 8;
  constexpr int kNTiles = 1408 / TILE_N;
  constexpr int kKTiles = K / TILE_K;

  extern __shared__ char smem_cta[];
  T *base = reinterpret_cast<T *>(
      (reinterpret_cast<uintptr_t>(mpk_smem(smem_cta)) + 127) & ~uintptr_t{127});
  T *a_ptr = base;
  T *bg_ptr = a_ptr + SMEM_M * TILE_K;
  T *bu_ptr = bg_ptr + TILE_K * TILE_N;

  smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_ptr);
  smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> Bg(bg_ptr);
  smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> Bu(bu_ptr);

  int const tid = mpk_tid();
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const half = warp >> 1;
  int const local = tid & 63;
  smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> &Bsm = half == 0 ? Bg : Bu;

  // Live tokens are packed at the front of the batch. Decode with one
  // request is 1, so one K-tile row is 16 chunks of 16 B and each of the
  // first 16 threads issues a single cp.async. m16 still reads 16 rows.
  int const live = moe_batch_tokens;
  int const a_rows = (live > 0 && live < BATCH) ? live : BATCH;
  if (half == 0) {
    for (int i = local; i < (SMEM_M - a_rows) * TILE_K; i += 64) {
      As.at(a_rows + i / TILE_K, i % TILE_K) = T(0.f);
    }
  }
#if MPK_MOE_PROF
  __shared__ int moe_rec_g[3];
  if (tid == 0) {
    int const tokens = moe_batch_tokens;
    int phase = -1;
    if (tokens >= 4) {
      phase = 0;
    } else if (tokens > 0 && tokens <= 2) {
      phase = 1;
    }
    int rec = 0;
    if (phase >= 0 && expert_offset == 0 &&
        atomicCAS(&moe_prof_lock[phase], 0, 1) == 0) {
      moe_prof_tokens[phase] = tokens;
      rec = phase + 1;
    }
    moe_rec_g[mpk_group_id()] = rec;
  }
  mpk_group_sync();
  int const rec_phase = moe_rec_g[mpk_group_id()] - 1;
#else
  mpk_group_sync();
  constexpr int rec_phase = -1;
#endif

  T const *w_expert = weight + (size_t)expert * (size_t)WN * (size_t)K;
  int const pair = warp & 1;
  int const col_base0 = pair * 32;
  int const col_base1 = col_base0 + 16;

  for (int n = 0; n < kNTiles; ++n) {
    float acc[2][8] = {};
    int const n_off = (half == 0 ? 0 : 1408) + n * TILE_N;
    T const *b_base = w_expert + (size_t)n_off * (size_t)K;

    for (int kt = 0; kt < kKTiles; ++kt) {
      int const src_k = kt * TILE_K;
      int const slot = n * kKTiles + kt;
      int const a_chunks = a_rows * (TILE_K / CHUNK);
      constexpr int b_chunks = TILE_N * (TILE_K / CHUNK);
      if (rec_phase >= 0) {
        unsigned long long a0 = 0;
        if (tid == 0) {
          a0 = moe_clock();
        }
        if (half == 0) {
          for (int c = local; c < a_chunks; c += 64) {
            int const row = c / (TILE_K / CHUNK);
            int const col = (c % (TILE_K / CHUNK)) * CHUNK;
            moe_cp16(As(row, col, 0), input + (size_t)row * K + src_k + col);
          }
        }
        if (tid == 0 && slot < MOE_PROF_N) {
          moe_prof_la_issue[rec_phase][slot] = (unsigned)(moe_clock() - a0);
          a0 = moe_clock();
        }
        if (half == 0) {
          asm volatile("cp.async.commit_group;\n" ::);
          asm volatile("cp.async.wait_group 0;\n" ::);
        }
        if (tid == 0 && slot < MOE_PROF_N) {
          moe_prof_la_wait[rec_phase][slot] = (unsigned)(moe_clock() - a0);
          moe_prof_la[rec_phase][slot] =
              moe_prof_la_issue[rec_phase][slot] +
              moe_prof_la_wait[rec_phase][slot];
        }
        unsigned long long b0 = 0;
        unsigned long long gb0 = 0;
        if (tid == 64) {
          b0 = moe_clock();
        }
        if (tid == 0) {
          gb0 = moe_clock();
        }
        for (int c = local; c < b_chunks; c += 64) {
          int const col = c / (TILE_K / CHUNK);
          int const row = (c % (TILE_K / CHUNK)) * CHUNK;
          moe_cp16(Bsm(row, col, 0),
                   b_base + (size_t)col * K + src_k + row);
        }
        if (tid == 64 && slot < MOE_PROF_N) {
          moe_prof_lb_issue[rec_phase][slot] = (unsigned)(moe_clock() - b0);
          b0 = moe_clock();
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        if (tid == 64 && slot < MOE_PROF_N) {
          moe_prof_lb_wait[rec_phase][slot] = (unsigned)(moe_clock() - b0);
          moe_prof_lb[rec_phase][slot] =
              moe_prof_lb_issue[rec_phase][slot] +
              moe_prof_lb_wait[rec_phase][slot];
        }
        if (tid == 0 && slot < MOE_PROF_N) {
          moe_prof_gate_lb[rec_phase][slot] = (unsigned)(moe_clock() - gb0);
        }
      } else {
        if (half == 0) {
          for (int c = local; c < a_chunks; c += 64) {
            int const row = c / (TILE_K / CHUNK);
            int const col = (c % (TILE_K / CHUNK)) * CHUNK;
            moe_cp16(As(row, col, 0), input + (size_t)row * K + src_k + col);
          }
        }
        for (int c = local; c < b_chunks; c += 64) {
          int const col = c / (TILE_K / CHUNK);
          int const row = (c % (TILE_K / CHUNK)) * CHUNK;
          moe_cp16(Bsm(row, col, 0),
                   b_base + (size_t)col * K + src_k + row);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
      }
#if MPK_MOE_PROF
      unsigned long long bar0 = 0;
      if (rec_phase >= 0 && tid == 0) {
        bar0 = moe_clock();
      }
#endif
      mpk_group_sync();
#if MPK_MOE_PROF
      if (rec_phase >= 0 && tid == 0 && slot < MOE_PROF_N) {
        moe_prof_bar[rec_phase][slot] = (unsigned)(moe_clock() - bar0);
      }
#endif

      unsigned long long m0 = 0;
      unsigned long long gm0 = 0;
      if (rec_phase >= 0 && tid == 64) {
        m0 = moe_clock();
      }
      if (rec_phase >= 0 && tid == 0) {
        gm0 = moe_clock();
      }
      uint32_t a_s[2][4];
      uint32_t b_s[2][2][4];
      auto ldsm_a = [&](int k, uint32_t *dst) {
        int const m_row = lane & 0xF;
        int const m_col = (k << 4) + ((lane >> 4) << 3);
        ldsm(As(m_row, m_col, 0), dst);
      };
      auto ldsm_b = [&](int k, int colb, uint32_t *dst) {
        int const n_row = (k << 4) + (((lane & 0xF) >> 3) << 3);
        int const n_col = colb + ((lane >> 4) << 3) + (lane & 0x7);
        ldsm(Bsm(n_row, n_col, 0), dst);
      };
      ldsm_a(0, a_s[0]);
      ldsm_b(0, col_base0, b_s[0][0]);
      ldsm_b(0, col_base1, b_s[0][1]);
#pragma unroll
      for (int k = 0; k < TILE_K / 16; ++k) {
        if (k + 1 < TILE_K / 16) {
          ldsm_a(k + 1, a_s[(k + 1) & 1]);
          ldsm_b(k + 1, col_base0, b_s[(k + 1) & 1][0]);
          ldsm_b(k + 1, col_base1, b_s[(k + 1) & 1][1]);
        }
        mma_m16n16k16_bf16bf16bf32(acc[0], a_s[k & 1], b_s[k & 1][0], acc[0]);
        mma_m16n16k16_bf16bf16bf32(acc[1], a_s[k & 1], b_s[k & 1][1], acc[1]);
      }
      if (rec_phase >= 0 && tid == 64 && slot < MOE_PROF_N) {
        moe_prof_mma[rec_phase][slot] = (unsigned)(moe_clock() - m0);
      }
      if (rec_phase >= 0 && tid == 0 && slot < MOE_PROF_N) {
        moe_prof_gate_mma[rec_phase][slot] = (unsigned)(moe_clock() - gm0);
      }
      mpk_group_sync();
    }

    unsigned long long s0 = 0;
    unsigned long long u0 = 0;
    if (rec_phase >= 0 && tid == 0) {
      s0 = moe_clock();
    }
    if (rec_phase >= 0 && tid == 64) {
      u0 = moe_clock();
    }
    int const col_base[2] = {col_base0, col_base1};
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int const row = (lane >> 2) + ((i & 0x1) << 3);
        int const col =
            col_base[ni] + ((lane & 0x3) << 1) + ((i >> 1) << 3);
        if (row >= BATCH) {
          continue;
        }
        int const slot1 = route[expert * BATCH + row];
        if (slot1 == 0) {
          continue;
        }
        float v0 = acc[ni][i << 1];
        float v1 = acc[ni][(i << 1) | 0x1];
        if (half == 0) {
          v0 = v0 / (1.0f + expf(-v0));
          v1 = v1 / (1.0f + expf(-v1));
        }
        T *dst = mid + ((size_t)row * TOPK + (slot1 - 1)) * ROW_STRIDE +
                 (half == 0 ? 0 : 1408) + n * TILE_N + col;
        dst[0] = T(v0);
        dst[1] = T(v1);
      }
    }
    if (rec_phase >= 0 && tid == 0 && n < MOE_PROF_N) {
      moe_prof_silu[rec_phase][n] = (unsigned)(moe_clock() - s0);
    }
    if (rec_phase >= 0 && tid == 64 && n < 22) {
      moe_prof_up_epi[rec_phase][n] = (unsigned)(moe_clock() - u0);
    }
    mpk_group_sync();
  }
  __threadfence();
  mpk_group_sync();
#if MPK_MOE_PROF
  if (rec_phase >= 0 && tid == 0) {
    int active = 0;
    int const rows = a_rows < BATCH ? a_rows : BATCH;
    for (int t = 0; t < rows; ++t) {
      if (route[expert * BATCH + t] != 0) {
        active += 1;
      }
    }
    moe_ws_publish_upper(rec_phase, active);
  }
#endif
}

// Store one N=64 tile. Two warps cover it: pair 0 owns columns 0 and 16,
// pair 1 owns columns 32 and 48. SiLU runs only on the gate tile.
template <typename T, int BATCH, int TOPK, int ROW_STRIDE>
__device__ __forceinline__ void moe_ws_store_pair(float acc[2][8],
                                                  int lane,
                                                  int col_base0,
                                                  int col_base1,
                                                  int is_gate,
                                                  int n,
                                                  int expert,
                                                  int const *route,
                                                  T *mid) {
  int const col_base[2] = {col_base0, col_base1};
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const row = (lane >> 2) + ((i & 0x1) << 3);
      int const col = col_base[ni] + ((lane & 0x3) << 1) + ((i >> 1) << 3);
      if (row >= BATCH) {
        continue;
      }
      int const slot1 = route[expert * BATCH + row];
      if (slot1 == 0) {
        continue;
      }
      float v0 = acc[ni][i << 1];
      float v1 = acc[ni][(i << 1) | 0x1];
      if (is_gate) {
        v0 = v0 / (1.0f + expf(-v0));
        v1 = v1 / (1.0f + expf(-v1));
      }
      T *dst = mid + ((size_t)row * TOPK + (slot1 - 1)) * ROW_STRIDE +
               (is_gate ? 0 : 1408) + n * 64 + col;
      dst[0] = T(v0);
      dst[1] = T(v1);
    }
  }
}

// Load/Compute. Warps 0-1 own cp.async of A and of one B tile. Warps 2-3
// own ldsm, MMA and SiLU. Gate finishes before up, so the two GEMMs share
// one B buffer. The idle stage is filled while the other stage is in MMA.
template <typename T, int BATCH, int K, int TOPK, int ROW_STRIDE, int WN>
__device__ __forceinline__ void moe_ws_gate_up_lc(T const *input,
                                                  T const *weight,
                                                  int const *route,
                                                  T *mid,
                                                  int expert,
                                                  int expert_offset) {
  constexpr int TILE_K = 128;
  constexpr int TILE_N = 64;
  constexpr int SMEM_M = 16;
  constexpr int CHUNK = 8;
  constexpr int kNTiles = 1408 / TILE_N;
  constexpr int kKTiles = K / TILE_K;
  constexpr int A_ELEMS = SMEM_M * TILE_K;
  constexpr int B_ELEMS = TILE_K * TILE_N;

  extern __shared__ char smem_cta[];
  T *base = reinterpret_cast<T *>(
      (reinterpret_cast<uintptr_t>(mpk_smem(smem_cta)) + 127) & ~uintptr_t{127});
  T *a_stage[2] = {base, base + A_ELEMS + B_ELEMS};
  T *b_stage[2] = {base + A_ELEMS, base + A_ELEMS + B_ELEMS + A_ELEMS};

  int const tid = mpk_tid();
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const local = tid & 63;
  int const is_load = warp < 2;
  int const is_compute = warp >= 2;
  int const pair = warp & 1;
  int const col_base0 = pair * 32;
  int const col_base1 = col_base0 + 16;
  int const live = moe_batch_tokens;
  int const a_rows = (live > 0 && live < BATCH) ? live : BATCH;
  T const *w_expert = weight + (size_t)expert * (size_t)WN * (size_t)K;

  if (is_load) {
    for (int s = 0; s < 2; ++s) {
      smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_stage[s]);
      for (int i = local; i < (SMEM_M - a_rows) * TILE_K; i += 64) {
        As.at(a_rows + i / TILE_K, i % TILE_K) = T(0.f);
      }
    }
  }
#if MPK_MOE_PROF
  __shared__ int moe_rec_lc[3];
  if (tid == 0) {
    int const tokens = moe_batch_tokens;
    int phase = -1;
    if (tokens >= 4) {
      phase = 0;
    } else if (tokens > 0 && tokens <= 2) {
      phase = 1;
    }
    int rec = 0;
    if (phase >= 0 && expert_offset == 0 &&
        atomicCAS(&moe_prof_lock[phase], 0, 1) == 0) {
      moe_prof_tokens[phase] = tokens;
      rec = phase + 1;
    }
    moe_rec_lc[mpk_group_id()] = rec;
  }
  mpk_group_sync();
  int const rec_phase = moe_rec_lc[mpk_group_id()] - 1;
#else
  mpk_group_sync();
  constexpr int rec_phase = -1;
#endif

  auto issue = [&](int stage, int n_off, int kt, int slot, int is_up) {
    smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_stage[stage]);
    smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> Bs(b_stage[stage]);
    int const src_k = kt * TILE_K;
    int const a_chunks = a_rows * (TILE_K / CHUNK);
    constexpr int b_chunks = TILE_N * (TILE_K / CHUNK);
    int const record = rec_phase >= 0 && slot >= 0 && slot < MOE_PROF_N;
    unsigned long long t0 = 0;
    if (record && tid == 0) {
      t0 = moe_clock();
    }
    for (int c = local; c < a_chunks; c += 64) {
      int const row = c / (TILE_K / CHUNK);
      int const col = (c % (TILE_K / CHUNK)) * CHUNK;
      moe_cp16(As(row, col, 0), input + (size_t)row * K + src_k + col);
    }
    if (record && tid == 0) {
      unsigned const dt = (unsigned)(moe_clock() - t0);
      if (is_up) {
        moe_prof_up_la[rec_phase][slot] = dt;
      } else {
        moe_prof_la_issue[rec_phase][slot] = dt;
      }
      t0 = moe_clock();
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    if (record && tid == 0) {
      unsigned const dt = (unsigned)(moe_clock() - t0);
      if (is_up) {
        moe_prof_up_la[rec_phase][slot] += dt;
      } else {
        moe_prof_la_wait[rec_phase][slot] = dt;
        moe_prof_la[rec_phase][slot] = moe_prof_la_issue[rec_phase][slot] + dt;
      }
      t0 = moe_clock();
    }
    for (int c = local; c < b_chunks; c += 64) {
      int const col = c / (TILE_K / CHUNK);
      int const row = (c % (TILE_K / CHUNK)) * CHUNK;
      moe_cp16(Bs(row, col, 0),
               w_expert + (size_t)(n_off + col) * K + src_k + row);
    }
    if (record && tid == 0) {
      unsigned const dt = (unsigned)(moe_clock() - t0);
      if (is_up) {
        moe_prof_up_lb[rec_phase][slot] = dt;
      } else {
        moe_prof_lb_issue[rec_phase][slot] = dt;
      }
      t0 = moe_clock();
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    if (record && tid == 0) {
      unsigned const dt = (unsigned)(moe_clock() - t0);
      if (is_up) {
        moe_prof_up_lb[rec_phase][slot] += dt;
      } else {
        moe_prof_lb_wait[rec_phase][slot] = dt;
        moe_prof_lb[rec_phase][slot] = moe_prof_lb_issue[rec_phase][slot] + dt;
      }
    }
  };
  auto mma_stage = [&](int stage, float acc[2][8]) {
    smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_stage[stage]);
    smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> Bs(b_stage[stage]);
    uint32_t a_s[2][4];
    uint32_t b_s[2][2][4];
    auto ldsm_a = [&](int k, uint32_t *dst) {
      int const m_row = lane & 0xF;
      int const m_col = (k << 4) + ((lane >> 4) << 3);
      ldsm(As(m_row, m_col, 0), dst);
    };
    auto ldsm_b = [&](int k, int colb, uint32_t *dst) {
      int const n_row = (k << 4) + (((lane & 0xF) >> 3) << 3);
      int const n_col = colb + ((lane >> 4) << 3) + (lane & 0x7);
      ldsm(Bs(n_row, n_col, 0), dst);
    };
    ldsm_a(0, a_s[0]);
    ldsm_b(0, col_base0, b_s[0][0]);
    ldsm_b(0, col_base1, b_s[0][1]);
#pragma unroll
    for (int k = 0; k < TILE_K / 16; ++k) {
      if (k + 1 < TILE_K / 16) {
        ldsm_a(k + 1, a_s[(k + 1) & 1]);
        ldsm_b(k + 1, col_base0, b_s[(k + 1) & 1][0]);
        ldsm_b(k + 1, col_base1, b_s[(k + 1) & 1][1]);
      }
      mma_m16n16k16_bf16bf16bf32(acc[0], a_s[k & 1], b_s[k & 1][0], acc[0]);
      mma_m16n16k16_bf16bf16bf32(acc[1], a_s[k & 1], b_s[k & 1][1], acc[1]);
    }
  };

  for (int n = 0; n < kNTiles; ++n) {
    int stage = 0;
    if (is_load) {
      issue(0, n * TILE_N, 0, n * kKTiles, 0);
    }
    mpk_group_sync();
    for (int gemm = 0; gemm < 2; ++gemm) {
      int const n_off = (gemm == 0 ? 0 : 1408) + n * TILE_N;
      float acc[2][8] = {};
      for (int kt = 0; kt < kKTiles; ++kt) {
        int const has_next = kt + 1 < kKTiles || gemm == 0;
        if (is_load && has_next) {
          int const next_kt = kt + 1 < kKTiles ? kt + 1 : 0;
          int const next_off =
              kt + 1 < kKTiles ? n_off : 1408 + n * TILE_N;
          int const next_is_up = gemm == 1 || kt + 1 >= kKTiles;
          int const next_slot = n * kKTiles + next_kt;
          issue(stage ^ 1, next_off, next_kt, next_slot, next_is_up);
        }
        unsigned long long m0 = 0;
        int const slot = n * kKTiles + kt;
        int const rec_m =
            rec_phase >= 0 && tid == 64 && slot < MOE_PROF_N;
        if (rec_m) {
          m0 = moe_clock();
        }
        if (is_compute) {
          mma_stage(stage, acc);
        }
        if (rec_m) {
          unsigned const dt = (unsigned)(moe_clock() - m0);
          if (gemm == 0) {
            moe_prof_mma[rec_phase][slot] = dt;
          } else {
            moe_prof_up_mma[rec_phase][slot] = dt;
          }
        }
        mpk_group_sync();
        if (has_next) {
          stage ^= 1;
        }
      }
      unsigned long long e0 = 0;
      if (rec_phase >= 0 && tid == 64 && n < 22) {
        e0 = moe_clock();
      }
      if (is_compute) {
        moe_ws_store_pair<T, BATCH, TOPK, ROW_STRIDE>(
            acc, lane, col_base0, col_base1, gemm == 0, n, expert, route, mid);
      }
      if (rec_phase >= 0 && tid == 64 && n < 22) {
        unsigned const dt = (unsigned)(moe_clock() - e0);
        if (gemm == 0) {
          moe_prof_silu[rec_phase][n] = dt;
        } else {
          moe_prof_up_epi[rec_phase][n] = dt;
        }
      }
      mpk_group_sync();
    }
  }
  __threadfence();
  mpk_group_sync();
#if MPK_MOE_PROF
  if (rec_phase >= 0 && tid == 0) {
    int active = 0;
    int const rows = a_rows < BATCH ? a_rows : BATCH;
    for (int t = 0; t < rows; ++t) {
      if (route[expert * BATCH + t] != 0) {
        active += 1;
      }
    }
    moe_ws_publish_upper(rec_phase, active);
  }
#endif
}

// A/B separation. Warps 0-1 load A and ldsm it. The fragment registers are
// written to shared memory, one copy per lane, because every warp's A
// fragment depends only on the lane id. Warps 2-3 load B, reload those
// registers, ldsm B and run MMA plus SiLU. Gate and up stay sequential so
// one B tile is enough.
template <typename T, int BATCH, int K, int TOPK, int ROW_STRIDE, int WN>
__device__ __forceinline__ void moe_ws_gate_up_ab(T const *input,
                                                  T const *weight,
                                                  int const *route,
                                                  T *mid,
                                                  int expert,
                                                  int expert_offset) {
  constexpr int TILE_K = 128;
  constexpr int TILE_N = 64;
  constexpr int SMEM_M = 16;
  constexpr int CHUNK = 8;
  constexpr int kNTiles = 1408 / TILE_N;
  constexpr int kKTiles = K / TILE_K;
  constexpr int kInner = TILE_K / 16;

  extern __shared__ char smem_cta[];
  T *base = reinterpret_cast<T *>(
      (reinterpret_cast<uintptr_t>(mpk_smem(smem_cta)) + 127) & ~uintptr_t{127});
  T *a_ptr = base;
  T *b_ptr = a_ptr + SMEM_M * TILE_K;
  uint32_t *frag = reinterpret_cast<uint32_t *>(b_ptr + TILE_K * TILE_N);

  int const tid = mpk_tid();
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const local = tid & 63;
  int const is_a = warp < 2;
  int const is_b = warp >= 2;
  int const pair = warp & 1;
  int const col_base0 = pair * 32;
  int const col_base1 = col_base0 + 16;
  int const live = moe_batch_tokens;
  int const a_rows = (live > 0 && live < BATCH) ? live : BATCH;
  T const *w_expert = weight + (size_t)expert * (size_t)WN * (size_t)K;
  (void)expert_offset;
  smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_ptr);
  smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> Bs(b_ptr);

  if (is_a) {
    for (int i = local; i < (SMEM_M - a_rows) * TILE_K; i += 64) {
      As.at(a_rows + i / TILE_K, i % TILE_K) = T(0.f);
    }
  }
  mpk_group_sync();

  for (int n = 0; n < kNTiles; ++n) {
    for (int gemm = 0; gemm < 2; ++gemm) {
      int const n_off = (gemm == 0 ? 0 : 1408) + n * TILE_N;
      float acc[2][8] = {};
      for (int kt = 0; kt < kKTiles; ++kt) {
        int const src_k = kt * TILE_K;
        if (is_a) {
          int const a_chunks = a_rows * (TILE_K / CHUNK);
          for (int c = local; c < a_chunks; c += 64) {
            int const row = c / (TILE_K / CHUNK);
            int const col = (c % (TILE_K / CHUNK)) * CHUNK;
            moe_cp16(As(row, col, 0), input + (size_t)row * K + src_k + col);
          }
          asm volatile("cp.async.commit_group;\n" ::);
          asm volatile("cp.async.wait_group 0;\n" ::);
        }
        if (is_b) {
          constexpr int b_chunks = TILE_N * (TILE_K / CHUNK);
          for (int c = local; c < b_chunks; c += 64) {
            int const col = c / (TILE_K / CHUNK);
            int const row = (c % (TILE_K / CHUNK)) * CHUNK;
            moe_cp16(Bs(row, col, 0),
                     w_expert + (size_t)(n_off + col) * K + src_k + row);
          }
          asm volatile("cp.async.commit_group;\n" ::);
          asm volatile("cp.async.wait_group 0;\n" ::);
        }
        mpk_group_sync();
        if (warp == 0) {
#pragma unroll
          for (int k = 0; k < kInner; ++k) {
            uint32_t a_s[4];
            int const m_row = lane & 0xF;
            int const m_col = (k << 4) + ((lane >> 4) << 3);
            ldsm(As(m_row, m_col, 0), a_s);
            uint32_t *slot = frag + ((k * 32 + lane) * 4);
            slot[0] = a_s[0];
            slot[1] = a_s[1];
            slot[2] = a_s[2];
            slot[3] = a_s[3];
          }
        }
        mpk_group_sync();
        if (is_b) {
          uint32_t b_s[2][4];
#pragma unroll
          for (int k = 0; k < kInner; ++k) {
            uint32_t a_s[4];
            uint32_t const *slot = frag + ((k * 32 + lane) * 4);
            a_s[0] = slot[0];
            a_s[1] = slot[1];
            a_s[2] = slot[2];
            a_s[3] = slot[3];
            int const n_row = (k << 4) + (((lane & 0xF) >> 3) << 3);
            int const n_col0 = col_base0 + ((lane >> 4) << 3) + (lane & 0x7);
            int const n_col1 = col_base1 + ((lane >> 4) << 3) + (lane & 0x7);
            ldsm(Bs(n_row, n_col0, 0), b_s[0]);
            ldsm(Bs(n_row, n_col1, 0), b_s[1]);
            mma_m16n16k16_bf16bf16bf32(acc[0], a_s, b_s[0], acc[0]);
            mma_m16n16k16_bf16bf16bf32(acc[1], a_s, b_s[1], acc[1]);
          }
        }
        mpk_group_sync();
      }
      if (is_b) {
        moe_ws_store_pair<T, BATCH, TOPK, ROW_STRIDE>(
            acc, lane, col_base0, col_base1, gemm == 0, n, expert, route, mid);
      }
      mpk_group_sync();
    }
  }
  __threadfence();
  mpk_group_sync();
}

template <typename T, int BATCH, int K, int TOPK, int ROW_STRIDE, int WN>
__device__ __forceinline__ void moe_ws_gate_up_dispatch(T const *input,
                                                       T const *weight,
                                                       int const *route,
                                                       T *mid,
                                                       int expert,
                                                       int expert_offset) {
  __shared__ int ws_g[3];
  if (mpk_tid() == 0) {
    int choice = moe_ws_upper_cur;
    if (choice < 0 || choice > 2) {
      choice = (int)UpperWS::PathSeparation;
    }
    ws_g[mpk_group_id()] = choice;
    moe_ws_upper_ran = choice;
    atomicAdd(&moe_ws_ran_n[choice], 1);
  }
  mpk_group_sync();
  int const ws = ws_g[mpk_group_id()];
  if (ws == (int)UpperWS::LoadCompute) {
    moe_ws_gate_up_lc<T, BATCH, K, TOPK, ROW_STRIDE, WN>(
        input, weight, route, mid, expert, expert_offset);
  } else if (ws == (int)UpperWS::ABSeparation) {
    moe_ws_gate_up_ab<T, BATCH, K, TOPK, ROW_STRIDE, WN>(
        input, weight, route, mid, expert, expert_offset);
  } else {
    moe_ws_gate_up<T, BATCH, K, TOPK, ROW_STRIDE, WN>(
        input, weight, route, mid, expert, expert_offset);
  }
}

// Down-GEMM store. Same m16n16 fragment map as the gate/up store. No SiLU:
// `mid` already holds SiLU(gate). Rows with an empty route slot are skipped,
// matching the cute epilogue.
template <typename T, int BATCH, int TOPK, int DOWN_N>
__device__ __forceinline__ void moe_ws_store_down(float acc[2][8],
                                                  int lane,
                                                  int col_base0,
                                                  int col_base1,
                                                  int n,
                                                  int expert,
                                                  int const *route,
                                                  T *down) {
  int const col_base[2] = {col_base0, col_base1};
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const row = (lane >> 2) + ((i & 0x1) << 3);
      int const col = col_base[ni] + ((lane & 0x3) << 1) + ((i >> 1) << 3);
      if (row >= BATCH) {
        continue;
      }
      int const slot1 = route[expert * BATCH + row];
      if (slot1 == 0) {
        continue;
      }
      T *dst = down + ((size_t)row * TOPK + (slot1 - 1)) * DOWN_N + n * 64 + col;
      dst[0] = T(acc[ni][i << 1]);
      dst[1] = T(acc[ni][(i << 1) | 0x1]);
    }
  }
}

template <typename T, int DOWN_K, int TILE_K>
__device__ __forceinline__ void moe_ws_cp_a(T *a_smem,
                                            T const *scratch,
                                            int kt,
                                            int local) {
  constexpr int SMEM_M = 16;
  constexpr int CHUNK = 8;
  constexpr int BATCH = 8;
  smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_smem);
  int const src_k = kt * TILE_K;
  constexpr int a_chunks = BATCH * (TILE_K / CHUNK);
  for (int c = local; c < a_chunks; c += 64) {
    int const row = c / (TILE_K / CHUNK);
    int const col = (c % (TILE_K / CHUNK)) * CHUNK;
    moe_cp16(As(row, col, 0), scratch + (size_t)row * DOWN_K + src_k + col);
  }
}

template <typename T, int DOWN_K, int TILE_K, int TILE_N>
__device__ __forceinline__ void moe_ws_cp_b(T *b_smem,
                                            T const *w_expert,
                                            int n_off,
                                            int kt,
                                            int local) {
  constexpr int CHUNK = 8;
  smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> Bs(b_smem);
  int const src_k = kt * TILE_K;
  constexpr int b_chunks = TILE_N * (TILE_K / CHUNK);
  for (int c = local; c < b_chunks; c += 64) {
    int const col = c / (TILE_K / CHUNK);
    int const row = (c % (TILE_K / CHUNK)) * CHUNK;
    moe_cp16(Bs(row, col, 0),
             w_expert + (size_t)(n_off + col) * DOWN_K + src_k + row);
  }
}

template <typename T, int TILE_K, int TILE_N>
__device__ __forceinline__ void moe_ws_mma_n64(T *a_smem,
                                               T *b_smem,
                                               int lane,
                                               int col_base0,
                                               int col_base1,
                                               float acc[2][8]) {
  constexpr int SMEM_M = 16;
  smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_smem);
  smem_col_2drow<T, 3, 3, 3, TILE_K, TILE_N, 1> Bs(b_smem);
  uint32_t a_s[2][4];
  uint32_t b_s[2][2][4];
  auto ldsm_a = [&](int k, uint32_t *dst) {
    int const m_row = lane & 0xF;
    int const m_col = (k << 4) + ((lane >> 4) << 3);
    ldsm(As(m_row, m_col, 0), dst);
  };
  auto ldsm_b = [&](int k, int colb, uint32_t *dst) {
    int const n_row = (k << 4) + (((lane & 0xF) >> 3) << 3);
    int const n_col = colb + ((lane >> 4) << 3) + (lane & 0x7);
    ldsm(Bs(n_row, n_col, 0), dst);
  };
  ldsm_a(0, a_s[0]);
  ldsm_b(0, col_base0, b_s[0][0]);
  ldsm_b(0, col_base1, b_s[0][1]);
#pragma unroll
  for (int k = 0; k < TILE_K / 16; ++k) {
    if (k + 1 < TILE_K / 16) {
      ldsm_a(k + 1, a_s[(k + 1) & 1]);
      ldsm_b(k + 1, col_base0, b_s[(k + 1) & 1][0]);
      ldsm_b(k + 1, col_base1, b_s[(k + 1) & 1][1]);
    }
    mma_m16n16k16_bf16bf16bf32(acc[0], a_s[k & 1], b_s[k & 1][0], acc[0]);
    mma_m16n16k16_bf16bf16bf32(acc[1], a_s[k & 1], b_s[k & 1][1], acc[1]);
  }
}

// SiLU(gate) is already in `mid`. This is the same product the fused loop
// writes into scratch: gate_col * up_col, bf16 rounding included.
template <typename T, int BATCH, int TOPK, int ROW_STRIDE, int DOWN_K, int TILE_K>
__device__ __forceinline__ void moe_ws_mul_k(T *a_smem,
                                             T *scratch,
                                             T const *mid,
                                             int const *route,
                                             int expert,
                                             int kt,
                                             int local,
                                             int stride) {
  constexpr int SMEM_M = 16;
  smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_smem);
  int const src_k = kt * TILE_K;
  for (int e = local; e < BATCH * TILE_K; e += stride) {
    int const row = e / TILE_K;
    int const col = e % TILE_K;
    int const slot1 = route[expert * BATCH + row];
    T prod = T(0.f);
    if (slot1 != 0) {
      T const *src = mid + ((size_t)row * TOPK + (slot1 - 1)) * ROW_STRIDE;
      int const gk = src_k + col;
      prod = src[gk] * src[DOWN_K + gk];
    }
    if (scratch != nullptr) {
      scratch[(size_t)row * DOWN_K + src_k + col] = prod;
    }
    if (a_smem != nullptr) {
      As.at(row, col) = prod;
    }
  }
}

template <typename T>
__device__ __forceinline__ void moe_ws_pad_rows(T *a_smem, int local) {
  constexpr int SMEM_M = 16;
  constexpr int TILE_K = 128;
  constexpr int BATCH = 8;
  smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_K, 1> As(a_smem);
  for (int i = local; i < (SMEM_M - BATCH) * TILE_K; i += 64) {
    As.at(BATCH + i / TILE_K, i % TILE_K) = T(0.f);
  }
}

// Load/Compute down GEMM. Warps 0-1 own cp.async of scratch (A) and W2 (B).
// Warps 2-3 own ldsm and MMA. The first W2 tile is issued before the multiply
// so that copy overlaps SiLU(gate)*up.
template <typename T, int BATCH, int TOPK, int ROW_STRIDE, int DOWN_N, int DOWN_K>
__device__ __forceinline__ void moe_ws_down_lc(T const *mid,
                                               T *scratch,
                                               T const *w2,
                                               T *down,
                                               int const *route,
                                               int expert,
                                               int expert_offset,
                                               int active) {
  static_assert(BATCH <= 8, "one m16 tile");
  static_assert(DOWN_K % 128 == 0, "down K walks in 128-wide tiles");
  static_assert(DOWN_N % 64 == 0, "down N walks in 64-wide tiles");
  constexpr int TILE_K = 128;
  constexpr int TILE_N = 64;
  constexpr int A_ELEMS = 16 * TILE_K;
  constexpr int B_ELEMS = TILE_K * TILE_N;
  constexpr int kNTiles = DOWN_N / TILE_N;
  constexpr int kKTiles = DOWN_K / TILE_K;
  static_assert(2 * (A_ELEMS + B_ELEMS) * (int)sizeof(T) <= 40960,
                "down Load/Compute exceeds the N=64 pipe-2 claim");

  extern __shared__ char smem_cta[];
  T *base = reinterpret_cast<T *>(
      (reinterpret_cast<uintptr_t>(mpk_smem(smem_cta)) + 127) & ~uintptr_t{127});
  T *a_stage[2] = {base, base + A_ELEMS + B_ELEMS};
  T *b_stage[2] = {base + A_ELEMS, base + A_ELEMS + B_ELEMS + A_ELEMS};

  int const tid = mpk_tid();
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const local = tid & 63;
  int const is_load = warp < 2;
  int const is_compute = warp >= 2;
  int const pair = warp & 1;
  int const col_base0 = pair * 32;
  int const col_base1 = col_base0 + 16;
  T const *w_expert = w2 + (size_t)expert * DOWN_N * DOWN_K;

  if (is_load) {
    moe_ws_pad_rows(a_stage[0], local);
    moe_ws_pad_rows(a_stage[1], local);
    moe_ws_cp_b<T, DOWN_K, TILE_K, TILE_N>(b_stage[0], w_expert, 0, 0, local);
    asm volatile("cp.async.commit_group;\n" ::);
  }
#if MPK_MOE_PROF
  __shared__ int moe_rec_lo[3];
  if (tid == 0) {
    int const phase = moe_ws_phase();
    int rec = 0;
    if (phase >= 0 && expert_offset == 0 &&
        atomicCAS(&moe_prof_lower_lock[phase], 0, 1) == 0) {
      rec = phase + 1;
    }
    moe_rec_lo[mpk_group_id()] = rec;
  }
  mpk_group_sync();
  int const rec_phase = moe_rec_lo[mpk_group_id()] - 1;
#else
  mpk_group_sync();
  constexpr int rec_phase = -1;
#endif

  unsigned mul_acc = 0;
  for (int kt = 0; kt < kKTiles; ++kt) {
    unsigned long long t0 = 0;
#if MPK_MOE_PROF
    if (tid == 0) {
      t0 = moe_clock();
    }
#endif
    // Decode keeps the multiply on the load warps. Compute warps only MMA.
    if (is_load) {
      moe_ws_mul_k<T, BATCH, TOPK, ROW_STRIDE, DOWN_K, TILE_K>(
          nullptr, scratch, mid, route, expert, kt, local, 64);
    }
#if MPK_MOE_PROF
    if (tid == 0) {
      unsigned const dt = (unsigned)(moe_clock() - t0);
      mul_acc += dt;
      if (rec_phase >= 0 && kt < 16) {
        moe_prof_mul_tile[rec_phase][kt] = dt;
      }
    }
#endif
  }
  moe_ws_note_mul(mul_acc, active);
  if (is_load) {
    asm volatile("cp.async.wait_group 0;\n" ::);
  }
  mpk_group_sync();

  for (int n = 0; n < kNTiles; ++n) {
    float acc[2][8] = {};
    int stage = 0;
    unsigned long long n0 = 0;
    if (rec_phase >= 0 && tid == 64) {
      n0 = moe_clock();
    }
    if (is_load) {
      int const slot0 = n * kKTiles;
      unsigned long long t0 = 0;
      if (rec_phase >= 0 && tid == 0 && slot0 < MOE_PROF_N) {
        t0 = moe_clock();
      }
      moe_ws_cp_a<T, DOWN_K, TILE_K>(a_stage[0], scratch, 0, local);
      if (rec_phase >= 0 && tid == 0 && slot0 < MOE_PROF_N) {
        moe_prof_dla[rec_phase][slot0] = (unsigned)(moe_clock() - t0);
        t0 = moe_clock();
      }
      asm volatile("cp.async.commit_group;\n" ::);
      asm volatile("cp.async.wait_group 0;\n" ::);
      if (rec_phase >= 0 && tid == 0 && slot0 < MOE_PROF_N) {
        moe_prof_dla[rec_phase][slot0] += (unsigned)(moe_clock() - t0);
        t0 = moe_clock();
      }
      if (n != 0) {
        moe_ws_cp_b<T, DOWN_K, TILE_K, TILE_N>(b_stage[0], w_expert, n * TILE_N,
                                              0, local);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        if (rec_phase >= 0 && tid == 0 && slot0 < MOE_PROF_N) {
          moe_prof_dlb[rec_phase][slot0] = (unsigned)(moe_clock() - t0);
        }
      }
    }
    mpk_group_sync();
    for (int kt = 0; kt < kKTiles; ++kt) {
      int const has_next = kt + 1 < kKTiles;
      int const slot = n * kKTiles + kt;
      if (is_load && has_next) {
        int const next = kt + 1;
        int const nslot = slot + 1;
        unsigned long long t0 = 0;
        if (rec_phase >= 0 && tid == 0 && nslot < MOE_PROF_N) {
          t0 = moe_clock();
        }
        moe_ws_cp_a<T, DOWN_K, TILE_K>(a_stage[stage ^ 1], scratch, next, local);
        if (rec_phase >= 0 && tid == 0 && nslot < MOE_PROF_N) {
          moe_prof_dla[rec_phase][nslot] = (unsigned)(moe_clock() - t0);
          t0 = moe_clock();
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        if (rec_phase >= 0 && tid == 0 && nslot < MOE_PROF_N) {
          moe_prof_dla[rec_phase][nslot] += (unsigned)(moe_clock() - t0);
          t0 = moe_clock();
        }
        moe_ws_cp_b<T, DOWN_K, TILE_K, TILE_N>(b_stage[stage ^ 1], w_expert,
                                              n * TILE_N, next, local);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        if (rec_phase >= 0 && tid == 0 && nslot < MOE_PROF_N) {
          moe_prof_dlb[rec_phase][nslot] = (unsigned)(moe_clock() - t0);
        }
      }
      if (is_compute) {
        moe_ws_mma_n64<T, TILE_K, TILE_N>(a_stage[stage], b_stage[stage], lane,
                                         col_base0, col_base1, acc);
      }
      unsigned long long p0 = 0;
      unsigned long long c0 = 0;
      if (rec_phase >= 0 && tid == 0 && slot < MOE_PROF_N) {
        p0 = moe_clock();
      }
      if (rec_phase >= 0 && tid == 64 && slot < MOE_PROF_N) {
        c0 = moe_clock();
      }
      mpk_group_sync();
      if (rec_phase >= 0 && tid == 0 && slot < MOE_PROF_N) {
        moe_prof_idle_p[rec_phase][slot] = (unsigned)(moe_clock() - p0);
      }
      if (rec_phase >= 0 && tid == 64 && slot < MOE_PROF_N) {
        unsigned const w = (unsigned)(moe_clock() - c0);
        moe_prof_wait_a[rec_phase][slot] = w;
        moe_prof_idle_c[rec_phase][slot] = w;
      }
      if (has_next) {
        stage ^= 1;
      }
    }
    if (rec_phase >= 0 && tid == 64 && n < 32) {
      moe_prof_down_n[rec_phase][n] = (unsigned)(moe_clock() - n0);
    }
    if (is_compute) {
      moe_ws_store_down<T, BATCH, TOPK, DOWN_N>(acc, lane, col_base0, col_base1,
                                               n, expert, route, down);
    }
    mpk_group_sync();
  }
  __threadfence();
  mpk_group_sync();
#if MPK_MOE_PROF
  if (rec_phase >= 0 && tid == 0) {
    moe_ws_publish_lower(rec_phase, active);
  }
#endif
}

// Element-wise / GEMM. Warps 0-1 only write SiLU(gate)*up into scratch.
// Warps 2-3 load that tile and W2, then ldsm and MMA. The multiply of K+1
// overlaps the MMA of K on the first N tile; later N tiles reload scratch.
template <typename T, int BATCH, int TOPK, int ROW_STRIDE, int DOWN_N, int DOWN_K>
__device__ __forceinline__ void moe_ws_down_eg(T const *mid,
                                               T *scratch,
                                               T const *w2,
                                               T *down,
                                               int const *route,
                                               int expert,
                                               int expert_offset,
                                               int active) {
  static_assert(BATCH <= 8, "one m16 tile");
  static_assert(DOWN_K % 128 == 0, "down K walks in 128-wide tiles");
  static_assert(DOWN_N % 64 == 0, "down N walks in 64-wide tiles");
  constexpr int TILE_K = 128;
  constexpr int TILE_N = 64;
  constexpr int V = 8;
  constexpr int A_ELEMS = 16 * TILE_K;
  constexpr int B_ELEMS = TILE_K * TILE_N;
  constexpr int kNTiles = DOWN_N / TILE_N;
  constexpr int kKTiles = DOWN_K / TILE_K;
  static_assert(2 * (A_ELEMS + B_ELEMS) * (int)sizeof(T) <= 40960,
                "down element-wise/GEMM exceeds the N=64 pipe-2 claim");

  extern __shared__ char smem_cta[];
  T *base = reinterpret_cast<T *>(
      (reinterpret_cast<uintptr_t>(mpk_smem(smem_cta)) + 127) & ~uintptr_t{127});
  T *a_stage[2] = {base, base + A_ELEMS + B_ELEMS};
  T *b_stage[2] = {base + A_ELEMS, base + A_ELEMS + B_ELEMS + A_ELEMS};

  int const tid = mpk_tid();
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const local = tid & 63;
  int const cons_local = tid - 64;
  int const is_prod = warp < 2;
  int const is_cons = warp >= 2;
  int const pair = warp & 1;
  int const col_base0 = pair * 32;
  int const col_base1 = col_base0 + 16;
  T const *w_expert = w2 + (size_t)expert * DOWN_N * DOWN_K;

  if (is_cons) {
    moe_ws_pad_rows(a_stage[0], cons_local);
    moe_ws_pad_rows(a_stage[1], cons_local);
  }

#if MPK_MOE_PROF
  __shared__ int moe_rec_eg[3];
  if (tid == 0) {
    int const phase = moe_ws_phase();
    int rec = 0;
    if (phase >= 0 && expert_offset == 0 &&
        atomicCAS(&moe_prof_lower_lock[phase], 0, 1) == 0) {
      rec = phase + 1;
    }
    moe_rec_eg[mpk_group_id()] = rec;
  }
  mpk_group_sync();
  int const rec_phase = moe_rec_eg[mpk_group_id()] - 1;
#else
  mpk_group_sync();
  constexpr int rec_phase = -1;
#endif

  auto produce_k = [&](int kt) {
    int const src_k = kt * TILE_K;
    constexpr int chunks = BATCH * (TILE_K / V);
    for (int e = local; e < chunks; e += 64) {
      int const row = e / (TILE_K / V);
      int const col = src_k + (e % (TILE_K / V)) * V;
      int const slot1 = route[expert * BATCH + row];
      T *dst = scratch + (size_t)row * DOWN_K + col;
      if (slot1 == 0) {
        *reinterpret_cast<uint4 *>(dst) = uint4{};
      } else {
        T const *src =
            mid + ((size_t)row * TOPK + (slot1 - 1)) * ROW_STRIDE + col;
        uint4 g = *reinterpret_cast<uint4 const *>(src);
        uint4 u = *reinterpret_cast<uint4 const *>(src + DOWN_K);
        uint4 out;
        T *ps = reinterpret_cast<T *>(&out);
        T const *gs = reinterpret_cast<T const *>(&g);
        T const *us = reinterpret_cast<T const *>(&u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          ps[j] = gs[j] * us[j];
        }
        *reinterpret_cast<uint4 *>(dst) = out;
      }
    }
  };
  auto load_ab = [&](int stage, int n_off, int kt) {
    moe_ws_cp_a<T, DOWN_K, TILE_K>(a_stage[stage], scratch, kt, cons_local);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    moe_ws_cp_b<T, DOWN_K, TILE_K, TILE_N>(b_stage[stage], w_expert, n_off, kt,
                                          cons_local);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
  };

  unsigned mul_acc = 0;
  for (int n = 0; n < kNTiles; ++n) {
    float acc[2][8] = {};
    int stage = 0;
    unsigned long long n0 = 0;
    unsigned long long t0 = 0;
    if (rec_phase >= 0 && tid == 64) {
      n0 = moe_clock();
    }
    if (is_prod && n == 0) {
#if MPK_MOE_PROF
      if (tid == 0) {
        t0 = moe_clock();
      }
#endif
      produce_k(0);
#if MPK_MOE_PROF
      if (tid == 0) {
        unsigned const dt = (unsigned)(moe_clock() - t0);
        mul_acc += dt;
        if (rec_phase >= 0) {
          moe_prof_mul_tile[rec_phase][0] = dt;
        }
      }
#endif
    }
    __threadfence();
    mpk_group_sync();
    if (is_cons) {
      load_ab(0, n * TILE_N, 0);
    }
    mpk_group_sync();
    for (int kt = 0; kt < kKTiles; ++kt) {
      int const has_next = kt + 1 < kKTiles;
      if (is_cons) {
        moe_ws_mma_n64<T, TILE_K, TILE_N>(a_stage[stage], b_stage[stage], lane,
                                         col_base0, col_base1, acc);
      }
      if (is_prod && n == 0 && has_next) {
#if MPK_MOE_PROF
        if (tid == 0) {
          t0 = moe_clock();
        }
#endif
        produce_k(kt + 1);
#if MPK_MOE_PROF
        if (tid == 0) {
          unsigned const dt = (unsigned)(moe_clock() - t0);
          mul_acc += dt;
          if (rec_phase >= 0 && kt + 1 < 16) {
            moe_prof_mul_tile[rec_phase][kt + 1] = dt;
          }
        }
#endif
      }
      __threadfence();
      mpk_group_sync();
      if (has_next && is_cons) {
        load_ab(stage ^ 1, n * TILE_N, kt + 1);
      }
      mpk_group_sync();
      if (has_next) {
        stage ^= 1;
      }
    }
    if (n == 0) {
      moe_ws_note_mul(mul_acc, active);
    }
    if (rec_phase >= 0 && tid == 64 && n < 32) {
      moe_prof_down_n[rec_phase][n] = (unsigned)(moe_clock() - n0);
    }
    if (is_cons) {
      moe_ws_store_down<T, BATCH, TOPK, DOWN_N>(acc, lane, col_base0, col_base1,
                                               n, expert, route, down);
    }
    mpk_group_sync();
  }
  __threadfence();
  mpk_group_sync();
#if MPK_MOE_PROF
  if (rec_phase >= 0 && tid == 0) {
    moe_ws_publish_lower(rec_phase, active);
  }
#endif
}

// Freeze the lower choice before any copy or MMA. A sparse profile picks
// per expert from the routed-row count; every other profile uses the latched
// strategy. Out-of-range values fall back to the 128-thread multiply and the
// cute down GEMM.
__device__ __forceinline__ int moe_ws_lower_choice(int active) {
  __shared__ int lo_g[3];
  if (mpk_tid() == 0) {
    int const tokens = moe_batch_tokens;
    int choice;
    // Prefill's multiply is the long one: warps 0-1 only multiply, warps 2-3
    // load and MMA. Decode's multiply is short: warps 0-1 multiply and then
    // load, warps 2-3 only MMA.
    if (tokens >= 4) {
      choice = (int)LowerWS::ElementwiseGemm;
    } else if (tokens > 0 && tokens <= 2) {
      choice = (int)LowerWS::LoadCompute;
    } else {
      choice = moe_ws_lower_cur;
      if (moe_ws_lower_per_expert) {
        choice = active >= 4 ? (int)LowerWS::ElementwiseGemm
                             : (int)LowerWS::LoadCompute;
      }
    }
    if (choice != (int)LowerWS::LoadCompute &&
        choice != (int)LowerWS::ElementwiseGemm) {
      choice = -1;
    }
    lo_g[mpk_group_id()] = choice;
    moe_ws_lower_ran = choice;
    if (choice >= 0) {
      atomicAdd(&moe_ws_lower_ran_n[choice], 1);
    } else {
      atomicAdd(&moe_ws_lower_fallback, 1);
    }
  }
  mpk_group_sync();
  return lo_g[mpk_group_id()];
}

// The claim has to be sized before the impl is instantiated, so the config is
// rebuilt here with the same arguments the impl uses. Kept adjacent to that
// call rather than shared with it: the impl's copy is what actually lays out
// the tiles, and a footprint that silently drifts from it is a buffer overrun.
template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int REDUCTION_SIZE,
          int PIPE,
          int TILE_N = 128>
struct MoeFootprint {
  static constexpr int P = PIPE < 2 ? 2 : PIPE;
  using Cfg = moe_config::GemmConfig<T, BATCH_SIZE, OUTPUT_SIZE,
                                     REDUCTION_SIZE, 16, TILE_N, 128, P, 1,
                                     float>;
  // Matches the impl: tiles plus the up-to-127 bytes the 128-byte alignment
  // can push the base forward by.
  static constexpr int BYTES = (int)(Cfg::kShmSize + 128);
};

template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int OUTPUT_STRIDE,
          int REDUCTION_SIZE,
          int NUM_EXPERTS,
          int NUM_TOPK,
          int EXPERT_STRIDE,
          bool NOBIAS,
          int PIPE_MAX = 3>
__device__ __forceinline__ void
    moe_linear_kernel(void const *input_ptr,
                      void const *weight_ptr,
                      void const *residual_ptr,
                      void const *expert_routing_ptr,
                      void const *expert_mask_ptr,
                      void *output_ptr,
                      int expert_offset) {
#define MPK_MOE_RUN(PIPE)                                                      \
  moe_linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, OUTPUT_STRIDE,            \
                         REDUCTION_SIZE, NUM_EXPERTS, NUM_TOPK, EXPERT_STRIDE, \
                         NOBIAS, PIPE>(                                        \
      input_ptr, weight_ptr, residual_ptr, expert_routing_ptr,                 \
      expert_mask_ptr, output_ptr, expert_offset)
#if !MPK_MOE_SEL
  // Co-residence uses N=64 (~41KB): two experts fit, and a 38016-byte
  // shallow linear still fits beside one. A single worker keeps N=128.
#if MPK_GROUPS_PER_CTA > 1
  constexpr int kMoEN = 64;
#else
  constexpr int kMoEN = 128;
#endif
#if MPK_MOE_FUSED
  // Down GEMM is folded into the gate+up task. The standalone down task
  // only keeps the graph edge and must not claim the arena.
  if constexpr (OUTPUT_SIZE == 2048 && REDUCTION_SIZE == 1408) {
    return;
  }
  if constexpr (OUTPUT_SIZE == 2816 && REDUCTION_SIZE == 2048) {
    int const *mask_i = static_cast<int const *>(expert_mask_ptr);
    int const nact = mask_i[NUM_EXPERTS];
    // Tasks past the compact expert list do no GEMM and take no arena.
    if (expert_offset >= nact) {
      return;
    }
    int const expert = mask_i[expert_offset];
    int const *route_early = static_cast<int const *>(expert_routing_ptr);
    int active = 0;
    for (int t = 0; t < BATCH_SIZE; ++t) {
      if (route_early[expert * BATCH_SIZE + t] != 0) {
        active += 1;
      }
    }
    // No routed row means the down epilogue would store nothing. Skip before
    // the claim so the other worker is not blocked on this footprint.
    if (active == 0) {
      if (mpk_tid() == 0) {
        atomicAdd(&moe_ws_skipped, 1);
      }
      return;
    }
    extern __shared__ char smem_cta[];
    if (mpk_tid() == 0) {
      int const need[3] = {
          (int)MoeFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE,
                            PIPE_MAX, kMoEN>::BYTES,
          0, 0};
      mpk_claim(smem_cta, need, 0);
    }
#if MPK_GROUPS_PER_CTA > 1
    mpk_group_sync();
#endif
    // Gate and up are the two halves of W13 (N=1408 each). Gate is stored
    // in columns [0, 1408) of `mid`, up in [1408, 2816).
    constexpr int kDownN = 2048;
    constexpr int kActK = 1408;
    T *w2 = const_cast<T *>(static_cast<T const *>(weight_ptr)) +
            NUM_EXPERTS * OUTPUT_SIZE * REDUCTION_SIZE;
    T *down = w2 + NUM_EXPERTS * kDownN * kActK;
    T *scratch = down + BATCH_SIZE * NUM_TOPK * kDownN +
                 expert_offset * BATCH_SIZE * kActK;
    int const *route = static_cast<int const *>(expert_routing_ptr);
    T *mid = static_cast<T *>(output_ptr);

    // Upper WS writes SiLU(gate) and up into `mid`. Lower WS then multiplies
    // those columns and runs the down GEMM. The 128-thread path remains the
    // fallback when the latched choice is not one of the two strategies.
    moe_ws_gate_up_dispatch<T, BATCH_SIZE, REDUCTION_SIZE, NUM_TOPK,
                           OUTPUT_STRIDE, OUTPUT_SIZE>(
        static_cast<T const *>(input_ptr), static_cast<T const *>(weight_ptr),
        route, mid, expert, expert_offset);

    int const lower_ws = moe_ws_lower_choice(active);
    if (lower_ws == (int)LowerWS::LoadCompute) {
      moe_ws_down_lc<T, BATCH_SIZE, NUM_TOPK, OUTPUT_STRIDE, kDownN, kActK>(
          mid, scratch, w2, down, route, expert, expert_offset, active);
    } else if (lower_ws == (int)LowerWS::ElementwiseGemm) {
      moe_ws_down_eg<T, BATCH_SIZE, NUM_TOPK, OUTPUT_STRIDE, kDownN, kActK>(
          mid, scratch, w2, down, route, expert, expert_offset, active);
    } else {
      for (int t = 0; t < BATCH_SIZE; ++t) {
        int const slot1 = route[expert * BATCH_SIZE + t];
        T *dst = scratch + t * kActK;
        if (slot1 == 0) {
          for (int i = mpk_tid(); i < kActK; i += MOE_NUM_THREADS) {
            dst[i] = T(0.f);
          }
        } else {
          T const *row = mid + (t * NUM_TOPK + (slot1 - 1)) * OUTPUT_STRIDE;
          for (int i = mpk_tid(); i < kActK; i += MOE_NUM_THREADS) {
            dst[i] = row[i] * row[kActK + i];
          }
        }
      }
      mpk_group_sync();
      moe_linear_kernel_impl<T, BATCH_SIZE, kDownN, kDownN, kActK, NUM_EXPERTS,
                             NUM_TOPK, EXPERT_STRIDE, true, PIPE_MAX, kMoEN>(
          scratch, w2, nullptr, expert_routing_ptr, expert_mask_ptr, down,
          expert_offset);
    }
    if (mpk_tid() == 0) {
      mpk_release(smem_cta);
    }
  } else
#endif
  {
  extern __shared__ char smem_cta[];
  if (mpk_tid() == 0) {
    int const need[3] = {
        (int)MoeFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE,
                          PIPE_MAX, kMoEN>::BYTES,
        0, 0};
    mpk_claim(smem_cta, need, 0);
  }
#if MPK_GROUPS_PER_CTA > 1
  mpk_group_sync();
#endif
  moe_linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, OUTPUT_STRIDE,
                         REDUCTION_SIZE, NUM_EXPERTS, NUM_TOPK, EXPERT_STRIDE,
                         NOBIAS, PIPE_MAX, kMoEN>(
      input_ptr, weight_ptr, residual_ptr, expert_routing_ptr,
      expert_mask_ptr, output_ptr, expert_offset);
  if (mpk_tid() == 0) {
    mpk_release(smem_cta);
  }
  }
#else
  extern __shared__ char smem_cta[];
  using FD = MoeFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE,
                          MPK_MOE_DEEP_PIPE>;
  using FM = MoeFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE,
                          MPK_MOE_MID_PIPE>;
  using FS = MoeFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE,
                          MPK_MOE_SHALLOW_PIPE>;
  // Zero marks a candidate the score and the allocator both skip: one that
  // cannot fit the arena even alone, or one that collapses onto its neighbour
  // because two of the three depths were set the same.
  int const need[3] = {
      (FD::BYTES <= MPK_ARENA_USABLE) ? FD::BYTES : 0,
      (MPK_MOE_MID_PIPE != MPK_MOE_DEEP_PIPE && FM::BYTES <= MPK_ARENA_USABLE)
          ? FM::BYTES
          : 0,
      (MPK_MOE_SHALLOW_PIPE != MPK_MOE_MID_PIPE &&
       MPK_MOE_SHALLOW_PIPE != MPK_MOE_DEEP_PIPE &&
       FS::BYTES <= MPK_ARENA_USABLE)
          ? FS::BYTES
          : 0};
  int const depth[3] = {MPK_MOE_DEEP_PIPE, MPK_MOE_MID_PIPE,
                        MPK_MOE_SHALLOW_PIPE};
  if (mpk_tid() == 0) {
    // Reduction tiles, the quantity the prologue term is charged against.
    constexpr int _fl = REDUCTION_SIZE / 128;
    // The static stall table rather than the measured EMA: the expert shapes
    // have never carried the instrumented variant, so there is nothing in
    // mpk_a_ema for them, and a zero there would flatten the coverage term to
    // the same value at every depth and leave the prologue to decide alone.
    int const pref = mpk_score_pick(smem_cta, mpk_a_static(64, _fl), _fl, need,
                                    depth, 256);
    mpk_wsel_note(mpk_wsel_req, pref);
    mpk_claim(smem_cta, need, pref);
  }
  mpk_group_sync();
  int const sel = mpk_selected(smem_cta) & 3;
  if (mpk_tid() == 0) {
    mpk_wsel_note(mpk_wsel_got, sel);
  }
  if (sel == 0) {
    MPK_MOE_RUN(MPK_MOE_DEEP_PIPE);
  } else if (sel == 1) {
    MPK_MOE_RUN(MPK_MOE_MID_PIPE);
  } else {
    MPK_MOE_RUN(MPK_MOE_SHALLOW_PIPE);
  }
  if (mpk_tid() == 0) {
    mpk_release(smem_cta);
  }
#endif
#undef MPK_MOE_RUN
}

} // namespace kernel