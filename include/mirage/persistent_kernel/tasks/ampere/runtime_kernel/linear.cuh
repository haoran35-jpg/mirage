/* Copyright 2025 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include "element_binary.cuh"
#include "element_unary.cuh"
#include "mma.cuh"
#include "reduction.cuh"
#include "smem_layout.cuh"
#include "tasks/common/common_header.cuh"

#define DEBUG 0

// A/B locality experiment. Undefined and 2 keep the historical wait_full
// sample. 0 strips those clocks for an uninstrumented latency binary. 1
// records per-tile regions into lin_ab_buf. Synchronization is unchanged.
#ifndef LIN_AB_MODE
#define LIN_AB_MODE 2
#endif

#if DEBUG
#define DCHECK(condition)                                                      \
  if ((condition) == 0) {                                                      \
    printf("Dcheck failed at %s:%d\n", __FILE__, __LINE__);                    \
  }
#else
#define DCHECK(condition)
#endif // DEBUG

namespace kernel {

using bfloat16 = type::bfloat16_t;

// 16-byte cp.async into smem. .cg allocates in L2 only, so two workers on
// one SM do not thrash each other's L1. L2::128B pulls the whole line for
// the contiguous 16-byte chunks that follow. sm_120 rejects the
// evict_first / evict_last modifiers on cp.async.
template <typename T, int BYTES = 16>
__device__ __forceinline__ void load_smem_linear(T *smem_ptr, T const *gmem_ptr) {
  uint32_t smem_int_ptr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(
                   smem_int_ptr),
               "l"(gmem_ptr),
               "n"(BYTES),
               "r"(BYTES));
}
template <typename T, int BYTES = 16>
__device__ __forceinline__ void load_smem_linear_a(T *smem_ptr, T const *gmem_ptr) {
  load_smem_linear<T, BYTES>(smem_ptr, gmem_ptr);
}
template <typename T, int BYTES = 16>
__device__ __forceinline__ void load_smem_linear_b(T *smem_ptr, T const *gmem_ptr) {
  load_smem_linear<T, BYTES>(smem_ptr, gmem_ptr);
}

// Pass join for the eight-warp linear kernel. Count is both warp groups.
__device__ __forceinline__ void ws_bar_arrive(int bar, int count) {
  asm volatile("bar.arrive %0, %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void ws_bar_sync(int bar, int count) {
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "r"(count) : "memory");
}

// Pipeline handshakes live in smem mbarriers, one full and one empty per
// stage. Named barriers stay with the worker-group allocator; a depth-3
// pipeline plus a fragment spill does not fit in that window.
__device__ __forceinline__ void lin_mbar_init(uint64_t *bar, int count) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "r"(count));
}
__device__ __forceinline__ void lin_mbar_inval(uint64_t *bar) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(addr) : "memory");
}
__device__ __forceinline__ void lin_mbar_arrive(uint64_t *bar) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(addr) : "memory");
}
__device__ __forceinline__ void lin_mbar_wait(uint64_t *bar, int parity) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("{\n\t"
               ".reg .pred __p;\n\t"
               "LAB_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.shared.b64 __p, [%0], %1;\n\t"
               "@__p bra.uni LAB_DONE_%=;\n\t"
               "bra.uni LAB_WAIT_%=;\n\t"
               "LAB_DONE_%=:\n\t"
               "}\n" ::"r"(addr),
               "r"(parity)
               : "memory");
}
__device__ __forceinline__ uint64_t *
    lin_bar(uint64_t *base, int depth, int grp, int stage, int kind) {
  return base + ((grp * depth + stage) * 2 + kind);
}

__device__ unsigned ws_bar_cyc[256];
__device__ unsigned ws_mma_cyc[256];
__device__ int ws_lat_print;
__device__ int ws_smem_init;
// Aware probe, written by thread 0. Host reads these after the launch.
__device__ int lin_aw_cold;
__device__ unsigned long long lin_aw_dt;
// Depth chosen from the consumer's first two K tiles. One CTA writes these.
// bar is the mbarrier wait on A, bwait is the cp.async wait on B (through the
// group barrier), mma is the ldmatrix+MMA region those waits sit next to.
__device__ int lin_pipe_eff;
__device__ unsigned lin_pipe_bar;
__device__ unsigned lin_pipe_bwait;
__device__ unsigned lin_pipe_mma;

template <int V> struct LinEff {
  static constexpr int value = V;
};

// Load/Compute only. Pass 0 runs at depth 1 and profiles with clock64.
// The last K tile's wait_full collapses once a copy stays in flight under
// the MMA. An exposed tail (last tile stays with the middle, and the middle
// wait exceeds the MMA) steps up by one, clamped to the allocated depth.
#ifndef LIN_PIPE_ADAPT
#define LIN_PIPE_ADAPT 0
#endif
// Scheduler ablation. Off, linear_kernel keeps the depth menu. On, it runs
// linear_kernel_impl at depth 1, or depth 2 when LIN_PIPE_ADAPT can promote.
#ifndef LIN_EXP_DISPATCH
#define LIN_EXP_DISPATCH 0
#endif
#ifndef LIN_WS_ADAPT
#define LIN_WS_ADAPT 0
#endif
// Fixed pipeline depth for the ablation entry. 0 keeps the adapt/default
// choice. 2 runs Load/Compute at depth 2 with no pass-0 demotion.
#ifndef LIN_FIXED_DEPTH
#define LIN_FIXED_DEPTH 0
#endif
// K tile. 64 is the microbench depth-2 shape (about 22 KB per worker).
// 128 is the wider tile used by the earlier prefill runs (about 43 KB).
#ifndef LIN_K_TILE
#define LIN_K_TILE 64
#endif
// Profile loadA, loadB, the consumer bar, and the MMA region, then pick
// depth and warp split from those four numbers. Depth 1 and depth 2 are the
// same mbarrier loop; only the stage count changes.
#ifndef LIN_RT_CHART
#define LIN_RT_CHART 0
#endif
// Same compiled pipeline as the chart, with the stage count held at 1.
#ifndef LIN_RT_LOCK
#define LIN_RT_LOCK 0
#endif
// Every load thread prefetches the A chunks it will copy this many K tiles
// later. The smem copy itself stays on all 128 threads. sm_120 rejects
// evict_first on prefetch.global.L2.
#ifndef LIN_A_PREFETCH
#define LIN_A_PREFETCH 0
#endif
#ifndef LIN_PREFETCH_DIST
#define LIN_PREFETCH_DIST 4
#endif
// One load thread times its own A completion and its own B completion.
#ifndef LIN_LOAD_LAT
#define LIN_LOAD_LAT 0
#endif
// Load group of four warps, matching the prefetch-GEMM split:
// warps 0-1 copy B, warp 2 copies A, warp 3 prefetches the later A tile into L2.
// MMA stays the other four warps. B gets two warps because the B tile is 16 KB
// and the A tile is 4 KB.
#ifndef LIN_PF_ROLES
#define LIN_PF_ROLES 0
#endif
// Start in Load/Compute. The first 32 K tiles time LoadA and LoadB alone.
// When A's completion still fits beside B (under 4x), later tasks keep all
// 128 load threads on B and move A's two issue rounds onto the math group.
// Otherwise Load/Compute stays. A warp split that takes threads off B is not
// this path: that lengthens B's 8 rounds.
#ifndef LIN_PF_ADAPT
#define LIN_PF_ADAPT 0
#endif
#ifndef LIN_PF_GAP_NUM
#define LIN_PF_GAP_NUM 2
#endif
#ifndef LIN_PF_GAP_DEN
#define LIN_PF_GAP_DEN 1
#endif
// ExpAB keeps one A-fragment slot. Two depth-2 spills do not fit two workers
// in the 96384-byte arena. The consumer copies the fragment into registers
// and releases the slot before MMA, so the producer can spill the next tile.
#ifndef LIN_AB_FRAG_ONE
#define LIN_AB_FRAG_ONE 0
#endif
// Profile LoadA/LoadB, then pick Group0=LoadA+LdsmA, Group1=LoadB+LdsmB+MMA.
#ifndef LIN_AB_PLAN
#define LIN_AB_PLAN 0
#endif
// Before each N pass, cp.async.ca streams that pass's B through stage 0 so
// the lines sit in L2. The K loop still uses cp.async.cg. When this is on,
// a later task takes the no-spill A/B split when profiled LoadA exceeds LoadB.
#ifndef LIN_B_WARM
#define LIN_B_WARM 0
#endif
// Every GEMM uses the no-spill split: group 0 only issues LoadA, group 1
// issues LoadB and does LdsmA, LdsmB, and MMA. Four warps per side, because
// the 64-column MMA is four m16n16 warps.
#ifndef LIN_AB_FORCE
#define LIN_AB_FORCE 0
#endif
// The LoadA group prefetches B this many K tiles ahead of the math group.
// prefetch.global.L2 only. sm_120 rejects evict hints on this instruction.
#ifndef LIN_B_PREFETCH
#define LIN_B_PREFETCH 0
#endif
#ifndef LIN_B_PREFETCH_DIST
#define LIN_B_PREFETCH_DIST 2
#endif
// Four warps prefetch A and B into L2. The other four run Load and Compute
// on one pipeline: the next global tile is issued under the current MMA.
#ifndef LIN_PF_W4
#define LIN_PF_W4 0
#endif
// Eight warps, two each: prefetch B, LoadA, LoadB, and LdsmA+LdsmB+MMA.
// The two MMA warps each own two m16n16 tiles so the N tile stays 64.
#ifndef LIN_W2
#define LIN_W2 0
#endif
// Two warps prefetch B. Three warps issue LoadA then LoadB. Three warps do
// LdsmA, LdsmB, and MMA. One MMA warp owns two m16n16 tiles; the other two
// own one each, so the N tile stays 64.
#ifndef LIN_W233
#define LIN_W233 0
#endif
// Four warps prefetch A and B into L2, two K tiles ahead. Two warps issue
// LoadA. The last two issue LoadB and do LdsmA, LdsmB, and MMA, each owning
// two m16n16 tiles so the N tile stays 64.
#ifndef LIN_W422
#define LIN_W422 0
#endif
// Depth 1: the next K tile is not issued until the current MMA finishes.
// Four warps prefetch A and B into L2, two tiles ahead. Two warps issue
// LoadA then LoadB into one smem stage. Two warps do LdsmA, LdsmB, and MMA
// after that copy, each owning two m16n16 tiles so the N tile stays 64.
#ifndef LIN_W4D1
#define LIN_W4D1 0
#endif

__device__ __forceinline__ void lin_cp_keep(int keep) {
  if (keep >= 2) {
    cp_async_wait<2>();
  } else if (keep == 1) {
    cp_async_wait<1>();
  } else {
    cp_async_wait<0>();
  }
}
#if LIN_PIPE_ADAPT
#define LIN_CP_KEEP(k) lin_cp_keep(k)
#else
#define LIN_CP_KEEP(k) cp_async_wait<(k)>()
#endif

__device__ __forceinline__ int lin_pick_promote(unsigned b_last, unsigned b_mid,
                                                unsigned b_sum, unsigned m_sum,
                                                int cur, int depth_max) {
  if (b_mid == 0 || m_sum == 0) {
    return cur;
  }
  bool collapsed =
      (unsigned long long)b_last * 2ull < (unsigned long long)b_mid;
  bool exposed =
      !collapsed && (unsigned long long)b_sum > (unsigned long long)m_sum;
  if (exposed && cur < depth_max) {
    return cur + 1;
  }
  return cur;
}

// Chart profile. One worker fills the sequences on its first slowed tile
// walk. ready/depth/plan are the decision every later task reads.
__device__ unsigned lin_rt_bar_seq[32];
__device__ unsigned lin_rt_mma_seq[32];
__device__ unsigned lin_rt_a_seq[32];
__device__ unsigned lin_rt_b_seq[32];
__device__ int lin_rt_seq_n;
__device__ int lin_rt_ready;
__device__ int lin_rt_depth;
__device__ int lin_rt_plan;
__device__ int lin_rt_printed;

// bar > mma: the copy is not hidden, so the pipeline gets one more stage.
// Otherwise the MMA dominates and the shallow Load/Compute pipe stays.
__device__ __forceinline__ int lin_chart_depth(unsigned bar, unsigned mma) {
  if (mma > 0 && bar > mma) {
    return 2;
  }
  return 1;
}
// loadA much longer than loadB: split the two copies across warp groups.
__device__ __forceinline__ int lin_chart_plan(unsigned load_a, unsigned load_b) {
  if ((unsigned long long)load_a > (unsigned long long)load_b * 2ull) {
    return 1;
  }
  return 0;
}

// One sample, four regions: loadA issue, loadB issue, consumer bar, MMA.
// 0 undecided (keep sampling). 1 Load/Compute shallow. 2 Load/Compute depth 2.
// 3 A/B shallow. 4 A/B depth 2. Later tasks read this once.
#ifndef LIN_FAST_ADAPT
#define LIN_FAST_ADAPT 0
#endif
__device__ int lin_fast_mode = 0;
__device__ unsigned lin_fast_la = 0;
__device__ unsigned lin_fast_lb = 0;

// Row 3: consumer stall longer than MMA → depth 2.
// Row 4: MMA longer than the stall → Load/Compute, shallow.
// Row 2: loadA issue at least twice loadB, and row 4 did not fire → A/B.
// Row 1: the two issues are not that far apart → Load/Compute.
__device__ __forceinline__ int lin_fast_pick(unsigned la, unsigned lb,
                                             unsigned bar, unsigned mma) {
  bool const deep = mma > 0 && bar > mma;
  bool const mma_long = mma > 0 && mma >= bar;
  bool const ab =
      !mma_long && (unsigned long long)la > (unsigned long long)lb * 2ull;
  if (ab) {
    return deep ? 4 : 3;
  }
  return deep ? 2 : 1;
}

// One decision per co-resident worker. Host reads these after the launch.
__device__ int lin_adapt_eff[2];
__device__ unsigned lin_adapt_bar[2];
__device__ unsigned lin_adapt_mma[2];
__device__ unsigned lin_adapt_mid[2];
__device__ unsigned lin_adapt_last[2];

__device__ __forceinline__ unsigned long long ws_clock64() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory");
  return t;
}

// One record per (N pass, K tile). Passes 0..1 and tiles 0..15 only.
// Each field is written by a single designated thread; fields do not alias.
struct LinAbSample {
  unsigned loadA_issue;
  unsigned loadB_issue;
  unsigned cp_wait_a;
  unsigned cp_wait_b;
  unsigned wait_full;
  unsigned wait_empty;
  unsigned ldsmA;
  unsigned ldsmB;
  unsigned mma;
  unsigned tile;
  unsigned frag_spill;
  unsigned frag_fill;
};
__device__ LinAbSample *lin_ab_buf;

__device__ __forceinline__ int lin_ab_index(int pass, int tile) {
#if LIN_AB_MODE == 1
  if (lin_ab_buf != nullptr && pass >= 0 && pass < 2 && tile >= 0 &&
      tile < 16) {
    return pass * 16 + tile;
  }
#else
  (void)pass;
  (void)tile;
#endif
  return -1;
}

// Eight warps, two groups of four. Group 0 is warps 0..3, group 1 is warps
// 4..7. An op is assigned to a group; every warp in that group runs it.
//   LoadA, LoadB : the group's 128 threads copy one K tile into smem.
//   Ldsm*, Mma   : each of the four warps owns 16 output columns.
enum class LinOp : int { LoadA = 0, LoadB = 1, LdsmA = 2, LdsmB = 3, Mma = 4 };

// A key is 1 when group 0 produces for group 1, and 2 the other way.
// Same-group edges are -1 and carry no mbarrier. Smem edges that share a
// direction share one barrier: the load group arrives once and the ldsm
// group waits once. Fragment spills are signaled later in the iteration, so
// they live in a second barrier namespace and never reuse a smem barrier.
template <int Depth, int WA, int WB, int WLdA, int WLdB, int WMma>
struct LinearPlan {
  static constexpr int depth = Depth;
  static constexpr int w[5] = {WA, WB, WLdA, WLdB, WMma};
  static constexpr bool role_ok(int r) { return r == 0 || r == 1; }
  static_assert(Depth >= 1 && Depth <= 4, "pipeline depth is 1, 2, 3, or 4");
  static_assert(role_ok(WA) && role_ok(WB) && role_ok(WLdA) && role_ok(WLdB) &&
                    role_ok(WMma),
                "each op is assigned to warp group 0 or 1");

  static constexpr bool owns(int g, LinOp op) {
    return w[static_cast<int>(op)] == g;
  }
  static constexpr bool loads(int g) {
    return owns(g, LinOp::LoadA) || owns(g, LinOp::LoadB);
  }
  static constexpr int key_of(int src, int dst, bool cross) {
    return cross ? (src * 2 + dst) : -1;
  }
  static constexpr int key_a = key_of(WA, WLdA, WA != WLdA);
  static constexpr int key_b = key_of(WB, WLdB, WB != WLdB);
  static constexpr int key_fa = key_of(WLdA, WMma, WLdA != WMma);
  static constexpr int key_fb = key_of(WLdB, WMma, WLdB != WMma);
  static constexpr bool x_frag_a = WLdA != WMma;
  static constexpr bool x_frag_b = WLdB != WMma;

  static constexpr bool smem_has(int k) { return key_a == k || key_b == k; }
  static constexpr bool frag_has(int k) { return key_fa == k || key_fb == k; }
  static constexpr int n_smem = (smem_has(1) ? 1 : 0) + (smem_has(2) ? 1 : 0);
  static constexpr int n_frag = (frag_has(1) ? 1 : 0) + (frag_has(2) ? 1 : 0);
  static constexpr int gid_in(int k, bool has1) {
    if (k < 0) {
      return -1;
    }
    if (k == 1) {
      return 0;
    }
    return has1 ? 1 : 0;
  }
  static constexpr int gid_frag(int k) {
    int g = gid_in(k, frag_has(1));
    return g < 0 ? -1 : g + n_smem;
  }
  static constexpr int grp_a = gid_in(key_a, smem_has(1));
  static constexpr int grp_b = gid_in(key_b, smem_has(1));
  static constexpr int grp_fa = gid_frag(key_fa);
  static constexpr int grp_fb = gid_frag(key_fb);
  static constexpr int ngroups = n_smem + n_frag;
  static constexpr int nbars = ngroups * depth * 2;

  static constexpr int prod(int g, LinOp op, int grp) {
    return (owns(g, op) && grp >= 0) ? grp : -1;
  }
  static constexpr int smem_prod(int g) {
    int a = prod(g, LinOp::LoadA, grp_a);
    return a >= 0 ? a : prod(g, LinOp::LoadB, grp_b);
  }
  static constexpr int smem_cons(int g) {
    int a = prod(g, LinOp::LdsmA, grp_a);
    return a >= 0 ? a : prod(g, LinOp::LdsmB, grp_b);
  }
  static constexpr int frag_prod(int g) {
    int a = prod(g, LinOp::LdsmA, grp_fa);
    return a >= 0 ? a : prod(g, LinOp::LdsmB, grp_fb);
  }
  static constexpr int frag_cons(int g) {
    return owns(g, LinOp::Mma) ? (grp_fa >= 0 ? grp_fa : grp_fb) : -1;
  }
};

static_assert(LinearPlan<2, 1, 1, 0, 0, 0>::ngroups == 1, "default is one smem edge");
static_assert(LinearPlan<2, 1, 1, 0, 0, 0>::x_frag_a == false, "default keeps frags in regs");
static_assert(LinearPlan<2, 0, 1, 0, 1, 1>::x_frag_a == true, "cross-group ldsm spills A");
static_assert(LinearPlan<2, 0, 1, 1, 0, 0>::n_smem == 2, "opposite smem edges stay apart");
static_assert(LinearPlan<2, 1, 0, 0, 1, 0>::ngroups == 3, "frag barrier is not a smem barrier");
static_assert(LinearPlan<2, 1, 0, 0, 1, 0>::grp_a !=
                  LinearPlan<2, 1, 0, 0, 1, 0>::grp_fb,
              "LoadA and the B fragment use different barriers");

template <typename T, int BATCH_SIZE, typename Plan>
struct LinearSmem {
  static constexpr int TILE = LIN_K_TILE;
  static constexpr int N_PARALLEL = 64;
  static constexpr int SMEM_M = BATCH_SIZE < 16 ? 16 : BATCH_SIZE;
  static constexpr int P = Plan::depth;
  static constexpr int NUM_ITERS_K = TILE / 16;
  static constexpr int WARPS = 4;
  static constexpr int pad = (int)sizeof(T) * 64;
  static constexpr int a_bytes = (int)sizeof(T) * SMEM_M * P * TILE;
  static constexpr int b_bytes = (int)sizeof(T) * TILE * P * N_PARALLEL;
  static constexpr int c_bytes = (int)sizeof(T) * BATCH_SIZE * N_PARALLEL;
  static constexpr int tile_bytes = pad + a_bytes + b_bytes + c_bytes;
  static constexpr int align8(int x) { return (x + 7) & ~7; }
  static constexpr int a_off = pad;
  static constexpr int b_off = pad + a_bytes;
  static constexpr int c_off = b_off + b_bytes;
  static constexpr int mbar_off = align8(tile_bytes);
  static constexpr int mbar_bytes = Plan::nbars * (int)sizeof(uint64_t);
  static constexpr int frag_a_off = mbar_off + mbar_bytes;
#if defined(LIN_AB_NO_SPILL) && LIN_AB_NO_SPILL
  static constexpr int frag_a_bytes = 0;
#else
  static constexpr int frag_stages = LIN_AB_FRAG_ONE ? 1 : P;
  static constexpr int frag_a_bytes =
      Plan::x_frag_a ? frag_stages * 32 * NUM_ITERS_K * 4 * (int)sizeof(uint32_t)
                     : 0;
#endif
  static constexpr int frag_b_off = frag_a_off + frag_a_bytes;
  static constexpr int frag_b_bytes =
      Plan::x_frag_b ? P * WARPS * 32 * NUM_ITERS_K * 4 * (int)sizeof(uint32_t)
                     : 0;
  // +8 covers a runtime alignment bump of the mbarrier pointer.
  static constexpr int bytes = frag_b_off + frag_b_bytes + 8;
};

// One warp group's K loop. Lambdas are the op effects. Barriers and fragment
// spills are inserted from LinearPlan, not written inside the lambdas.
template <int Group, int BATCH_SIZE, typename Plan, typename T, bool Aware = false,
          int StageLock = 0,
          typename InD,
          typename WD, typename OD, typename InS, typename WS, typename OS>
__device__ __forceinline__ void linear_group_loop(
    int lane, int local_warp, int local_tid, int K, int n_lo, int n_cols,
    int n_base, bool active, int num_active_tokens, InD input_dmem,
    WD weight_dmem, OD output_dmem, InS input_smem, WS weight_smem,
    OS output_smem, uint64_t *mbars, uint32_t *frag_a, uint32_t *frag_b,
    int *bar_slot, int pass, int *cold_slot, int *pipe_slot) {
  (void)cold_slot;
  (void)pipe_slot;
  constexpr int CHUNK = 16 / sizeof(T);
  constexpr int TILE = LIN_K_TILE;
  constexpr int LOG_TILE = log2_constexpr(TILE);
  constexpr int LOG_CHUNK = log2_constexpr(CHUNK);
  constexpr int CHUNKS_PER_ROW_A = TILE / CHUNK;
  constexpr int CHUNKS_PER_COL_B = TILE / CHUNK;
  constexpr int NUM_CHUNKS_A = BATCH_SIZE * CHUNKS_PER_ROW_A;
  constexpr int NUM_ITERS_K = TILE / 16;
  constexpr int N_ATOM = 16;
  constexpr int N_PARALLEL = 64;
  constexpr int N_TILES = N_ATOM / 16;
  constexpr int GROUP_THREADS = 128;
  constexpr int CHUNKS_PER_ROW_C = N_ATOM / CHUNK;
  constexpr int NUM_CHUNKS_WARP_C = BATCH_SIZE * CHUNKS_PER_ROW_C;
  constexpr int D = Plan::depth;
  constexpr bool kMath = Plan::owns(Group, LinOp::Mma);
  // cp.async.wait is per thread. When this group both writes and reads a
  // tile, the four warps need their own barrier before ldmatrix. Named bars
  // 14 and 15 sit above the pass join.
  constexpr bool kCpSync =
      (Plan::owns(Group, LinOp::LoadA) && Plan::owns(Group, LinOp::LdsmA)) ||
      (Plan::owns(Group, LinOp::LoadB) && Plan::owns(Group, LinOp::LdsmB));
  // Barriers 14 and 15 belong to a lone worker. A second worker in the same
  // CTA also needs a pair, taken from the slice bar_base already reserves.
  int const kCpBar = (MPK_GROUPS_PER_CTA <= 1)
                         ? (14 + Group)
                         : (1 + MPK_GROUPS_PER_CTA +
                            mpk_group_id() * (MPK_GROUPS_PER_CTA >= 3 ? 4 : 5) +
                            Group);
#if LIN_PF_W4
  if constexpr (Group == 1) {
    for (int tile = 0; tile < K; ++tile) {
      int const src_k = tile << LOG_TILE;
      for (int c = local_tid; c < NUM_CHUNKS_A; c += GROUP_THREADS) {
        int const row = c / CHUNKS_PER_ROW_A;
        int const col = (c % CHUNKS_PER_ROW_A) << LOG_CHUNK;
        T const *p = input_dmem(row, col + src_k);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
      }
      int const nchunks_b = n_cols * CHUNKS_PER_COL_B;
      for (int c = local_tid; c < nchunks_b; c += GROUP_THREADS) {
        int const col = c / CHUNKS_PER_COL_B;
        int const row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
        T const *p = weight_dmem(row + src_k, col + n_lo);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
      }
    }
    return;
  }
#endif
  auto cp_sync = [&]() {
    if constexpr (kCpSync) {
      asm volatile("bar.sync %0, %1;" ::"r"(kCpBar), "r"(GROUP_THREADS)
                   : "memory");
    }
  };
  int const n_off = local_warp * N_ATOM;
  int const num_chunks_b = n_cols * CHUNKS_PER_COL_B;

  // Accumulator lives in every group. Fragment buffers are declared on the
  // path that reads them, so a same-group math warp keeps two k16 tiles
  // instead of the whole K tile.
  float s_frag[N_TILES][8] = {};

#if LIN_FAST_ADAPT
  // StageLock 1 keeps one in-flight tile inside a depth-2 allocation, so the
  // first task matches the locked depth-1 pipe without a runtime divisor.
  constexpr int stage_mod = (StageLock == 1) ? 1 : D;
#elif LIN_PIPE_ADAPT || LIN_RT_CHART || LIN_RT_LOCK
  int stage_mod = D;
#else
  constexpr int stage_mod = D;
#endif
#if LIN_RT_CHART
  // Slot 1 is this same loop with one stage. Slot 2 is the same loop with
  // the next copy overlapped under the current MMA.
  auto apply_chart_depth = [&]() {
    if (pipe_slot != nullptr && pipe_slot[0] >= 1 && pipe_slot[0] <= D) {
      stage_mod = pipe_slot[0];
    } else {
      stage_mod = 1;
    }
  };
#endif

  auto load_a = [&](int tile) {
    int stage = tile % stage_mod;
    int src_k = tile << LOG_TILE;
#pragma unroll
    for (int c = local_tid; c < NUM_CHUNKS_A; c += GROUP_THREADS) {
      int row = c / CHUNKS_PER_ROW_A;
      int col = (c % CHUNKS_PER_ROW_A) << LOG_CHUNK;
      load_smem_linear_a(input_smem(row, col, stage), input_dmem(row, col + src_k));
    }
  };
  auto load_b = [&](int tile) {
    int stage = tile % stage_mod;
    int src_k = tile << LOG_TILE;
    if (n_cols == N_PARALLEL) {
      constexpr int kFull = N_PARALLEL * (TILE / CHUNK);
#pragma unroll
      for (int chunk = 0; chunk < kFull / GROUP_THREADS; ++chunk) {
        int c = local_tid + chunk * GROUP_THREADS;
        int col = c / CHUNKS_PER_COL_B;
        int row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
        load_smem_linear_b(weight_smem(row, col, stage),
                  weight_dmem(row + src_k, col + n_lo));
      }
    } else {
      for (int c = local_tid; c < num_chunks_b; c += GROUP_THREADS) {
        int col = c / CHUNKS_PER_COL_B;
        int row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
        load_smem_linear_b(weight_smem(row, col, stage),
                  weight_dmem(row + src_k, col + n_lo));
      }
    }
  };
#if LIN_A_PREFETCH || LIN_PF_ADAPT
  // Same chunks this thread will copy, LIN_PREFETCH_DIST K tiles ahead.
  auto prefetch_a = [&](int tile) {
    if (tile >= K) {
      return;
    }
    int src_k = tile << LOG_TILE;
    for (int c = local_tid; c < NUM_CHUNKS_A; c += GROUP_THREADS) {
      int row = c / CHUNKS_PER_ROW_A;
      int col = (c % CHUNKS_PER_ROW_A) << LOG_CHUNK;
      T const *p = input_dmem(row, col + src_k);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
    }
  };
#endif
  auto issue = [&](int tile) {
#if LIN_AB_MODE == 1
    int ix = local_tid == 0 ? lin_ab_index(pass, tile) : -1;
    unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
    // Optional: a group that owns both loads finishes A before issuing B.
    // The two asymmetric copies then add on that group's critical path
    // instead of sharing one cp.async pipeline. Off unless S1_SERIAL=1.
#if defined(S1_SERIAL) && S1_SERIAL
    if constexpr (Plan::owns(Group, LinOp::LoadA) &&
                  Plan::owns(Group, LinOp::LoadB)) {
      load_a(tile);
      cp_async_fence();
      cp_async_wait<0>();
      cp_sync();
      load_b(tile);
      cp_async_fence();
      return;
    }
#endif
#if LIN_PF_ROLES
    if constexpr (Plan::owns(Group, LinOp::LoadA) &&
                  Plan::owns(Group, LinOp::LoadB)) {
      int const stage = tile % stage_mod;
      int const src_k = tile << LOG_TILE;
      if (local_warp <= 1) {
        int const nchunks = (n_cols == N_PARALLEL)
                                ? (N_PARALLEL * (TILE / CHUNK))
                                : num_chunks_b;
        for (int c = local_tid; c < nchunks; c += 64) {
          int col = c / CHUNKS_PER_COL_B;
          int row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
          load_smem_linear_b(weight_smem(row, col, stage),
                             weight_dmem(row + src_k, col + n_lo));
        }
      } else if (local_warp == 2) {
        for (int c = lane; c < NUM_CHUNKS_A; c += 32) {
          int row = c / CHUNKS_PER_ROW_A;
          int col = (c % CHUNKS_PER_ROW_A) << LOG_CHUNK;
          load_smem_linear_a(input_smem(row, col, stage),
                             input_dmem(row, col + src_k));
        }
      } else if (tile + LIN_PREFETCH_DIST < K) {
        int const psrc = (tile + LIN_PREFETCH_DIST) << LOG_TILE;
        for (int c = lane; c < NUM_CHUNKS_A; c += 32) {
          int row = c / CHUNKS_PER_ROW_A;
          int col = (c % CHUNKS_PER_ROW_A) << LOG_CHUNK;
          T const *p = input_dmem(row, col + psrc);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
        }
      }
      cp_async_fence();
      return;
    }
#endif
#if LIN_PF_ADAPT
    if constexpr (Plan::owns(Group, LinOp::LoadA) &&
                  Plan::owns(Group, LinOp::LoadB)) {
      int const mode = pipe_slot != nullptr ? pipe_slot[0] : 1;
      int const stage = tile % stage_mod;
      int const src_k = tile << LOG_TILE;
      if (mode == 3) {
        load_b(tile);
        cp_async_fence();
        return;
      }
      if (mode == 1 || mode == 4) {
        load_a(tile);
        load_b(tile);
        cp_async_fence();
        return;
      }
      if (mode == 2) {
        if (local_warp <= 1) {
          int const nchunks = (n_cols == N_PARALLEL)
                                  ? (N_PARALLEL * (TILE / CHUNK))
                                  : num_chunks_b;
          for (int c = local_tid; c < nchunks; c += 64) {
            int col = c / CHUNKS_PER_COL_B;
            int row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
            load_smem_linear_b(weight_smem(row, col, stage),
                               weight_dmem(row + src_k, col + n_lo));
          }
        } else if (local_warp == 2) {
          for (int c = lane; c < NUM_CHUNKS_A; c += 32) {
            int row = c / CHUNKS_PER_ROW_A;
            int col = (c % CHUNKS_PER_ROW_A) << LOG_CHUNK;
            load_smem_linear_a(input_smem(row, col, stage),
                               input_dmem(row, col + src_k));
          }
        } else if (tile + LIN_PREFETCH_DIST < K) {
          int const psrc = (tile + LIN_PREFETCH_DIST) << LOG_TILE;
          for (int c = lane; c < NUM_CHUNKS_A; c += 32) {
            int row = c / CHUNKS_PER_ROW_A;
            int col = (c % CHUNKS_PER_ROW_A) << LOG_CHUNK;
            T const *p = input_dmem(row, col + psrc);
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
          }
        }
        cp_async_fence();
        return;
      }
      prefetch_a(tile + LIN_PREFETCH_DIST);
      bool const lat_rec = mode == 0 && pass == 0 && tile < 32 &&
                           blockIdx.x == 0 && mpk_group_id() == 0 &&
                           local_tid == 0;
      if (lat_rec) {
        unsigned long long t0 = ws_clock64();
        load_a(tile);
        cp_async_fence();
        cp_async_wait<0>();
        lin_rt_a_seq[tile] = (unsigned)(ws_clock64() - t0);
        t0 = ws_clock64();
        load_b(tile);
        cp_async_fence();
        cp_async_wait<0>();
        lin_rt_b_seq[tile] = (unsigned)(ws_clock64() - t0);
        lin_rt_seq_n = tile + 1;
        return;
      }
      load_a(tile);
      load_b(tile);
      cp_async_fence();
      return;
    }
#endif
#if LIN_RT_CHART
    bool const rt_rec =
        pass == 0 && tile < 32 && blockIdx.x == 0 && mpk_group_id() == 0 &&
        local_tid == 0 &&
        (Plan::owns(Group, LinOp::LoadA) || Plan::owns(Group, LinOp::LoadB));
    unsigned long long rt_t = rt_rec ? ws_clock64() : 0;
#endif
#if LIN_A_PREFETCH
    if constexpr (Plan::owns(Group, LinOp::LoadA)) {
      prefetch_a(tile + LIN_PREFETCH_DIST);
    }
#endif
#if LIN_LOAD_LAT
    // Completion, not issue launch. This thread waits for its own A copies,
    // then its own B copies. The other threads still overlap the two.
    bool const lat_rec =
        pass == 0 && tile < 32 && blockIdx.x == 0 && mpk_group_id() == 0 &&
        local_tid == 0 && Plan::owns(Group, LinOp::LoadA) &&
        Plan::owns(Group, LinOp::LoadB);
    if (lat_rec) {
      unsigned long long t0 = ws_clock64();
      load_a(tile);
      cp_async_fence();
      cp_async_wait<0>();
      lin_rt_a_seq[tile] = (unsigned)(ws_clock64() - t0);
      t0 = ws_clock64();
      load_b(tile);
      cp_async_fence();
      cp_async_wait<0>();
      lin_rt_b_seq[tile] = (unsigned)(ws_clock64() - t0);
      lin_rt_seq_n = tile + 1;
      return;
    }
#endif
#if LIN_FAST_ADAPT
    // Issue time of this thread's own copies, not the consumer stall.
    // The profile task is Load/Compute, so one group owns both loads.
    bool const fast_issue =
        StageLock == 1 && pass == 0 && tile == 0 && (int)blockIdx.x == 0 &&
        local_tid == 0 && Plan::owns(Group, LinOp::LoadA) &&
        Plan::owns(Group, LinOp::LoadB) &&
        *((volatile int *)&lin_fast_mode) == 0;
    unsigned long long fast_issue_t = 0;
    if constexpr (StageLock == 1) {
      if (fast_issue) {
        fast_issue_t = ws_clock64();
      }
    }
#endif
    if constexpr (Plan::owns(Group, LinOp::LoadA)) {
      load_a(tile);
    }
#if LIN_FAST_ADAPT
    if constexpr (StageLock == 1) {
      if (fast_issue) {
        lin_fast_la = (unsigned)(ws_clock64() - fast_issue_t);
        fast_issue_t = ws_clock64();
      }
    }
#endif
#if LIN_RT_CHART
    unsigned rt_a = rt_rec ? (unsigned)(ws_clock64() - rt_t) : 0;
    if (rt_rec) {
      rt_t = ws_clock64();
    }
#endif
#if LIN_AB_MODE == 1
    if (ix >= 0 && Plan::owns(Group, LinOp::LoadA)) {
      unsigned long long t1 = ws_clock64();
      lin_ab_buf[ix].loadA_issue = (unsigned)(t1 - t0);
      t0 = t1;
    }
#endif
    if constexpr (Plan::owns(Group, LinOp::LoadB)) {
      load_b(tile);
    }
#if LIN_FAST_ADAPT
    if constexpr (StageLock == 1) {
      if (fast_issue) {
        lin_fast_lb = (unsigned)(ws_clock64() - fast_issue_t);
        __threadfence();
      }
    }
#endif
#if LIN_RT_CHART
    if (rt_rec) {
      lin_rt_a_seq[tile] = rt_a;
      lin_rt_b_seq[tile] = (unsigned)(ws_clock64() - rt_t);
    }
#endif
#if LIN_AB_MODE == 1
    if (ix >= 0 && Plan::owns(Group, LinOp::LoadB)) {
      lin_ab_buf[ix].loadB_issue = (unsigned)(ws_clock64() - t0);
    }
#endif
    cp_async_fence();
  };
  auto wait_full = [&](int grp, int tile, bool time_it) {
    int stage = tile % stage_mod;
    int parity = (tile / stage_mod) & 1;
    uint64_t *bar = lin_bar(mbars, D, grp, stage, 0);
#if LIN_AB_MODE == 1
    int ix = (kMath && local_warp == 0 && lane == 0) ? lin_ab_index(pass, tile)
                                                     : -1;
    unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
    if (time_it) {
      unsigned long long t0w = ws_clock64();
      lin_mbar_wait(bar, parity);
      unsigned long long t1 = ws_clock64();
      int i = *bar_slot;
      ws_bar_cyc[i] = (unsigned)(t1 - t0w);
      *bar_slot = i + 1;
    } else {
      lin_mbar_wait(bar, parity);
    }
#if LIN_AB_MODE == 1
    if (ix >= 0) {
      lin_ab_buf[ix].wait_full = (unsigned)(ws_clock64() - t0);
    }
#endif
  };
  auto arrive_full = [&](int grp, int tile) {
    __threadfence_block();
    lin_mbar_arrive(lin_bar(mbars, D, grp, tile % stage_mod, 0));
  };
  auto arrive_empty = [&](int grp, int tile) {
    lin_mbar_arrive(lin_bar(mbars, D, grp, tile % stage_mod, 1));
  };
  auto wait_reuse = [&](int grp, int tile) {
    int parity = ((tile / stage_mod) - 1) & 1;
#if LIN_AB_MODE == 1
    int ix = local_tid == 0 ? lin_ab_index(pass, tile) : -1;
    unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
    lin_mbar_wait(lin_bar(mbars, D, grp, tile % stage_mod, 1), parity);
#if LIN_AB_MODE == 1
    if (ix >= 0) {
      lin_ab_buf[ix].wait_empty = (unsigned)(ws_clock64() - t0);
    }
#endif
  };

  // Same-group ldmatrix+MMA keeps two k16 fragments and overlaps
  // ldmatrix(k+1) with mma(k). When this group also owns the loads and the
  // pipeline is at least two stages deep, the next global tile is issued at
  // k==0 and completed on the last k, so the copy sits under the MMA.
  constexpr bool kPipe =
      Plan::owns(Group, LinOp::LdsmA) && Plan::owns(Group, LinOp::LdsmB) &&
      Plan::owns(Group, LinOp::Mma) && !Plan::x_frag_a && !Plan::x_frag_b;
  // A/B split: group 0 owns LoadA+LdsmA and spills A, group 1 owns
  // LoadB+LdsmB+MMA. Each side pipelines its own global tile under the
  // k loop, and the math side overlaps ldmatrix(k+1) with mma(k).
  constexpr bool kAb =
      Plan::x_frag_a && !Plan::x_frag_b &&
      ((Plan::owns(Group, LinOp::LoadA) && Plan::owns(Group, LinOp::LdsmA) &&
        !Plan::owns(Group, LinOp::Mma)) ||
       (Plan::owns(Group, LinOp::LoadB) && Plan::owns(Group, LinOp::LdsmB) &&
        Plan::owns(Group, LinOp::Mma) && !Plan::owns(Group, LinOp::LdsmA)));

  if constexpr (kPipe) {
    uint32_t a_pipe[2][4];
    uint32_t b_pipe[2][4];
#if LIN_AB_MODE == 1
    unsigned prof_ldsm_a = 0, prof_ldsm_b = 0, prof_mma = 0;
#endif
    auto ldsm_k = [&](int stage, int k, int buf) {
      int const m_row = lane & 0xF;
      int const a_col_lane = (lane >> 4) << 3;
      int const m_col = (k << 4) + a_col_lane;
#if LIN_AB_MODE == 1
      bool rec = local_warp == 0 && lane == 0;
      unsigned long long t0 = rec ? ws_clock64() : 0;
#endif
      ldsm(input_smem(m_row, m_col, stage), a_pipe[buf]);
#if LIN_AB_MODE == 1
      if (rec) {
        prof_ldsm_a += (unsigned)(ws_clock64() - t0);
        t0 = ws_clock64();
      }
#endif
      int const n_row_lane = ((lane & 0xF) >> 3) << 3;
      int const b_col_lane = a_col_lane + (lane & 0x7);
      int const n_row = (k << 4) + n_row_lane;
      int const n_col = n_off + b_col_lane;
      ldsm(weight_smem(n_row, n_col, stage), b_pipe[buf]);
#if LIN_AB_MODE == 1
      if (rec) {
        prof_ldsm_b += (unsigned)(ws_clock64() - t0);
      }
#endif
    };
    auto mma_buf = [&](int buf) {
#if LIN_AB_MODE == 1
      bool rec = local_warp == 0 && lane == 0;
      unsigned long long t0 = rec ? ws_clock64() : 0;
#endif
      mma_m16n16k16_bf16bf16bf32(s_frag[0], a_pipe[buf], b_pipe[buf],
                                 s_frag[0]);
#if LIN_AB_MODE == 1
      if (rec) {
        prof_mma += (unsigned)(ws_clock64() - t0);
      }
#endif
    };
    auto mma_tile = [&](int stage, int tile_i) {
      if (!active) {
        return;
      }
#if LIN_AB_MODE == 1
      prof_ldsm_a = prof_ldsm_b = prof_mma = 0;
#endif
      ldsm_k(stage, 0, 0);
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K - 1; ++k) {
        ldsm_k(stage, k + 1, (k + 1) & 1);
        mma_buf(k & 1);
      }
      mma_buf((NUM_ITERS_K - 1) & 1);
#if LIN_AB_MODE == 1
      int ix = (local_warp == 0 && lane == 0) ? lin_ab_index(pass, tile_i) : -1;
      if (ix >= 0) {
        lin_ab_buf[ix].ldsmA = prof_ldsm_a;
        lin_ab_buf[ix].ldsmB = prof_ldsm_b;
        lin_ab_buf[ix].mma = prof_mma;
      }
#endif
    };

    if constexpr (Plan::smem_cons(Group) < 0) {
      if constexpr (D == 1) {
        // One stage: the next tile cannot be written until this tile's
        // ldmatrix calls have finished.
        if (K > 0) {
          issue(0);
          cp_async_wait<0>();
          cp_sync();
        }
        for (int n = 0; n < K; ++n) {
          mma_tile(0, n);
          if (n + 1 < K) {
            // Every warp finishes ldmatrix before the only stage is reused.
            cp_sync();
            issue(n + 1);
            cp_async_wait<0>();
            cp_sync();
          }
        }
      } else if (K < 2) {
        if (K == 1) {
          issue(0);
          cp_async_wait<0>();
          cp_sync();
          mma_tile(0, 0);
        }
      } else {
        int const eff = K < D ? K : D;
        int const warmup = eff - 1;
        for (int t = 0; t < warmup; ++t) {
          issue(t);
        }
        if (eff >= 3) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        cp_sync();
        if (active) {
          ldsm_k(0, 0, 0);
        }
#pragma unroll 1
        for (int n = 0; n < K; ++n) {
#pragma unroll
          for (int k = 0; k < NUM_ITERS_K; ++k) {
            int const k_next = (k + 1) % NUM_ITERS_K;
            if (k == 0) {
              int const next = n + eff - 1;
              if (next < K) {
                issue(next);
              } else {
                cp_async_fence();
              }
            }
            if (k == NUM_ITERS_K - 1) {
              if (eff >= 3 && (K - n) > 2) {
                cp_async_wait<1>();
              } else {
                cp_async_wait<0>();
              }
              cp_sync();
            }
            if (active) {
              int const stage =
                  (k == NUM_ITERS_K - 1) ? ((n + 1) % eff) : (n % eff);
              ldsm_k(stage, k_next, (k + 1) & 1);
              mma_buf(k & 1);
            }
          }
        }
      }
    } else {
#if LIN_PIPE_ADAPT
      if (pass == 0) {
        stage_mod = 1;
      } else if (pipe_slot != nullptr && pipe_slot[0] >= 1 &&
                 pipe_slot[0] <= D) {
        stage_mod = pipe_slot[0];
      } else {
        stage_mod = 1;
      }
#endif
#if LIN_RT_LOCK
      stage_mod = 1;
#elif LIN_RT_CHART
      apply_chart_depth();
#endif
      int issued = 0;
#if LIN_PF_ADAPT
      // Mode 3: this math group copies A. The load group copies only B.
      // Prologue tiles are waited here. Later tiles stay in flight across
      // one MMA, then the oldest group is retired before ldmatrix.
      bool const math_a = kMath && pipe_slot != nullptr && pipe_slot[0] == 3;
      int a_pending = 0;
      int const a_lead = stage_mod < K ? stage_mod : K;
      auto math_a_bar = [&]() {
        asm volatile("bar.sync %0, %1;" ::"r"(kCpBar), "r"(GROUP_THREADS)
                     : "memory");
      };
      if (math_a && a_lead > 0) {
        for (int t = 0; t < a_lead; ++t) {
          load_a(t);
          cp_async_fence();
        }
        cp_async_wait<0>();
        math_a_bar();
      }
#endif
      unsigned prof_bar = 0, prof_mma = 0, prof_last = 0, prof_mid = ~0u;
      int mid_n = 0;
      int const sample_lo = K >= 8 ? 4 : 1;
      int const sample_hi = K >= 8 ? 8 : K;
      if constexpr (Plan::loads(Group)) {
        int prologue = stage_mod < K ? stage_mod : K;
        for (; issued < prologue; ++issued) {
          issue(issued);
        }
        if (issued > stage_mod - 1) {
          LIN_CP_KEEP(stage_mod - 1);
        } else if (issued > 0) {
          cp_async_wait<0>();
        }
        cp_sync();
      }
      for (int n = 0; n < K; ++n) {
#if LIN_AB_MODE == 1
        unsigned long long tile_t0 = 0;
        int tile_ix = (kMath && local_warp == 0 && lane == 0)
                          ? lin_ab_index(pass, n)
                          : -1;
        if (tile_ix >= 0) {
          tile_t0 = ws_clock64();
        }
#endif
        if constexpr (Plan::smem_prod(Group) >= 0) {
          arrive_full(Plan::smem_prod(Group), n);
        }
#if LIN_PIPE_ADAPT
        bool const sample_pipe = kMath && local_warp == 0 && lane == 0 &&
                                 pass == 0 && n >= sample_lo && n < sample_hi;
        bool const sample_last = kMath && local_warp == 0 && lane == 0 &&
                                 pass == 0 && n == K - 1;
#else
        bool const sample_pipe = false;
        bool const sample_last = false;
        (void)sample_lo;
        (void)sample_hi;
#endif
#if LIN_RT_CHART
        bool const rt_rec = pass == 0 && n < 32 && stage_mod == 1 &&
                            blockIdx.x == 0 && mpk_group_id() == 0 &&
                            local_tid == 0;
        unsigned long long rt_t0 = 0;
        unsigned rt_bar = 0;
#endif
#if LIN_FAST_ADAPT
        unsigned long long fast_t0 = 0;
        unsigned fast_bar = 0;
        bool const fast_rec =
            StageLock == 1 && pass == 0 && n == 0 && (int)blockIdx.x == 0 &&
            mpk_group_id() == 0 && local_tid == 0 &&
            Plan::smem_cons(Group) >= 0 &&
            *((volatile int *)&lin_fast_mode) == 0;
#endif
        if constexpr (Plan::smem_cons(Group) >= 0) {
#if LIN_AB_MODE == 2
          bool time_it = kMath && local_warp == 0 && lane == 0 &&
                         *bar_slot < 256 && mpk_group_id() == 0;
#else
          bool time_it = false;
#endif
          unsigned long long bar_t0 =
              (sample_pipe || sample_last) ? ws_clock64() : 0;
#if LIN_RT_CHART
          if (rt_rec) {
            rt_t0 = ws_clock64();
          }
#endif
#if LIN_FAST_ADAPT
          if constexpr (StageLock == 1) {
            if (fast_rec) {
              fast_t0 = ws_clock64();
            }
          }
#endif
          wait_full(Plan::smem_cons(Group), n, time_it);
#if LIN_PF_ADAPT
          if (math_a && n >= a_lead) {
            cp_async_wait<0>();
            __threadfence_block();
            math_a_bar();
            a_pending = 0;
          }
#endif
#if LIN_RT_CHART
          if (rt_rec) {
            rt_bar = (unsigned)(ws_clock64() - rt_t0);
          }
#endif
#if LIN_FAST_ADAPT
          if constexpr (StageLock == 1) {
            if (fast_rec) {
              fast_bar = (unsigned)(ws_clock64() - fast_t0);
              fast_t0 = ws_clock64();
            }
          }
#endif
          if (sample_pipe || sample_last) {
            unsigned dt = (unsigned)(ws_clock64() - bar_t0);
            if (sample_pipe) {
              prof_bar += dt;
              if (dt < prof_mid) {
                prof_mid = dt;
              }
              ++mid_n;
            }
            if (sample_last) {
              prof_last = dt;
            }
          }
        }
        unsigned long long mma_t0 = 0;
#if LIN_AB_MODE == 2
        bool time_mma = kMath && local_warp == 0 && lane == 0 &&
                        *bar_slot > 0 && mpk_group_id() == 0;
        if (time_mma) {
          mma_t0 = ws_clock64();
        }
#else
        bool time_mma = false;
#endif
        unsigned long long pipe_mma_t0 = sample_pipe ? ws_clock64() : 0;
#if LIN_RT_CHART
        if (rt_rec) {
          rt_t0 = ws_clock64();
        }
#endif
        mma_tile(n % stage_mod, n);
        if (sample_pipe) {
          prof_mma += (unsigned)(ws_clock64() - pipe_mma_t0);
        }
#if LIN_RT_CHART
        if (rt_rec) {
          lin_rt_bar_seq[n] = rt_bar;
          lin_rt_mma_seq[n] = (unsigned)(ws_clock64() - rt_t0);
          lin_rt_seq_n = n + 1;
        }
#endif
#if LIN_FAST_ADAPT
        if constexpr (StageLock == 1) {
          if (fast_rec) {
            unsigned fast_mma = (unsigned)(ws_clock64() - fast_t0);
            unsigned la = *((volatile unsigned *)&lin_fast_la);
            unsigned lb = *((volatile unsigned *)&lin_fast_lb);
            int nxt = lin_fast_pick(la, lb, fast_bar, fast_mma);
            lin_fast_mode = nxt;
            __threadfence();
            printf("LIN_FAST from=0 to=%d la=%u lb=%u bar=%u mma=%u\n", nxt, la,
                   lb, fast_bar, fast_mma);
          }
        }
#endif
#if LIN_AB_MODE == 2
        if (time_mma) {
          int mi = *bar_slot - 1;
          if (mi < 256) {
            ws_mma_cyc[mi] = (unsigned)(ws_clock64() - mma_t0);
          }
        }
#endif
        // mbarrier.arrive is the join. Each thread arrives only after its
        // own ldmatrix, and the phase completes after every arrive, so a
        // named bar.sync in front of it only serializes the four math warps.
        if constexpr (Plan::smem_cons(Group) >= 0) {
          arrive_empty(Plan::smem_cons(Group), n);
#if LIN_PF_ADAPT
          if (math_a) {
            int const next_a = n + a_lead;
            if (next_a < K) {
              // Tile n+a_lead reuses this tile's stage. Every math warp has
              // to finish ldmatrix before any warp writes that stage.
              math_a_bar();
              load_a(next_a);
              cp_async_fence();
              a_pending += 1;
            }
          }
#endif
        }
#if LIN_AB_MODE == 1
        if (tile_ix >= 0) {
          lin_ab_buf[tile_ix].tile = (unsigned)(ws_clock64() - tile_t0);
        }
#endif
        if (n + 1 >= K) {
          break;
        }
        if constexpr (Plan::loads(Group)) {
          if (issued < K) {
            if constexpr (Plan::smem_prod(Group) >= 0) {
              if (issued >= stage_mod) {
                wait_reuse(Plan::smem_prod(Group), issued);
              }
            }
            issue(issued);
            ++issued;
            if (issued > stage_mod - 1) {
              LIN_CP_KEEP(stage_mod - 1);
            } else {
              cp_async_wait<0>();
            }
          } else {
            cp_async_wait<0>();
          }
          cp_sync();
        }
      }
#if LIN_PIPE_ADAPT
      if (kMath && local_warp == 0 && lane == 0 && pass == 0 &&
          pipe_slot != nullptr && mid_n > 0) {
        int const chosen =
            lin_pick_promote(prof_last, prof_mid, prof_bar, prof_mma, 1, D);
        pipe_slot[0] = chosen;
        pipe_slot[1] = (int)prof_bar;
        pipe_slot[2] = (int)prof_mma;
        pipe_slot[3] = (int)prof_last;
        int const slot = mpk_group_id();
        if (slot >= 0 && slot < 2) {
          lin_adapt_eff[slot] = chosen;
          lin_adapt_bar[slot] = prof_bar;
          lin_adapt_mma[slot] = prof_mma;
          lin_adapt_mid[slot] = prof_mid;
          lin_adapt_last[slot] = prof_last;
        }
        if (slot == 0) {
          lin_pipe_eff = chosen;
          lin_pipe_bar = prof_bar;
          lin_pipe_mma = prof_mma;
        }
      }
#endif
    }
  } else if constexpr (kAb) {
    constexpr bool kMathAb = Plan::owns(Group, LinOp::Mma);
    auto ab_wait = [&](int n_left) {
      if constexpr (D >= 3) {
        if (n_left > 2) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
      } else {
        cp_async_wait<0>();
        (void)n_left;
      }
    };
    auto ldsm_a_k = [&](int stage, int k, uint32_t *dst) {
      int const m_row = lane & 0xF;
      int const m_col = (k << 4) + ((lane >> 4) << 3);
      ldsm(input_smem(m_row, m_col, stage), dst);
    };
    auto ldsm_b_k = [&](int stage, int k, uint32_t *dst) {
      int const n_row = (k << 4) + (((lane & 0xF) >> 3) << 3);
      int const n_col = n_off + ((lane >> 4) << 3) + (lane & 0x7);
      ldsm(weight_smem(n_row, n_col, stage), dst);
    };
    auto spill_k = [&](int tile, int k, uint32_t *src) {
      int const frag_slot = LIN_AB_FRAG_ONE ? 0 : (tile % D);
      uint32_t *slot =
          frag_a + ((frag_slot * 32 + lane) * NUM_ITERS_K + k) * 4;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        slot[r] = src[r];
      }
    };
    auto fill_k = [&](int tile, int k, uint32_t *dst) {
      int const frag_slot = LIN_AB_FRAG_ONE ? 0 : (tile % D);
      uint32_t *slot =
          frag_a + ((frag_slot * 32 + lane) * NUM_ITERS_K + k) * 4;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        dst[r] = slot[r];
      }
    };

    if constexpr (D == 1 || false) {
      for (int n = 0; n < K; ++n) {
        if constexpr (!kMathAb) {
          issue(n);
          cp_async_wait<0>();
          cp_sync();
          if (n >= D) {
            wait_reuse(Plan::frag_prod(Group), n);
          }
          if (local_warp == 0) {
            uint32_t tmp[4];
#pragma unroll
            for (int k = 0; k < NUM_ITERS_K; ++k) {
              ldsm_a_k(0, k, tmp);
              spill_k(n, k, tmp);
            }
            __threadfence_block();
          }
          cp_sync();
          arrive_full(Plan::frag_prod(Group), n);
        } else {
          wait_full(Plan::frag_cons(Group), n, false);
          issue(n);
          cp_async_wait<0>();
          cp_sync();
          if (active) {
            uint32_t a_k[4], b_k[4];
#pragma unroll
            for (int k = 0; k < NUM_ITERS_K; ++k) {
              fill_k(n, k, a_k);
              ldsm_b_k(0, k, b_k);
              mma_m16n16k16_bf16bf16bf32(s_frag[0], a_k, b_k, s_frag[0]);
            }
          }
          cp_sync();
          arrive_empty(Plan::frag_cons(Group), n);
        }
      }
    } else if constexpr (LIN_AB_FRAG_ONE) {
      // Group 0 loads A and ldmatrix's it into one fragment slot. Group 1
      // loads B under its MMA, ldmatrix's B, and reads that fragment.
      auto load_b_chunk = [&](int tile, int chunk) {
        int stage = tile % D;
        int src_k = tile << LOG_TILE;
        int c = local_tid + chunk * GROUP_THREADS;
        int col = c / CHUNKS_PER_COL_B;
        int row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
        load_smem_linear(weight_smem(row, col, stage),
                         weight_dmem(row + src_k, col + n_lo));
      };
      if constexpr (!kMathAb) {
        for (int n = 0; n < K; ++n) {
          if (n > 0) {
            wait_reuse(Plan::frag_prod(Group), n + D - 1);
          }
          issue(n);
          cp_async_wait<0>();
          cp_sync();
          if (local_warp == 0) {
            uint32_t tmp[4];
#pragma unroll
            for (int k = 0; k < NUM_ITERS_K; ++k) {
              ldsm_a_k(n % D, k, tmp);
              spill_k(n, k, tmp);
            }
          }
          __threadfence_block();
          cp_sync();
          arrive_full(Plan::frag_prod(Group), n);
        }
      } else {
        if (K > 0) {
          issue(0);
          cp_async_wait<0>();
          cp_sync();
        }
        for (int n = 0; n < K; ++n) {
          wait_full(Plan::frag_cons(Group), n, false);
          uint32_t a_hold[NUM_ITERS_K][4];
#pragma unroll
          for (int k = 0; k < NUM_ITERS_K; ++k) {
            fill_k(n, k, a_hold[k]);
          }
          arrive_empty(Plan::frag_cons(Group), n);
          int const stage = n % D;
          uint32_t b_buf[2][4];
          if (active) {
            ldsm_b_k(stage, 0, b_buf[0]);
          }
#pragma unroll
          for (int k = 0; k < NUM_ITERS_K; ++k) {
            if (n + 1 < K && n_cols == N_PARALLEL) {
              load_b_chunk(n + 1, k);
            }
            if (active && k + 1 < NUM_ITERS_K) {
              ldsm_b_k(stage, k + 1, b_buf[(k + 1) & 1]);
            }
            if (active) {
              mma_m16n16k16_bf16bf16bf32(s_frag[0], a_hold[k], b_buf[k & 1],
                                         s_frag[0]);
            }
          }
          if (n + 1 < K) {
            if (n_cols != N_PARALLEL) {
              issue(n + 1);
            }
            cp_async_fence();
            cp_async_wait<0>();
            cp_sync();
          }
        }
      }
    } else {
      // A stays in the load smem. The math group ldmatrix's it directly, so
      // the fragment round trip is gone. B is issued on the math group and
      // overlaps that group's MMA; A is issued on the other group at the
      // same time, which is the whole point of the split.
      constexpr int kBChunks =
          (N_PARALLEL * (TILE / CHUNK)) / GROUP_THREADS;
      static_assert(kBChunks == NUM_ITERS_K, "one B chunk per k-step");
      auto load_b_chunk = [&](int tile, int chunk) {
        int stage = tile % D;
        int src_k = tile << LOG_TILE;
        int c = local_tid + chunk * GROUP_THREADS;
        int col = c / CHUNKS_PER_COL_B;
        int row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
        load_smem_linear(weight_smem(row, col, stage),
                  weight_dmem(row + src_k, col + n_lo));
      };
      auto math_tile = [&](int stage) {
        if (!active) {
          return;
        }
        uint32_t a_buf[2][4];
        uint32_t b_buf[2][4];
        ldsm_a_k(stage, 0, a_buf[0]);
        ldsm_b_k(stage, 0, b_buf[0]);
#pragma unroll
        for (int k = 0; k < NUM_ITERS_K; ++k) {
          if (k + 1 < NUM_ITERS_K) {
            ldsm_a_k(stage, k + 1, a_buf[(k + 1) & 1]);
            ldsm_b_k(stage, k + 1, b_buf[(k + 1) & 1]);
          }
          mma_m16n16k16_bf16bf16bf32(s_frag[0], a_buf[k & 1], b_buf[k & 1],
                                     s_frag[0]);
        }
      };
      auto prefetch_b = [&](int tile) {
#if LIN_B_PREFETCH
        if (tile < 0 || tile >= K || n_cols != N_PARALLEL) {
          return;
        }
        int const src_k = tile << LOG_TILE;
#pragma unroll
        for (int chunk = 0; chunk < kBChunks; ++chunk) {
          int const c = local_tid + chunk * GROUP_THREADS;
          int const col = c / CHUNKS_PER_COL_B;
          int const row = (c % CHUNKS_PER_COL_B) << LOG_CHUNK;
          T const *p = weight_dmem(row + src_k, col + n_lo);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
        }
#else
        (void)tile;
#endif
      };
      if constexpr (!kMathAb) {
        if (K >= 2 && D >= 2) {
          int const deep = K < D ? K : D;
          // Pass 0 runs at lead 1 so the consumer stall is visible. The
          // choice is a compile-time depth on every later pass.
          bool const adapt = K >= 4 && D >= 3 && pipe_slot != nullptr;
          auto produce = [&](auto tag) {
            constexpr int eff = decltype(tag)::value;
            int const warmup = eff - 1;
#if LIN_B_PREFETCH
            for (int t = 0; t < warmup + LIN_B_PREFETCH_DIST && t < K; ++t) {
              prefetch_b(t);
            }
#endif
            for (int t = 0; t < warmup; ++t) {
              issue(t);
            }
            if constexpr (eff >= 4) {
              cp_async_wait<2>();
            } else if constexpr (eff >= 3) {
              cp_async_wait<1>();
            } else {
              cp_async_wait<0>();
            }
            cp_sync();
#pragma unroll 1
            for (int n = 0; n < K; ++n) {
              if (n >= D) {
                wait_reuse(Plan::frag_prod(Group), n);
              }
#if LIN_B_PREFETCH
              prefetch_b(n + warmup + LIN_B_PREFETCH_DIST);
#endif
              arrive_full(Plan::frag_prod(Group), n);
              int const next = n + eff - 1;
              if (next >= D) {
                wait_reuse(Plan::frag_prod(Group), next);
              }
              if (next >= warmup && next < K) {
                issue(next);
              }
              if (n + 1 < K) {
                if constexpr (eff >= 4) {
                  if ((K - n) > 3) {
                    cp_async_wait<2>();
                  } else {
                    cp_async_wait<0>();
                  }
                } else if constexpr (eff >= 3) {
                  if ((K - n) > 2) {
                    cp_async_wait<1>();
                  } else {
                    cp_async_wait<0>();
                  }
                } else {
                  cp_async_wait<0>();
                }
                cp_sync();
              }
              if constexpr (eff == 2) {
                if (adapt && pass == 0 && n == 1) {
                  __syncthreads();
                }
              }
            }
          };
          if (adapt && (pass == 0 || pipe_slot[0] < 3)) {
            produce(LinEff<2>{});
          } else if (deep <= 2) {
            produce(LinEff<2>{});
          } else if constexpr (D >= 4) {
            if (deep >= 4) {
              produce(LinEff<4>{});
            } else {
              produce(LinEff<3>{});
            }
          } else if constexpr (D == 3) {
            produce(LinEff<3>{});
          } else {
            produce(LinEff<2>{});
          }
        } else {
#pragma unroll 1
          for (int n = 0; n < K; ++n) {
            if (n >= D) {
              wait_reuse(Plan::frag_prod(Group), n);
            }
            issue(n);
            cp_async_wait<0>();
            cp_sync();
            arrive_full(Plan::frag_prod(Group), n);
          }
        }
      } else if (K < 2) {
        if (K == 1) {
          issue(0);
          cp_async_wait<0>();
          cp_sync();
          wait_full(Plan::frag_cons(Group), 0, false);
          math_tile(0);
          cp_sync();
          arrive_empty(Plan::frag_cons(Group), 0);
        }
      } else {
        int const deep = K < D ? K : D;
        bool const adapt = K >= 4 && D >= 3 && pipe_slot != nullptr;
        auto consume = [&](auto tag) {
          constexpr int eff = decltype(tag)::value;
          int const warmup = eff - 1;
          for (int t = 0; t < warmup; ++t) {
            issue(t);
          }
          if constexpr (eff >= 4) {
            cp_async_wait<2>();
          } else if constexpr (eff >= 3) {
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
          cp_sync();
          unsigned bar_acc = 0, b_acc = 0, mma_acc = 0;
#pragma unroll 1
          for (int n = 0; n < K; ++n) {
            bool const rec = adapt && pass == 0 && n < 2 &&
                             local_warp == 0 && lane == 0 && eff == 2;
            unsigned long long t0 = rec ? ws_clock64() : 0;
            wait_full(Plan::frag_cons(Group), n, false);
            if (rec) {
              bar_acc += (unsigned)(ws_clock64() - t0);
            }
            int const next = n + eff - 1;
            bool prefetch =
                next >= warmup && next < K && n_cols == N_PARALLEL;
            int const stage = n % D;
            uint32_t a_buf[2][4];
            uint32_t b_buf[2][4];
            if (rec) {
              t0 = ws_clock64();
            }
            if (active) {
              ldsm_a_k(stage, 0, a_buf[0]);
              ldsm_b_k(stage, 0, b_buf[0]);
            }
#pragma unroll
            for (int k = 0; k < NUM_ITERS_K; ++k) {
              if (prefetch) {
                load_b_chunk(next, k);
              }
              if (active && k + 1 < NUM_ITERS_K) {
                ldsm_a_k(stage, k + 1, a_buf[(k + 1) & 1]);
                ldsm_b_k(stage, k + 1, b_buf[(k + 1) & 1]);
              }
              if (active) {
                mma_m16n16k16_bf16bf16bf32(s_frag[0], a_buf[k & 1],
                                           b_buf[k & 1], s_frag[0]);
              }
            }
            if (rec) {
              mma_acc += (unsigned)(ws_clock64() - t0);
            }
            if (prefetch) {
              cp_async_fence();
            } else if (next >= warmup && next < K) {
              issue(next);
            }
            cp_sync();
            if (n + 1 < K) {
              if (rec) {
                t0 = ws_clock64();
              }
              if constexpr (eff >= 4) {
                if ((K - n) > 3) {
                  cp_async_wait<2>();
                } else {
                  cp_async_wait<0>();
                }
              } else if constexpr (eff >= 3) {
                if ((K - n) > 2) {
                  cp_async_wait<1>();
                } else {
                  cp_async_wait<0>();
                }
              } else {
                cp_async_wait<0>();
              }
              cp_sync();
              if (rec) {
                b_acc += (unsigned)(ws_clock64() - t0);
              }
            }
            arrive_empty(Plan::frag_cons(Group), n);
            if constexpr (eff == 2) {
              if (adapt && pass == 0 && n == 1) {
                if (local_warp == 0 && lane == 0) {
                  int const chosen =
                      (bar_acc + b_acc) > mma_acc ? deep : 2;
                  pipe_slot[0] = chosen;
                  pipe_slot[1] = (int)bar_acc;
                  pipe_slot[2] = (int)b_acc;
                  pipe_slot[3] = (int)mma_acc;
                  lin_pipe_eff = chosen;
                  lin_pipe_bar = bar_acc;
                  lin_pipe_bwait = b_acc;
                  lin_pipe_mma = mma_acc;
                }
                __syncthreads();
              }
            }
          }
        };
        if (adapt && (pass == 0 || pipe_slot[0] < 3)) {
          consume(LinEff<2>{});
        } else if (deep <= 2) {
          consume(LinEff<2>{});
        } else if constexpr (D >= 4) {
          if (deep >= 4) {
            consume(LinEff<4>{});
          } else {
            consume(LinEff<3>{});
          }
        } else if constexpr (D == 3) {
          consume(LinEff<3>{});
        } else {
          consume(LinEff<2>{});
        }
      }
    }
  } else if constexpr (Plan::loads(Group) || Plan::owns(Group, LinOp::LdsmA) ||
                       Plan::owns(Group, LinOp::LdsmB) ||
                       Plan::owns(Group, LinOp::Mma)) {
    uint32_t a_frag[NUM_ITERS_K][4];
    uint32_t b_frag[N_TILES][NUM_ITERS_K][4];
    auto ldsm_a = [&](int tile) {
      int stage = tile % stage_mod;
      int const m_row = lane & 0xF;
      int const a_col_lane = (lane >> 4) << 3;
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K; k++) {
        int const m_col = (k << 4) + a_col_lane;
        ldsm(input_smem(m_row, m_col, stage), a_frag[k]);
      }
    };
    auto ldsm_b = [&](int tile) {
      int stage = tile % stage_mod;
      int const a_col_lane = (lane >> 4) << 3;
      int const n_row_lane = ((lane & 0xF) >> 3) << 3;
      int const b_col_lane = a_col_lane + (lane & 0x7);
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K; k++) {
        int const n_row = (k << 4) + n_row_lane;
#pragma unroll
        for (int ni = 0; ni < N_TILES; ni++) {
          int const n_col = n_off + (ni << 4) + b_col_lane;
          ldsm(weight_smem(n_row, n_col, stage), b_frag[ni][k]);
        }
      }
    };
    auto spill_a = [&](int tile) {
      int stage = tile % D;
      uint32_t *slot = frag_a + ((stage * 32 + lane) * NUM_ITERS_K) * 4;
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K; k++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          slot[k * 4 + r] = a_frag[k][r];
        }
      }
    };
    auto spill_b = [&](int tile) {
      int stage = tile % D;
      uint32_t *slot =
          frag_b + (((stage * 4 + local_warp) * 32 + lane) * NUM_ITERS_K) * 4;
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K; k++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          slot[k * 4 + r] = b_frag[0][k][r];
        }
      }
    };
    auto fill_a = [&](int tile) {
      int stage = tile % D;
      uint32_t *slot = frag_a + ((stage * 32 + lane) * NUM_ITERS_K) * 4;
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K; k++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          a_frag[k][r] = slot[k * 4 + r];
        }
      }
    };
    auto fill_b = [&](int tile) {
      int stage = tile % D;
      uint32_t *slot =
          frag_b + (((stage * 4 + local_warp) * 32 + lane) * NUM_ITERS_K) * 4;
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K; k++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          b_frag[0][k][r] = slot[k * 4 + r];
        }
      }
    };
    auto mma = [&]() {
#pragma unroll
      for (int k = 0; k < NUM_ITERS_K; k++) {
#pragma unroll
        for (int ni = 0; ni < N_TILES; ni++) {
          mma_m16n16k16_bf16bf16bf32(s_frag[ni], a_frag[k], b_frag[ni][k],
                                     s_frag[ni]);
        }
      }
    };

    auto cp_wait_at = [&](int nwait, int tile) {
#if LIN_AB_MODE == 1
      int ix = local_tid == 0 ? lin_ab_index(pass, tile) : -1;
      unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
      if (nwait == 0) {
        cp_async_wait<0>();
      } else {
#if LIN_PIPE_ADAPT
        lin_cp_keep(nwait);
#else
        cp_async_wait<D - 1>();
#endif
      }
#if LIN_AB_MODE == 1
      if (ix >= 0) {
        unsigned d = (unsigned)(ws_clock64() - t0);
        if constexpr (Plan::owns(Group, LinOp::LoadA)) {
          lin_ab_buf[ix].cp_wait_a = d;
        }
        if constexpr (Plan::owns(Group, LinOp::LoadB)) {
          lin_ab_buf[ix].cp_wait_b = d;
        }
      }
#endif
    };

#if LIN_PIPE_ADAPT
    if (pass == 0) {
      stage_mod = 1;
    } else if (pipe_slot != nullptr && pipe_slot[0] >= 1 &&
               pipe_slot[0] <= D) {
      stage_mod = pipe_slot[0];
    } else {
      stage_mod = 1;
    }
#endif
#if LIN_RT_LOCK
    stage_mod = 1;
#elif LIN_RT_CHART
    apply_chart_depth();
#endif
    int issued = 0;
    if constexpr (Plan::loads(Group)) {
      int prologue = stage_mod < K ? stage_mod : K;
      for (; issued < prologue; ++issued) {
        issue(issued);
      }
      if (issued > stage_mod - 1) {
        cp_wait_at(stage_mod - 1, 0);
      } else if (issued > 0) {
        cp_wait_at(0, 0);
      }
      cp_sync();
    }

    for (int n = 0; n < K; ++n) {
#if LIN_AB_MODE == 1
      unsigned long long tile_t0 = 0;
      int tile_ix =
          (kMath && local_warp == 0 && lane == 0) ? lin_ab_index(pass, n) : -1;
      if (tile_ix >= 0) {
        tile_t0 = ws_clock64();
      }
#endif
      if constexpr (Plan::smem_prod(Group) >= 0) {
        arrive_full(Plan::smem_prod(Group), n);
      }
      if constexpr (Plan::smem_cons(Group) >= 0) {
#if LIN_AB_MODE == 2
        bool time_it = kMath && local_warp == 0 && lane == 0 && *bar_slot < 256;
#else
        bool time_it = false;
#endif
        wait_full(Plan::smem_cons(Group), n, time_it);
      }
      if constexpr (Plan::owns(Group, LinOp::LdsmA)) {
        bool run_a = Plan::x_frag_a ? (local_warp == 0) : active;
        if (run_a) {
#if LIN_AB_MODE == 1
          int ix = (local_warp == 0 && lane == 0) ? lin_ab_index(pass, n) : -1;
          unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
          ldsm_a(n);
#if LIN_AB_MODE == 1
          if (ix >= 0) {
            lin_ab_buf[ix].ldsmA = (unsigned)(ws_clock64() - t0);
          }
#endif
        }
      }
      if constexpr (Plan::owns(Group, LinOp::LdsmB)) {
        bool col_live = (n_lo + n_off) < (n_lo + n_cols);
        bool run_b = Plan::x_frag_b ? col_live : active;
        if (run_b) {
#if LIN_AB_MODE == 1
          int ix = (local_warp == 0 && lane == 0) ? lin_ab_index(pass, n) : -1;
          unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
          ldsm_b(n);
#if LIN_AB_MODE == 1
          if (ix >= 0) {
            lin_ab_buf[ix].ldsmB = (unsigned)(ws_clock64() - t0);
          }
#endif
        }
      }
      if constexpr (Plan::frag_prod(Group) >= 0) {
        if (n >= stage_mod) {
          wait_reuse(Plan::frag_prod(Group), n);
        }
        bool stored = false;
        if constexpr (Plan::x_frag_a) {
          if (local_warp == 0) {
#if LIN_AB_MODE == 1
            int ix = lane == 0 ? lin_ab_index(pass, n) : -1;
            unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
            spill_a(n);
#if LIN_AB_MODE == 1
            if (ix >= 0) {
              lin_ab_buf[ix].frag_spill = (unsigned)(ws_clock64() - t0);
            }
#endif
            stored = true;
          }
        }
        if constexpr (Plan::x_frag_b) {
          if ((n_lo + n_off) < (n_lo + n_cols)) {
            spill_b(n);
            stored = true;
          }
        }
        if (stored) {
          __threadfence_block();
        }
        arrive_full(Plan::frag_prod(Group), n);
      }
      if constexpr (Plan::frag_cons(Group) >= 0) {
#if LIN_AB_MODE == 2
        bool time_it = kMath && local_warp == 0 && lane == 0 &&
                       *bar_slot < 256 && Plan::smem_cons(Group) < 0;
#else
        bool time_it = false;
#endif
        wait_full(Plan::frag_cons(Group), n, time_it);
        if (active) {
          if constexpr (Plan::x_frag_a) {
#if LIN_AB_MODE == 1
            int ix =
                (local_warp == 0 && lane == 0) ? lin_ab_index(pass, n) : -1;
            unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
            fill_a(n);
#if LIN_AB_MODE == 1
            if (ix >= 0) {
              lin_ab_buf[ix].frag_fill = (unsigned)(ws_clock64() - t0);
            }
#endif
          }
          if constexpr (Plan::x_frag_b) {
            fill_b(n);
          }
        }
      }
      if constexpr (kMath) {
        if (active) {
#if LIN_AB_MODE == 1
          int ix = (local_warp == 0 && lane == 0) ? lin_ab_index(pass, n) : -1;
          unsigned long long t0 = ix >= 0 ? ws_clock64() : 0;
#endif
          mma();
#if LIN_AB_MODE == 1
          if (ix >= 0) {
            lin_ab_buf[ix].mma = (unsigned)(ws_clock64() - t0);
          }
#endif
        }
      }
      if constexpr (Plan::smem_cons(Group) >= 0) {
        arrive_empty(Plan::smem_cons(Group), n);
      }
      if constexpr (Plan::frag_cons(Group) >= 0) {
        arrive_empty(Plan::frag_cons(Group), n);
      }
#if LIN_AB_MODE == 1
      if (tile_ix >= 0) {
        lin_ab_buf[tile_ix].tile = (unsigned)(ws_clock64() - tile_t0);
      }
#endif
      if (n + 1 >= K) {
        break;
      }
      if constexpr (Plan::loads(Group)) {
        if (issued < K) {
          if constexpr (Plan::smem_prod(Group) >= 0) {
            if (issued >= stage_mod) {
              wait_reuse(Plan::smem_prod(Group), issued);
            }
          }
          issue(issued);
          int const issued_tile = issued;
          ++issued;
          if (issued > stage_mod - 1) {
            cp_wait_at(stage_mod - 1, issued_tile);
          } else {
            cp_wait_at(0, issued_tile);
          }
        } else {
          cp_wait_at(0, n);
        }
        cp_sync();
      }
    }
  }

  if constexpr (kMath) {
    if (active) {
      int const n_tiles = N_ATOM / 16;
      for (int ni = 0; ni < n_tiles; ni++) {
        int col_base = n_off + (ni << 4);
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
          int row_in_warp = (lane >> 2) + ((i & 0x1) << 3);
          int col = col_base + ((lane & 0x3) << 1) + ((i >> 1) << 3);
          if (row_in_warp < num_active_tokens) {
            output_smem.at(row_in_warp, col) += bfloat16(s_frag[ni][(i << 1)]);
            output_smem.at(row_in_warp, col + 1) +=
                bfloat16(s_frag[ni][(i << 1) | 0x1]);
          }
        }
      }
      for (int c = lane; c < NUM_CHUNKS_WARP_C; c += 32) {
        int row = c / CHUNKS_PER_ROW_C;
        int src_col = n_off + ((c % CHUNKS_PER_ROW_C) << LOG_CHUNK);
        int dst_col = n_base + ((c % CHUNKS_PER_ROW_C) << LOG_CHUNK);
        *((__uint128_t *)((void *)&output_dmem.at(row, dst_col))) =
            *((__uint128_t *)((void *)&output_smem.at(row, src_col)));
      }
    }
  }
  (void)frag_a;
  (void)frag_b;
  (void)bar_slot;
}

template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int REDUCTION_SIZE,
          int O_STRIDE,
          int DEPTH,
          int WA,
          int WB,
          int WLdA,
          int WLdB,
          int WMma,
          bool SAMPLE,
          bool AWARE = false,
          int StageLock = 0>
__device__ __forceinline__ void linear_kernel_impl(void const *input_ptr,
                                              void const *weight_ptr,
                                              void const *residual_ptr,
                                              void *output_ptr,
                                              int num_active_tokens,
                                              bool residual) {
  using Plan = LinearPlan<DEPTH, WA, WB, WLdA, WLdB, WMma>;
  using Mem = LinearSmem<T, BATCH_SIZE, Plan>;
  constexpr int CHUNK_SIZE = 16 / sizeof(T);
  constexpr int TILE_SIZE = LIN_K_TILE;
  constexpr int log2_CHUNK_SIZE = log2_constexpr(CHUNK_SIZE);
  constexpr int FORLOOP_RANGE = REDUCTION_SIZE / TILE_SIZE;
  constexpr int N_ATOM = 16;
  constexpr int N_PARALLEL = 64;
  constexpr int WS_THREADS = 256;
  constexpr int GROUP_THREADS = 128;
  constexpr int SMEM_M = Mem::SMEM_M;
  static_assert(OUTPUT_SIZE % 16 == 0, "N must be a multiple of 16");
  static_assert(REDUCTION_SIZE % TILE_SIZE == 0, "K must be a multiple of the K tile");
  static_assert(BATCH_SIZE <= 16, "this kernel issues one m16 tile");
  static_assert(TILE_SIZE % 16 == 0, "MMA walks the K tile in 16-wide steps");
  static_assert(N_PARALLEL == 64, "four warps of 16 columns per group");
  static_assert(WS_THREADS == 256, "two warp groups of four warps");
  static_assert(MPK_GROUPS_PER_CTA <= 3, "three groups fill barriers 1..15");
  constexpr int NUM_PASSES = (OUTPUT_SIZE + N_PARALLEL - 1) / N_PARALLEL;
  // One slot per warp group. The aware path stores the first-line verdict.
  __shared__ int lin_cold_flag[2];
  constexpr int kMma = Plan::w[static_cast<int>(LinOp::Mma)];

  int warp_idx = warp_id();
  int lane_idx = lane_id();
  int const group = warp_idx >> 2;
  int const local_warp = warp_idx & 3;
  int const local_tid = local_warp * 32 + lane_idx;

  num_active_tokens =
      num_active_tokens < BATCH_SIZE ? num_active_tokens : BATCH_SIZE;

  T const *__restrict__ d_input = static_cast<T const *>(input_ptr);
  T const *__restrict__ d_weight = static_cast<T const *>(weight_ptr);
  T const *__restrict__ d_residual = static_cast<T const *>(residual_ptr);
  T *__restrict__ d_output = static_cast<T *>(output_ptr);
  if (residual_ptr == nullptr) {
    assert(!residual);
  }

  using InputDmem = dmem_row_const<T, BATCH_SIZE, TILE_SIZE, REDUCTION_SIZE>;
  using WeightDmem = dmem_col_const<T, TILE_SIZE, N_PARALLEL, REDUCTION_SIZE>;
  using ResidualDmem = dmem_row_const<T, BATCH_SIZE, OUTPUT_SIZE, O_STRIDE>;
  using OutputDmem = dmem_row<T, BATCH_SIZE, OUTPUT_SIZE, O_STRIDE>;
  InputDmem input_dmem(d_input);
  WeightDmem weight_dmem(d_weight);
  ResidualDmem residual_dmem(d_residual);
  OutputDmem output_dmem(d_output);

  extern __shared__ char smem_cta[];
  char *smem = mpk_smem(smem_cta);
  T *shared_input = (T *)(smem + Mem::a_off);
  T *shared_weight = (T *)(smem + Mem::b_off);
  T *shared_output = (T *)(smem + Mem::c_off);
  uintptr_t mbar_addr =
      ((uintptr_t)(smem + Mem::mbar_off) + 7) & ~(uintptr_t)7;
  uint64_t *mbars = (uint64_t *)mbar_addr;
  uint32_t *frag_a = (uint32_t *)(mbars + Plan::nbars);
  uint32_t *frag_b = (uint32_t *)((char *)frag_a + Mem::frag_a_bytes);

  using InputSmem = smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_SIZE, Plan::depth>;
  using WeightSmem =
      smem_col_2drow<T, 3, 3, 3, TILE_SIZE, N_PARALLEL, Plan::depth>;
  using OutputFullSmem =
      smem_row<T, 3, 3, 3, BATCH_SIZE, N_PARALLEL, N_PARALLEL>;
  InputSmem input_smem(shared_input);
  WeightSmem weight_smem(shared_weight);
  OutputFullSmem output_smem(shared_output);

  constexpr int kBarsPerGroup = MPK_GROUPS_PER_CTA >= 3 ? 4 : 5;
  int const bar_base = MPK_GROUPS_PER_CTA <= 1
                           ? 1
                           : (1 + MPK_GROUPS_PER_CTA +
                              mpk_group_id() * kBarsPerGroup);
#if MPK_GROUPS_PER_CTA < 3
  int const pass_bar = bar_base + 4;
#else
  (void)bar_base;
#endif
  auto group_sync = [&]() {
#if MPK_GROUPS_PER_CTA >= 3
    mpk_group_sync();
#else
    ws_bar_sync(pass_bar, WS_THREADS);
#endif
  };

  __shared__ int s_bar_i[MPK_GROUPS_PER_CTA];
  __shared__ int s_mbar_live[MPK_GROUPS_PER_CTA];
  // [0] chosen depth, [1] bar wait, [2] B wait, [3] MMA region. Pass 0 fills
  // it; later passes read [0]. Shared so the two groups agree.
  __shared__ int lin_pipe_slot[MPK_GROUPS_PER_CTA][4];
  if (threadIdx.x == 0) {
    lin_pipe_eff = 0;
    lin_pipe_bar = 0;
    lin_pipe_bwait = 0;
    lin_pipe_mma = 0;
  }
#if MPK_GROUPS_PER_CTA <= 1
  // Shared memory is per launch. Gating this on a global CAS skips every
  // launch after the first, and the next GEMM then inits mbarriers from garbage.
  if (threadIdx.x == 0) {
    s_bar_i[0] = 0;
    s_mbar_live[0] = 0;
    for (int s = 0; s < 4; ++s) {
      lin_pipe_slot[0][s] = 0;
    }
  }
  __syncthreads();
#else
  // Per worker. A CTA __syncthreads here would wait for the neighbour task.
  if (mpk_tid() == 0) {
    s_bar_i[mpk_group_id()] = 0;
    s_mbar_live[mpk_group_id()] = 0;
    for (int s = 0; s < 4; ++s) {
      lin_pipe_slot[mpk_group_id()][s] = 0;
    }
  }
  mpk_group_sync();
#endif

  // Hit: both warp groups compute independent N tiles. A DRAM miss leaves
  // that split slower than one specialized pipeline, so the cold path is
  // the ordinary loop below.
  auto run_split = [&]() {
  for (int pass = 0; pass < NUM_PASSES; pass++) {
    int const n_lo = pass * N_PARALLEL;
    int const n_cols = (n_lo + N_PARALLEL <= OUTPUT_SIZE) ? N_PARALLEL
                                                          : (OUTPUT_SIZE - n_lo);
#if LIN_W2 || LIN_W233 || LIN_W422 || LIN_W4D1
    {
      int const tid = warp_idx * 32 + lane_idx;
#if LIN_W4D1
      int const role = warp_idx < 4 ? 0 : warp_idx < 6 ? 1 : 3;
      int const pref_local = warp_idx * 32 + lane_idx;
      int const load_local = (warp_idx - 4) * 32 + lane_idx;
      int const b_local = load_local;
      constexpr int kPref = 128;
      constexpr int kLoad = 64;
#elif LIN_W422
      int const role = warp_idx < 4 ? 0 : warp_idx < 6 ? 1 : 3;
      int const pref_local = warp_idx * 32 + lane_idx;
      int const load_local = (warp_idx - 4) * 32 + lane_idx;
      int const b_local = (warp_idx - 6) * 32 + lane_idx;
      constexpr int kPref = 128;
      constexpr int kLoad = 64;
#elif LIN_W233
      int const role = warp_idx < 2 ? 0 : warp_idx < 5 ? 1 : 3;
      int const pref_local = warp_idx * 32 + lane_idx;
      int const load_local = (warp_idx - 2) * 32 + lane_idx;
      int const b_local = load_local;
      constexpr int kPref = 64;
      constexpr int kLoad = 96;
#else
      int const role = warp_idx >> 1;
      int const pref_local = lane_idx + (warp_idx & 1) * 32;
      int const load_local = pref_local;
      int const b_local = load_local;
      constexpr int kPref = 64;
      constexpr int kLoad = 64;
#endif
      constexpr int kAChunks = BATCH_SIZE * (TILE_SIZE / CHUNK_SIZE);
      int const nchunks_b = n_cols * (TILE_SIZE / CHUNK_SIZE);
      int const nchunks_c = BATCH_SIZE * (n_cols / CHUNK_SIZE);
      auto prefetch_b = [&](int tile) {
        if (role != 0 || tile < 0 || tile >= FORLOOP_RANGE) {
          return;
        }
        int const src_k = tile << log2_constexpr(TILE_SIZE);
#if LIN_W422 || LIN_W4D1
        for (int c = pref_local; c < kAChunks; c += kPref) {
          int const row = c / (TILE_SIZE / CHUNK_SIZE);
          int const col = (c % (TILE_SIZE / CHUNK_SIZE)) << log2_CHUNK_SIZE;
          T const *p = input_dmem(row, col + src_k);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
        }
#endif
        for (int c = pref_local; c < nchunks_b; c += kPref) {
          int const col = c / (TILE_SIZE / CHUNK_SIZE);
          int const row = (c % (TILE_SIZE / CHUNK_SIZE)) << log2_CHUNK_SIZE;
          T const *p = weight_dmem(row + src_k, col + n_lo);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
        }
      };
      auto issue_a = [&](int tile) {
        if (role != 1) {
          return;
        }
#if LIN_W4D1
        int const stage = 0;
#else
        int const stage = tile & 1;
#endif
        int const src_k = tile << log2_constexpr(TILE_SIZE);
        for (int c = load_local; c < kAChunks; c += kLoad) {
          int const row = c / (TILE_SIZE / CHUNK_SIZE);
          int const col = (c % (TILE_SIZE / CHUNK_SIZE)) << log2_CHUNK_SIZE;
          load_smem_linear(input_smem(row, col, stage),
                           input_dmem(row, col + src_k));
        }
        asm volatile("cp.async.commit_group;\n" ::);
      };
      auto issue_b = [&](int tile) {
#if LIN_W4D1 || LIN_W233
        if (role != 1) {
#elif LIN_W422
        if (role != 3) {
#else
        if (role != 2) {
#endif
          return;
        }
#if LIN_W4D1
        int const stage = 0;
#else
        int const stage = tile & 1;
#endif
        int const src_k = tile << log2_constexpr(TILE_SIZE);
        for (int c = b_local; c < nchunks_b; c += kLoad) {
          int const col = c / (TILE_SIZE / CHUNK_SIZE);
          int const row = (c % (TILE_SIZE / CHUNK_SIZE)) << log2_CHUNK_SIZE;
          load_smem_linear(weight_smem(row, col, stage),
                           weight_dmem(row + src_k, col + n_lo));
        }
        asm volatile("cp.async.commit_group;\n" ::);
      };
      auto wait_copies = [&]() {
#if LIN_W4D1 || LIN_W233
        if (role == 1) {
#elif LIN_W422
        if (role == 1 || role == 3) {
#else
        if (role == 1 || role == 2) {
#endif
          asm volatile("cp.async.wait_group 0;\n" ::);
        }
      };
      for (int c = tid; c < nchunks_c; c += WS_THREADS) {
        int const row = c / (n_cols / CHUNK_SIZE);
        int const dst_col = (c % (n_cols / CHUNK_SIZE)) << log2_CHUNK_SIZE;
        *((__uint128_t *)((void *)&output_smem.at(row, dst_col))) = 0ul;
      }
#if LIN_W4D1
      if (FORLOOP_RANGE > 0) {
        prefetch_b(0);
        prefetch_b(1);
      }
#else
      if (FORLOOP_RANGE > 0) {
        prefetch_b(1);
        prefetch_b(2);
        issue_a(0);
        issue_b(0);
        wait_copies();
      }
#endif
      ws_bar_sync(pass_bar, WS_THREADS);
      float acc[2][8] = {};
      for (int n = 0; n < FORLOOP_RANGE; ++n) {
#if LIN_W4D1
        prefetch_b(n + 2);
        issue_a(n);
        issue_b(n);
        wait_copies();
        ws_bar_sync(pass_bar, WS_THREADS);
#else
        if (n + 1 < FORLOOP_RANGE) {
          issue_a(n + 1);
          issue_b(n + 1);
        }
        prefetch_b(n + 2);
#endif
        if (role == 3) {
#if LIN_W4D1
          int const stage = 0;
#else
          int const stage = n & 1;
#endif
#if LIN_W233
          int const col_base[2] = {warp_idx == 5   ? 0
                                   : warp_idx == 6 ? 32
                                                   : 48,
                                   warp_idx == 5 ? 16 : 64};
#else
          int const pair = warp_idx - 6;
          int const col_base[2] = {pair * 32, pair * 32 + 16};
#endif
          uint32_t a_s[2][4];
          uint32_t b_s[2][2][4];
          auto ldsm_a = [&](int k, uint32_t *dst) {
            int const m_row = lane_idx & 0xF;
            int const m_col = (k << 4) + ((lane_idx >> 4) << 3);
            ldsm(input_smem(m_row, m_col, stage), dst);
          };
          auto ldsm_b = [&](int k, int col_base, uint32_t *dst) {
            int const n_row = (k << 4) + (((lane_idx & 0xF) >> 3) << 3);
            int const n_col =
                col_base + ((lane_idx >> 4) << 3) + (lane_idx & 0x7);
            ldsm(weight_smem(n_row, n_col, stage), dst);
          };
          bool const live0 = col_base[0] < n_cols;
          bool const live1 = col_base[1] < n_cols;
          if (live0 || live1) {
            ldsm_a(0, a_s[0]);
          }
          if (live0) {
            ldsm_b(0, col_base[0], b_s[0][0]);
          }
          if (live1) {
            ldsm_b(0, col_base[1], b_s[0][1]);
          }
#pragma unroll
          for (int k = 0; k < TILE_SIZE / 16; ++k) {
            if (k + 1 < TILE_SIZE / 16) {
              if (live0) {
                ldsm_a(k + 1, a_s[(k + 1) & 1]);
                ldsm_b(k + 1, col_base[0], b_s[(k + 1) & 1][0]);
              }
              if (live1) {
                if (!live0) {
                  ldsm_a(k + 1, a_s[(k + 1) & 1]);
                }
                ldsm_b(k + 1, col_base[1], b_s[(k + 1) & 1][1]);
              }
            }
            if (live0) {
              mma_m16n16k16_bf16bf16bf32(acc[0], a_s[k & 1], b_s[k & 1][0],
                                         acc[0]);
            }
            if (live1) {
              mma_m16n16k16_bf16bf16bf32(acc[1], a_s[k & 1], b_s[k & 1][1],
                                         acc[1]);
            }
          }
        }
#if LIN_W4D1
        ws_bar_sync(pass_bar, WS_THREADS);
#else
        wait_copies();
        ws_bar_sync(pass_bar, WS_THREADS);
#endif
      }
      if (role == 3) {
#if LIN_W233
        int const col_base[2] = {warp_idx == 5   ? 0
                                 : warp_idx == 6 ? 32
                                                 : 48,
                                 warp_idx == 5 ? 16 : 64};
#else
        int const pair = warp_idx - 6;
        int const col_base[2] = {pair * 32, pair * 32 + 16};
#endif
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          if (col_base[ni] >= n_cols) {
            continue;
          }
#pragma unroll
          for (uint32_t i = 0; i < 4; i++) {
            int const row_in_warp = (lane_idx >> 2) + ((i & 0x1) << 3);
            int const col = col_base[ni] + ((lane_idx & 0x3) << 1) +
                            ((i >> 1) << 3);
            if (row_in_warp < num_active_tokens) {
              output_smem.at(row_in_warp, col) += bfloat16(acc[ni][(i << 1)]);
              output_smem.at(row_in_warp, col + 1) +=
                  bfloat16(acc[ni][(i << 1) | 0x1]);
            }
          }
          __syncwarp();
          for (int c = lane_idx; c < BATCH_SIZE * 2; c += 32) {
            int const row = c >> 1;
            int const src_col = col_base[ni] + ((c & 1) << 3);
            int const dst_col = n_lo + src_col;
            *((__uint128_t *)((void *)&output_dmem.at(row, dst_col))) =
                *((__uint128_t *)((void *)&output_smem.at(row, src_col)));
          }
        }
      }
      ws_bar_sync(pass_bar, WS_THREADS);
    }
    continue;
#endif
    int const n_base = n_lo + local_warp * N_ATOM;
    bool const active = (group == kMma) && (n_base < OUTPUT_SIZE);
    int const num_chunks_c = BATCH_SIZE * (n_cols / CHUNK_SIZE);

    // The group that does not own the accumulator writes the residual (or
    // zeros) into the output tile before the K loop.
    if (group != kMma) {
      for (int c = local_tid; c < num_chunks_c; c += GROUP_THREADS) {
        int row = c / (n_cols / CHUNK_SIZE);
        int dst_col = (c % (n_cols / CHUNK_SIZE)) << log2_CHUNK_SIZE;
        int src_col = dst_col + n_lo;
        if (residual) {
          load_smem_linear(output_smem(row, dst_col), residual_dmem(row, src_col));
        } else {
          *((__uint128_t *)((void *)&output_smem.at(row, dst_col))) = 0ul;
        }
      }
      if (residual) {
        cp_async_fence();
        cp_async_wait<0>();
        __threadfence_block();
        __syncwarp();
      }
    }
    if (warp_idx == 0 && lane_idx == 0 && Plan::nbars > 0) {
      for (int i = 0; i < Plan::nbars; ++i) {
        if (s_mbar_live[mpk_group_id()]) {
          lin_mbar_inval(mbars + i);
        }
        lin_mbar_init(mbars + i, GROUP_THREADS);
      }
      s_mbar_live[mpk_group_id()] = 1;
    }
#if LIN_RT_CHART
    if (mpk_tid() == 0) {
      int ready = *((volatile int *)&lin_rt_ready);
      int depth = *((volatile int *)&lin_rt_depth);
      // 1 is the same pipeline with one stage. 2 overlaps the next copy.
      lin_pipe_slot[mpk_group_id()][0] = (ready && depth >= 2) ? 2 : 1;
    }
#endif
#if LIN_PF_ADAPT
    if (mpk_tid() == 0) {
      int ready = *((volatile int *)&lin_rt_ready);
      int plan = *((volatile int *)&lin_rt_plan);
      // 0 profiles Load/Compute. 1 keeps it. 3 moves A onto the math group.
      lin_pipe_slot[mpk_group_id()][0] = ready ? plan : 0;
    }
#endif
#if LIN_B_WARM
    // Group 1 owns B on both Load/Compute and the A/B split. Stage 0 is
    // 16 KB, so each wave is 1024 lines of 16 B and then wait_all.
    if (group == 1) {
      char *slot = (char *)shared_weight;
      T const *base =
          d_weight + (size_t)n_lo * (size_t)REDUCTION_SIZE;
      size_t n16 = ((size_t)n_cols * (size_t)REDUCTION_SIZE) >> 3;
      for (size_t wave = 0; wave < n16; wave += 1024) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          size_t j = wave + (size_t)local_tid + (size_t)r * 128;
          if (j < n16 && j < wave + 1024) {
            unsigned smem_ptr = static_cast<unsigned>(
                __cvta_generic_to_shared(slot + (j - wave) * 16));
            asm volatile(
                "cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_ptr),
                "l"(reinterpret_cast<char const *>(base) + j * 16));
          }
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
      }
    }
#endif
    group_sync();
#if defined(LIN_AB_A_PER_PASS) && LIN_AB_A_PER_PASS
    // Each N tile reads its own A, so an unwarmed A stays cold for every
    // pass instead of hitting L2 after pass 0.
    InputDmem pass_input(d_input + (size_t)pass * (size_t)BATCH_SIZE *
                                       (size_t)REDUCTION_SIZE);
#else
    InputDmem pass_input(d_input);
#endif
    if (group == 0) {
      linear_group_loop<0, BATCH_SIZE, Plan, T, AWARE, StageLock>(
          lane_idx, local_warp, local_tid, FORLOOP_RANGE, n_lo, n_cols, n_base,
          active, num_active_tokens, pass_input, weight_dmem, output_dmem,
          input_smem, weight_smem, output_smem, mbars, frag_a, frag_b,
          &s_bar_i[mpk_group_id()], pass, &lin_cold_flag[0],
          lin_pipe_slot[mpk_group_id()]);
    } else {
      linear_group_loop<1, BATCH_SIZE, Plan, T, AWARE, StageLock>(
          lane_idx, local_warp, local_tid, FORLOOP_RANGE, n_lo, n_cols, n_base,
          active, num_active_tokens, pass_input, weight_dmem, output_dmem,
          input_smem, weight_smem, output_smem, mbars, frag_a, frag_b,
          &s_bar_i[mpk_group_id()], pass, &lin_cold_flag[1],
          lin_pipe_slot[mpk_group_id()]);
    }
    group_sync();
#if LIN_PF_ADAPT
    if (pass == 0 && blockIdx.x == 0 && mpk_group_id() == 0 &&
        mpk_tid() == 0 && lin_rt_seq_n > 0) {
      if (atomicCAS(&lin_rt_printed, 0, 1) == 0) {
        int n = lin_rt_seq_n < 32 ? lin_rt_seq_n : 32;
        unsigned sa = 0, sb = 0;
        for (int i = 0; i < n; ++i) {
          sa += lin_rt_a_seq[i];
          sb += lin_rt_b_seq[i];
        }
        // Solo A under 4x solo B: A still fits beside B.
        // After B is in L2 the two copies are both hits, so the 2x gap
        // does not appear. Split when the 32-tile sum still has A slower.
#if LIN_B_WARM && LIN_AB_PLAN
        int plan = (sb > 0 && sa > sb) ? 4 : 1;
#elif LIN_AB_PLAN
        // Group 0 takes LoadA+LdsmA. Group 1 takes LoadB+LdsmB+MMA.
        int plan =
            (sb > 0 && (unsigned long long)sa < (unsigned long long)sb * 4ull)
                ? 4
                : 1;
#else
        // The math group takes A's 2 rounds and the 128 load threads keep B.
        int plan =
            (sb > 0 && (unsigned long long)sa < (unsigned long long)sb * 4ull)
                ? 3
                : 1;
#endif
        lin_rt_plan = plan;
        __threadfence();
        atomicExch(&lin_rt_ready, 1);
        if (plan == 4) {
#if LIN_B_WARM
          printf("AB_ADAPT n=%d loadA=%u loadB=%u plan=4 rule=ab_hot\n", n, sa,
                 sb);
#else
          printf("AB_ADAPT n=%d loadA=%u loadB=%u plan=4 rule=ab_g0\n", n, sa,
                 sb);
#endif
        } else if (plan == 3) {
          printf("AB_ADAPT n=%d loadA=%u loadB=%u plan=3 rule=math_a\n", n, sa,
                 sb);
        } else {
          printf("AB_ADAPT n=%d loadA=%u loadB=%u plan=1 rule=keep_lc\n", n, sa,
                 sb);
        }
        printf("LD_SEQ loadA");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_a_seq[i]);
        printf("\nLD_SEQ loadB");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_b_seq[i]);
        printf("\n");
      }
    }
#endif
#if LIN_LOAD_LAT
    if (pass == 0 && blockIdx.x == 0 && mpk_group_id() == 0 &&
        mpk_tid() == 0 && lin_rt_seq_n > 0) {
      if (atomicCAS(&lin_rt_printed, 0, 1) == 0) {
        int n = lin_rt_seq_n < 32 ? lin_rt_seq_n : 32;
        unsigned sa = 0, sb = 0;
        for (int i = 0; i < n; ++i) {
          sa += lin_rt_a_seq[i];
          sb += lin_rt_b_seq[i];
        }
        printf("LD_LAT n=%d prefetch=%d dist=%d loadA=%u loadB=%u\n", n,
               LIN_A_PREFETCH, LIN_PREFETCH_DIST, sa, sb);
        printf("LD_SEQ loadA");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_a_seq[i]);
        printf("\nLD_SEQ loadB");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_b_seq[i]);
        printf("\n");
      }
    }
#endif
#if LIN_RT_CHART
    if (pass == 0 && blockIdx.x == 0 && mpk_group_id() == 0 &&
        mpk_tid() == 0 && lin_rt_seq_n > 0) {
      if (atomicCAS(&lin_rt_printed, 0, 1) == 0) {
        int n = lin_rt_seq_n < 32 ? lin_rt_seq_n : 32;
        unsigned sa = 0, sb = 0, sbar = 0, smma = 0;
        unsigned bar_min = ~0u, bar_max = 0, mma_min = ~0u, mma_max = 0;
        for (int i = 0; i < n; ++i) {
          sa += lin_rt_a_seq[i];
          sb += lin_rt_b_seq[i];
          sbar += lin_rt_bar_seq[i];
          smma += lin_rt_mma_seq[i];
          if (lin_rt_bar_seq[i] < bar_min) bar_min = lin_rt_bar_seq[i];
          if (lin_rt_bar_seq[i] > bar_max) bar_max = lin_rt_bar_seq[i];
          if (lin_rt_mma_seq[i] < mma_min) mma_min = lin_rt_mma_seq[i];
          if (lin_rt_mma_seq[i] > mma_max) mma_max = lin_rt_mma_seq[i];
        }
        int depth = lin_chart_depth(sbar, smma);
        int plan = lin_chart_plan(sa, sb);
#if LIN_RT_CHART
        lin_rt_depth = depth;
        lin_rt_plan = plan;
        __threadfence();
        atomicExch(&lin_rt_ready, 1);
        if (sbar > smma) {
          printf("RT_ADAPT n=%d loadA=%u loadB=%u bar=%u mma=%u bar_min=%u bar_max=%u mma_min=%u mma_max=%u depth=%d plan=%d rule=bar_high_deeper\n",
                 n, sa, sb, sbar, smma, bar_min, bar_max, mma_min, mma_max, depth, plan);
        } else {
          printf("RT_ADAPT n=%d loadA=%u loadB=%u bar=%u mma=%u bar_min=%u bar_max=%u mma_min=%u mma_max=%u depth=%d plan=%d rule=mma_high_shallower\n",
                 n, sa, sb, sbar, smma, bar_min, bar_max, mma_min, mma_max, depth, plan);
        }
#else
        if (sbar > smma) {
          printf("RT_PROFILE n=%d loadA=%u loadB=%u bar=%u mma=%u bar_min=%u bar_max=%u mma_min=%u mma_max=%u depth=%d plan=%d rule=bar_high_deeper\n",
                 n, sa, sb, sbar, smma, bar_min, bar_max, mma_min, mma_max, depth, plan);
        } else {
          printf("RT_PROFILE n=%d loadA=%u loadB=%u bar=%u mma=%u bar_min=%u bar_max=%u mma_min=%u mma_max=%u depth=%d plan=%d rule=mma_high_shallower\n",
                 n, sa, sb, sbar, smma, bar_min, bar_max, mma_min, mma_max, depth, plan);
        }
#endif
        printf("RT_SEQ bar");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_bar_seq[i]);
        printf("\nRT_SEQ mma");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_mma_seq[i]);
        printf("\nRT_SEQ loadA");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_a_seq[i]);
        printf("\nRT_SEQ loadB");
        for (int i = 0; i < n; ++i) printf(" %u", lin_rt_b_seq[i]);
        printf("\n");
      }
    }
#endif
  }
  };

  if constexpr (AWARE) {
    __shared__ __align__(16) char lin_probe_buf[32];
    if (threadIdx.x == 0) {
      // Wait for the copy. Two independent ld.global overlap and report
      // ~130 cycles for both a hit and a miss.
      unsigned long long t0 = clock64();
      load_smem_linear(reinterpret_cast<T *>(lin_probe_buf), weight_dmem(0, 0));
      cp_async_fence();
      cp_async_wait<0>();
      unsigned long long dt_b = clock64() - t0;
      t0 = clock64();
      load_smem_linear(reinterpret_cast<T *>(lin_probe_buf + 16), input_dmem(0, 0));
      cp_async_fence();
      cp_async_wait<0>();
      unsigned long long dt_a = clock64() - t0;
      lin_aw_dt = dt_b | (dt_a << 32);
      // Hot cp.async of 16B is about 400-600 cycles once the TLB is paid;
      // a DRAM miss stays above 850.
      lin_cold_flag[0] = (dt_b > 750ull) || (dt_a > 750ull);
      lin_aw_cold = lin_cold_flag[0];
    }
    __syncthreads();
    if (lin_cold_flag[0] == 0 && !residual) {
      using Hot0 = LinearPlan<2, 0, 0, 0, 0, 0>;
      using HotMem = LinearSmem<T, BATCH_SIZE, Hot0>;
      constexpr int hot_stride = (HotMem::bytes + 127) & ~127;
      using InS = smem_row_2dcol<T, 3, 3, 3, SMEM_M, TILE_SIZE, 2>;
      using WsS = smem_col_2drow<T, 3, 3, 3, TILE_SIZE, N_PARALLEL, 2>;
      using OsS = smem_row<T, 3, 3, 3, BATCH_SIZE, N_PARALLEL, N_PARALLEL>;
      char *base = smem + group * hot_stride;
      InS in_s((T *)(base + HotMem::a_off));
      WsS w_s((T *)(base + HotMem::b_off));
      OsS o_s((T *)(base + HotMem::c_off));
      // Both groups step together. A hit is served with ordinary vector
      // loads into per-group smem; cp.async across two groups raced.
      for (int base_pass = 0; base_pass < NUM_PASSES; base_pass += 2) {
        int const pass = base_pass + group;
        int const n_lo = pass * N_PARALLEL;
        int const n_cols = N_PARALLEL;
        int const n_off = local_warp * N_ATOM;
        int const n_base = n_lo + n_off;
        int const num_chunks_c = BATCH_SIZE * (n_cols / CHUNK_SIZE);
        for (int c = local_tid; c < num_chunks_c; c += GROUP_THREADS) {
          int row = c / (n_cols / CHUNK_SIZE);
          int dst_col = (c % (n_cols / CHUNK_SIZE)) << log2_CHUNK_SIZE;
          *((__uint128_t *)((void *)&o_s.at(row, dst_col))) = 0ul;
        }
        __syncthreads();
#if defined(LIN_AB_A_PER_PASS) && LIN_AB_A_PER_PASS
        InputDmem pass_input(d_input + (size_t)pass * (size_t)BATCH_SIZE *
                                           (size_t)REDUCTION_SIZE);
#else
        InputDmem pass_input(d_input);
#endif
        float acc[8] = {};
        auto issue = [&](int tile) {
          int const stage = tile & 1;
          int const src_k = tile << 7;
          for (int c = local_tid; c < BATCH_SIZE * 16; c += GROUP_THREADS) {
            int row = c >> 4;
            int col = (c & 15) << 3;
            load_smem_linear(in_s(row, col, stage), pass_input(row, col + src_k));
          }
          for (int chunk = 0; chunk < 8; ++chunk) {
            int c = local_tid + chunk * GROUP_THREADS;
            int col = c >> 4;
            int row = (c & 15) << 3;
            load_smem_linear(w_s(row, col, stage),
                      weight_dmem(row + src_k, col + n_lo));
          }
          cp_async_fence();
        };
        issue(0);
        cp_async_wait<0>();
        __syncthreads();
        for (int n = 0; n < FORLOOP_RANGE; ++n) {
          if (n + 1 < FORLOOP_RANGE) {
            issue(n + 1);
          }
          int const stage = n & 1;
          uint32_t a_buf[2][4];
          uint32_t b_buf[2][4];
          auto ldsm_a = [&](int k, uint32_t *dst) {
            int m_row = lane_idx & 0xF;
            int m_col = (k << 4) + ((lane_idx >> 4) << 3);
            ldsm(in_s(m_row, m_col, stage), dst);
          };
          auto ldsm_b = [&](int k, uint32_t *dst) {
            int n_row = (k << 4) + (((lane_idx & 0xF) >> 3) << 3);
            int n_col = n_off + ((lane_idx >> 4) << 3) + (lane_idx & 0x7);
            ldsm(w_s(n_row, n_col, stage), dst);
          };
          ldsm_a(0, a_buf[0]);
          ldsm_b(0, b_buf[0]);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if (k + 1 < 8) {
              ldsm_a(k + 1, a_buf[(k + 1) & 1]);
              ldsm_b(k + 1, b_buf[(k + 1) & 1]);
            }
            mma_m16n16k16_bf16bf16bf32(acc, a_buf[k & 1], b_buf[k & 1], acc);
          }
          __syncthreads();
          if (n + 1 < FORLOOP_RANGE) {
            cp_async_wait<0>();
            __syncthreads();
          }
        }
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
          int row_in_warp = (lane_idx >> 2) + ((i & 0x1) << 3);
          int col = n_off + ((lane_idx & 0x3) << 1) + ((i >> 1) << 3);
          if (row_in_warp < num_active_tokens) {
            o_s.at(row_in_warp, col) = bfloat16(acc[(i << 1)]);
            o_s.at(row_in_warp, col + 1) = bfloat16(acc[(i << 1) | 0x1]);
          }
        }
        __syncwarp();
        for (int c = lane_idx; c < BATCH_SIZE * 2; c += 32) {
          int row = c >> 1;
          int src_col = n_off + ((c & 1) << 3);
          int dst_col = n_base + ((c & 1) << 3);
          *((__uint128_t *)((void *)&output_dmem.at(row, dst_col))) =
              *((__uint128_t *)((void *)&o_s.at(row, src_col)));
        }
        __syncthreads();
      }
    } else {
      run_split();
    }
  } else {
    run_split();
  }
#if MPK_GROUPS_PER_CTA <= 1
  __syncthreads();
#else
  mpk_group_sync();
#endif
  if (warp_idx == 0 && lane_idx == 0 && mpk_group_id() == 0 &&
      s_bar_i[0] >= 256 &&
      atomicCAS(&ws_lat_print, 0, 1) == 0) {
    printf("WS_BAR n=%d\n", 256);
    for (int i = 0; i < 256; ++i) {
      printf("%u%c", ws_bar_cyc[i], (i + 1 == 256) ? '\n' : ' ');
    }
  }
  (void)SAMPLE;
}

// Bytes of one depth under one warp-group assignment. P is that depth.
template <typename T, int BATCH_SIZE, int OUTPUT_SIZE, int REDUCTION_SIZE,
          typename Plan>
struct LinearFootprint {
  static constexpr int ATOM = 16;
  static constexpr int N_PARALLEL = 64;
  static constexpr int K_TILE = LIN_K_TILE;
  static constexpr int FL = REDUCTION_SIZE / K_TILE;
  static constexpr int P = Plan::depth;
  static constexpr int bytes = LinearSmem<T, BATCH_SIZE, Plan>::bytes;
  static constexpr int _out = OUTPUT_SIZE;
  static_assert(_out > 0, "output extent is part of the task shape");
};


#if LIN_FAST_ADAPT
// Depth-1 profile stays out of the worker kernel. The steady path is the
// same Load/Compute instantiation the static three-plan branch inlines.
template <typename T, int BATCH_SIZE, int OUTPUT_SIZE, int REDUCTION_SIZE,
          int O_STRIDE>
__device__ __noinline__ void linear_kernel_depth1(void const *input_ptr,
                                                   void const *weight_ptr,
                                                   void const *residual_ptr,
                                                   void *output_ptr,
                                                   int num_active_tokens,
                                                   bool residual) {
  linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE, 2, 1,
                     1, 0, 0, 0, false, false, 1>(
      input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
      residual);
}

template <typename T, int BATCH_SIZE, int OUTPUT_SIZE, int REDUCTION_SIZE,
          int O_STRIDE>
__device__ __noinline__ void linear_kernel_ab_shallow(void const *input_ptr,
                                                      void const *weight_ptr,
                                                      void const *residual_ptr,
                                                      void *output_ptr,
                                                      int num_active_tokens,
                                                      bool residual) {
  linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE, 2, 0,
                     1, 0, 1, 1, false, false, 1>(
      input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
      residual);
}

template <typename T, int BATCH_SIZE, int OUTPUT_SIZE, int REDUCTION_SIZE,
          int O_STRIDE>
__device__ __noinline__ void linear_kernel_ab_deep(void const *input_ptr,
                                                   void const *weight_ptr,
                                                   void const *residual_ptr,
                                                   void *output_ptr,
                                                   int num_active_tokens,
                                                   bool residual) {
  linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE, 2, 0,
                     1, 0, 1, 1, false, false, 0>(
      input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
      residual);
}
#endif

// Eight warps, two groups of four. Group 0 is warps 0..3, group 1 is warps
// 4..7. WA..WMma assign LoadA, LoadB, LdsmA, LdsmB, Mma to a group. Depths
// 3, 2, and 1 are compiled; the arena picker chooses one. The default keeps
// loads on group 1 and ldmatrix+MMA on group 0.
template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int REDUCTION_SIZE,
          int O_STRIDE = OUTPUT_SIZE,
          int WA = 1,
          int WB = 1,
          int WLdA = 0,
          int WLdB = 0,
          int WMma = 0>
__device__ __forceinline__ void linear_kernel(void const *input_ptr,
                                              void const *weight_ptr,
                                              void const *residual_ptr,
                                              void *output_ptr,
                                              int num_active_tokens,
                                              bool residual) {
  extern __shared__ char smem_cta[];
#if LIN_EXP_DISPATCH
#if LIN_FAST_ADAPT
  // Steady state uses the static three-plan branch. Depth 1 is a separate
  // noinline call, so it does not lighten the Load/Compute copy that runs.
  {
    using FastLC = LinearPlan<2, 1, 1, 0, 0, 0>;
    using FastAB = LinearPlan<2, 0, 1, 0, 1, 1>;
    constexpr int lc_raw = LinearSmem<T, BATCH_SIZE, FastLC>::bytes;
    constexpr int ab_raw = LinearSmem<T, BATCH_SIZE, FastAB>::bytes;
    constexpr int lc_bytes = (lc_raw + 127) & ~127;
    constexpr int ab_bytes = (ab_raw + 127) & ~127;
    __shared__ int exp_pick[MPK_GROUPS_PER_CTA];
    int const exp_g = mpk_group_id();
    int const mode0 = *((volatile int *)&lin_fast_mode);
    int const claim_bytes = (mode0 == 3 || mode0 == 4) ? ab_bytes : lc_bytes;
    if (mpk_tid() == 0) {
      int const need[3] = {claim_bytes, claim_bytes, claim_bytes};
      mpk_claim(smem_cta, need, 0);
    }
    mpk_group_sync();
    if (mpk_tid() == 0) {
      exp_pick[exp_g] = 0;
    }
    mpk_group_sync();
    int const mode = *((volatile int *)&lin_fast_mode);
    if (mode == 0 || mode == 1) {
      linear_kernel_depth1<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE>(
          input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
          residual);
    } else if (mode == 3) {
      linear_kernel_ab_shallow<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE,
                               O_STRIDE>(
          input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
          residual);
    } else if (mode == 4) {
      linear_kernel_ab_deep<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE,
                            O_STRIDE>(
          input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
          residual);
    } else {
      linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE,
                         2, 1, 1, 0, 0, 0, false>(
          input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
          residual);
    }
    mpk_group_sync();
    if (mpk_tid() == 0) {
      mpk_release(smem_cta);
    }
  }
  return;
#else
  // Scheduler entry for the prefill ablation. Depth is 1, or 2 when the
  // pipe can promote. Warp assignment stays Load/Compute unless the probe
  // says A is more than twice B.
#if LIN_RT_CHART || LIN_RT_LOCK
  constexpr int EXP_DEPTH = 2;
#elif LIN_FIXED_DEPTH
  constexpr int EXP_DEPTH = LIN_FIXED_DEPTH;
#elif LIN_PIPE_ADAPT
  constexpr int EXP_DEPTH = 2;
#else
  constexpr int EXP_DEPTH = 1;
#endif
  using ExpLC = LinearPlan<EXP_DEPTH, 1, 1, 0, 0, 0>;
  using ExpAB = LinearPlan<EXP_DEPTH, 0, 1, 0, 1, 1>;
  using ExpFused = LinearPlan<EXP_DEPTH, 0, 0, 0, 0, 0>;
  constexpr int kLcBytes = LinearSmem<T, BATCH_SIZE, ExpLC>::bytes;
  constexpr int kAbBytes = LinearSmem<T, BATCH_SIZE, ExpAB>::bytes;
  constexpr int kFusedBytes = LinearSmem<T, BATCH_SIZE, ExpFused>::bytes;
  __shared__ int exp_pick[MPK_GROUPS_PER_CTA];
  int const exp_g = mpk_group_id();
  // Claim the larger plan first. The probe then times one K tile inside this
  // group's own slice. A fixed offset in the CTA smem sits on the other
  // group's live claim and faults the launch.
  if (mpk_tid() == 0) {
#if LIN_W2 || LIN_W233 || LIN_W422 || LIN_W4D1 || LIN_PF_W4
    exp_pick[exp_g] = 2;
    int const raw = kFusedBytes;
#elif LIN_AB_FORCE
    exp_pick[exp_g] = 1;
    int const raw = kAbBytes;
#elif LIN_AB_PLAN
    int const ready = *((volatile int *)&lin_rt_ready);
    int const plan = *((volatile int *)&lin_rt_plan);
    int const ab = ready && plan == 4;
    exp_pick[exp_g] = ab ? 1 : 0;
    int const raw = ab ? kAbBytes : kLcBytes;
#else
#if LIN_WS_ADAPT
    int const raw = kLcBytes > kAbBytes ? kLcBytes : kAbBytes;
#else
    int const raw = kLcBytes;
#endif
#endif
    int const nbytes = (raw + 127) & ~127;
    int const need[3] = {nbytes, nbytes, nbytes};
    mpk_claim(smem_cta, need, 0);
  }
  mpk_group_sync();
#if LIN_WS_ADAPT
  __shared__ unsigned long long exp_t0[MPK_GROUPS_PER_CTA];
  __shared__ unsigned exp_acyc[MPK_GROUPS_PER_CTA];
  __shared__ unsigned exp_bcyc[MPK_GROUPS_PER_CTA];
  auto exp_time = [&](void const *gmem, int chunks, unsigned *slot) {
    int const tx = mpk_tid();
    char *dst = mpk_smem(smem_cta);
    mpk_group_sync();
    if (tx == 0) {
      exp_t0[exp_g] = clock64();
    }
    mpk_group_sync();
    if (tx < 128) {
      for (int c = tx; c < chunks; c += 128) {
        unsigned sm =
            static_cast<unsigned>(__cvta_generic_to_shared(dst + c * 16));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(sm),
                     "l"(static_cast<char const *>(gmem) + c * 16));
      }
      asm volatile("cp.async.commit_group;\n" ::);
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    mpk_group_sync();
    if (tx == 0) {
      *slot = (unsigned)(clock64() - exp_t0[exp_g]);
    }
  };
  exp_time(input_ptr, BATCH_SIZE * LIN_K_TILE * (int)sizeof(T) / 16, &exp_acyc[exp_g]);
  exp_time(weight_ptr, 64 * LIN_K_TILE * (int)sizeof(T) / 16, &exp_bcyc[exp_g]);
  if (mpk_tid() == 0) {
    exp_pick[exp_g] =
        ((unsigned long long)exp_acyc[exp_g] > (unsigned long long)exp_bcyc[exp_g] * 2ull)
            ? 1
            : 0;
  }
#else
  if (mpk_tid() == 0) {
#if LIN_W2 || LIN_W233 || LIN_W422 || LIN_W4D1 || LIN_PF_W4 || LIN_AB_FORCE || LIN_AB_PLAN
    // exp_pick was set with the claim.
#else
#if LIN_RT_CHART
    // Depth is chosen inside the K loop from the chart. The warp split stays
    // Load/Compute: the A/B plan's spill does not fit two workers in the arena.
    // RT_ADAPT still prints the plan the chart computed.
    exp_pick[exp_g] = 0;
#else
    exp_pick[exp_g] = 0;
#endif
#endif
  }
#endif
  mpk_group_sync();
  int const exp_which = exp_pick[exp_g];
  if (exp_which == 2) {
    linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE,
                       EXP_DEPTH, 0, 0, 0, 0, 0, false>(
        input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
        residual);
  } else if (exp_which == 0) {
    linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE,
                       EXP_DEPTH, 1, 1, 0, 0, 0, false>(
        input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
        residual);
  } else {
    linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE,
                       EXP_DEPTH, 0, 1, 0, 1, 1, false>(
        input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,
        residual);
  }
  mpk_group_sync();
  if (mpk_tid() == 0) {
    mpk_release(smem_cta);
  }
  return;
#endif
#endif
  using P0 = LinearPlan<3, WA, WB, WLdA, WLdB, WMma>;
  using P1 = LinearPlan<2, WA, WB, WLdA, WLdB, WMma>;
  using P2 = LinearPlan<1, WA, WB, WLdA, WLdB, WMma>;
  using F0 = LinearFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, P0>;
  using F1 = LinearFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, P1>;
  using F2 = LinearFootprint<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, P2>;
  constexpr bool HEAVY = (REDUCTION_SIZE / LIN_K_TILE) >= MPK_HEAVY_FORLOOP;
#if MPK_SEL_POLICY == 5
  // Decided from this instantiation's own template parameters, so the claim
  // below sees one constant candidate and, at one group per CTA, folds away
  // entirely.
  constexpr int _PREF =
      mpk_static_pick(mpk_a_static(F2::ATOM, F2::FL), F2::FL, F0::bytes,
                      F1::bytes, F2::bytes, F0::P, F1::P, F2::P,
                      MPK_ARENA_USABLE);
  int const need[3] = {_PREF == 0 ? F0::bytes : 0, _PREF == 1 ? F1::bytes : 0,
                       _PREF == 2 ? F2::bytes : 0};
#elif MPK_SEL_POLICY >= 3
  // The profile decides, so every compiled depth stays on the menu.
  int const need[3] = {F0::bytes, F1::bytes, F2::bytes};
#else
  // Heavy tasks offer only the deep variant so they end up alone; light ones
  // offer the packable depths and share.
  int const need[3] = {HEAVY ? F0::bytes : 0, HEAVY ? 0 : F1::bytes,
                       HEAVY ? 0 : F2::bytes};
#endif
  if (mpk_tid() == 0) {
    int pref = -1;
#if MPK_SEL_POLICY == 5
    pref = _PREF;
#elif MPK_SEL_POLICY >= 3
    // Depths come from the footprints, not the macros, so a variant clamped by
    // a short reduction loop is scored at the depth it will really run.
    int const depth[3] = {F0::P, F1::P, F2::P};
    constexpr int _SID = MPK_SHAPE_ID(log2_constexpr(BATCH_SIZE),
                                      log2_constexpr(F2::ATOM),
                                      log2_constexpr(F2::FL));
    static_assert(_SID >= 0 && _SID < MPK_NUM_SHAPES,
                  "shape id out of range");
    // Probing runs the shallowest variant deliberately. Sampling at the depth
    // the score already likes can only confirm an upper bound: a covered
    // pipeline has no stall to measure, so a comes back at zero and the score
    // concludes that depth was enough. The shallowest variant is the one most
    // likely to run short of loads, which is what makes the stall observable.
    // Hoisted out of the guarded region below: the sampling bit is read after
    // it, whichever arm compiles.
    bool _probe = false;
#if MPK_SEL_DEBUG == 1
    pref = 2;
#elif MPK_SEL_DEBUG == 2
    pref = -1;
#else
    // What this CTA already decided for this shape. A hit ends the matter
    // without touching global memory, which is the whole point: the two loads
    // it replaces sit on the one thread the entire group waits behind, and at
    // ~550ns per task they cost several times what the depth choice wins.
    signed char *const _pc = mpk_pick_arr(smem_cta);
#if MPK_REMAIN_W
    // Read off the cell the worker loop wrote, on this same thread.
    int const _rb = mpk_rem_bucket(mpk_rem_arr(smem_cta)[mpk_group_id()]);
#else
    int const _rb = 0;
#endif
    int const _key = _SID * MPK_PICK_BUCKETS + (_rb % MPK_PICK_BUCKETS);
    int const _cached =
        (MPK_SCORE_LIVE || MPK_TENANCY_W) ? 0 : _pc[_key];
    if (_cached > 0) {
      pref = _cached - 1;
    } else {
      bool _final = false;
      _probe = mpk_should_sample(_SID, &_final);
      if (!_probe) {
        // An unmeasured shape reads as a = 0 rather than declining to score.
        // That is the honest prior -- assume the loads are covered until a
        // stall says otherwise -- and it is the only answer available for a
        // reduction too short to sample, since the window [SKIP, FL-2) is
        // empty once FL drops to 4. It is also the right answer there: with no
        // stall to hide, the prologue term decides and the shallowest live
        // depth wins.
        // Seeded here rather than on every task: it is a property of the
        // shape, the score below is its only reader, and an unconditional
        // atomic on one shared address is what the other 143 workers are
        // queueing behind.
        {
          int const _sf = need[2] > 0 ? need[2] : need[1];
          atomicMax(&mpk_co_foot, _sf);
#if MPK_CO_FOOT_MIN
          atomicMin(&mpk_co_foot_lo, _sf);
#endif
        }
        int const _a = mpk_a_ema[_SID];
#if MPK_REMAIN_W
        int const _w = mpk_bucket_w(_rb);
#else
        int const _w = mpk_crit_w(_SID);
#endif
        pref = mpk_score_pick(smem_cta, _a > 0 ? _a - 1 : 0, F2::FL, need,
                              depth, _w);
        mpk_k_sel[_SID] = 1 + pref;
#if MPK_RW_HIST
        mpk_rw_note(mpk_rem_arr(smem_cta)[mpk_group_id()], pref);
#endif
        // Only once the budget is spent, so no CTA freezes a decision taken
        // from an estimate still moving under it.
        // Exact, not an approximation: with the weight quantised to the
        // bucket the answer is a function of the key and nothing else.
        if (_final && !MPK_SCORE_LIVE && !MPK_TENANCY_W) {
          _pc[_key] = (signed char)(1 + pref);
        }
      } else {
        // Shallowest candidate the report will accept. Below depth 3 the wait
        // drains the pipeline on every tile, so the stall carries no
        // information about coverage and mpk_a_report drops it.
        pref = (depth[2] >= 3) ? 2 : ((depth[1] >= 3) ? 1 : 0);
      }
    }
#endif // MPK_SEL_DEBUG
#endif // MPK_SEL_POLICY >= 3
    mpk_wsel_note(mpk_wsel_req, pref);
    mpk_claim(smem_cta, need, pref);
#if MPK_SEL_POLICY >= 3 && MPK_SEL_POLICY != 5
    // Rides in bit 2 of the selection cell so the group picks it up from the
    // barrier below instead of needing another broadcast.
    if (_probe) {
      mpk_sel_arr(smem_cta)[mpk_group_id()] |= 4;
    }
#endif
  }
  mpk_group_sync();
  int const _cell = mpk_selected(smem_cta);
  int const sel = _cell & 3;
  if (mpk_tid() == 0) {
    mpk_wsel_note(mpk_wsel_got, sel);
  }
#if MPK_SEL_POLICY == 5
  // Nothing samples, so the instrumented instantiation is unreachable and the
  // dispatch below compiles to one call per depth instead of two.
  constexpr bool smp = false;
#else
  bool const smp = (_cell & 4) != 0;
#endif
#define MPK_LIN_RUN(DEPTH)                                                     \
  do {                                                                         \
    if (smp) {                                                                 \
      linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE, \
                         DEPTH, WA, WB, WLdA, WLdB, WMma, true>(               \
          input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,  \
          residual);                                                           \
    } else {                                                                   \
      linear_kernel_impl<T, BATCH_SIZE, OUTPUT_SIZE, REDUCTION_SIZE, O_STRIDE, \
                         DEPTH, WA, WB, WLdA, WLdB, WMma, false>(              \
          input_ptr, weight_ptr, residual_ptr, output_ptr, num_active_tokens,  \
          residual);                                                           \
    }                                                                          \
  } while (0)
  if (sel == 0) {
    MPK_LIN_RUN(3);
  } else if (sel == 1) {
    MPK_LIN_RUN(2);
  } else {
    MPK_LIN_RUN(1);
  }
#undef MPK_LIN_RUN
  mpk_group_sync();
  if (mpk_tid() == 0) {
    mpk_release(smem_cta);
  }
}
} // namespace kernel
