/* Warp-group scoping and per-CTA arena allocation for MPK workers. */
#pragma once

#include "runtime_header.h"
#include "worker_config.h"

// Number of independent logical workers packed into one worker CTA.
#ifndef MPK_GROUPS_PER_CTA
#define MPK_GROUPS_PER_CTA 2
#endif

// How many of the compiled groups actually run. Groups at or above this index
// retire immediately, keeping the CTA shape of a MPK_GROUPS_PER_CTA build
// while leaving only this many logical workers alive.
#ifndef MPK_ACTIVE_GROUPS
#define MPK_ACTIVE_GROUPS 2
#endif

// Upper bound on the idle-worker poll backoff, in nanoseconds. 10 reproduces
// the original flat poll.
#ifndef MPK_POLL_BACKOFF_MAX
#define MPK_POLL_BACKOFF_MAX 10
#endif

#ifndef MPK_WORKER_MAP_GROUP_MAJOR
#define MPK_WORKER_MAP_GROUP_MAJOR 1
#endif

// KV stages in paged attention. Only 1 and 2 exist: the buffers are a named
// pair swapped on parity, not a circular array, so there is no third stage
// without rewriting the loop, and a third stage would cost 32768 bytes that
// nothing could pack around anyway.
#ifndef MPK_ATTN_PIPE
#define MPK_ATTN_PIPE 1
#endif

// Candidate buffer depths, deepest first. These are the ahead-of-time Twill
// variants the megakernel binary carries.
#ifndef MPK_DEEP_PIPE
#define MPK_DEEP_PIPE 4
#endif
#ifndef MPK_MID_PIPE
#define MPK_MID_PIPE 3
#endif
#ifndef MPK_SHALLOW_PIPE
#define MPK_SHALLOW_PIPE 2
#endif

// Depth for the expert GEMMs. Separate from the dense shallow candidate:
// that one is about what fits beside a neighbour, this one is the only
// depth three quarters of the model GEMM work ever runs at.
#ifndef MPK_MOE_PIPE
#define MPK_MOE_PIPE 2
#endif

// Let the expert GEMMs choose their depth at dispatch time like the dense ones,
// instead of running the single build-time MPK_MOE_PIPE. Their footprint is
// much larger than a dense tile's, so which of these fits beside a neighbour is
// a sharper question there than it is on the dense path.
#ifndef MPK_MOE_SEL
#define MPK_MOE_SEL 0
#endif
#ifndef MPK_MOE_DEEP_PIPE
#define MPK_MOE_DEEP_PIPE 4
#endif
#ifndef MPK_MOE_MID_PIPE
#define MPK_MOE_MID_PIPE 3
#endif
#ifndef MPK_MOE_SHALLOW_PIPE
#define MPK_MOE_SHALLOW_PIPE 2
#endif

// 0 = always take the shallowest candidate (no packing, fixed variant),
// 1 = equal slices, 2 = first-fit byte allocation with depth degradation,
// 3 = 2 plus a profile-derived preference for which depth to try first,
// 4 = equal slices with the depth chosen by score instead of by depth order.
#ifndef MPK_SEL_POLICY
#define MPK_SEL_POLICY 3
#endif

// Sampling of the K loop. Two clock64 reads per tile on one lane of one warp.
#ifndef MPK_PROFILE_N
#define MPK_PROFILE_N (MPK_SEL_POLICY >= 3)
#endif
// K tiles to let go by before sampling, so the pipeline is in steady state.
#ifndef MPK_PROFILE_SKIP
#define MPK_PROFILE_SKIP 2
#endif
// stall/II below this (Q8, so 13 is about 5%) counts as the load being hidden.
// What a second resident task is actually worth, in Q8. Measured on the Llama
// graph: 2x concurrency costs 1.89x per-task latency in the decode-heavy mix,
// so the extra tenant delivers 2/1.89 - 1 = 0.058 of a task's throughput.
// What one extra pipeline stage actually delays the first MMA by, as a Q8
// fraction of an initiation interval. Read off the shape x depth table: 0.21,
// 0.25, 0.20 and 0.32 for FL from 32 down to 4, against the 1.0 the old fill
// term assumed. The prologue's loads are issued back to back and overlap each
// other, so filling the buffer costs about one load latency in total rather
// than one interval per stage.
#ifndef MPK_FILL_PHI_Q8
#define MPK_FILL_PHI_Q8 64
#endif
#ifndef MPK_SIGMA_Q8
#define MPK_SIGMA_Q8 15
#endif
#ifndef MPK_COVERED_Q8
#define MPK_COVERED_Q8 13
#endif
// Short-circuits part of the selection path so its cost can be attributed.
// 0 normal, 1 force shallowest and skip the decision, 2 express no preference.
#ifndef MPK_SEL_DEBUG
#define MPK_SEL_DEBUG 0
#endif
// Instrumented tasks per shape before the estimate is frozen.
#ifndef MPK_PROFILE_SAMPLES
#define MPK_PROFILE_SAMPLES 8
#endif
// Where the shape table is handed back, in uint64 slots. Must sit past every
// event the profiler writes; the scripts allocate 20000 * 128.
#ifndef MPK_PROFILE_DUMP_OFF
#define MPK_PROFILE_DUMP_OFF (20000 * 128 - 256)
#endif

// A task whose reduction loop is at least this long dominates the critical
// path, and giving it a co-tenant stretches it far more than the extra
// concurrency is worth (measured: the longest task goes 23168 -> 46432 ns and
// sets the whole makespan). Such tasks offer only their deepest variant, whose
// footprint no longer leaves room for anyone else, so they run alone.
#ifndef MPK_HEAVY_FORLOOP
#define MPK_HEAVY_FORLOOP 999
#endif

// One signed char per (shape, bucket) living between MPK_PICK_OFF and
// MPK_REM_W_OFF, which is 512 bytes. With 256 shapes that allows two buckets,
// and buckets only do anything when the runtime remaining count is being read.
#if MPK_REMAIN_W
#define MPK_PICK_BUCKETS 2
#else
#define MPK_PICK_BUCKETS 1
#endif
// Ready tasks queued behind the one each group is about to run, one int per
// group, written by the worker loop and read by the score. 768..832 is the
// tail of the pick table's 512-byte region, unused while it holds one bucket
// per shape.
#define MPK_QD_OFF 768
#define MPK_REM_W_OFF 832
#define MPK_META_BYTES 896
#define MPK_LOCK_OFF 0
#define MPK_OFF_OFF 64
#define MPK_LEN_OFF 128
#define MPK_SEL_OFF 192
#define MPK_ACT_OFF 256
// One byte per shape id, holding 1 + the candidate index this CTA settled on.
// Zero means ask global. See mpk_pick_arr.
#define MPK_PICK_OFF 320
#define MPK_ARENA_USABLE                                                       \
  ((int)mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE - MPK_META_BYTES)
__device__ __forceinline__ int *mpk_act_cell(char *a) {
  return reinterpret_cast<int *>(a + MPK_ACT_OFF);
}
// Live groups in this CTA, and the arena each one may claim from. Both are
// launch-time quantities now, so a single binary covers a deep-and-alone
// configuration and a shallow-and-paired one.
__device__ __forceinline__ int mpk_active(char *a) {
  return *mpk_act_cell(a);
}
__device__ __forceinline__ int mpk_slice(char *a) {
  return MPK_ARENA_USABLE / mpk_active(a);
}

#define MPK_NUM_SHAPES 256
// BATCH_SIZE and the output atom are powers of two across the range linear.cuh
// accepts, so packing their logs gives a dense, collision-free id.
// The batch log gets its own three bits and is not biased. Biasing it by 3 made
// every task narrower than 8 rows produce a negative id, and a negative id is
// an out-of-bounds write into whatever precedes mpk_k_sel.
#define MPK_SHAPE_ID(BLOG2, ALOG2, FLLOG2)                                     \
  ((((BLOG2) & 7) << 5) | ((((ALOG2) - 4) & 3) << 3) |                         \
   ((FLLOG2) < 7 ? (FLLOG2) : 7))

// Stall per load in flight, in Q8, per shape class. A task at depth k keeps
// k-2 loads in flight and waits a/(k-2) of an interval on each, so this single
// number sizes the coverage term at every candidate depth. Held offset by one
// because zero is itself a measurement -- fully covered -- and something still
// has to mean that nobody has reported yet.
__device__ int mpk_a_ema[MPK_NUM_SHAPES];
// 1 + candidate index, written only so the host can read back what was picked.
__device__ int mpk_k_sel[MPK_NUM_SHAPES];
// Largest shallowest-variant footprint any shape in this graph has offered:
// the biggest neighbour a task has to be able to leave room for. Seeded by the
// wrappers, so it reflects the workload rather than a guess.
__device__ int mpk_co_foot = 0;
// 1 makes R ask whether the leftover holds the smallest shape in the graph
// rather than the largest. Seeded to something no footprint can exceed, so the
// first atomicMin is the one that sets it.
#ifndef MPK_CO_FOOT_MIN
#define MPK_CO_FOOT_MIN 0
#endif
__device__ int mpk_co_foot_lo = 1 << 30;

__device__ __forceinline__ int mpk_co_foot_ref() {
#if MPK_CO_FOOT_MIN
  int const v = mpk_co_foot_lo;
  return (v == (1 << 30)) ? 0 : v;
#else
  return mpk_co_foot;
#endif
}
// Tasks of each shape that have carried the instrumented variant.
__device__ int mpk_seen[MPK_NUM_SHAPES];

// True for the first MPK_PROFILE_SAMPLES tasks of a shape and false after, so
// the measurement cost is paid once per shape rather than once per task.
// Also reports whether the budget is spent, from the same load: that is the
// condition under which a is final and the pick may be cached per CTA.
__device__ __forceinline__ bool mpk_should_sample(int sid, bool *done) {
  if (mpk_seen[sid] >= MPK_PROFILE_SAMPLES) {
    *done = true;
    return false;
  }
  *done = false;
  return atomicAdd(&mpk_seen[sid], 1) < MPK_PROFILE_SAMPLES;
}

// Twill's score at each compiled depth, in integers:
//   eta(k) = 1/(1 + a/(k-2))  *  1/(1 + phi*(k-1)/FL),   times R(k)
// The first factor is coverage: a task at depth k keeps k-2 loads in flight,
// because the wait is cp_async_wait<PIPE_MAX - 2>, and loses a/(k-2) of an
// interval to each. It is a hyperbola rather than the clip it used to be --
// measured curves keep improving past the depth a clip calls sufficient.
// The second is the prologue, charged phi of an interval per stage.
// Depth 2 is excluded outright: wait<0> drains every copy on every tile, so it
// overlaps nothing. It survives only as a fallback for an arena too small to
// hold anything better.
// How much of the packing term a shape is willing to act on, Q8. 256 is the
// old behaviour; 0 is a shape that will not trade its own depth for a
// neighbour's slice. Filled from the graph at build time -- see the header
// comment on why this is not read at runtime.
#ifndef MPK_CRIT_N
#define MPK_CRIT_N 0
#endif
#ifndef MPK_CRIT_SIDS
#define MPK_CRIT_SIDS {22, 0, 0, 0}
#endif
#ifndef MPK_CRIT_WS
#define MPK_CRIT_WS {0, 256, 256, 256}
#endif

// Runtime criticality, from the trigger event's outstanding producer count.
// 0 keeps the compiled mpk_crit_w weights; 1 reads r per task.
#ifndef MPK_REMAIN_W
#define MPK_REMAIN_W 0
#endif

// Let the packing term follow the worker's own ready-queue depth instead of a
// launch-time constant. 0 restores the fixed weight.
#ifndef MPK_TENANCY_W
#define MPK_TENANCY_W 1
#endif
// Queue depth at or below which the machine is treated as short of tasks, so a
// co-tenant is worth its slice, and at or above which it is treated as
// oversubscribed, so the group runs alone as deep as the arena allows. Between
// them the weight is interpolated. Defaults bracket the measured crossover,
// which sits between 3.3 and 13.3 ready tasks per worker.
#ifndef MPK_QD_LO
#define MPK_QD_LO 2
#endif
#ifndef MPK_QD_HI
#define MPK_QD_HI 4
#endif
// The queue-depth cells live in the tail of the pick table's region, which is
// only free while that table holds one bucket per shape. Checked here rather
// than beside MPK_QD_OFF, which the preprocessor reaches before this knob has
// a value and would therefore never fire.
#if MPK_PICK_BUCKETS != 1 && MPK_TENANCY_W
#error "MPK_QD_OFF overlaps the pick table when it has more than one bucket"
#endif
// Lower bound on the weight, Q8. A task with r == 1 scores with the packing
// term switched off entirely at 0; raising the floor keeps some of it.
#ifndef MPK_REMAIN_W_FLOOR
#define MPK_REMAIN_W_FLOOR 0
#endif

// r, coarsened. Four levels is all the weight below resolves, and a small
// fixed key is what lets the decision be cached instead of recomputed.
__device__ __forceinline__ int mpk_rem_bucket(int r) {
  if (r <= 1) {
    return 0;
  }
  if (r <= 2) {
    return 1;
  }
  return (r <= 4) ? 2 : 3;
}

// w = 1 - 1/r in Q8 at the bucket's representative r, clamped to the floor.
// Written as a ternary chain and not a table: a four-int array indexed by a
// runtime value is exactly what nvcc puts in local memory, and this runs on
// the one thread the rest of the group is waiting behind.
__device__ __forceinline__ int mpk_bucket_w(int b) {
  int const w = (b == 0) ? 0 : ((b == 1) ? 128 : ((b == 2) ? 192 : 256));
  return (w < MPK_REMAIN_W_FLOOR) ? MPK_REMAIN_W_FLOOR : w;
}

// Where the worker loop parks r for the task it is about to run, one int per
// group. Written and read by the same thread, so it needs no fence.
// Written and read by the same thread, so it needs no fence.
__device__ __forceinline__ int *mpk_qd_arr(char *a) {
  return reinterpret_cast<int *>(a + MPK_QD_OFF);
}

__device__ __forceinline__ int *mpk_rem_arr(char *a) {
  return reinterpret_cast<int *>(a + MPK_REM_W_OFF);
}

__device__ __forceinline__ int mpk_crit_w(int sid) {
  int const s[4] = MPK_CRIT_SIDS;
  int const w[4] = MPK_CRIT_WS;
  int r = 256;
  for (int i = 0; i < 4; ++i) {
    if (i < MPK_CRIT_N && s[i] == sid) {
      r = w[i];
    }
  }
  return r;
}

// Stages that overlap with the one being computed: k stages leave k - 1
// loads outstanding, so 1 is what the buffer gives. 2 was the previous value
// and scores double buffering as covering nothing.
#ifndef MPK_COV_F
#define MPK_COV_F 1
#endif

// Whether the packing term reads the arena's current occupancy instead of
// assuming an empty one. Off restores the shape-only score.
#ifndef MPK_SCORE_LIVE
#define MPK_SCORE_LIVE 1
#endif

// Defined below; the score needs the held byte counts.
__device__ __forceinline__ int *mpk_len_arr(char *a);
__device__ __forceinline__ int mpk_group_id();
__device__ constexpr int mpk_static_eta(int k, int a_q8, int fl);

// w_q8 is by value: under MPK_TENANCY_W the queue depth replaces whatever the
// caller computed from the shape.
__device__ __forceinline__ int mpk_score_pick(char *arena, int a_q8, int fl,
                                              int const need[3],
                                              int const depth[3],
                                              int w_q8) {
  int const cap = mpk_active(arena);
#if MPK_TENANCY_W
  // How much work is waiting behind this group. The read is of a cell this
  // same thread wrote at fetch time.
  int const _qd = mpk_qd_arr(arena)[mpk_group_id()];
  if (_qd >= MPK_QD_HI) {
    // Oversubscribed. Concurrency is not the scarce thing -- per-task latency
    // is -- so run alone rather than shrink to make room for a neighbour.
    // Which depth to run alone at is still eta's question, and taking the
    // deepest answered it wrongly: depth 4 lost to depth 3 at every worker
    // count on the occupancy grid, by 0.87% at 144 workers and 1.69% at 16,
    // because the prologue it adds is never repaid at these reduction lengths.
    // This branch short-circuits the score, so it was deciding 69% of the
    // graph's tasks without consulting the term that knows that.
    int solo = -1, solo_s = -1;
    for (int i = 0; i < 3; ++i) {
      if (need[i] <= 0 || need[i] > MPK_ARENA_USABLE) {
        continue;
      }
      int const s = mpk_static_eta(depth[i], a_q8, fl);
      if (s > solo_s) {
        solo_s = s;
        solo = i;
      }
    }
    if (solo >= 0) {
      return solo;
    }
  }
  // Linear between the two thresholds. The measured curve is not linear -- it
  // peaks just above one task per worker and falls off on both sides -- but the
  // score only has to order three candidates, and the ordering flips once.
  w_q8 = (_qd <= MPK_QD_LO)
             ? 256
             : (256 * (MPK_QD_HI - _qd) / (MPK_QD_HI - MPK_QD_LO));
#endif
#if MPK_SCORE_LIVE
  // What the peers are holding right now. Racy by construction -- nothing is
  // locked here and a peer may claim between this read and ours -- but a claim
  // that loses the race waits, it does not corrupt, and a hint that is right
  // most of the time is what the score wants.
  int _held = 0;
  for (int j = 0; j < cap; ++j) {
    if (j != mpk_group_id()) {
      _held += mpk_len_arr(arena)[j];
    }
  }
  int const _free = MPK_ARENA_USABLE - _held;
#else
  int const _free = MPK_ARENA_USABLE;
#endif
  int best = -1, best_s = -1, fallback = -1;
  for (int i = 0; i < 3; ++i) {
    if (need[i] <= 0 || need[i] > MPK_ARENA_USABLE) {
      continue;
    }
#if MPK_SCORE_LIVE
    // Placeable now. A candidate over this would spin until a peer released,
    // and waiting for room to run deeper is worse than running shallow. If
    // none fit, fallback still answers.
    if (need[i] > _free) {
      continue;
    }
#endif
#if MPK_SEL_POLICY == 4
    if (need[i] > mpk_slice(arena)) {
      continue;
    }
#endif
    int const k = depth[i];
    if (fallback < 0 || depth[fallback] < k) {
      fallback = i;
    }
    // Depth 2 is a candidate like any other. It used to be skipped here
    // because the coverage term below evaluated it at zero, which is a
    // property of the old f and not of the pipeline.
    if (k < 2) {
      continue;
    }
    unsigned const f = (unsigned)(k - MPK_COV_F);
    // f/(f + a) in Q16, with a in Q8. 32-bit throughout: the numerator tops
    // out at 3<<24 and 64-bit division here costs more than the whole score.
    unsigned const cov = (f << 24) / ((f << 8) + (unsigned)a_q8);
    // fl/(fl + phi*(k-1)) in Q16, with phi in Q8. Good for FL up to 255.
    unsigned const fill = ((unsigned)fl << 24) /
                          (((unsigned)fl << 8) + (k - 1) * MPK_FILL_PHI_Q8);
#if MPK_SEL_POLICY == 4
    int const r = cap;
#else
    // Not how many of this task fit, but whether what is left over still
    // holds somebody else.
    int const rest = _free - need[i];
    int const mf = mpk_co_foot_ref();
    int r = 1 + ((mf > 0) ? (rest / mf) : 0);
    r = (r < cap) ? r : cap;
#endif
    // Q8. The first tenant is worth a whole task, the ones after it only what
    // the SM has left to give.
    int const r_q8 =
        256 + (((r > 1 ? r - 1 : 0) * MPK_SIGMA_Q8 * w_q8) >> 8);
    int const s = (int)((((unsigned long long)cov * fill) >> 16) * r_q8 >> 8);
    if (s > best_s) {
      best_s = s;
      best = i;
    }
  }
  return (best >= 0) ? best : (fallback >= 0 ? fallback : 2);
}

// Stall per load in flight, Q8, as measured on the shape x depth sweep. The
// axis that decides it is the output atom, which sets how much MMA work each
// loaded K-tile feeds: 64 columns cover the load almost entirely (0.023-0.031
// measured), 32 leave more exposed (0.051), 16 more still (0.082). A reduction
// under 8 tiles reports zero because the sampling window [SKIP, FL-2) has no
// interior left -- and zero is right there anyway, since with no stall to hide
// the prologue term decides.
__device__ constexpr int mpk_a_static(int atom, int fl) {
  if (fl < 8) {
    return 0;
  }
  if (atom <= 16) {
    return 21;
  }
  if (atom <= 32) {
    return 13;
  }
  return 8;
}

// eta(k) in Q16, the same coverage and prologue terms mpk_score_pick uses.
// R(k) is deliberately absent: how many tasks share an SM is a property of the
// arena at that instant, not of the shape, and it is the allocator's to decide.
__device__ constexpr int mpk_static_eta(int k, int a_q8, int fl) {
  if (k < 3) {
    return -1;
  }
  long long const f = k - 2;
  long long const cov = ((f << 24) / ((f << 8) + a_q8));
  long long const fill =
      (((long long)fl << 24) / (((long long)fl << 8) + (k - 1) * MPK_FILL_PHI_Q8));
  return (int)((cov * fill) >> 16);
}

// Best candidate for a shape, decided from its template parameters alone.
__device__ constexpr int mpk_static_pick(int a_q8, int fl, int b0, int b1,
                                         int b2, int p0, int p1, int p2,
                                         int arena) {
  int const nd[3] = {b0, b1, b2};
  int const dp[3] = {p0, p1, p2};
  int best = -1, best_s = -1, fallback = -1;
  for (int i = 0; i < 3; ++i) {
    if (nd[i] <= 0 || nd[i] > arena) {
      continue;
    }
    if (fallback < 0 || dp[fallback] < dp[i]) {
      fallback = i;
    }
    int const s = mpk_static_eta(dp[i], a_q8, fl);
    if (s > best_s) {
      best_s = s;
      best = i;
    }
  }
  return (best >= 0) ? best : (fallback >= 0 ? fallback : 2);
}

__device__ __forceinline__ int mpk_group_id() {
#if MPK_GROUPS_PER_CTA == 1
  return 0;
#else
  return threadIdx.x / NUM_THREADS;
#endif
}

// Per-worker tally of requested versus granted depth. Sized for 144 CTAs at up
// to four groups; the note is a no-op past the end rather than a wild write.
#ifndef MPK_WSEL
#define MPK_WSEL 1
#endif
#define MPK_WSEL_WORKERS 576
#define MPK_WSEL_DUMP_OFF (20000 * 128)
__device__ unsigned int mpk_wsel_req[MPK_WSEL_WORKERS * 3];
__device__ unsigned int mpk_wsel_got[MPK_WSEL_WORKERS * 3];

__device__ __forceinline__ void mpk_wsel_note(unsigned int *arr, int cand) {
#if MPK_WSEL
  int const w = blockIdx.x * MPK_GROUPS_PER_CTA + mpk_group_id();
  if (cand >= 0 && cand < 3 && w < MPK_WSEL_WORKERS) {
    atomicAdd(&arr[w * 3 + cand], 1u);
  }
#else
  (void)arr;
  (void)cand;
#endif
}

__device__ __forceinline__ int mpk_tid() {
#if MPK_GROUPS_PER_CTA == 1
  return threadIdx.x;
#else
  return threadIdx.x % NUM_THREADS;
#endif
}

 // Barrier 0 belongs to __syncthreads(), so groups take 1..G. A CTA has 16
 // hardware barriers, capping MPK_GROUPS_PER_CTA at 15.
 // G>=3 builds a CTA wider than 512 threads. bar.sync with a count of
 // NUM_THREADS inside that CTA does not return on sm_120, so the join is a
 // per-group counter. mpk_sw_barrier_init() must run once, with every thread
 // still in the CTA, before the first mpk_group_sync().
 #if MPK_GROUPS_PER_CTA >= 3
 // Zero-filled. A 768-thread __syncthreads does not return on this CTA, so the
 // first join cannot be a shared counter that itself needs a barrier to publish.
 __device__ int mpk_cta_cnt_g[128];
 __device__ int mpk_cta_gen_g[128];
 __device__ int mpk_cta_phase_g[128 * 1024];
 __device__ int mpk_sw_cnt_g[128 * 4];
 __device__ int mpk_sw_gen_g[128 * 4];
 __device__ int mpk_sw_phase_g[128 * 1024];

 __device__ __forceinline__ void mpk_cta_sync() {
   int const blk = (int)blockIdx.x;
   int const me = (int)threadIdx.x;
   int const n = (int)blockDim.x;
   int *phase_cell = &mpk_cta_phase_g[blk * 1024 + me];
   int const phase = *phase_cell;
   int *cnt = &mpk_cta_cnt_g[blk];
   int *gen = &mpk_cta_gen_g[blk];
   __threadfence_block();
   int const pos = atomicAdd(cnt, 1);
   if (pos == n - 1) {
     atomicExch(cnt, 0);
     __threadfence_block();
     atomicExch(gen, phase + 1);
   } else {
     while (*((volatile int *)gen) != phase + 1) {
       __nanosleep(32);
     }
     __threadfence_block();
   }
   *phase_cell = phase + 1;
 }
 #endif

 __device__ __forceinline__ void mpk_group_sync() {
 #if MPK_GROUPS_PER_CTA == 1
   __syncthreads();
 #elif MPK_GROUPS_PER_CTA >= 3
   int const blk = (int)blockIdx.x;
   int const g = mpk_group_id();
   int const me = (int)threadIdx.x;
   int *phase_cell = &mpk_sw_phase_g[blk * 1024 + me];
   int const phase = *phase_cell;
   int *cnt = &mpk_sw_cnt_g[blk * 4 + g];
   int *gen = &mpk_sw_gen_g[blk * 4 + g];
   __threadfence_block();
   int const pos = atomicAdd(cnt, 1);
   if (pos == NUM_THREADS - 1) {
     atomicExch(cnt, 0);
     __threadfence_block();
     atomicExch(gen, phase + 1);
   } else {
     while (*((volatile int *)gen) != phase + 1) {
       __nanosleep(32);
     }
     __threadfence_block();
   }
   *phase_cell = phase + 1;
 #else
   asm volatile("bar.sync %0, %1;" ::"r"(mpk_group_id() + 1), "r"(NUM_THREADS)
                : "memory");
 #endif
 }

__device__ __forceinline__ int *mpk_off_arr(char *a) {
  return reinterpret_cast<int *>(a + MPK_OFF_OFF);
}
__device__ __forceinline__ int *mpk_len_arr(char *a) {
  return reinterpret_cast<int *>(a + MPK_LEN_OFF);
}
__device__ __forceinline__ int *mpk_sel_arr(char *a) {
  return reinterpret_cast<int *>(a + MPK_SEL_OFF);
}
// This CTA's memory of what the score decided, so the decision is made once
// instead of re-read from global on every task. Safe to cache because the
// score depends only on a, and a is frozen once the sample budget is spent --
// which is the condition under which an entry may be written.
__device__ __forceinline__ signed char *mpk_pick_arr(char *a) {
  return reinterpret_cast<signed char *>(a + MPK_PICK_OFF);
}

__device__ __forceinline__ void mpk_alloc_init(char *a, int active) {
  *reinterpret_cast<int *>(a + MPK_LOCK_OFF) = 0;
  *mpk_act_cell(a) = active < 1 ? 1 : active;
  int const slice = MPK_ARENA_USABLE / (active < 1 ? 1 : active);
  for (int g = 0; g < MPK_GROUPS_PER_CTA; ++g) {
    mpk_off_arr(a)[g] = g * slice;
    mpk_len_arr(a)[g] = 0;
    mpk_sel_arr(a)[g] = 0;
  }
  for (int s = 0; s < MPK_NUM_SHAPES * MPK_PICK_BUCKETS; ++s) {
    mpk_pick_arr(a)[s] = 0;
  }
}

#ifndef MPK_CLAIM_DEBUG
#define MPK_CLAIM_DEBUG 0
#endif

__device__ __forceinline__ void mpk_lock(char *a) {
  int *l = reinterpret_cast<int *>(a + MPK_LOCK_OFF);
  while (atomicCAS(l, 0, 1) != 0) {
    __nanosleep(32);
  }
  __threadfence_block();
}

__device__ __forceinline__ void mpk_unlock(char *a) {
  __threadfence_block();
  atomicExch(reinterpret_cast<int *>(a + MPK_LOCK_OFF), 0);
}

// Lowest offset at which `need` bytes do not overlap any other group's live
// interval, or -1 if the arena cannot hold it. Caller holds the lock.
__device__ __forceinline__ int mpk_first_fit(char *a, int need, int self) {
  int *off = mpk_off_arr(a);
  int *len = mpk_len_arr(a);
  int cand = 0;
  for (int pass = 0; pass < MPK_GROUPS_PER_CTA + 1; ++pass) {
    bool moved = false;
    for (int g = 0; g < MPK_GROUPS_PER_CTA; ++g) {
      if (g == self || len[g] == 0) {
        continue;
      }
      if (cand < off[g] + len[g] && cand + need > off[g]) {
        cand = off[g] + len[g];
        moved = true;
      }
    }
    if (!moved) {
      break;
    }
  }
  return (cand + need <= MPK_ARENA_USABLE) ? cand : -1;
}

// Whether candidate i can be placed right now, and if so, place it. Caller
// holds the lock. Split out of mpk_claim so the search can try a preference
// first without materialising an order[] -- with a runtime pref that array's
// indices are data-dependent, and nvcc answers by spilling it to local memory,
// which is a round trip through L1 on the thread the whole group waits behind.
__device__ __forceinline__ bool mpk_try_place(char *a, int const need[3],
                                              int i, int g) {
  if (need[i] <= 0) {
    return false;
  }
#if MPK_SEL_POLICY == 1 || MPK_SEL_POLICY == 4
  // Equal slices: a candidate is admissible only if it fits one slice.
  if (need[i] > mpk_slice(a)) {
    return false;
  }
  int const o = g * mpk_slice(a);
#else
  int const o = mpk_first_fit(a, need[i], g);
  if (o < 0) {
    return false;
  }
#endif
  mpk_off_arr(a)[g] = o;
  mpk_len_arr(a)[g] = need[i];
  mpk_sel_arr(a)[g] = i;
  return true;
}

// Place a candidate that fits, trying `pref` first when the caller has one and
// otherwise running deepest to shallowest. Index 0 is the deepest; a size of 0
// marks a candidate that collapses onto another and should be skipped.
__device__ __forceinline__ void mpk_claim(char *a, int const need[3],
                                          int pref) {
  int const g = mpk_group_id();
#if MPK_GROUPS_PER_CTA == 1
  // No neighbour can want the space, so this is only a choice of which
  // candidate to run.
  int sel = -1;
  if (pref >= 0 && pref < 3 && need[pref] > 0 &&
      need[pref] <= MPK_ARENA_USABLE) {
    sel = pref;
  } else {
    for (int i = 0; i < 3; ++i) {
      if (need[i] > 0 && need[i] <= MPK_ARENA_USABLE) {
        sel = i;
        break;
      }
    }
  }
  if (sel < 0) {
    sel = 2;
  }
  // Held from the previous task, since nothing here releases it: if the
  // footprint has not changed there is nothing to place, which turns the claim
  // into a per-phase cost instead of a per-task one.
  if (mpk_len_arr(a)[g] == need[sel] && mpk_sel_arr(a)[g] == sel) {
    return;
  }
  mpk_off_arr(a)[g] = 0;
  mpk_len_arr(a)[g] = need[sel];
  mpk_sel_arr(a)[g] = sel;
#elif MPK_SEL_POLICY == 0
  // Fixed shallowest variant in an equal slice: the no-packing baseline.
  mpk_off_arr(a)[g] = g * mpk_slice(a);
  mpk_len_arr(a)[g] = need[2];
  mpk_sel_arr(a)[g] = 2;
#else
  int _spin = 0;
  for (;;) {
    mpk_lock(a);
    if (pref >= 0 && pref < 3 && mpk_try_place(a, need, pref, g)) {
      mpk_unlock(a);
      return;
    }
    for (int i = 0; i < 3; ++i) {
      if (i != pref && mpk_try_place(a, need, i, g)) {
        mpk_unlock(a);
        return;
      }
    }
    mpk_unlock(a);
    __nanosleep(128);
#if MPK_CLAIM_DEBUG
    if (++_spin == 400000) {
      printf("[claim stuck] blk=%d grp=%d need=%d/%d/%d  len=%d/%d "
             "off=%d/%d  usable=%d\n",
             (int)blockIdx.x, g, need[0], need[1], need[2],
             mpk_len_arr(a)[0], mpk_len_arr(a)[1], mpk_off_arr(a)[0],
             mpk_off_arr(a)[1], MPK_ARENA_USABLE);
      __trap();
    }
#else
    (void)_spin;
#endif
  }
#endif
}

__device__ __forceinline__ void mpk_release(char *a) {
#if MPK_GROUPS_PER_CTA == 1
  // Deliberately held. The next task re-places it only if it needs a different
  // footprint, so a run of same-shape tasks claims once. Safe only because a
  // lone group has no neighbour to starve -- with more groups, holding while
  // someone else spins in the retry loop above is a deadlock.
  (void)a;
#elif MPK_SEL_POLICY != 0
  mpk_lock(a);
  mpk_len_arr(a)[mpk_group_id()] = 0;
  mpk_unlock(a);
#else
  mpk_len_arr(a)[mpk_group_id()] = 0;
#endif
}

__device__ __forceinline__ int mpk_selected(char *a) {
  return mpk_sel_arr(a)[mpk_group_id()];
}

// Shared-memory high-water mark, for the motivation measurement only. Off by
// default and compiled out entirely when off.
#ifndef MPK_WATERMARK
#define MPK_WATERMARK 0
#endif
#define MPK_HWM_SLOTS 256
// Sits below the shape table, which occupies the last 128 slots.
#define MPK_HWM_DUMP_OFF (MPK_PROFILE_DUMP_OFF - MPK_HWM_SLOTS)
__device__ int mpk_hwm[MPK_HWM_SLOTS];

// Index-dependent, so a task that happens to write a constant the sentinel
// also holds still moves the mark.
__device__ __forceinline__ unsigned mpk_poison_word(int i) {
  return 0xA5A50000u ^ (unsigned)i;
}

__device__ __forceinline__ void mpk_poison(char *a) {
  unsigned *w = reinterpret_cast<unsigned *>(a + MPK_META_BYTES);
  int const n = MPK_ARENA_USABLE / 4;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    w[i] = mpk_poison_word(i);
  }
}

// Highest byte any task in this CTA disturbed. Every thread walks its own
// stride and one atomicMax folds them, rather than leaving 24576 loads to the
// group leader.
__device__ __forceinline__ void mpk_hwm_report(char *a) {
  unsigned const *w = reinterpret_cast<unsigned const *>(a + MPK_META_BYTES);
  int const n = MPK_ARENA_USABLE / 4;
  int hi = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    if (w[i] != mpk_poison_word(i)) {
      hi = i + 1;
    }
  }
  if (hi > 0 && blockIdx.x < MPK_HWM_SLOTS) {
    atomicMax(&mpk_hwm[blockIdx.x], MPK_META_BYTES + hi * 4);
  }
}

// Task types are small integers assigned by the compiler; 512 covers every one
// the generated graph uses with room to spare.
#define MPK_OP_SLOTS 512
#define MPK_OP_DUMP_OFF (MPK_HWM_DUMP_OFF - MPK_OP_SLOTS)
__device__ int mpk_op_hwm[MPK_OP_SLOTS];
__device__ int mpk_op_cnt[MPK_OP_SLOTS];

// Highest byte this one task disturbed, folded into the running maximum for
// its type. The arena was re-poisoned immediately before the task ran, so the
// mark belongs to this task alone and not to whatever the worker did earlier.
__device__ __forceinline__ void mpk_op_hwm_report(char *a, int op) {
  if (op < 0 || op >= MPK_OP_SLOTS) {
    return;
  }
  unsigned const *w = reinterpret_cast<unsigned const *>(a + MPK_META_BYTES);
  int const n = MPK_ARENA_USABLE / 4;
  int hi = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    if (w[i] != mpk_poison_word(i)) {
      hi = i + 1;
    }
  }
  if (hi > 0) {
    atomicMax(&mpk_op_hwm[op], MPK_META_BYTES + hi * 4);
  }
  if (threadIdx.x == 0) {
    atomicAdd(&mpk_op_cnt[op], 1);
  }
}

// How many producers a task's trigger event still owed at the moment the task
// began, itself included. Off by default: it costs one uncached acquire load
// per task, on the critical path of starting one.
#ifndef MPK_REMAIN_HIST
#define MPK_REMAIN_HIST 0
#endif
#define MPK_REM_SLOTS 512
#define MPK_REM_DUMP_OFF (MPK_OP_DUMP_OFF - 2 * MPK_REM_SLOTS)
__device__ unsigned long long mpk_rem_hist[MPK_REM_SLOTS];
// The width of the event as well, so tasks feeding a narrow merge can be told
// apart from tasks feeding the wide end-of-graph event they all share.
__device__ unsigned long long mpk_nt_hist[MPK_REM_SLOTS];

// Slot 0 collects everything the histogram cannot name, so a graph with wide
// fan-in still reports a total that adds up.
__device__ __forceinline__ void mpk_rem_note(int rem, int nt) {
  int b = (rem < 1) ? 1 : rem;
  if (b >= MPK_REM_SLOTS) {
    b = 0;
  }
  atomicAdd(&mpk_rem_hist[b], 1ull);
  int w = (nt < 1) ? 1 : nt;
  if (w >= MPK_REM_SLOTS) {
    w = 0;
  }
  atomicAdd(&mpk_nt_hist[w], 1ull);
}


// Which depth each r bucket ended up choosing. Off by default: one atomic per
// task on a 21-entry array, which is cheap but not free.
#ifndef MPK_RW_HIST
#define MPK_RW_HIST 0
#endif
#define MPK_RW_BUCKETS 7
#define MPK_RW_SLOTS (MPK_RW_BUCKETS * 3)
#define MPK_RW_DUMP_OFF (MPK_REM_DUMP_OFF - 32)
__device__ unsigned long long mpk_rw_hist[MPK_RW_SLOTS];

__device__ __forceinline__ int mpk_rw_bucket(int r) {
  if (r <= 1) {
    return 0;
  }
  if (r <= 2) {
    return 1;
  }
  if (r <= 4) {
    return 2;
  }
  if (r <= 8) {
    return 3;
  }
  if (r <= 16) {
    return 4;
  }
  return (r <= 64) ? 5 : 6;
}

__device__ __forceinline__ void mpk_rw_note(int r, int cand) {
  if (cand < 0 || cand > 2) {
    return;
  }
  atomicAdd(&mpk_rw_hist[mpk_rw_bucket(r) * 3 + cand], 1ull);
}

__device__ int mpk_dbg_stage[32];
__device__ int mpk_dbg_beg[512];
__device__ int mpk_dbg_end[512];

// Base of the region this group currently holds.
__device__ __forceinline__ char *mpk_smem(char *base) {
  return base + MPK_META_BYTES + mpk_off_arr(base)[mpk_group_id()];
}
