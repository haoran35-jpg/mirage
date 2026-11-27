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
#include "norm.cuh"
#include "reduction.cuh"
#include "rotary_embedding.cuh"
#include "smem_layout.cuh"
#include "tasks/common/common_header.cuh"
#include "tasks/hopper/norm_hopper.cuh"
#include "tasks/hopper/rotary_embedding_hopper.cuh"
#include "tasks/hopper/utils.cuh"

namespace kernel {

// Joins the 128 threads that stay in the stock task. The worker group is 256
// threads wide; on that path the upper half has already returned, so a
// NUM_THREADS barrier never completes. The warp-specialized path does not
// use this barrier.
// 0: every math warp copies K and V. 1, 2, 4: that many extra warps copy
// only V. The four math warps still own the 64 query rows and still copy K.
#ifndef MPK_ATTN_ROLE
#define MPK_ATTN_ROLE 0
#endif

__device__ __forceinline__ void attn_role_sync() {
#if MPK_ATTN_ROLE == 4
  mpk_group_sync();
#elif MPK_ATTN_ROLE == 1 || MPK_ATTN_ROLE == 2
  // Bars 5 and 12 are outside the group joins (1, 2), the split joins
  // (14, 15) and the linear role joins (3, 4 and 8, 9).
  int const bar = mpk_group_id() == 0 ? 5 : 12;
  constexpr int kArrive = MPK_ATTN_ROLE == 2 ? 192 : 160;
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "r"(kArrive) : "memory");
#endif
}

__device__ __forceinline__ void mpk_split_sync() {
  // Bars 1 and 2 are the worker-group joins. The threads that returned at
  // the top are already waiting on those, so this join uses 14 and 15.
  asm volatile("bar.sync %0, %1;" ::"r"(14 + mpk_group_id()), "r"(128)
               : "memory");
}

// Rotate-half RoPE over `num_rows` consecutive smem rows starting at `row0`.
// Row r uses position r / ROWS_PER_POS. Each thread owns whole (i, i + half)
// pairs, so the in-place update has no hazard and needs no mid-pass barrier.
// The caller joins afterwards.
template <typename T, typename SmemT, int HEAD_DIM, int ROWS_PER_POS>
__device__ __forceinline__ void attn_rope_rows(SmemT smem,
                                               T const *cos_ptr,
                                               T const *sin_ptr,
                                               int num_rows,
                                               int row0) {
  constexpr int HALF = HEAD_DIM / 2;
  int const total = num_rows * HALF;
#pragma unroll 4
  for (int idx = mpk_tid(); idx < total; idx += 128) {
    int const r = idx / HALF;
    int const i = idx % HALF;
    int const pos = r / ROWS_PER_POS;
    T const *c = cos_ptr + pos * HEAD_DIM;
    T const *s = sin_ptr + pos * HEAD_DIM;
    float const c0 = static_cast<float>(c[i]);
    float const s0 = static_cast<float>(s[i]);
    float const c1 = static_cast<float>(c[i + HALF]);
    float const s1 = static_cast<float>(s[i + HALF]);
    float const x0 = static_cast<float>(smem.at(row0 + r, i));
    float const x1 = static_cast<float>(smem.at(row0 + r, i + HALF));
    smem.at(row0 + r, i) = static_cast<T>(x0 * c0 - x1 * s0);
    smem.at(row0 + r, i + HALF) = static_cast<T>(x1 * c1 + x0 * s1);
  }
}

// .cg keeps the line in L2 only, so two workers on one SM do not evict
// each other's L1. L2::128B fills the line behind the 16-byte chunk.
template <typename T, int BYTES = 16>
__device__ __forceinline__ void attn_cp(T *smem_ptr, T const *gmem_ptr) {
  uint32_t smem_int_ptr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(
                   smem_int_ptr),
               "l"(gmem_ptr),
               "n"(BYTES),
               "r"(BYTES));
}

#include "attn_split_ws.cuh"

// The profiled tile spent 22162 cycles in QK+softmax+PV and 1961+2699 in the
// two copies. A second warp group issuing those copies was slower. K is
// already in flight across softmax+PV. V is committed as its own cp.async
// group so it stays in flight across QK+softmax, and the 4 math warps keep
// the m16n16k16 issue width. The claim is unchanged, so both workers fit.
#ifndef MPK_ATTN_KVPIPE
#define MPK_ATTN_KVPIPE 0
#endif

__device__ int attn_pipe_n = 0;
__device__ unsigned attn_pipe_waitk[40];
__device__ unsigned attn_pipe_qk[40];
__device__ unsigned attn_pipe_soft[40];
__device__ unsigned attn_pipe_waitv[40];
__device__ unsigned attn_pipe_pv[40];

__device__ void attn_pipe_dump() {
  int n = attn_pipe_n;
  if (n > 40) {
    n = 40;
  }
  printf("ATTN_PIPE n=%d\n", n);
  printf("ATTN_PIPE_CLK waitK n=%d", n);
  for (int i = 0; i < n; ++i) {
    printf(" %u", attn_pipe_waitk[i]);
  }
  printf("\nATTN_PIPE_CLK QK n=%d", n);
  for (int i = 0; i < n; ++i) {
    printf(" %u", attn_pipe_qk[i]);
  }
  printf("\nATTN_PIPE_CLK softmax n=%d", n);
  for (int i = 0; i < n; ++i) {
    printf(" %u", attn_pipe_soft[i]);
  }
  printf("\nATTN_PIPE_CLK waitV n=%d", n);
  for (int i = 0; i < n; ++i) {
    printf(" %u", attn_pipe_waitv[i]);
  }
  printf("\nATTN_PIPE_CLK PV n=%d", n);
  for (int i = 0; i < n; ++i) {
    printf(" %u", attn_pipe_pv[i]);
  }
  printf("\n");
}

// NOTE(Jinchen): this task implements the paged attention where a causal mask
// is applied. In each task, we process one request with one or more tokens
template <typename T,
          int NUM_QO_HEADS,
          int NUM_KV_HEADS,
          int NUM_QO_GROUPS,
          int KV_CACHE_STRIDE,
          int QKV_STRIDE,
          int O_STRIDE,
          int HEAD_DIM,
          int SEQ_LEN,
          int MAX_SEQ_LEN,
          int PAGE_SIZE,
          int MAX_TOKENS = 8,
          bool PARTITION_KV = true,
          int NUM_KV_CHUNKS = 1>
__device__ __forceinline__ void
    multitoken_paged_attention_task_impl_32_64_split_kv(
        void const *qkv_ptr,
        void *paged_k_cache_ptr,
        void *paged_v_cache_ptr,
        void *output_ptr,
        int const *qo_indptr_buffer_ptr,
        int const *paged_kv_indptr_buffer_ptr,
        int const *paged_kv_indices_buffer_ptr,
        int const *paged_kv_last_page_len_buffer_ptr,
        int16_t request_id,
        bool qk_norm,
        bool rope,
        void const *q_norm_weight_ptr,
        void const *k_norm_weight_ptr,
        void const *cos_ptr,
        void const *sin_ptr,
        float q_eps,
        float k_eps,
        void *lse,
        int kv_idx) {

  constexpr int NUM_QO_PER_KV = NUM_QO_HEADS / NUM_KV_HEADS;

  // Q is copied into registers after RoPE, and V reuses that smem. K keeps
  // its own tile, so the next K can be in flight while PV reads V. The
  // claim stays one Q-sized region plus one K tile, and two copies fit.
  // 128 threads stay in the kernel.
#ifndef MPK_SPLIT_KV_TILE
#define MPK_SPLIT_KV_TILE 48
#endif
#ifndef MPK_NSA
#define MPK_NSA 0
#endif
  constexpr int CP_CHUNK_SIZE = 16 / sizeof(T);
  constexpr int KV_TILE_SIZE = MPK_SPLIT_KV_TILE;
#if MPK_NSA
  // Tile 48 is the width the pipelined split kernel already sustains, and
  // two copies (about 82 KB) still fit beside each other in the 96384 B arena.
  static_assert(KV_TILE_SIZE == 48, "NSA keeps the tile-48 pipeline");
#ifndef MPK_NSA_WINDOW
#define MPK_NSA_WINDOW 512
#endif
#ifndef MPK_NSA_TOPK
#define MPK_NSA_TOPK 1
#endif
#ifndef MPK_NSA_CMP_BASE
#error "MPK_NSA_CMP_BASE is the first token row of the compressed tail"
#endif
#endif
  constexpr int MAX_PAGES_PER_REQUEST =
      (MAX_SEQ_LEN + PAGE_SIZE - 1) / PAGE_SIZE;
  constexpr int THREADS_PER_WARPGROUP = 128;
  constexpr int CONSUMER_WARPGROUPS = 1;
  constexpr int kAttnThreads = 128;

  // 6 + group id lands on the Load/Compute pass barrier of the other worker.
  constexpr int CONSUMER_WARPGROUP_SYNC_BARRIER_ID = 10;

  // NOTE(Jinchen): we use m16n16k16 mma to compute matrix multiplication
  // constexpr int MMA_ITERS_M = (MAX_TOKENS * NUM_QO_PER_KV  + 15) / 16;

  // The activation tensor holds every request in the batch. This task is one
  // request, and prepare_next_batch caps that request at 16 rows.
  constexpr int Q_ROWS = MAX_TOKENS < 16 ? MAX_TOKENS : 16;
  constexpr int NUM_Q = Q_ROWS * NUM_QO_PER_KV;

  // constexpr int NUM_WARPS_Q = (NUM_Q  <= 16) ? 1 : 4;
  constexpr int HEAD_DIM_COPY_ITER = HEAD_DIM / CP_CHUNK_SIZE;

  constexpr int HEAD_DIM_ITER = HEAD_DIM / 16;

  constexpr int NUM_ITER_QK_N = (KV_TILE_SIZE / (16));

  constexpr int GLOBAL_ITERS_M = (NUM_Q + 64 - 1) / 64;

  // now we don't support iteration over Q
  //  assert(GLOBAL_ITERS_M == 1);
  //  the scale factor for normalization in softmax
  float const sm_scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM)) * log2e;

  // size_t KV_CACHE_OFFSET = kv_idx * SEQ_LEN;

  int warp_idx = warp_id();
  int lane_idx = lane_id();

  int const first_token_pos = qo_indptr_buffer_ptr[request_id];
  int const last_token_pos = qo_indptr_buffer_ptr[request_id + 1];
  // Exit the current task is number of query tokens is zero
  if (first_token_pos == last_token_pos) {
    return;
  }
  int const num_tokens = last_token_pos - first_token_pos;

  // NOTE(Jinchen): to simplify the implementation, we assume that the metadata
  // of the paged KV cache includes the new tokens, i.e., spaces are allocated
  // before the request is processed, while the real data is copied into the
  // corresponding pages after that
  int const first_page_pos = paged_kv_indptr_buffer_ptr[request_id];
  int const last_page_pos = paged_kv_indptr_buffer_ptr[request_id + 1];
  int const num_pages = last_page_pos - first_page_pos;
  int seq_len = (num_pages - 1) * PAGE_SIZE +
                paged_kv_last_page_len_buffer_ptr[request_id];

  int const global_seq_len = seq_len;

  seq_len = PARTITION_KV ? (((seq_len - kv_idx * SEQ_LEN) >= SEQ_LEN)
                                ? SEQ_LEN
                                : (seq_len - kv_idx * SEQ_LEN))
                         : seq_len;

  if (seq_len <= 0) {
    return;
  }

  int kv_cache_offset = PARTITION_KV ? kv_idx * SEQ_LEN : 0;

  // Sliding window: query t sees keys in (qpos - W, qpos]. The earliest key
  // any query of this task needs belongs to the first one.
#ifndef MPK_SWA_WINDOW
#define MPK_SWA_WINDOW 0
#endif
#ifndef MPK_SWA_SKIP
#define MPK_SWA_SKIP 1
#endif
  int swa_iter0 = 0;
#if MPK_SWA_WINDOW > 0 && MPK_SWA_SKIP
  {
    int const win_lo = (global_seq_len - num_tokens) - MPK_SWA_WINDOW + 1;
    if (kv_cache_offset + seq_len <= win_lo) {
      return;
    }
    swa_iter0 = max(win_lo - kv_cache_offset, 0) / KV_TILE_SIZE;
  }
#endif
  // if(mpk_tid() == 0){
  //   printf("seq_len %d, global_seq_len %d, kv_cache_offset %d\n", seq_len,
  //   global_seq_len, kv_cache_offset);
  // }

  // valid_lens = [seq_len - num_tokens + 1 + i for i in range(num_tokens)]
  // seq_len = 7 * 64 + 64 = 512
  // num tokens = 8
  // One table per worker. The two workers on this CTA may hold different
  // requests, and a shared table would mix their pages.
  __shared__ __align__(16) int page_tables[2][MAX_PAGES_PER_REQUEST];
  T const *__restrict__ d_q =
      reinterpret_cast<T const *>(qkv_ptr) + first_token_pos * QKV_STRIDE;
  T const *__restrict__ d_k = d_q + NUM_QO_PER_KV * HEAD_DIM;
  T const *__restrict__ d_v = d_k + HEAD_DIM;
  T *__restrict__ d_paged_k_cache = reinterpret_cast<T *>(paged_k_cache_ptr);
  T *__restrict__ d_paged_v_cache = reinterpret_cast<T *>(paged_v_cache_ptr);
  T *__restrict__ d_output =
      reinterpret_cast<T *>(output_ptr) + first_token_pos * O_STRIDE;
  extern __shared__ char smem_cta[];

  // Dense Llama path: warps 4-7 issue copies, warps 0-3 keep the math.
  // NSA, sliding window, and QK-norm stay on the 128-thread kernel.
  // attn_fast 0 samples Load/Compute, 1 stays there, 2 is the K/V split.
  // 3 leaves this gate and runs the deeper cp.async pipeline below.
  int const attn_mode = MPK_ATTN_FAST ? *((volatile int *)&attn_fast) : 0;
  if (attn_mode != 3 && !MPK_ATTN_KVPIPE && MPK_ATTN_SPLIT_WS &&
      NUM_THREADS == 256 && MPK_NSA == 0 && MPK_SWA_WINDOW == 0 && !qk_norm) {
    if (mpk_tid() < 128) {
      for (int i = mpk_tid(); i < num_pages; i += 128) {
        page_tables[mpk_group_id()][i] =
            paged_kv_indices_buffer_ptr[first_page_pos + i];
      }
    }
    mpk_group_sync();
    split_ws_exec<T, NUM_QO_HEADS, NUM_KV_HEADS, NUM_QO_GROUPS, KV_CACHE_STRIDE,
                  QKV_STRIDE, O_STRIDE, HEAD_DIM, PAGE_SIZE, Q_ROWS,
                  KV_TILE_SIZE, PARTITION_KV, NUM_KV_CHUNKS>(
        smem_cta, page_tables[mpk_group_id()], d_q, d_k, d_v, d_paged_k_cache,
        d_paged_v_cache, d_output,
        static_cast<T const *>(cos_ptr), static_cast<T const *>(sin_ptr), lse,
        seq_len, global_seq_len, num_tokens, kv_cache_offset, first_token_pos,
        rope);
    return;
  }
  constexpr int kRoleVThreads = MPK_ATTN_ROLE == 4   ? 128
                                : MPK_ATTN_ROLE == 2 ? 64
                                : MPK_ATTN_ROLE == 1 ? 32
                                                     : 0;
  bool const v_loader = kRoleVThreads > 0 && mpk_tid() >= 128 &&
                        mpk_tid() < 128 + kRoleVThreads;
  if (!v_loader && mpk_tid() >= 128) {
    return;
  }
  bool const attn_deep =
      MPK_ATTN_FAST && *((volatile int *)&attn_fast) == 3;
  int *page_indices = page_tables[mpk_group_id()];
  if (!v_loader) {
    for (int i = mpk_tid(); i < num_pages; i += kAttnThreads) {
      page_indices[i] = paged_kv_indices_buffer_ptr[first_page_pos + i];
    }
    mpk_split_sync();
  }

  // DTensors' layouts
  using QDmem =
      dmem_row_const<T, Q_ROWS, HEAD_DIM * NUM_QO_PER_KV, QKV_STRIDE>;
  using KVDmem = dmem_row_const<T, Q_ROWS, HEAD_DIM, QKV_STRIDE>;
  using KVCacheDmem = dmem_row<T, KV_TILE_SIZE, HEAD_DIM, KV_CACHE_STRIDE>;
  using ODmem = dmem_row<T, Q_ROWS, HEAD_DIM * NUM_QO_PER_KV, O_STRIDE>;

  QDmem q_dmem(d_q);
  KVDmem k_dmem(d_k), v_dmem(d_v);
  KVCacheDmem paged_k_cache_dmem(d_paged_k_cache),
      paged_v_cache_dmem(d_paged_v_cache);
  ODmem o_dmem(d_output);

  // STensors' offsets and sizes
  constexpr size_t ZERO_BUFFER_OFFSET = 0;
  constexpr size_t ZERO_BUFFER_SIZE = sizeof(T) * 8;

  constexpr size_t S_Q_OFFSET = ZERO_BUFFER_OFFSET + ZERO_BUFFER_SIZE;
  constexpr size_t S_Q_SIZE = sizeof(T) * Q_ROWS * NUM_QO_PER_KV * HEAD_DIM;

  constexpr size_t S_K_OFFSET = S_Q_OFFSET + S_Q_SIZE;
  constexpr size_t S_K_SIZE = sizeof(T) * KV_TILE_SIZE * HEAD_DIM;

  constexpr size_t S_K_BUFFER_OFFSET = S_K_OFFSET;
  constexpr size_t S_K_BUFFER_SIZE = 0;

  // K and V are both resident, so one round trip brings in a whole tile and
  // V is never queued behind QK. The tile is 48 rows so Q + K + V is 41 KB
  // and two copies fit in one CTA.
  constexpr size_t S_V_OFFSET = S_K_OFFSET + S_K_SIZE;
  constexpr size_t S_V_SIZE = S_K_SIZE;

  constexpr size_t S_V_BUFFER_OFFSET = S_V_OFFSET;
  constexpr size_t S_V_BUFFER_SIZE = 0;

  // align to size of float
  constexpr size_t S_Q_NORM_SUM_OFFSET =
      ((S_V_OFFSET + S_V_SIZE + sizeof(float) - 1) &
       ~size_t(sizeof(float) - 1));
  constexpr size_t S_Q_NORM_SUM_SIZE =
      sizeof(float) * 4; // 4 floats for 4 warps

  constexpr size_t S_K_NORM_SUM_OFFSET =
      S_Q_NORM_SUM_OFFSET + S_Q_NORM_SUM_SIZE;

  constexpr size_t S_K_NORM_SUM_SIZE = sizeof(float) * 4;

  // stage2 flash meta buffer

  // Warps 4..7 return before the math. Sizing the scratch for them pushes
  // the claim to 70 KB and the second worker cannot enter.
  constexpr int kAttnScratchThreads = NUM_THREADS < 128 ? NUM_THREADS : 128;
  constexpr size_t S_M_BUFFER_OFFSET = ZERO_BUFFER_OFFSET + ZERO_BUFFER_SIZE;
  constexpr size_t S_M_BUFFER_SIZE =
      sizeof(float) * GLOBAL_ITERS_M * kAttnScratchThreads * 2;

  constexpr size_t S_D_BUFFER_OFFSET = S_M_BUFFER_OFFSET + S_M_BUFFER_SIZE;
  constexpr size_t S_D_BUFFER_SIZE =
      sizeof(float) * GLOBAL_ITERS_M * kAttnScratchThreads * 2;

  constexpr size_t S_O_BUFFER_OFFSET = S_D_BUFFER_OFFSET + S_D_BUFFER_SIZE;
  constexpr size_t S_O_BUFFER_SIZE =
      sizeof(float) * GLOBAL_ITERS_M * kAttnScratchThreads * 64;

  // stage3 output buffer
  constexpr size_t S_O_OFFSET = ZERO_BUFFER_OFFSET + ZERO_BUFFER_OFFSET;
  // constexpr size_t S_O_SIZE = S_Q_SIZE;

  // The m/d/o scratch above is never touched by this kernel, so it does not
  // belong in the claim. The tile, not the scratch, sets the footprint.
  constexpr size_t S_TOTAL_RAW = S_K_NORM_SUM_OFFSET + S_K_NORM_SUM_SIZE;
  constexpr size_t S_TOTAL_OFFSET = (S_TOTAL_RAW + 127) & ~size_t(127);
  static_assert(S_TOTAL_OFFSET >= S_Q_SIZE + ZERO_BUFFER_SIZE,
                "output staging reuses the Q region");
  // if (mpk_tid() == 0){
  //   printf("S_TOTAL_OFFSET %llu, MAX_DYNAMIC_SHARED_MEMORY_SIZE %llu\n",
  //   S_TOTAL_OFFSET, mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE);
  // }
  static_assert(S_TOTAL_OFFSET <= MPK_ARENA_USABLE);
#ifndef MPK_SPLIT_REQUIRE_TWO
#define MPK_SPLIT_REQUIRE_TWO 1
#endif
  static_assert(!MPK_SPLIT_REQUIRE_TWO ||
                    2 * S_TOTAL_OFFSET <= MPK_ARENA_USABLE,
                "two attention chunks must fit in one CTA");

  if (mpk_tid() == 0) {
    int const need[3] = {(int)(S_TOTAL_OFFSET), 0, 0};
    mpk_claim(smem_cta, need, 0);
  }
  if (!v_loader) {
    mpk_split_sync();
  }
#if MPK_ATTN_ROLE != 0
  // Claim and the page table are visible to the V warps after this join.
  attn_role_sync();
#endif
  char *smem = mpk_smem(smem_cta);

  T *zero_buf = reinterpret_cast<T *>(smem + ZERO_BUFFER_OFFSET);
  clear_smem_buffer<T, 8>(zero_buf);
  T *s_q = reinterpret_cast<T *>(smem + S_Q_OFFSET);
  T *s_k = reinterpret_cast<T *>(smem + S_K_OFFSET);
  T *s_k_buffer = reinterpret_cast<T *>(smem + S_K_BUFFER_OFFSET);
  T *s_v = reinterpret_cast<T *>(smem + S_V_OFFSET);
  T *s_v_buffer = reinterpret_cast<T *>(smem + S_V_BUFFER_OFFSET);
  T *s_o = reinterpret_cast<T *>(smem + S_O_OFFSET);

  float *s_q_norm_sum = reinterpret_cast<float *>(smem + S_Q_NORM_SUM_OFFSET);
  float *s_k_norm_sum = reinterpret_cast<float *>(smem + S_K_NORM_SUM_OFFSET);
  // float *s_m_buffer = reinterpret_cast<float *>(smem + S_M_BUFFER_OFFSET);
  // float *s_d_buffer = reinterpret_cast<float *>(smem + S_D_BUFFER_OFFSET);
  // float *s_o_buffer = reinterpret_cast<float *>(smem + S_O_BUFFER_OFFSET);

  // STensors' layouts
  using ZeroBufferSmem = smem_row<T, 0, 0, 0, 1, 8, 8>;
  using QOSmem = smem_row_tiled<T,
                                3,
                                3,
                                3,
                                Q_ROWS * NUM_QO_PER_KV,
                                HEAD_DIM,
                                HEAD_DIM>;
  using KVSmem = smem_row_tiled<T, 3, 3, 3, KV_TILE_SIZE, HEAD_DIM, HEAD_DIM>;

  // using QSmem = smem_row_tiled_new<T, 3, 3, 3, MAX_TOKENS * NUM_QO_PER_KV,
  // HEAD_DIM, HEAD_DIM>;
  ZeroBufferSmem zero_buffer(zero_buf);
  QOSmem q_smem(s_q);
  QOSmem o_smem(s_o);
  KVSmem k_smem(s_k), v_smem(s_v);
  KVSmem k_buffer_smem(s_k_buffer), v_buffer_smem(s_v_buffer);

  int const num_iters = (seq_len + KV_TILE_SIZE - 1) / KV_TILE_SIZE;
  int curr_iter_len = min(seq_len - swa_iter0 * KV_TILE_SIZE, KV_TILE_SIZE);

#if MPK_ATTN_ROLE != 0
  // V warps copy V for the whole chunk. Each tile meets the math warps
  // once before PV and once after, so the single V buffer stays put.
  if (v_loader) {
    int const local = mpk_tid() - 128;
    int seq_base = swa_iter0 * KV_TILE_SIZE;
    int rows = curr_iter_len;
    for (int iter = swa_iter0; iter < num_iters; ++iter) {
      for (int chunk_idx = local; chunk_idx < rows * HEAD_DIM_COPY_ITER;
           chunk_idx += kRoleVThreads) {
        int const dst_row = chunk_idx / HEAD_DIM_COPY_ITER;
        int const col = (chunk_idx % HEAD_DIM_COPY_ITER) * CP_CHUNK_SIZE;
        int const pos = dst_row + seq_base + kv_cache_offset;
        if (pos < global_seq_len - num_tokens) {
          int const src_row =
              page_indices[pos / PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE;
          attn_cp(v_smem(dst_row, col), paged_v_cache_dmem(src_row, col));
        } else {
          int const src_row = dst_row + seq_base - (seq_len - num_tokens);
          attn_cp(v_smem(dst_row, col), v_dmem(src_row, col));
        }
      }
      cp_async_fence();
      cp_async_wait<0>();
      attn_role_sync();
      attn_role_sync();
      if (iter + 1 < num_iters) {
        seq_base += rows;
        rows = min(seq_len - seq_base, KV_TILE_SIZE);
      }
    }
    return;
  }
#endif

  // printf("num_iters %d, curr_iter_len %d, seq_len %d, num_tokens %d\n",
  // num_iters, curr_iter_len, seq_len, num_tokens);
  // PAGE_SIZE = 4
  // if(mpk_tid() == 0){
  //   printf("seq_length %d, %d, %d, %d, %d\n", seq_len, KV_TILE_SIZE,
  //   num_pages, PAGE_SIZE, paged_kv_last_page_len_buffer_ptr[request_id]);
  // }
  int cp_finished_seq_len = 0;
  // assert no leafover to be handled when loading qkv
  static_assert(HEAD_DIM % CP_CHUNK_SIZE == 0);

  // Loads look the page up per row, so the tile need not divide the page.
  // The write-back of new K/V rows still takes one page per tile; the new
  // rows start on a multiple of 16 and PAGE_SIZE is a multiple of 16, so a
  // run of at most 16 of them stays inside one page.
  static_assert(PAGE_SIZE % 16 == 0 && KV_TILE_SIZE % 16 == 0);

  // 8 * 4 * 16(8 bytes per load)
#pragma unroll
  for (int chunk_idx = mpk_tid();
       chunk_idx < num_tokens * NUM_QO_PER_KV * HEAD_DIM_COPY_ITER;
       chunk_idx += kAttnThreads) {

    int src_row = chunk_idx / (NUM_QO_PER_KV * HEAD_DIM_COPY_ITER);
    int src_col =
        (chunk_idx % (NUM_QO_PER_KV * HEAD_DIM_COPY_ITER)) * CP_CHUNK_SIZE;

    int dst_row = src_row * NUM_QO_PER_KV + src_col / HEAD_DIM;
    int dst_col = src_col % HEAD_DIM;
    attn_cp(q_smem(dst_row, dst_col), (q_dmem(src_row, src_col)));
  }

  // Brings the next `rows` rows of K and V into the two tiles with one fence.
  // The tile is not a divisor of the page, so the page is looked up per row.
  auto issue_kv = [&](int rows, bool do_k, bool do_v) {
#pragma unroll 2
    for (int chunk_idx = mpk_tid(); chunk_idx < rows * HEAD_DIM_COPY_ITER;
         chunk_idx += kAttnThreads) {
      int dst_row = chunk_idx / HEAD_DIM_COPY_ITER;
      int col = (chunk_idx % HEAD_DIM_COPY_ITER) * CP_CHUNK_SIZE;
      int const pos = dst_row + cp_finished_seq_len + kv_cache_offset;
      if (pos < global_seq_len - num_tokens) {
        int const src_row =
            page_indices[pos / PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE;
        if (do_k) {
          attn_cp(k_smem(dst_row, col), paged_k_cache_dmem(src_row, col));
        }
        if (do_v) {
          attn_cp(v_smem(dst_row, col), paged_v_cache_dmem(src_row, col));
        }
      } else {
        int const src_row =
            dst_row + cp_finished_seq_len - (seq_len - num_tokens);
        if (do_k) {
          attn_cp(k_smem(dst_row, col), k_dmem(src_row, col));
        }
        if (do_v) {
          attn_cp(v_smem(dst_row, col), v_dmem(src_row, col));
        }
      }
    }
    cp_async_fence();
  };
  // Bits of iters this chunk attends. cmp is the subset that attends as one
  // mean token; the rest of keep is raw K/V (window, sink, or selected).
  uint32_t nsa_keep = 0xffffffffu;
  uint32_t nsa_cmp = 0;
  uint32_t nsa_win = 0xffffffffu;
  bool nsa_cmp_iter = false;
  bool nsa_pack_iter = false;
  bool nsa_dense = false;
  int nsa_pack_len = 0;
#if MPK_NSA
  cp_async_fence();
  cp_async_wait<0>();
  mpk_split_sync();
  if (rope) {
    attn_rope_rows<T, QOSmem, HEAD_DIM, NUM_QO_PER_KV>(
        q_smem,
        static_cast<T const *>(cos_ptr) +
            (global_seq_len - num_tokens) * HEAD_DIM,
        static_cast<T const *>(sin_ptr) +
            (global_seq_len - num_tokens) * HEAD_DIM,
        num_tokens * NUM_QO_PER_KV,
        0);
  }
  mpk_split_sync();
  uint32_t win_mask = 0;
  int const q0 = global_seq_len - num_tokens;
  int const nsa_iters = num_iters < 32 ? num_iters : 32;
  for (int iter = 0; iter < nsa_iters; ++iter) {
    int const start = kv_cache_offset + iter * KV_TILE_SIZE;
    int const len = min(seq_len - iter * KV_TILE_SIZE, KV_TILE_SIZE);
    // The first block is the sink. A tile that overlaps the window of the
    // earliest query in this step is attended raw.
    bool const in_win =
        start == 0 || start + len > q0 - MPK_NSA_WINDOW;
    if (in_win) {
      win_mask |= 1u << iter;
    }
  }
  // The scored top-1 on this workload is the last block outside the window.
  // A per-tile QK of the compressed row plus a barrier costs as much as the
  // MMA it was meant to avoid, so the selection is that block directly.
  int best_i0 = -1;
  for (int iter = nsa_iters - 1; iter >= 0; --iter) {
    if ((win_mask & (1u << iter)) == 0) {
      best_i0 = iter;
      break;
    }
  }
  int best_i1 = -1;
  uint32_t const nsa_all =
      nsa_iters == 32 ? 0xffffffffu : ((1u << nsa_iters) - 1u);
  uint32_t nsa_cmp_r = nsa_all & ~win_mask;
  if (best_i0 >= 0) {
    nsa_cmp_r &= ~(1u << best_i0);
  }
#if MPK_NSA_TOPK >= 2
  if (best_i1 >= 0) {
    nsa_cmp_r &= ~(1u << best_i1);
  }
#endif
  nsa_keep = nsa_all;
  nsa_cmp = nsa_cmp_r;
  nsa_win = win_mask;
  // A chunk that is entirely inside the window has no compressed tile. It
  // runs the same prefetch loop as the dense split kernel.
  nsa_dense = (nsa_cmp_r == 0);
  volatile uint32_t nsa_keep_v = nsa_keep;
  volatile uint32_t nsa_cmp_v = nsa_cmp_r;
  volatile uint32_t nsa_win_v = nsa_win;
#else
  cp_finished_seq_len = swa_iter0 * KV_TILE_SIZE;
#if MPK_ATTN_KVPIPE
  // Q is still uncommitted, so this fence closes Q+K. V is the next group
  // and stays in flight until PV.
  issue_kv(curr_iter_len, true, false);
  issue_kv(curr_iter_len, false, true);
#elif MPK_ATTN_ROLE != 0
  // V warps own this buffer. The fence still closes the Q copies above.
  issue_kv(curr_iter_len, true, false);
#else
  // Deeper pipe: K and V are separate groups, so V stays in flight across QK.
  if (attn_deep) {
    issue_kv(curr_iter_len, true, false);
    issue_kv(curr_iter_len, false, true);
  } else {
    issue_kv(curr_iter_len, true, true);
  }
#endif
  cp_finished_seq_len += curr_iter_len;
#endif

  float m_local[GLOBAL_ITERS_M][2]; // 2 * 128 threads = 256
#pragma unroll
  for (int m = 0; m < GLOBAL_ITERS_M; m++) {
#if MPK_SWA_WINDOW > 0 || MPK_NSA
    m_local[m][0] = -1e30f;
    m_local[m][1] = -1e30f;
#else
    m_local[m][0] = -inf;
    m_local[m][1] = -inf;
#endif
  }
  float d[GLOBAL_ITERS_M][2];
#pragma unroll
  for (int m = 0; m < GLOBAL_ITERS_M; m++) {
    d[m][0] = 1.f;
    d[m][1] = 1.f;
  }
  float o[GLOBAL_ITERS_M][HEAD_DIM / 16][8];
#pragma unroll
  for (int m = 0; m < GLOBAL_ITERS_M; m++) {
#pragma unroll
    for (int n = 0; n < HEAD_DIM_ITER; n++) {
      clear_8_floats(o[m][n]);
    }
  }

#if MPK_NSA
  // Compressed tiles are not loop iterations. A continue is not enough: nvcc
  // software-pipelines the next iteration's MMA above it, so the dropped tile
  // still updates o[]. Every iteration of this loop performs one MMA.
  int nsa_raw_n = 0;
  int nsa_has_cmp = 0;
  for (int i = 0; i < nsa_iters; ++i) {
    if (nsa_cmp_v & (1u << i)) {
      nsa_has_cmp = 1;
    } else {
      ++nsa_raw_n;
    }
  }
  int const nsa_loop_n = nsa_dense ? num_iters : nsa_raw_n + nsa_has_cmp;
  bool nsa_pref = false;
  int iter = 0;
  if (nsa_dense) {
    cp_finished_seq_len = 0;
    curr_iter_len = min(seq_len, KV_TILE_SIZE);
    issue_kv(curr_iter_len, true, true);
    cp_finished_seq_len += curr_iter_len;
  }
#pragma unroll 1
  for (int nsa_t = 0; nsa_t < nsa_loop_n; ++nsa_t) {
    int const nsa_pack_now = !nsa_dense && nsa_has_cmp && nsa_t + 1 == nsa_loop_n;
    nsa_pack_iter = nsa_pack_now != 0;
    nsa_cmp_iter = nsa_pack_iter;
    if (nsa_dense) {
      iter = nsa_t;
    } else if (nsa_pack_now) {
      // One uniform 32-wide MMA for every mean token in this chunk. Rows
      // past nsa_pack_len are zero and masked out of the softmax.
      int p = 0;
      for (int src = 0; src < nsa_iters; ++src) {
        if ((nsa_cmp_v & (1u << src)) == 0) {
          continue;
        }
        int const row =
            MPK_NSA_CMP_BASE + kv_cache_offset / KV_TILE_SIZE + src;
        for (int chunk_idx = mpk_tid(); chunk_idx < HEAD_DIM_COPY_ITER;
             chunk_idx += kAttnThreads) {
          int const col = chunk_idx * CP_CHUNK_SIZE;
          attn_cp(k_smem(p, col), paged_k_cache_dmem(row, col));
          attn_cp(v_smem(p, col), paged_v_cache_dmem(row, col));
        }
        ++p;
      }
      nsa_pack_len = p;
      for (int e = mpk_tid(); e < (KV_TILE_SIZE - p) * HEAD_DIM;
           e += kAttnThreads) {
        int const r = p + e / HEAD_DIM;
        int const c = e % HEAD_DIM;
        k_smem.at(r, c) = static_cast<T>(0.f);
        v_smem.at(r, c) = static_cast<T>(0.f);
      }
      cp_async_fence();
      curr_iter_len = KV_TILE_SIZE;
    } else {
      while (iter < nsa_iters && (nsa_cmp_v & (1u << iter)) != 0) {
        ++iter;
      }
      curr_iter_len = min(seq_len - iter * KV_TILE_SIZE, KV_TILE_SIZE);
      if (!nsa_pref) {
        cp_finished_seq_len = iter * KV_TILE_SIZE;
        issue_kv(curr_iter_len, true, true);
      }
      nsa_pref = false;
    }
#else
#if MPK_ATTN_KVPIPE
  // block 0 / worker 0 records the first 40 tiles of chunks that are at
  // least 8 tiles long. The short first step is one tile and is skipped.
  int pipe_base = -1;
  if (mpk_tid() == 0 && (int)blockIdx.x == 0 && mpk_group_id() == 0 &&
      (num_iters - swa_iter0) >= 8 && attn_pipe_n < 40) {
    pipe_base = attn_pipe_n;
  }
#endif
#pragma unroll 1
  for (int iter = swa_iter0; iter < num_iters; iter++) {
#endif
    int next_iter_len = iter + 1 < num_iters
                            ? min(seq_len - cp_finished_seq_len, KV_TILE_SIZE)
                            : 0;
#if MPK_NSA
    // The window chunk is contiguous, so the dense prefetch above already
    // overlaps the next tile. Early chunks jump to the next raw block.
    if (!nsa_dense) {
      int nsa_next = nsa_iters;
      if (!nsa_pack_iter) {
        nsa_next = iter + 1;
        while (nsa_next < nsa_iters && (nsa_cmp_v & (1u << nsa_next)) != 0) {
          ++nsa_next;
        }
      }
      if (nsa_next < nsa_iters) {
        cp_finished_seq_len = nsa_next * KV_TILE_SIZE;
        next_iter_len = min(seq_len - cp_finished_seq_len, KV_TILE_SIZE);
        nsa_pref = true;
      } else {
        next_iter_len = 0;
      }
    }
#endif
    // K (and, on the first tile, Q) is the older group. V stays in flight
    // through QK and softmax. The stock wait_all held QK until V landed.
#if MPK_ATTN_KVPIPE && !MPK_NSA
    unsigned long long pipe_c0 = 0;
    if (mpk_tid() == 0 && pipe_base >= 0) {
      pipe_c0 = clock64();
    }
    cp_async_wait<1>();
    if (mpk_tid() == 0 && pipe_base >= 0) {
      int slot = pipe_base + iter - swa_iter0;
      if (slot >= 0 && slot < 40) {
        attn_pipe_waitk[slot] = (unsigned)(clock64() - pipe_c0);
      }
    }
#else
    if (attn_deep) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
#endif
    mpk_split_sync();

    int kv_tokens_to_process =
        min(curr_iter_len,
            max(iter * KV_TILE_SIZE + curr_iter_len + kv_cache_offset -
                    (global_seq_len - num_tokens),
                0));
    int first_kv_token_to_process =
        iter * KV_TILE_SIZE + curr_iter_len - kv_tokens_to_process;
#if MPK_NSA
    // Packed means were RoPE'd when they were written. Do not rope or store
    // them again.
    if (nsa_pack_iter) {
      kv_tokens_to_process = 0;
      first_kv_token_to_process = 0;
    }
#endif

    if (qk_norm) {
      // Q norm
      if (iter == swa_iter0 && !MPK_NSA) {
        rms_norm_hopper<T,
                        QOSmem,
                        NUM_QO_PER_KV,
                        HEAD_DIM,
                        THREADS_PER_WARPGROUP * CONSUMER_WARPGROUPS,
                        CONSUMER_WARPGROUP_SYNC_BARRIER_ID>(
            q_smem,
            static_cast<T const *>(q_norm_weight_ptr),
            s_q_norm_sum,
            q_eps,
            num_tokens /*window_size*/,
            0 /*token_offset*/,
            rope,
            static_cast<T const *>(cos_ptr) +
                (global_seq_len - num_tokens) * HEAD_DIM,
            static_cast<T const *>(sin_ptr) +
                (global_seq_len - num_tokens) * HEAD_DIM);
      }
      // K norm
      if (kv_tokens_to_process > 0) {
        rms_norm_hopper<T,
                        KVSmem,
                        1,
                        HEAD_DIM,
                        THREADS_PER_WARPGROUP * CONSUMER_WARPGROUPS,
                        CONSUMER_WARPGROUP_SYNC_BARRIER_ID>(
            k_smem,
            static_cast<T const *>(k_norm_weight_ptr),
            s_k_norm_sum,
            k_eps,
            kv_tokens_to_process /*window_size*/,
            curr_iter_len - kv_tokens_to_process,
            rope,
            static_cast<T const *>(cos_ptr) +
                (first_kv_token_to_process + kv_cache_offset) * HEAD_DIM,
            static_cast<T const *>(sin_ptr) +
                (first_kv_token_to_process + kv_cache_offset) * HEAD_DIM);
      }
    } else if (rope) {
      // One pass over every row instead of a barrier and a global load per
      // token and head. The loads are independent, so they overlap.
      if (iter == swa_iter0 && !MPK_NSA) {
        attn_rope_rows<T, QOSmem, HEAD_DIM, NUM_QO_PER_KV>(
            q_smem,
            static_cast<T const *>(cos_ptr) +
                (global_seq_len - num_tokens) * HEAD_DIM,
            static_cast<T const *>(sin_ptr) +
                (global_seq_len - num_tokens) * HEAD_DIM,
            num_tokens * NUM_QO_PER_KV,
            0);
      }
      if (!nsa_cmp_iter && kv_tokens_to_process > 0) {
        attn_rope_rows<T, KVSmem, HEAD_DIM, 1>(
            k_smem,
            static_cast<T const *>(cos_ptr) +
                (first_kv_token_to_process + kv_cache_offset) * HEAD_DIM,
            static_cast<T const *>(sin_ptr) +
                (first_kv_token_to_process + kv_cache_offset) * HEAD_DIM,
            kv_tokens_to_process,
            curr_iter_len - kv_tokens_to_process);
      }
    }

    mpk_split_sync();
#if MPK_NSA
    int const nsa_rows = curr_iter_len;
#else
    int const nsa_rows = curr_iter_len;
#endif

    // update the KV Cache
    if (!nsa_cmp_iter && kv_tokens_to_process > 0) {
      int page_idx =
          page_indices[(first_kv_token_to_process + kv_cache_offset) /
                       PAGE_SIZE];
      for (int elem_idx = mpk_tid();
           elem_idx < kv_tokens_to_process * HEAD_DIM;
           elem_idx += kAttnThreads) {
        int token_idx = elem_idx / HEAD_DIM;
        int col = elem_idx % HEAD_DIM;
        // int page_idx = page_indices[(token_idx + first_kv_token_to_process) /
        // PAGE_SIZE];
        int page_offset =
            (token_idx + first_kv_token_to_process + kv_cache_offset) %
            PAGE_SIZE;
        int src_row = (token_idx + first_kv_token_to_process) % KV_TILE_SIZE;
        int dst_row = page_idx * PAGE_SIZE + page_offset;
        paged_k_cache_dmem.at(dst_row, col) = k_smem.at(src_row, col);
      }
    }

    // printf("kv idx %d, kv cache first value %f, kv_tokens_to_process %d\n",
    // kv_idx, (float)paged_k_cache_dmem.at(0, 0), kv_tokens_to_process);

#if MPK_NSA
    // Mean of this raw block, taken before the next block's prefetch reuses
    // the K and V tiles. A later chunk reads it as one compressed token.
    if (!nsa_cmp_iter && curr_iter_len > 0) {
      int const col = mpk_tid();
      float sk = 0.f, sv = 0.f;
      for (int r = 0; r < curr_iter_len; ++r) {
        sk += static_cast<float>(k_smem.at(r, col));
        sv += static_cast<float>(v_smem.at(r, col));
      }
      float const inv = 1.f / static_cast<float>(curr_iter_len);
      int const row =
          MPK_NSA_CMP_BASE + kv_cache_offset / KV_TILE_SIZE + iter;
      paged_k_cache_dmem.at(row, col) = static_cast<T>(sk * inv);
      paged_v_cache_dmem.at(row, col) = static_cast<T>(sv * inv);
    }
#endif

    // compute X = QK^T
    // NOTE(Jinchen): we use m16n16k16 mma, and let warp layout be
    // 1x4x1, so mma iterates over m and k dimensions

    // mma from 16X16X64 -> 64X16X16
#if MPK_ATTN_KVPIPE && !MPK_NSA
    unsigned long long pipe_qk0 = 0;
    if (mpk_tid() == 0 && pipe_base >= 0) {
      pipe_qk0 = clock64();
    }
#endif
    float x_frag_f[GLOBAL_ITERS_M][NUM_ITER_QK_N][8];
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
      for (int n = 0; n < NUM_ITER_QK_N; n++) {
        clear_8_floats(x_frag_f[m][n]);
      }
    }
    uint32_t q_frag[4], kt_frag[4];

#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
#pragma unroll
      // loop for N dim when NUM_WARP_Q is 4
      for (int n = 0; n < NUM_ITER_QK_N; n++) {
        // if partition Q across 4 warps, we need to loop over this N
        // else we partition N across 4 warps(N is KV_CHUNK_SIZE = 64)
        int kt_col = (n << 4) + ((lane_idx >> 4) << 3) + (lane_idx & 0x7);
#pragma unroll
        for (int k = 0; k < HEAD_DIM_ITER; k++) {
          int kt_row = (k << 4) + (((lane_idx & 0xF) >> 3) << 3);
          int q_col = (k << 4) + ((lane_idx >> 4) << 3);
          int q_row = (m << 6) + (warp_idx << 4) + (lane_idx & 0xF);
          T *src_ptr_Q = q_row < num_tokens * NUM_QO_PER_KV
                             ? q_smem(q_row, q_col)
                             : zero_buffer(0, 0);
          T *src_ptr_KT = kt_col < nsa_rows ? k_smem(kt_col, kt_row)
                                                 : (zero_buffer(0, 0));
          ldsm(src_ptr_Q, q_frag);
          ldsm(src_ptr_KT, kt_frag);

          // if(mpk_tid() == 0 ){
          //     printf("kv idx %d, q frag is n %d, k %d, value %f\n", kv_idx,
          //     n,k, (float)src_ptr_Q[0]); printf("kv idx %d, kt_frag frag is n
          //     %d, k %d, kt_col %d,curr_iter_len %d, value %f\n", kv_idx, n,k,
          //     kt_col, curr_iter_len , (float)src_ptr_KT[0]);
          // }
          mma_m16n16k16_bf16bf16bf32(
              x_frag_f[m][n], q_frag, kt_frag, x_frag_f[m][n]);
        }
      }
    }
#if MPK_ATTN_KVPIPE && !MPK_NSA
    if (mpk_tid() == 0 && pipe_base >= 0) {
      int slot = pipe_base + iter - swa_iter0;
      if (slot >= 0 && slot < 40) {
        attn_pipe_qk[slot] = (unsigned)(clock64() - pipe_qk0);
      }
    }
#endif
    // K is dead once QK is done. Its next tile moves while softmax and PV run.
    mpk_split_sync();
    if (next_iter_len > 0) {
      issue_kv(next_iter_len, true, false);
    }
#if MPK_ATTN_KVPIPE && !MPK_NSA
    unsigned long long pipe_sf0 = 0;
    if (mpk_tid() == 0 && pipe_base >= 0) {
      pipe_sf0 = clock64();
    }
#endif

    float m_prev[GLOBAL_ITERS_M][2];
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
      m_prev[m][0] = m_local[m][0];
      m_prev[m][1] = m_local[m][1];
#pragma unroll
      for (int n = 0; n < NUM_ITER_QK_N; n++) {
#pragma unroll
        for (int frag_idx = 0; frag_idx < 8; frag_idx++) {
          // row_base = (m * 16) + (lane_idx / 4)
          // col_base = (warp_idx * 16) + ((lane_idx % 4) * 2)
          // row_offset = ((frag_idx % 4) / 2) * 8
          // col_offset = ((frag_idx / 4) * 8) + (frag_idx % 2)
          // todo: Xinhao, this is m << 4 or m << 6?
          int row = (m << 4) + (lane_idx >> 2) +
                    (((frag_idx & 0x3) >> 1) << 3) + (warp_idx << 4);
          int col = (n << 4) + ((lane_idx & 0x3) << 1) +
                    ((frag_idx >> 2) << 3) + (frag_idx & 0x1);
          int token_idx = row / NUM_QO_PER_KV;

          // col <= token idx + 512 - 8
          bool is_valid = (row < num_tokens * NUM_QO_PER_KV) &&
                          (col < curr_iter_len) &&
                          ((col + iter * KV_TILE_SIZE + kv_cache_offset) <=
                           (token_idx + global_seq_len - num_tokens));
#if MPK_SWA_WINDOW > 0
          // One unsigned compare is both masks: a key after the query wraps
          // to a huge value, a key before the window is >= W.
          is_valid = (row < num_tokens * NUM_QO_PER_KV) &&
                     ((unsigned)((token_idx + global_seq_len - num_tokens) -
                                 (col + iter * KV_TILE_SIZE +
                                  kv_cache_offset)) <
                      (unsigned)MPK_SWA_WINDOW);
#endif
#if MPK_NSA
          if (nsa_pack_iter) {
            // Every packed key is before the window, so it is causal for
            // every query in this step. Columns past the packed means are
            // zeros and must not enter the softmax.
            is_valid = (row < num_tokens * NUM_QO_PER_KV) &&
                       (col < nsa_pack_len);
          } else if ((nsa_win_v & (1u << iter)) &&
                     (kv_cache_offset + iter * KV_TILE_SIZE) != 0 &&
                     (unsigned)((token_idx + global_seq_len - num_tokens) -
                                (col + iter * KV_TILE_SIZE +
                                 kv_cache_offset)) >=
                         (unsigned)MPK_NSA_WINDOW) {
            // Sink stays causal-only. A selected block is not in nsa_win, so
            // it stays raw even though it sits outside the window.
            is_valid = false;
          }
#endif
          // -inf is 5e4 in this build. A fully masked tile then has
          // exp2(-5e4 - -5e4) = 1 and the masked keys come back.
          x_frag_f[m][n][frag_idx] =
              is_valid ? x_frag_f[m][n][frag_idx] : -1e30f;
          m_local[m][(frag_idx & 0x3) >> 1] =
              max(m_local[m][(frag_idx & 0x3) >> 1], x_frag_f[m][n][frag_idx]);
        }
      }
    }

// update m_local: get local max across 4 threads in a row
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
      m_local[m][0] = max(m_local[m][0], shfl_xor_sync(m_local[m][0], 0x1));
      m_local[m][0] = max(m_local[m][0], shfl_xor_sync(m_local[m][0], 0x2));
      m_local[m][1] = max(m_local[m][1], shfl_xor_sync(m_local[m][1], 0x1));
      m_local[m][1] = max(m_local[m][1], shfl_xor_sync(m_local[m][1], 0x2));
    }

    // A row whose window misses a tile keeps its running max. With a finite
    // floor instead of -inf that is exp2(0), not exp2(-inf - -inf) = NaN.
    float (&m_sub)[GLOBAL_ITERS_M][2] = m_local;
    float rescale[GLOBAL_ITERS_M][2];
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
      rescale[m][0] =
          ptx_exp2(m_prev[m][0] * sm_scale - m_sub[m][0] * sm_scale);
      rescale[m][1] =
          ptx_exp2(m_prev[m][1] * sm_scale - m_sub[m][1] * sm_scale);
    }

    // update d: get partial sum
    float d_partial[GLOBAL_ITERS_M][2];
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
      d_partial[m][0] = 0.f;
      d_partial[m][1] = 0.f;
#pragma unroll
      for (int n = 0; n < NUM_ITER_QK_N; n++) {
#pragma unroll
        for (int frag_idx = 0; frag_idx < 8; frag_idx++) {
          // x_frag_f[m][n][frag_idx] =
          //     x_frag_f[m][n][frag_idx] != -inf
          //         ? ptx_exp2(x_frag_f[m][n][frag_idx] * sm_scale -
          //                m_local[m][(frag_idx & 0x3) >> 1] * sm_scale)
          //         : 0.f;

          {
            float const raw = x_frag_f[m][n][frag_idx];
            x_frag_f[m][n][frag_idx] =
                raw < -1e20f ? 0.f
                             : ptx_exp2(raw * sm_scale -
                                        m_sub[m][(frag_idx & 0x3) >> 1] *
                                            sm_scale);
          }

          // x_frag_f[m][n][frag_idx] = ptx_exp2(x_frag_f[m][n][frag_idx] *
          // sm_scale -  m_local[m][(frag_idx & 0x3) >> 1] * sm_scale);
          d_partial[m][(frag_idx & 0x3) >> 1] += x_frag_f[m][n][frag_idx];
        }
      }
    }
    // update d: get local sum across 4 threads in a row
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
      d_partial[m][0] += shfl_xor_sync(d_partial[m][0], 0x1);
      d_partial[m][0] += shfl_xor_sync(d_partial[m][0], 0x2);
      d_partial[m][1] += shfl_xor_sync(d_partial[m][1], 0x1);
      d_partial[m][1] += shfl_xor_sync(d_partial[m][1], 0x2);
      d[m][0] *= rescale[m][0];
      d[m][1] *= rescale[m][1];
      d[m][0] += d_partial[m][0];
      d[m][1] += d_partial[m][1];
    }

    // update o: rescale
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
#pragma unroll
      for (int n = 0; n < HEAD_DIM_ITER; n++) {
#pragma unroll
        for (int frag_idx = 0; frag_idx < 8; frag_idx++) {
          o[m][n][frag_idx] *= rescale[m][(frag_idx & 0x3) >> 1];
        }
      }
    }
    // QK = 64 X 64, v = 64 X 128
    // 16 * 64 64 * 128 -> 16 * 128, K in different warps
    // 64 * 64 * 64 * 128, M in different warps

#if MPK_ATTN_KVPIPE && !MPK_NSA
    if (mpk_tid() == 0 && pipe_base >= 0) {
      int slot = pipe_base + iter - swa_iter0;
      if (slot >= 0 && slot < 40) {
        attn_pipe_soft[slot] = (unsigned)(clock64() - pipe_sf0);
      }
    }
    // The older group is this tile's V. The newer group, when there is a
    // next tile, is its K and has to stay in flight across PV.
    unsigned long long pipe_wv0 = 0;
    if (mpk_tid() == 0 && pipe_base >= 0) {
      pipe_wv0 = clock64();
    }
    if (next_iter_len > 0) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    if (mpk_tid() == 0 && pipe_base >= 0) {
      int slot = pipe_base + iter - swa_iter0;
      if (slot >= 0 && slot < 40) {
        attn_pipe_waitv[slot] = (unsigned)(clock64() - pipe_wv0);
      }
    }
    mpk_split_sync();
#else
    if (attn_deep) {
      if (next_iter_len > 0) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      mpk_split_sync();
    }
#endif
#if MPK_ATTN_ROLE != 0 && !MPK_NSA
    attn_role_sync();
#endif
    if (!nsa_cmp_iter && kv_tokens_to_process > 0) {
      int page_idx =
          page_indices[(first_kv_token_to_process + kv_cache_offset) /
                       PAGE_SIZE];
      for (int elem_idx = mpk_tid();
           elem_idx < kv_tokens_to_process * HEAD_DIM;
           elem_idx += kAttnThreads) {
        int token_idx = elem_idx / HEAD_DIM;
        int col = elem_idx % HEAD_DIM;
        int page_offset =
            (token_idx + first_kv_token_to_process + kv_cache_offset) %
            PAGE_SIZE;
        int src_row = (token_idx + first_kv_token_to_process) % KV_TILE_SIZE;
        int dst_row = page_idx * PAGE_SIZE + page_offset;
        paged_v_cache_dmem.at(dst_row, col) = v_smem.at(src_row, col);
      }
    }
    // update o: compute O = exp(X - m) * V and accumulate
    // use m16n16k16 mma to compute and let warp layout be 1x1x4
#if MPK_ATTN_KVPIPE && !MPK_NSA
    unsigned long long pipe_pv0 = 0;
    if (mpk_tid() == 0 && pipe_base >= 0) {
      pipe_pv0 = clock64();
    }
#endif
    uint32_t x_frag[GLOBAL_ITERS_M][NUM_ITER_QK_N][4], v_frag[4];
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
#pragma unroll
      for (int n = 0; n < HEAD_DIM_ITER; n++) {
#pragma unroll
        for (int k = 0; k < NUM_ITER_QK_N; k++) {
          convert_f32_to_bf16_uint32(x_frag_f[m][k], x_frag[m][k]);
          int v_row = (k << 4) + (lane_idx & 0xF);
          int v_col = (n << 4) + ((lane_idx >> 4) << 3);
          T *src_ptr_V = v_row < nsa_rows ? v_smem(v_row, v_col)
                                               : (zero_buffer(0, 0));
          ldsm_t(src_ptr_V, v_frag);
          mma_m16n16k16_bf16bf16bf32(o[m][n], x_frag[m][k], v_frag, o[m][n]);
        }
      }
    }
#if MPK_ATTN_KVPIPE && !MPK_NSA
    if (mpk_tid() == 0 && pipe_base >= 0) {
      int slot = pipe_base + iter - swa_iter0;
      if (slot >= 0 && slot < 40) {
        attn_pipe_pv[slot] = (unsigned)(clock64() - pipe_pv0);
      }
    }
#endif
    // V is dead once PV is done. Its next tile moves while the loop turns.
#if MPK_ATTN_ROLE != 0 && !MPK_NSA
    attn_role_sync();
    if (next_iter_len > 0) {
      cp_finished_seq_len += next_iter_len;
    }
#else
    mpk_split_sync();
    if (next_iter_len > 0) {
      issue_kv(next_iter_len, false, true);
      cp_finished_seq_len += next_iter_len;
    }
#endif
#if MPK_NSA
    if (!nsa_dense && !nsa_pack_iter) {
      ++iter;
    }
#endif
    curr_iter_len = next_iter_len;
  }
#if MPK_ATTN_KVPIPE && !MPK_NSA
  if (mpk_tid() == 0 && pipe_base >= 0) {
    int room = 40 - pipe_base;
    int recorded = num_iters - swa_iter0;
    if (recorded > room) {
      recorded = room;
    }
    attn_pipe_n = pipe_base + recorded;
    if (attn_pipe_n >= 40 && pipe_base < 40) {
      attn_pipe_dump();
    }
  }
#endif

  // update m
  if (PARTITION_KV) {
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
      m_local[m][0] *= m_local[m][0] != -inf ? sm_scale : 1.f;
      m_local[m][1] *= m_local[m][1] != -inf ? sm_scale : 1.f;
    }
  }

  // result: 64 * 128
#pragma unroll
  for (int m = 0; m < GLOBAL_ITERS_M; m++) {
#pragma unroll
    for (int i = 0; i < HEAD_DIM_ITER; i++) {
      int row = ((mpk_tid() >> 5) << 4) + (lane_idx >> 2);
      int col = ((lane_idx & 3) << 1) + (i << 4);

      float d0 = d[m][0];
      float d1 = d[m][1];
#if MPK_SWA_WINDOW > 0 || MPK_NSA
      // A row with no key in this chunk has d == 0 and o == 0; keep it 0.
      d0 = d0 > 0.f ? d0 : 1.f;
      d1 = d1 > 0.f ? d1 : 1.f;
#endif

      int const c16 = col >> 4; // same for col, col+8

      o_smem.at(row, col) = bfloat16(o[m][c16][0] / d0);
      o_smem.at(row, col + 1) = bfloat16(o[m][c16][1] / d0);

      o_smem.at(row + 8, col) = bfloat16(o[m][c16][2] / d1);
      o_smem.at(row + 8, col + 1) = bfloat16(o[m][c16][3] / d1);

      o_smem.at(row, col + 8) = bfloat16(o[m][c16][4] / d0);
      o_smem.at(row, col + 9) = bfloat16(o[m][c16][5] / d0);

      o_smem.at(row + 8, col + 8) = bfloat16(o[m][c16][6] / d1);
      o_smem.at(row + 8, col + 9) = bfloat16(o[m][c16][7] / d1);
    }
  }
  mpk_split_sync();

  // store the output
  // 32 * 128
  // 32, 128
  // dst_row = 32 / 4
  // dst_col = 128 + (32 % 4) * 128
  // 8 * 4 * 128 head1, head2, head3 head4, 8 token 4 heads
  for (int elem_idx = mpk_tid();
       elem_idx < num_tokens * NUM_QO_PER_KV * HEAD_DIM;
       elem_idx += kAttnThreads) {
    // int src_row = (elem_idx / HEAD_DIM) % 2;
    int src_row = elem_idx / HEAD_DIM;
    int src_col = elem_idx % HEAD_DIM;
    int dst_row = src_row / NUM_QO_PER_KV;
    int dst_col = src_col + (src_row % NUM_QO_PER_KV) * HEAD_DIM;

    // printf("blockIdx.x %d, mpk_tid() %d, dst_row %d, dst_col %d, val
    // %f\n",blockIdx.x,  mpk_tid(), dst_row, dst_col,
    // (float)o_smem.at(src_row, src_col));

    o_dmem.at(dst_row, dst_col) = o_smem.at(src_row, src_col);
  }

  // store the log exp sum if use split KV

  if constexpr (PARTITION_KV) {
#pragma unroll
    for (int m = 0; m < GLOBAL_ITERS_M; m++) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        int idx = m * 64 + warp_idx * 16 + j * 8 + lane_idx / 4;
        if (idx < (num_tokens * NUM_QO_HEADS)) {

          int token_idx = idx / NUM_QO_HEADS;
          int head_idx = idx % NUM_QO_HEADS;

          int offset = head_idx +
                       (token_idx + first_token_pos) * NUM_KV_CHUNKS *
                           NUM_QO_HEADS * NUM_QO_GROUPS;

#if MPK_NSA
          reinterpret_cast<float *>(lse)[offset] =
              m_local[m][j] < -1e20f ? -inf
                                     : ptx_log2(d[m][j]) + m_local[m][j];
#else
          reinterpret_cast<float *>(lse)[offset] =
              ptx_log2(d[m][j]) + m_local[m][j];
#endif
        }
      }
    }
    mpk_split_sync();
  }
#if MPK_NSA
  __threadfence();
#endif
  if (mpk_tid() == 0) {
    mpk_release(smem_cta);
  }
}
} // namespace kernel