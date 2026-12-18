// Llama 3.1 8B prefill as a chain of ordinary kernels.
// PDL=1 issues independent loads, then
// cudaTriggerProgrammaticLaunchCompletion, and the consumer calls
// cudaGridDependencySynchronize before reading the producer activation.
// Attention is the Llama 3.1 8B shape: 32 query heads, 8 KV heads, dim 128.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using bf16 = __nv_bfloat16;

__device__ __forceinline__ void cp_async16(void* smem, void const* gmem) {
  unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sm), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_wait0() {
  asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void pdl_kick(int pdl) {
  if (pdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
}
__device__ __forceinline__ void pdl_wait(int pdl) {
  if (pdl) {
    cudaGridDependencySynchronize();
  }
}

static CUcontext green_ctx = nullptr;
static CUgreenCtx green_raw = nullptr;
static CUstream green_streams[8] = {};
static CUevent green_ends[8] = {};
static CUevent green_ev0 = nullptr;
static int nstreams = 1;
static int stream_i = 0;
static int green_sms = 0;
static bool green_ready = false;
static int capturing = 0;
static CUcontext capture_prev = nullptr;
static cudaGraph_t graph = nullptr;
static cudaGraphExec_t graph_exec = nullptr;
static int graph_nodes = 0;
static int graph_edges = 0;
static int graph_prog = 0;
static int force_pdl = -1;

static const char* cu_name(CUresult r) {
  const char* s = nullptr;
  cuGetErrorString(r, &s);
  return s ? s : "?";
}

static void ensure_green() {
  if (green_ready) {
    return;
  }
  green_ready = true;
  const char* env = std::getenv("MPK_LIMIT_SM");
  if (!env || !env[0]) {
    return;
  }
  int want = std::atoi(env);
  CUdevice dev;
  CUresult r = cuDeviceGet(&dev, 0);
  CUdevResource all;
  std::memset(&all, 0, sizeof(all));
  r = cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM);
  std::printf("SM_POOL count=%u minPart=%u align=%u %s\n", all.sm.smCount,
              all.sm.minSmPartitionSize, all.sm.smCoscheduledAlignment, cu_name(r));
  unsigned nb = 1;
  CUdevResource part;
  CUdevResource rest;
  std::memset(&part, 0, sizeof(part));
  std::memset(&rest, 0, sizeof(rest));
  r = cuDevSmResourceSplitByCount(&part, &nb, &all, &rest,
                                  CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING,
                                  (unsigned)want);
  std::printf("SM_SPLIT groups=%u part=%u %s\n", nb, part.sm.smCount, cu_name(r));
  CUdevResourceDesc desc = nullptr;
  r = cuDevResourceGenerateDesc(&desc, &part, 1);
  std::printf("SM_DESC %s\n", cu_name(r));
  r = cuGreenCtxCreate(&green_raw, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
  std::printf("GREEN_CREATE %s\n", cu_name(r));
  r = cuCtxFromGreenCtx(&green_ctx, green_raw);
  std::printf("GREEN_CTX %s\n", cu_name(r));
  r = cuGreenCtxStreamCreate(&green_streams[0], green_raw, CU_STREAM_NON_BLOCKING, 0);
  std::printf("GREEN_STREAM %s\n", cu_name(r));
  CUdevResource got;
  std::memset(&got, 0, sizeof(got));
  cuGreenCtxGetDevResource(green_raw, &got, CU_DEV_RESOURCE_TYPE_SM);
  green_sms = (int)got.sm.smCount;
  std::printf("GREEN_SM %d\n", green_sms);
  CUcontext prev = nullptr;
  cuCtxGetCurrent(&prev);
  cuCtxSetCurrent(green_ctx);
  cuEventCreate(&green_ev0, CU_EVENT_DEFAULT);
  cuEventCreate(&green_ends[0], CU_EVENT_DEFAULT);
  cuCtxSetCurrent(prev);
  nstreams = 1;
  stream_i = 0;
  std::fflush(stdout);
}

static void sync_work() {
  ensure_green();
  if (green_streams[0]) {
    for (int i = 0; i < nstreams; ++i) {
      cuStreamSynchronize(green_streams[i]);
    }
  } else {
    cudaDeviceSynchronize();
  }
}

void open_streams(int64_t n) {
  ensure_green();
  int want = (int)n;
  if (want < 1) {
    want = 1;
  }
  if (want > 8) {
    want = 8;
  }
  if (!green_raw) {
    std::printf("STREAMS refused, no green context\n");
    std::fflush(stdout);
    return;
  }
  CUcontext prev = nullptr;
  cuCtxGetCurrent(&prev);
  cuCtxSetCurrent(green_ctx);
  for (int i = 1; i < want; ++i) {
    if (!green_streams[i]) {
      CUresult r = cuGreenCtxStreamCreate(&green_streams[i], green_raw, CU_STREAM_NON_BLOCKING, 0);
      cuEventCreate(&green_ends[i], CU_EVENT_DEFAULT);
      std::printf("STREAM_CREATE %d %s\n", i, cu_name(r));
    }
  }
  cuCtxSetCurrent(prev);
  nstreams = want;
  stream_i = 0;
  std::printf("STREAMS %d\n", nstreams);
  std::fflush(stdout);
}

void use_stream(int64_t i) {
  int k = (int)i;
  if (k < 0) {
    k = 0;
  }
  if (k >= nstreams) {
    k = k % nstreams;
  }
  stream_i = k;
}

void launch_ex(void const* fn, dim3 grid, dim3 block, int smem, cudaStream_t stream,
               void** args, int pdl) {
  ensure_green();
  CUcontext prev = nullptr;
  bool switched = false;
  if (green_ctx) {
    stream = reinterpret_cast<cudaStream_t>(green_streams[stream_i]);
    if (!capturing) {
      cuCtxGetCurrent(&prev);
      cuCtxSetCurrent(green_ctx);
      switched = true;
    }
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  int use_pdl = force_pdl >= 0 ? force_pdl : pdl;
  cudaLaunchAttribute attr;
  std::memset(&attr, 0, sizeof(attr));
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaError_t err;
  if (use_pdl) {
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    err = cudaLaunchKernelExC(&cfg, fn, args);
  } else {
    err = cudaLaunchKernel(fn, grid, block, args, smem, stream);
  }
  if (err != cudaSuccess) {
    printf("launch error %s\n", cudaGetErrorString(err));
  }
  if (switched) {
    cuCtxSetCurrent(prev);
  }
}

__global__ void smid_k(int* seen) {
  if (threadIdx.x == 0) {
    unsigned sm = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (sm < 512) {
      atomicExch(seen + sm, 1);
    }
  }
}

int sm_touch() {
  ensure_green();
  auto t = torch::zeros({512}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt));
  cudaDeviceSynchronize();
  int* p = t.data_ptr<int>();
  void* args[] = {&p};
  launch_ex((void const*)smid_k, dim3(1024), dim3(128), 0, nullptr, args, 0);
  sync_work();
  auto h = t.cpu();
  int n = 0;
  for (int i = 0; i < 512; ++i) {
    n += h[i].item<int>() ? 1 : 0;
  }
  std::printf("SM_TOUCH %d green=%d\n", n, green_sms);
  std::fflush(stdout);
  return n;
}

void sync() {
  sync_work();
}

int64_t timer_begin() {
  ensure_green();
  if (!green_ev0) {
    return 0;
  }
  cuEventRecord(green_ev0, green_streams[0]);
  for (int i = 1; i < nstreams; ++i) {
    cuStreamWaitEvent(green_streams[i], green_ev0, 0);
  }
  return 0;
}

int64_t timer_end() {
  ensure_green();
  if (!green_ev0) {
    return 0;
  }
  float mx = 0.f;
  for (int i = 0; i < nstreams; ++i) {
    cuEventRecord(green_ends[i], green_streams[i]);
  }
  for (int i = 0; i < nstreams; ++i) {
    cuEventSynchronize(green_ends[i]);
    float ms = 0.f;
    cuEventElapsedTime(&ms, green_ev0, green_ends[i]);
    if (ms > mx) {
      mx = ms;
    }
  }
  return (int64_t)((double)mx * 1e6);
}

static int count_edges(cudaGraph_t g, int* nodes_out) {
  size_t nnodes = 0;
  cudaGraphGetNodes(g, nullptr, &nnodes);
  *nodes_out = (int)nnodes;
  size_t nedges = 4096;
  std::vector<cudaGraphNode_t> from(nedges), to(nedges);
  std::vector<cudaGraphEdgeData> ed(nedges);
  cudaError_t err = cudaGraphGetEdges(g, from.data(), to.data(), ed.data(), &nedges);
  if (err != cudaSuccess) {
    std::printf("EDGE_QUERY %s\n", cudaGetErrorString(err));
    return -1;
  }
  int prog = 0;
  for (size_t i = 0; i < nedges; ++i) {
    if (ed[i].type == cudaGraphDependencyTypeProgrammatic ||
        ed[i].from_port == cudaGraphKernelNodePortProgrammatic) {
      ++prog;
    }
  }
  graph_edges = (int)nedges;
  graph_prog = prog;
  std::printf("GRAPH nodes=%d edges=%d programmatic=%d default=%d\n", *nodes_out,
              graph_edges, prog, graph_edges - prog);
  std::fflush(stdout);
  return prog;
}

static void promote_programmatic(cudaGraph_t g) {
  size_t nedges = 4096;
  std::vector<cudaGraphNode_t> from(nedges), to(nedges);
  std::vector<cudaGraphEdgeData> ed(nedges);
  cudaError_t err = cudaGraphGetEdges(g, from.data(), to.data(), ed.data(), &nedges);
  if (err != cudaSuccess) {
    std::printf("PROMOTE_QUERY %s\n", cudaGetErrorString(err));
    return;
  }
  int changed = 0;
  for (size_t i = 0; i < nedges; ++i) {
    if (ed[i].type == cudaGraphDependencyTypeProgrammatic) {
      continue;
    }
    cudaGraphEdgeData neu;
    std::memset(&neu, 0, sizeof(neu));
    neu.from_port = cudaGraphKernelNodePortProgrammatic;
    neu.to_port = 0;
    neu.type = cudaGraphDependencyTypeProgrammatic;
    err = cudaGraphRemoveDependencies(g, &from[i], &to[i], &ed[i], 1);
    if (err != cudaSuccess) {
      std::printf("PROMOTE_REMOVE %s\n", cudaGetErrorString(err));
      continue;
    }
    err = cudaGraphAddDependencies(g, &from[i], &to[i], &neu, 1);
    if (err != cudaSuccess) {
      std::printf("PROMOTE_ADD %s\n", cudaGetErrorString(err));
      cudaGraphAddDependencies(g, &from[i], &to[i], &ed[i], 1);
      continue;
    }
    ++changed;
  }
  std::printf("PROMOTE changed=%d\n", changed);
  std::fflush(stdout);
}

void capture_begin() {
  ensure_green();
  stream_i = 0;
  if (graph_exec) {
    cudaGraphExecDestroy(graph_exec);
    graph_exec = nullptr;
  }
  if (graph) {
    cudaGraphDestroy(graph);
    graph = nullptr;
  }
  graph_nodes = graph_edges = graph_prog = 0;
  cuCtxGetCurrent(&capture_prev);
  cuCtxSetCurrent(green_ctx);
  cudaError_t err = cudaStreamBeginCapture(reinterpret_cast<cudaStream_t>(green_streams[0]),
                                           cudaStreamCaptureModeRelaxed);
  capturing = err == cudaSuccess;
  std::printf("CAPTURE_BEGIN %s\n", cudaGetErrorString(err));
  std::fflush(stdout);
  if (!capturing) {
    cuCtxSetCurrent(capture_prev);
  }
}

void capture_end() {
  if (!capturing) {
    std::printf("CAPTURE_END not capturing\n");
    std::fflush(stdout);
    return;
  }
  cudaGraph_t g = nullptr;
  cudaError_t err = cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(green_streams[0]), &g);
  capturing = 0;
  cuCtxSetCurrent(capture_prev);
  std::printf("CAPTURE_END %s\n", cudaGetErrorString(err));
  std::fflush(stdout);
  if (err != cudaSuccess || !g) {
    return;
  }
  int nodes = 0;
  count_edges(g, &nodes);
  graph_nodes = nodes;
  cuCtxSetCurrent(green_ctx);
  err = cudaGraphInstantiate(&graph_exec, g, 0);
  cuCtxSetCurrent(capture_prev);
  std::printf("INSTANTIATE %s\n", cudaGetErrorString(err));
  std::fflush(stdout);
  if (err != cudaSuccess) {
    cudaGraphDestroy(g);
    graph_exec = nullptr;
    return;
  }
  graph = g;
}

void graph_make_serial() {
  if (!graph) {
    return;
  }
  size_t nedges = 4096;
  std::vector<cudaGraphNode_t> from(nedges), to(nedges);
  std::vector<cudaGraphEdgeData> ed(nedges);
  cudaError_t err = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &nedges);
  if (err != cudaSuccess) {
    std::printf("SERIAL_QUERY %s\n", cudaGetErrorString(err));
    std::fflush(stdout);
    return;
  }
  int changed = 0;
  for (size_t i = 0; i < nedges; ++i) {
    cudaGraphEdgeData neu;
    std::memset(&neu, 0, sizeof(neu));
    err = cudaGraphRemoveDependencies(graph, &from[i], &to[i], &ed[i], 1);
    if (err != cudaSuccess) {
      std::printf("SERIAL_REMOVE %s\n", cudaGetErrorString(err));
      continue;
    }
    err = cudaGraphAddDependencies(graph, &from[i], &to[i], &neu, 1);
    if (err != cudaSuccess) {
      std::printf("SERIAL_ADD %s\n", cudaGetErrorString(err));
      cudaGraphAddDependencies(graph, &from[i], &to[i], &ed[i], 1);
      continue;
    }
    ++changed;
  }
  size_t nnodes = 0;
  cudaGraphGetNodes(graph, nullptr, &nnodes);
  std::vector<cudaGraphNode_t> nodes(nnodes);
  cudaGraphGetNodes(graph, nodes.data(), &nnodes);
  int cleared = 0, clear_fail = 0;
  cudaError_t clear_err = cudaSuccess;
  for (size_t i = 0; i < nnodes; ++i) {
    cudaGraphNodeType ty;
    cudaGraphNodeGetType(nodes[i], &ty);
    if (ty != cudaGraphNodeTypeKernel) {
      continue;
    }
    cudaKernelNodeAttrValue val;
    std::memset(&val, 0, sizeof(val));
    cudaError_t e = cudaGraphKernelNodeSetAttribute(
        nodes[i], cudaLaunchAttributeProgrammaticStreamSerialization, &val);
    if (e == cudaSuccess) {
      ++cleared;
    } else {
      ++clear_fail;
      clear_err = e;
    }
  }
  std::printf("CLEAR_ATTR ok=%d fail=%d %s\n", cleared, clear_fail, cudaGetErrorString(clear_err));
  std::fflush(stdout);
  if (graph_exec) {
    cudaGraphExecDestroy(graph_exec);
    graph_exec = nullptr;
  }
  CUcontext prev = nullptr;
  cuCtxGetCurrent(&prev);
  cuCtxSetCurrent(green_ctx);
  err = cudaGraphInstantiate(&graph_exec, graph, 0);
  cuCtxSetCurrent(prev);
  int ncount = 0;
  count_edges(graph, &ncount);
  graph_nodes = ncount;
  std::printf("SERIAL changed=%d instantiate %s\n", changed, cudaGetErrorString(err));
  std::fflush(stdout);
}

void graph_dump() {
  if (!graph) {
    std::printf("DUMP no graph\n");
    std::fflush(stdout);
    return;
  }
  size_t n = 0;
  cudaGraphGetNodes(graph, nullptr, &n);
  std::vector<cudaGraphNode_t> nodes(n);
  cudaGraphGetNodes(graph, nodes.data(), &n);
  int shown = 0;
  for (size_t i = 0; i < n && shown < 6; ++i) {
    cudaGraphNodeType ty;
    cudaGraphNodeGetType(nodes[i], &ty);
    if (ty != cudaGraphNodeTypeKernel) {
      std::printf("NODE %zu type %d\n", i, (int)ty);
      std::fflush(stdout);
      continue;
    }
    cudaKernelNodeParams p;
    std::memset(&p, 0, sizeof(p));
    cudaError_t err = cudaGraphKernelNodeGetParams(nodes[i], &p);
    std::printf("NODE %zu grid %u %u block %u smem %u %s\n", i, p.gridDim.x, p.gridDim.y,
                p.blockDim.x, p.sharedMemBytes, cudaGetErrorString(err));
    if (p.kernelParams) {
      for (int a = 0; a < 4; ++a) {
        unsigned raw = 0;
        if (p.kernelParams[a]) {
          std::memcpy(&raw, p.kernelParams[a], sizeof(raw));
        }
        std::printf("  arg%d %p raw %u\n", a, p.kernelParams[a], raw);
      }
    }
    ++shown;
  }
  std::printf("DUMP n=%zu\n", n);
  std::fflush(stdout);
}

void set_force_pdl(int64_t v) {
  force_pdl = (int)v;
}

int graph_ready() {
  return graph_exec != nullptr;
}

std::vector<int64_t> graph_info() {
  return {graph_nodes, graph_edges, graph_prog};
}

int64_t graph_replay() {
  ensure_green();
  if (!graph_exec) {
    return 0;
  }
  CUcontext prev = nullptr;
  cuCtxGetCurrent(&prev);
  cuCtxSetCurrent(green_ctx);
  cuEventRecord(green_ev0, green_streams[0]);
  cudaError_t err = cudaGraphLaunch(graph_exec, reinterpret_cast<cudaStream_t>(green_streams[0]));
  cuEventRecord(green_ends[0], green_streams[0]);
  cuEventSynchronize(green_ends[0]);
  cuCtxSetCurrent(prev);
  if (err != cudaSuccess) {
    std::printf("REPLAY %s\n", cudaGetErrorString(err));
    std::fflush(stdout);
    return 0;
  }
  float ms = 0.f;
  cuEventElapsedTime(&ms, green_ev0, green_ends[0]);
  return (int64_t)((double)ms * 1e6);
}

// C[M,N] = A[M,K] @ B[N,K]^T. BM=BN=BK=64. 128 threads, 4 warps of 32x32.
template <int PDL>
__global__ void __launch_bounds__(128) gemm_k(bf16 const* __restrict__ A,
                                              bf16 const* __restrict__ B,
                                              bf16* __restrict__ C, int M, int N,
                                              int K) {
  constexpr int BM = 64, BN = 64, BK = 64;
  int m0 = blockIdx.y * BM;
  int n0 = blockIdx.x * BN;
  int tid = threadIdx.x;

  extern __shared__ __align__(16) char smem[];
  bf16* As = reinterpret_cast<bf16*>(smem);
  bf16* Bs = As + BM * BK;
  float* Os = reinterpret_cast<float*>(Bs + BN * BK);

  auto issue_b = [&](int k0) {
    for (int c = tid; c < (BN * BK) / 8; c += 128) {
      int elem = c * 8;
      int row = elem / BK;
      int col = elem % BK;
      cp_async16(&Bs[row * BK + col], &B[(n0 + row) * K + (k0 + col)]);
    }
  };
  auto issue_a = [&](int k0) {
    for (int c = tid; c < (BM * BK) / 8; c += 128) {
      int elem = c * 8;
      int row = elem / BK;
      int col = elem % BK;
      int gr = m0 + row;
      if (gr < M) {
        cp_async16(&As[row * BK + col], &A[gr * K + (k0 + col)]);
      }
    }
  };

  // Weights do not depend on the producer. Issue them, then let the
  // successor grid in, then wait before touching the activation.
  issue_b(0);
  cp_commit();
  pdl_kick(PDL);
  pdl_wait(PDL);
  if (m0 + BM > M) {
    for (int i = tid; i < BM * BK; i += 128) {
      As[i] = __float2bfloat16(0.f);
    }
    __syncthreads();
  }
  issue_a(0);
  cp_commit();
  cp_wait0();
  __syncthreads();

  int warp = tid >> 5;
  int wy = warp >> 1;
  int wx = warp & 1;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) nvcuda::wmma::fill_fragment(acc[i][j], 0.f);

  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, bf16,
                                 nvcuda::wmma::row_major>
              af;
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, bf16,
                                 nvcuda::wmma::col_major>
              bf;
          int ar = wy * 32 + i * 16;
          int bc = wx * 32 + j * 16;
          nvcuda::wmma::load_matrix_sync(af, &As[ar * BK + kk], BK);
          nvcuda::wmma::load_matrix_sync(bf, &Bs[bc * BK + kk], BK);
          nvcuda::wmma::mma_sync(acc[i][j], af, bf, acc[i][j]);
        }
      }
    }
    __syncthreads();
    if (k0 + BK < K) {
      issue_b(k0 + BK);
      issue_a(k0 + BK);
      cp_commit();
      cp_wait0();
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int r = wy * 32 + i * 16;
      int c = wx * 32 + j * 16;
      nvcuda::wmma::store_matrix_sync(&Os[r * BN + c], acc[i][j], BN,
                                      nvcuda::wmma::mem_row_major);
    }
  __syncthreads();
  for (int e = tid; e < BM * BN; e += 128) {
    int r = e / BN;
    int c = e % BN;
    int gr = m0 + r;
    int gc = n0 + c;
    if (gr < M && gc < N) {
      C[gr * (int64_t)N + gc] = __float2bfloat16(Os[e]);
    }
  }
}

template <int PDL>
__global__ void rmsnorm_k(bf16 const* __restrict__ x, bf16 const* __restrict__ w,
                          bf16* __restrict__ y, int M, int H, float eps) {
  int row = blockIdx.x;
  if (row >= M) {
    return;
  }
  int tid = threadIdx.x;
  int nvec = H >> 7;
  // Weight is independent of the producer activation.
  float ww[32];
  float xv[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    if (i < nvec) {
      ww[i] = __bfloat162float(w[tid + i * 128]);
    }
  }
  pdl_kick(PDL);
  pdl_wait(PDL);
  float ss = 0.f;
  bf16 const* xr = x + (int64_t)row * H;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    if (i < nvec) {
      xv[i] = __bfloat162float(xr[tid + i * 128]);
      ss += xv[i] * xv[i];
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    ss += __shfl_xor_sync(0xffffffff, ss, m);
  }
  __shared__ float red[4];
  int warp = tid >> 5;
  int lane = tid & 31;
  if (lane == 0) {
    red[warp] = ss;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 4) ? red[lane] : 0.f;
#pragma unroll
    for (int m = 2; m > 0; m >>= 1) {
      v += __shfl_xor_sync(0xffffffff, v, m);
    }
    if (lane == 0) {
      red[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
  }
  __syncthreads();
  float inv = red[0];
  bf16* yr = y + (int64_t)row * H;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    if (i < nvec) {
      yr[tid + i * 128] = __float2bfloat16(xv[i] * inv * ww[i]);
    }
  }
}

template <int PDL>
__global__ void silu_k(bf16 const* __restrict__ gu, bf16* __restrict__ act, int M,
                       int I) {
  int64_t n = (int64_t)M * I;
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  pdl_kick(PDL);
  pdl_wait(PDL);
  if (idx < n) {
    int64_t row = idx / I;
    int col = (int)(idx - row * I);
    float g = __bfloat162float(gu[row * (2 * I) + col]);
    float u = __bfloat162float(gu[row * (2 * I) + I + col]);
    float s = g / (1.f + expf(-g));
    act[idx] = __float2bfloat16(s * u);
  }
}

template <int PDL>
__global__ void embed_k(int64_t const* __restrict__ ids, bf16 const* __restrict__ emb,
                        bf16* __restrict__ h, int M, int H) {
  int row = blockIdx.x;
  if (row >= M) {
    return;
  }
  pdl_kick(PDL);
  pdl_wait(PDL);
  int64_t id = ids[row];
  bf16 const* src = emb + id * H;
  bf16* dst = h + (int64_t)row * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    dst[c] = src[c];
  }
}

// One block: 16 query rows x one query head. 4 warps, each owns 4 rows.
// QKV row is [Q | K | V]. HD is 64 or 128. KV head = q_head / (nq/nkv).
template <int PDL, int HD>
__global__ void attn_k(bf16 const* __restrict__ qkv, bf16* __restrict__ att,
                       bf16 const* __restrict__ cos, bf16 const* __restrict__ sin,
                       int S, int nq, int nkv) {
  constexpr int QT = 16;
  constexpr int KT = 64;
  constexpr int VECS = HD / 32;
  constexpr int HALF = HD / 2;
  int q0 = blockIdx.x * QT;
  int qh = blockIdx.y;
  int kh = qh / (nq / nkv);
  int qstr = (nq + 2 * nkv) * HD;
  int ostr = nq * HD;
  int kbase = nq * HD;
  int vbase = (nq + nkv) * HD;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  float scale = rsqrtf(static_cast<float>(HD)) * 1.4426950408889634f;

  pdl_kick(PDL);
  pdl_wait(PDL);

  __shared__ __align__(16) bf16 Ks[KT][HD];
  __shared__ __align__(16) bf16 Vs[KT][HD];

  int rows[4];
  float qv[4][VECS];
  float m[4], l[4], acc[4][VECS];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    rows[r] = q0 + warp + r * 4;
    m[r] = -1e30f;
    l[r] = 0.f;
#pragma unroll
    for (int i = 0; i < VECS; ++i) {
      acc[r][i] = 0.f;
      qv[r][i] = 0.f;
    }
    int row = rows[r];
    if (row < S) {
      bf16 const* src = qkv + (int64_t)row * qstr + qh * HD;
      float raw[VECS];
#pragma unroll
      for (int i = 0; i < VECS; ++i) {
        raw[i] = __bfloat162float(src[lane + i * 32]);
      }
      bf16 const* cs = cos + (int64_t)row * HD;
      bf16 const* sn = sin + (int64_t)row * HD;
#pragma unroll
      for (int p = 0; p < VECS / 2; ++p) {
        int d0 = lane + p * 32;
        int d1 = d0 + HALF;
        float x0 = raw[p];
        float x1 = raw[p + VECS / 2];
        float c0 = __bfloat162float(cs[d0]);
        float s0 = __bfloat162float(sn[d0]);
        float c1 = __bfloat162float(cs[d1]);
        float s1 = __bfloat162float(sn[d1]);
        qv[r][p] = x0 * c0 - x1 * s0;
        qv[r][p + VECS / 2] = x1 * c1 + x0 * s1;
      }
    }
  }

  for (int k0 = 0; k0 < S; k0 += KT) {
    int tile = min(KT, S - k0);
    for (int r = 0; r < tile; ++r) {
      int kp = k0 + r;
      if (tid < HD) {
        bf16 const* ks = qkv + (int64_t)kp * qstr + kbase + kh * HD;
        Ks[r][tid] = ks[tid];
      }
    }
    __syncthreads();
    for (int r = 0; r < tile; ++r) {
      int kp = k0 + r;
      float y = 0.f;
      if (tid < HD) {
        float x = __bfloat162float(Ks[r][tid]);
        float other = __bfloat162float(Ks[r][tid ^ HALF]);
        float cs = __bfloat162float(cos[(int64_t)kp * HD + tid]);
        float sn = __bfloat162float(sin[(int64_t)kp * HD + tid]);
        y = (tid < HALF) ? (x * cs - other * sn) : (x * cs + other * sn);
      }
      __syncthreads();
      if (tid < HD) {
        Ks[r][tid] = __float2bfloat16(y);
      }
      __syncthreads();
    }
    for (int r = 0; r < tile; ++r) {
      int kp = k0 + r;
      if (tid < HD) {
        bf16 const* vs = qkv + (int64_t)kp * qstr + vbase + kh * HD;
        Vs[r][tid] = vs[tid];
      }
    }
    __syncthreads();

#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
      int row = rows[qi];
      if (row >= S) {
        continue;
      }
      int kend = min(tile, row - k0 + 1);
      for (int k = 0; k < kend; ++k) {
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < VECS; ++i) {
          dot += qv[qi][i] * __bfloat162float(Ks[k][lane + i * 32]);
        }
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
          dot += __shfl_xor_sync(0xffffffff, dot, sh);
        }
        float score = dot * scale;
        float mn = fmaxf(m[qi], score);
        float alpha = exp2f(m[qi] - mn);
        float p = exp2f(score - mn);
        l[qi] = l[qi] * alpha + p;
        m[qi] = mn;
#pragma unroll
        for (int i = 0; i < VECS; ++i) {
          acc[qi][i] = acc[qi][i] * alpha + p * __bfloat162float(Vs[k][lane + i * 32]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    int row = rows[qi];
    if (row >= S || l[qi] == 0.f) {
      continue;
    }
    float inv = 1.f / l[qi];
    bf16* dst = att + (int64_t)row * ostr + qh * HD;
#pragma unroll
    for (int i = 0; i < VECS; ++i) {
      dst[lane + i * 32] = __float2bfloat16(acc[qi][i] * inv);
    }
  }
}

template <int PDL>
__global__ void probe_primary(unsigned long long* t_trig, unsigned long long* t_exit) {
  pdl_kick(1);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    unsigned long long t0 = gtime();
    *t_trig = t0;
    while (gtime() - t0 < 200000ull) {
    }
    *t_exit = gtime();
  }
}
template <int PDL>
__global__ void probe_secondary(unsigned long long* t_in, unsigned long long* t_sync) {
  if (threadIdx.x == 0) {
    atomicMin(t_in, gtime());
  }
  pdl_wait(PDL);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *t_sync = gtime();
  }
}

void gemm(torch::Tensor A, torch::Tensor B, torch::Tensor C, int64_t pdl) {
  int M = A.size(0), K = A.size(1), N = B.size(0);
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 block(128);
  dim3 grid((N + 63) / 64, (M + 63) / 64);
  int smem = (64 * 64 + 64 * 64) * (int)sizeof(bf16) + 64 * 64 * (int)sizeof(float);
  bf16* a = reinterpret_cast<bf16*>(A.data_ptr());
  bf16* b = reinterpret_cast<bf16*>(B.data_ptr());
  bf16* c = reinterpret_cast<bf16*>(C.data_ptr());
  void* args[] = {&a, &b, &c, &M, &N, &K};
  launch_ex(pdl ? (void const*)gemm_k<1> : (void const*)gemm_k<0>, grid, block, smem,
            stream, args, (int)pdl);
}

void rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps, int64_t pdl) {
  int M = x.size(0), H = x.size(1);
  float e = (float)eps;
  auto stream = c10::cuda::getCurrentCUDAStream();
  bf16* xp = reinterpret_cast<bf16*>(x.data_ptr());
  bf16* wp = reinterpret_cast<bf16*>(w.data_ptr());
  bf16* yp = reinterpret_cast<bf16*>(y.data_ptr());
  void* args[] = {&xp, &wp, &yp, &M, &H, &e};
  launch_ex(pdl ? (void const*)rmsnorm_k<1> : (void const*)rmsnorm_k<0>, dim3(M), dim3(128),
            0, stream, args, (int)pdl);
}

void silu(torch::Tensor gu, torch::Tensor act, int64_t pdl) {
  int M = gu.size(0), I = act.size(1);
  auto stream = c10::cuda::getCurrentCUDAStream();
  int threads = 256;
  int blocks = (int)(((int64_t)M * I + threads - 1) / threads);
  bf16* g = reinterpret_cast<bf16*>(gu.data_ptr());
  bf16* a = reinterpret_cast<bf16*>(act.data_ptr());
  void* args[] = {&g, &a, &M, &I};
  launch_ex(pdl ? (void const*)silu_k<1> : (void const*)silu_k<0>, dim3(blocks), dim3(threads),
            0, stream, args, (int)pdl);
}

void embed(torch::Tensor ids, torch::Tensor table, torch::Tensor h, int64_t pdl) {
  int M = ids.size(0), H = h.size(1);
  auto stream = c10::cuda::getCurrentCUDAStream();
  int64_t* id = ids.data_ptr<int64_t>();
  bf16* e = reinterpret_cast<bf16*>(table.data_ptr());
  bf16* o = reinterpret_cast<bf16*>(h.data_ptr());
  void* args[] = {&id, &e, &o, &M, &H};
  launch_ex(pdl ? (void const*)embed_k<1> : (void const*)embed_k<0>, dim3(M), dim3(256), 0,
            stream, args, (int)pdl);
}

void attn(torch::Tensor qkv, torch::Tensor att, torch::Tensor cos, torch::Tensor sin,
          int64_t nq, int64_t nkv, int64_t hd, int64_t pdl) {
  int S = qkv.size(0);
  int nq_i = (int)nq;
  int nkv_i = (int)nkv;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid((S + 15) / 16, nq_i);
  bf16* q = reinterpret_cast<bf16*>(qkv.data_ptr());
  bf16* o = reinterpret_cast<bf16*>(att.data_ptr());
  bf16* c = reinterpret_cast<bf16*>(cos.data_ptr());
  bf16* s = reinterpret_cast<bf16*>(sin.data_ptr());
  void* args[] = {&q, &o, &c, &s, &S, &nq_i, &nkv_i};
  if (hd == 128) {
    launch_ex(pdl ? (void const*)attn_k<1, 128> : (void const*)attn_k<0, 128>, grid, dim3(128),
              0, stream, args, (int)pdl);
  } else if (hd == 64) {
    launch_ex(pdl ? (void const*)attn_k<1, 64> : (void const*)attn_k<0, 64>, grid, dim3(128), 0,
              stream, args, (int)pdl);
  } else {
    printf("unsupported head dim %ld\n", (long)hd);
  }
}

static std::vector<int64_t> probe_on(cudaStream_t stream, int use, const char* tag) {
  auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kLong);
  auto t0 = torch::zeros({1}, opts);
  auto t1 = torch::zeros({1}, opts);
  auto t2 = torch::full({1}, (int64_t)-1, opts);
  auto t3 = torch::zeros({1}, opts);
  cudaDeviceSynchronize();
  unsigned long long* a = reinterpret_cast<unsigned long long*>(t0.data_ptr<int64_t>());
  unsigned long long* b = reinterpret_cast<unsigned long long*>(t1.data_ptr<int64_t>());
  unsigned long long* c = reinterpret_cast<unsigned long long*>(t2.data_ptr<int64_t>());
  unsigned long long* d = reinterpret_cast<unsigned long long*>(t3.data_ptr<int64_t>());
  void* args1[] = {&a, &b};
  void* args2[] = {&c, &d};
  // Leading PDL launch, then the measured pair. No non-PDL work between them.
  launch_ex((void const*)probe_primary<1>, dim3(4), dim3(128), 0, stream, args1, 1);
  launch_ex(use ? (void const*)probe_primary<1> : (void const*)probe_primary<0>, dim3(4),
            dim3(128), 0, stream, args1, use);
  launch_ex(use ? (void const*)probe_secondary<1> : (void const*)probe_secondary<0>, dim3(4),
            dim3(128), 0, stream, args2, use);
  sync_work();
  long long enter_minus = (long long)t2.item<int64_t>() - (long long)t1.item<int64_t>();
  long long sync_minus = (long long)t3.item<int64_t>() - (long long)t1.item<int64_t>();
  std::printf("PROBE %s pdl=%d trig=%lld exit=%lld enter=%lld sync=%lld "
              "enter_minus_exit=%lld sync_minus_exit=%lld\n",
              tag, use, (long long)t0.item<int64_t>(), (long long)t1.item<int64_t>(),
              (long long)t2.item<int64_t>(), (long long)t3.item<int64_t>(), enter_minus,
              sync_minus);
  std::fflush(stdout);
  return {t0.item<int64_t>(), t1.item<int64_t>(), t2.item<int64_t>(), t3.item<int64_t>()};
}

std::vector<int64_t> probe(int64_t pdl) {
  int use = (int)pdl;
  cudaStream_t nb;
  cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking);
  probe_on(nb, use, "fresh");
  auto cur = c10::cuda::getCurrentCUDAStream();
  auto out = probe_on(cur, use, "torch");
  cudaStreamDestroy(nb);
  return out;
}

std::string last_error() {
  cudaError_t e = cudaGetLastError();
  return cudaGetErrorString(e);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &gemm);
  m.def("rmsnorm", &rmsnorm);
  m.def("silu", &silu);
  m.def("embed", &embed);
  m.def("attn", &attn);
  m.def("probe", &probe);
  m.def("last_error", &last_error);
  m.def("sm_touch", &sm_touch);
  m.def("sync", &sync);
  m.def("timer_begin", &timer_begin);
  m.def("timer_end", &timer_end);
  m.def("open_streams", &open_streams);
  m.def("use_stream", &use_stream);
  m.def("capture_begin", &capture_begin);
  m.def("capture_end", &capture_end);
  m.def("graph_ready", &graph_ready);
  m.def("graph_info", &graph_info);
  m.def("graph_replay", &graph_replay);
  m.def("graph_make_serial", &graph_make_serial);
  m.def("graph_dump", &graph_dump);
  m.def("set_force_pdl", &set_force_pdl);
}
