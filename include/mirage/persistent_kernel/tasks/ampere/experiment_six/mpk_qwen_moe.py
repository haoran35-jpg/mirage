#!/usr/bin/env python3
"""Two Qwen1.5-MoE-shaped requests through the Ampere MPK kernels.

The requests are the first two traced ones: context 4808 then 10 new
tokens, and context 3180 then 8 new tokens. Prefill emits the first new
token; the rest are decode steps. Both sit in one persistent kernel.
A 128-thread worker covers 8 token rows, so the step holds 8 tokens and
each request takes 4 of them while both are in prefill. Qwen1.5-MoE-A2.7B
has 60 experts; the stock topk kernel only accepts 128 or 256, so this
model uses 128. One layer keeps the expert weights on a 32 GB GPU.

Kernels: linear.cuh (QKV, O, router, shared expert, lm_head),
the Ampere split-KV attention, moe_linear.cuh (gate+up and down).
"""
import json
import os

import torch

import mirage
from mirage import PersistentKernel

H = 2048
NQ, NKV, HD = 16, 16, 128
QKV = (NQ + 2 * NKV) * HD
ATTN_OUT = NQ * HD
E = 128
TOPK = 4
I = 1408
W13 = 2 * I
SHARED = 5632
SHARED_UP = 2 * SHARED
VOCAB = 151936
# 128 experts, VPT 8: one warp owns 2 rows. A 128-thread worker has 4
# warps, so one step holds 8 token rows. Two requests share that step.
STEP = 8
B = 2
M = STEP
PAGE = 128
MAXSEQ = 8192
CTX = [32, 24] if os.environ.get("SMOKE", "0") == "1" else [4808, 3180]
DECODE = [1, 1] if os.environ.get("SMOKE", "0") == "1" else [9, 7]
NREQ = len(CTX)
LAYERS = int(os.environ.get("LAYERS", "1"))
# One task per activated expert does gate+up, SiLU and down. W13 and W2
# weights sit in one allocation so the device kernel can find W2 and the
# down buffer from the W13 pointer.
FUSED = os.environ.get("FUSED", "0") == "1"
NPAGE = NREQ * ((MAXSEQ + PAGE - 1) // PAGE)


def rope_tables(n, d):
    half = d // 2
    pair = torch.arange(half, dtype=torch.float32)
    theta = torch.pow(1000000.0, -2.0 * pair / d)
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    ang = pos * theta.unsqueeze(0)
    c = torch.cos(ang)
    s = torch.sin(ang)
    return (torch.cat([c, c], dim=1).to(torch.bfloat16),
            torch.cat([s, s], dim=1).to(torch.bfloat16))


def main():
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    nw = int(os.environ.get("WORKERS", "128"))
    nsch = int(os.environ.get("NSCH", "128"))
    blk = (int(os.environ.get("BLK", "128")), 1, 1)

    meta = dict(
        tokens=torch.randint(0, VOCAB, (NREQ, MAXSEQ), dtype=torch.int64,
                             device=dev),
        step=torch.zeros(NREQ, dtype=torch.int32, device=dev),
        prompt_lengths=torch.tensor(CTX, dtype=torch.int32, device=dev),
        num_new_tokens=torch.tensor(DECODE, dtype=torch.int32, device=dev),
        qo_indptr_buffer=torch.zeros(B + 1, dtype=torch.int32, device=dev),
        paged_kv_indptr_buffer=torch.zeros(B + 1, dtype=torch.int32,
                                           device=dev),
        paged_kv_indices_buffer=torch.arange(NPAGE, dtype=torch.int32,
                                             device=dev),
        paged_kv_last_page_len_buffer=torch.zeros(B, dtype=torch.int32,
                                                  device=dev))
    p = PersistentKernel.get_default_init_parameters()
    p.update(dict(test_mode=True, num_workers=nw, num_local_schedulers=nsch,
                  num_remote_schedulers=0, mpi_rank=0, world_size=1,
                  max_num_batched_tokens=M, max_num_batched_requests=B,
                  profiler_tensor=None, max_num_pages=NPAGE, page_size=PAGE,
                  max_seq_length=MAXSEQ, meta_tensors=meta))
    pk = PersistentKernel(**p)
    keep = []

    def T(*shape, zero=False, scale=None, dtype=dt):
        t = (torch.zeros(*shape, dtype=dtype, device=dev) if zero else
             torch.randn(*shape, dtype=dtype, device=dev))
        if scale is not None:
            t = t * scale
        keep.append(t)
        return t

    def W(*shape):
        return T(*shape, scale=shape[-1] ** -0.5)

    cos_h, sin_h = rope_tables(MAXSEQ, HD)
    cos_h, sin_h = cos_h.to(dev), sin_h.to(dev)
    keep.extend([cos_h, sin_h])
    cs = pk.attach_input(cos_h, name="cos")
    sn = pk.attach_input(sin_h, name="sin")
    qn = pk.attach_input(T(HD), name="qn")
    kn = pk.attach_input(T(HD), name="kn")
    emb = pk.attach_input(W(VOCAB, H), name="emb")
    ids = pk.attach_input(torch.zeros(M, 1, dtype=torch.int64, device=dev),
                          name="ids")
    keep.append(pk._model_tensors["ids"])

    wt = []
    fused_down = None
    for L in range(LAYERS):
        entry = dict(
            n1=pk.attach_input(T(H), name=f"n1w_{L}"),
            qkv=pk.attach_input(W(QKV, H), name=f"wqkv_{L}"),
            o=pk.attach_input(W(H, ATTN_OUT), name=f"wo_{L}"),
            n2=pk.attach_input(T(H), name=f"n2w_{L}"),
            gate=pk.attach_input(W(E, H), name=f"wgate_{L}"),
            sgu=pk.attach_input(W(SHARED_UP, H), name=f"sgu_{L}"),
            sdn=pk.attach_input(W(H, SHARED), name=f"sdn_{L}"),
            kc=pk.attach_input(T(NPAGE, PAGE, NKV, HD, zero=True),
                               name=f"kc_{L}"),
            vc=pk.attach_input(T(NPAGE, PAGE, NKV, HD, zero=True),
                               name=f"vc_{L}"))
        if FUSED:
            n13 = E * W13 * H
            nw2 = E * H * I
            nd = M * TOPK * H
            ns = (M * TOPK) * M * I
            blob = torch.empty(n13 + nw2 + nd + ns, dtype=dt, device=dev)
            keep.append(blob)
            w13_t = blob[:n13].view(E, W13, H)
            w2_t = blob[n13:n13 + nw2].view(E, H, I)
            down_t = blob[n13 + nw2:n13 + nw2 + nd].view(M, TOPK, H)
            w13_t.copy_(torch.randn_like(w13_t) * (H ** -0.5))
            w2_t.copy_(torch.randn_like(w2_t) * (I ** -0.5))
            down_t.zero_()
            entry["w13"] = pk.attach_input(w13_t, name=f"w13_{L}")
            entry["w2"] = pk.attach_input(w2_t, name=f"w2_{L}")
            if fused_down is None:
                fused_down = down_t
        else:
            entry["w13"] = pk.attach_input(W(E, W13, H), name=f"w13_{L}")
            entry["w2"] = pk.attach_input(W(E, H, I), name=f"w2_{L}")
        wt.append(entry)
    nf = pk.attach_input(T(H), name="nf")

    h0_t = T(M, H, zero=True)
    h1_t = T(M, H, zero=True)
    h0 = pk.attach_input(h0_t, name="h0")
    h1 = pk.attach_input(h1_t, name="h1")
    n1 = pk.attach_input(T(M, H, zero=True), name="n1")
    qkv = pk.attach_input(T(M, QKV, zero=True), name="qkv")
    att = pk.attach_input(T(M, ATTN_OUT, zero=True), name="att")
    n2 = pk.attach_input(T(M, H, zero=True), name="n2")
    gate = pk.attach_input(T(M, E, zero=True), name="gate")
    topw = pk.attach_input(torch.zeros(M, TOPK, dtype=torch.float32,
                                       device=dev), name="topw")
    keep.append(pk._model_tensors["topw"])
    idx = pk.attach_input(torch.zeros(E, M, dtype=torch.int32, device=dev),
                          name="idx")
    keep.append(pk._model_tensors["idx"])
    mask = pk.attach_input(torch.zeros(E + 1, dtype=torch.int32, device=dev),
                           name="mask")
    keep.append(pk._model_tensors["mask"])
    mid = pk.attach_input(T(M, TOPK, W13, zero=True), name="mid")
    silu = pk.attach_input(T(M, TOPK, I, zero=True), name="silu")
    down = pk.attach_input(
        fused_down if FUSED else T(M, TOPK, H, zero=True), name="down")
    routed = pk.attach_input(T(M, H, zero=True), name="routed")
    sgu = pk.attach_input(T(M, SHARED_UP, zero=True), name="sgu")
    sact = pk.attach_input(T(M, SHARED, zero=True), name="sact")

    KVC = int(os.environ.get("MPK_KV_CHUNK", "256"))
    nchunk = (MAXSEQ + KVC - 1) // KVC
    qo_per_kv = NQ // NKV
    lse = pk.new_tensor(
        dims=(M, nchunk * qo_per_kv, NKV),
        strides=(nchunk * NQ, 1, nchunk * qo_per_kv),
        dtype=mirage.float32, name="lse")
    att_tmp = pk.new_tensor(
        dims=(M, nchunk * qo_per_kv * HD, NKV),
        strides=(nchunk * NQ * HD, 1, nchunk * qo_per_kv * HD),
        dtype=mirage.bfloat16, name="attmp")

    pk.embed_layer(input=ids, weight=emb, output=h0, grid_dim=(1, 1, 1),
                   block_dim=blk, input_source=1)
    for L in range(LAYERS):
        w = wt[L]
        pk.rmsnorm_layer(input=h0, weight=w["n1"], output=n1,
                         grid_dim=(M, 1, 1), block_dim=blk)
        pk.linear_layer(input=n1, weight=w["qkv"], output=qkv,
                        grid_dim=(QKV // 64, 1, 1), block_dim=blk)
        pk.paged_attention_split_kv_layer(
            input=qkv, k_cache=w["kc"], v_cache=w["vc"], q_norm=qn, k_norm=kn,
            cos_pos_embed=cs, sin_pos_embed=sn, lse=lse, output=att_tmp,
            attention_params=(NQ, nchunk),
            grid_dim=(B, NKV, nchunk), block_dim=blk)
        pk.paged_attention_split_kv_merge_layer(
            lse=lse, output_tmp=att_tmp, output=att,
            attention_params=(NQ, HD),
            grid_dim=(B, NKV, 1), block_dim=blk)
        pk.linear_with_residual_layer(
            input=att, weight=w["o"], residual=h0, output=h1,
            grid_dim=(H // 64, 1, 1), block_dim=blk)
        pk.rmsnorm_layer(input=h1, weight=w["n2"], output=n2,
                         grid_dim=(M, 1, 1), block_dim=blk)
        pk.linear_layer(input=n2, weight=w["gate"], output=gate,
                        grid_dim=(E // 64, 1, 1), block_dim=blk)
        pk.moe_topk_softmax_routing_layer(
            input=gate, output=(topw, idx, mask),
            grid_dim=(1, 1, 1), block_dim=blk)
        # Fused: one task per compact-list slot (at most M*TOPK experts).
        # SiLU and the standalone down GEMM stay as one empty task each so
        # the mul-sum still waits until the fused task has written `down`.
        pk.moe_w13_linear_layer(
            input=n2, weight=w["w13"], moe_routing_indices=idx,
            moe_mask=mask, output=mid,
            grid_dim=((M * TOPK, 1, 1) if FUSED else (E, 1, 1)),
            block_dim=blk)
        pk.moe_silu_mul_layer(
            input=mid, output=silu,
            grid_dim=((1, 1, 1) if FUSED else (M, TOPK, 1)),
            block_dim=blk)
        pk.moe_w2_linear_layer(
            input=silu, weight=w["w2"], moe_routing_indices=idx,
            moe_mask=mask, output=down,
            grid_dim=((1, 1, 1) if FUSED else (E, 1, 1)),
            block_dim=blk)
        pk.moe_mul_sum_add_layer(
            input=down, weight=topw, residual=h1, output=routed,
            grid_dim=(M, 1, 1), block_dim=blk)
        pk.linear_layer(input=n2, weight=w["sgu"], output=sgu,
                        grid_dim=(SHARED_UP // 64, 1, 1), block_dim=blk)
        pk.silu_mul_layer(input=sgu, output=sact,
                          grid_dim=(SHARED // 64, 1, 1), block_dim=blk)
        pk.linear_with_residual_layer(
            input=sact, weight=w["sdn"], residual=routed, output=h0,
            grid_dim=(H // 64, 1, 1), block_dim=blk)
    nfin = pk.attach_input(T(M, H, zero=True), name="nfin")
    pk.rmsnorm_layer(input=h0, weight=nf, output=nfin,
                     grid_dim=(M, 1, 1), block_dim=blk)
    logits = T(M, VOCAB, zero=True)
    pk.linear_layer(input=nfin, weight=emb,
                    output=pk.attach_input(logits, name="logits"),
                    grid_dim=(VOCAB // 64, 1, 1), block_dim=blk)

    out = os.environ.get("OUT", "/tmp/mpk_qwen_moe_build")
    print(f"BUILD layers={LAYERS} experts={E} ctx={CTX} decode={DECODE} "
          f"workers={nw} fused={int(FUSED)}", flush=True)
    pk.compile(output_dir=out)
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    pk()
    ev1.record()
    torch.cuda.synchronize()
    host_ns = int(ev0.elapsed_time(ev1) * 1e6)

    step = pk.meta_tensors["step"].cpu().tolist()
    lg = logits.float()
    finite = int(torch.isfinite(lg).all().item() and
                 torch.isfinite(h0_t.float()).all().item())
    per = M // B
    expect = [c + d for c, d in zip(CTX, DECODE)]
    print("RESULT " + json.dumps(dict(
        model="qwen1.5-moe-a2.7b-test", layers=LAYERS, experts=E, topk=TOPK,
        hidden=H, intermediate=I, shared=SHARED, ctx=CTX, decode=DECODE,
        generated=[d + 1 for d in DECODE], tile=M, per_req=per,
        prefill_steps=[(c + per - 1) // per for c in CTX],
        workers=nw, host_ns=host_ns, host_ms=round(host_ns / 1e6, 3),
        step=step, step_ok=int(step == expect), finite=finite,
        logit_abs_mean=round(float(lg.abs().mean()), 5))))
    return 0 if step == expect and finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
