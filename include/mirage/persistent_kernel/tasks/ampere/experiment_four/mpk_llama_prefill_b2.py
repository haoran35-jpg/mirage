#!/usr/bin/env python3
"""Llama 3.1 8B prefill of the first 8 code-trace contexts, through MPK.

One persistent kernel. Each request is fed in chunks of 16 tokens. BATCH=2
admits two requests into one step so the two workers on an SM take the same
kind of task. Generated tokens are recorded and not decoded. Weights are
random bf16.

Env: WORKERS, NSCH, BLK, TAG, OUT, LAYERS.
"""
import json
import math
import os

import torch

import mirage
from mirage import PersistentKernel

H = 4096
NQ, NKV, HD = 32, 8, 128
QKV = (NQ + 2 * NKV) * HD
ATTN_OUT = NQ * HD
INTER = 14336
UP = 2 * INTER
VOCAB = 128256
STEP = 16
B = int(os.environ.get("BATCH", "1"))
M = STEP * B
PAGE = 128
MAXSEQ = 8192
CTX = [4808, 3180, 110, 7433, 34, 374, 6985, 34]
GEN = [10, 8, 27, 14, 12, 14, 9, 23]
if os.environ.get("SMOKE", "0") == "1":
    CTX = [32]
    GEN = [1]
CTX = CTX[: int(os.environ.get("NKEEP", str(len(CTX))))]
GEN = GEN[: len(CTX)]
NREQ = len(CTX)
NPAGE = NREQ * ((MAXSEQ + PAGE - 1) // PAGE)
# Two pages past the scheduler's allocation hold one mean K/V per 32-token
# block. The scheduler never hands those pages out.
NSA_EXTRA = 2 if os.environ.get("NSA", "0") == "1" else 0
LAYERS = int(os.environ.get("LAYERS", "32"))
TAG = os.environ.get("TAG", "prefill")


def rope_tables(n, d):
    half = d // 2
    pair = torch.arange(half, dtype=torch.float32)
    theta = torch.pow(500000.0, -2.0 * pair / d)
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    ang = pos * theta.unsqueeze(0)
    c = torch.cos(ang)
    s = torch.sin(ang)
    cos = torch.cat([c, c], dim=1)
    sin = torch.cat([s, s], dim=1)
    return cos.to(torch.bfloat16), sin.to(torch.bfloat16)


def main():
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    nw = int(os.environ.get("WORKERS", "72"))
    nsch = int(os.environ.get("NSCH", "72"))
    blk = (int(os.environ.get("BLK", "128")), 1, 1)

    meta = dict(
        tokens=torch.randint(0, VOCAB, (NREQ, MAXSEQ), dtype=torch.int64,
                             device=dev),
        step=torch.zeros(NREQ, dtype=torch.int32, device=dev),
        prompt_lengths=torch.tensor(CTX, dtype=torch.int32, device=dev),
        qo_indptr_buffer=torch.zeros(B + 1, dtype=torch.int32, device=dev),
        paged_kv_indptr_buffer=torch.zeros(B + 1, dtype=torch.int32, device=dev),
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

    def W(out, red):
        return T(out, red, scale=red ** -0.5)

    cos_h, sin_h = rope_tables(MAXSEQ, HD)
    cos_h = cos_h.to(dev)
    sin_h = sin_h.to(dev)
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
    dbg = {}

    def _kt(L):
        t = T(NPAGE + NSA_EXTRA, PAGE, NKV, HD)
        if NSA_EXTRA:
            t[NPAGE:].zero_()
        if L == 0:
            dbg["kc"] = t
        return t

    def _vt(L):
        t = T(NPAGE + NSA_EXTRA, PAGE, NKV, HD)
        if NSA_EXTRA:
            t[NPAGE:].zero_()
        if L == 0:
            dbg["vc"] = t
        return t

    for L in range(LAYERS):
        wt.append(dict(
            n1=pk.attach_input(T(H), name=f"n1w_{L}"),
            qkv=pk.attach_input(W(QKV, H), name=f"wqkv_{L}"),
            o=pk.attach_input(W(H, ATTN_OUT), name=f"wo_{L}"),
            n2=pk.attach_input(T(H), name=f"n2w_{L}"),
            gu=pk.attach_input(W(UP, H), name=f"wgu_{L}"),
            dn=pk.attach_input(W(H, INTER), name=f"wdn_{L}"),
            kc=pk.attach_input(_kt(L), name=f"kc_{L}"),
            vc=pk.attach_input(_vt(L), name=f"vc_{L}")))
    nf = pk.attach_input(T(H), name="nf")

    h = pk.attach_input(T(M, H, zero=True), name="x0")
    pk.embed_layer(input=ids, weight=emb, output=h, grid_dim=(1, 1, 1),
                   block_dim=blk, input_source=1)
    for L in range(LAYERS):
        w = wt[L]
        n1 = pk.attach_input(T(M, H, zero=True), name=f"n1_{L}")
        pk.rmsnorm_layer(input=h, weight=w["n1"], output=n1,
                         grid_dim=(M, 1, 1), block_dim=blk)
        qkv_t = T(M, QKV, zero=True)
        if L == 0:
            dbg["qkv"] = qkv_t
        qkv = pk.attach_input(qkv_t, name=f"qkv_{L}")
        pk.linear_layer(input=n1, weight=w["qkv"], output=qkv,
                        grid_dim=(QKV // 64, B, 1), block_dim=blk)
        KVC = int(os.environ.get("MPK_KV_CHUNK", "256"))
        nchunk = (MAXSEQ + KVC - 1) // KVC
        qo_per_kv = NQ // NKV
        # Token-major, then kv head, then chunk: the layout the split and merge
        # tasks index. A contiguous (token, chunk*head, kv head) tensor makes
        # them read and write different elements.
        lse = pk.new_tensor(
            dims=(M, nchunk * qo_per_kv, NKV),
            strides=(nchunk * NQ, 1, nchunk * qo_per_kv),
            dtype=mirage.float32, name=f"lse_{L}")
        att_tmp = pk.new_tensor(
            dims=(M, nchunk * qo_per_kv * HD, NKV),
            strides=(nchunk * NQ * HD, 1, nchunk * qo_per_kv * HD),
            dtype=mirage.bfloat16, name=f"attmp_{L}")
        att_t = T(M, ATTN_OUT, zero=True)
        if L == 0:
            dbg["att"] = att_t
        att = pk.attach_input(att_t, name=f"att_{L}")
        if os.environ.get("UNSPLIT", "0") == "1":
            pk.paged_attention_layer(
                input=qkv, k_cache=w["kc"], v_cache=w["vc"], q_norm=qn,
                k_norm=kn, cos_pos_embed=cs, sin_pos_embed=sn, output=att,
                grid_dim=(B, NKV, 1), block_dim=blk, enable_qk_norm=False)
        else:
            pk.paged_attention_split_kv_layer(
                input=qkv, k_cache=w["kc"], v_cache=w["vc"], q_norm=qn, k_norm=kn,
                cos_pos_embed=cs, sin_pos_embed=sn, lse=lse, output=att_tmp,
                attention_params=(NQ, nchunk),
                grid_dim=(B, NKV, nchunk), block_dim=blk, enable_qk_norm=False)
            pk.paged_attention_split_kv_merge_layer(
                lse=lse, output_tmp=att_tmp, output=att,
                attention_params=(NQ, HD),
                grid_dim=(B, NKV, 1), block_dim=blk)
        o = pk.attach_input(T(M, H, zero=True), name=f"o_{L}")
        pk.linear_layer(input=att, weight=w["o"], output=o,
                        grid_dim=(H // 64, B, 1), block_dim=blk)
        n2 = pk.attach_input(T(M, H, zero=True), name=f"n2_{L}")
        pk.rmsnorm_layer(input=o, weight=w["n2"], output=n2,
                         grid_dim=(M, 1, 1), block_dim=blk)
        gu = pk.attach_input(T(M, UP, zero=True), name=f"gu_{L}")
        pk.linear_layer(input=n2, weight=w["gu"], output=gu,
                        grid_dim=(UP // 64, B, 1), block_dim=blk)
        act = pk.attach_input(T(M, INTER, zero=True), name=f"act_{L}")
        pk.silu_mul_layer(input=gu, output=act,
                          grid_dim=(INTER // 64, B, 1), block_dim=blk)
        h = pk.attach_input(T(M, H, zero=True), name=f"dn_{L}")
        pk.linear_layer(input=act, weight=w["dn"], output=h,
                        grid_dim=(H // 64, B, 1), block_dim=blk)
    nfin = pk.attach_input(T(M, H, zero=True), name="nfin")
    pk.rmsnorm_layer(input=h, weight=nf, output=nfin,
                     grid_dim=(M, 1, 1), block_dim=blk)
    logits = T(M, VOCAB, zero=True)
    pk.linear_layer(input=nfin, weight=emb,
                    output=pk.attach_input(logits, name="logits"),
                    grid_dim=(VOCAB // 64, B, 1), block_dim=blk)

    out = os.environ.get("OUT", "/tmp/mpk_llama_prefill_build")
    print(f"BUILD tag={TAG} workers={nw} nsch={nsch} layers={LAYERS} batch={B}",
          flush=True)
    pk.compile(output_dir=out)
    torch.cuda.synchronize()

    tokens = sum(CTX)
    per = (2 * QKV * H + 2 * H * ATTN_OUT + 2 * UP * H + 2 * H * INTER)
    gemm = per * tokens * LAYERS + 2 * tokens * VOCAB * H

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    if os.environ.get("SMOKE", "0") == "1":
        import threading
        import time

        def _watch():
            for _ in range(12):
                time.sleep(2)
                print("WATCH step",
                      pk.meta_tensors["step"].detach().cpu().tolist(),
                      flush=True)

        threading.Thread(target=_watch, daemon=True).start()
    ev0.record()
    pk()
    ev1.record()
    torch.cuda.synchronize()
    host_ns = int(ev0.elapsed_time(ev1) * 1e6)

    step = pk.meta_tensors["step"].cpu().tolist()
    lg = logits.float()
    finite = int(torch.isfinite(lg).all().item())
    print("RESULT " + json.dumps(dict(
        tag=TAG, model="llama-3.1-8b", layers=LAYERS, workers=nw, nsch=nsch,
        m_tile=M, ctx=CTX, generated=GEN, tokens=tokens,
        host_ns=host_ns, gemm_flops=gemm,
        tflops=round(gemm / (host_ns * 1e3), 4) if host_ns else 0,
        step=step, step_ok=int(step == CTX), finite=finite,
        logit_abs_mean=round(float(lg.abs().mean()), 5))))
    if os.environ.get("CHECK", "0") == "1":
        check_attention(pk, dbg, cos_h, sin_h)
    if os.environ.get("CHECK", "0") == "1":
        check_attention(pk, dbg, cos_h, sin_h)
    return 0 if step == CTX and finite else 1


def check_attention(pk, dbg, cos_h, sin_h):
    """Layer-0 attention of the final step against a fp32 reference."""
    win = int(os.environ.get("CHECK_WINDOW", "0"))
    G = CTX[-1]
    n = G % STEP or STEP
    ind = pk.meta_tensors["paged_kv_indptr_buffer"].cpu().tolist()
    idx = pk.meta_tensors["paged_kv_indices_buffer"].cpu().tolist()
    pages = idx[ind[0]:ind[1]]
    if not pages:
        pages = list(range((G + PAGE - 1) // PAGE))
    # Locate the real page of the last block by matching the new K rows.
    qkv0 = dbg["qkv"][:n].float().reshape(n, NKV, NQ // NKV + 2, HD)
    kn = qkv0[:, :, NQ // NKV, :]
    cpos = torch.arange(G - n, G, device=kn.device)
    cc = cos_h[cpos].float()[:, None, :]
    ss = sin_h[cpos].float()[:, None, :]
    hh = HD // 2
    knr = torch.cat([kn[..., :hh] * cc[..., :hh] - kn[..., hh:] * ss[..., :hh],
                     kn[..., hh:] * cc[..., hh:] + kn[..., :hh] * ss[..., hh:]],
                    dim=-1)
    slot0 = (G - n) % PAGE
    lastpg = (G - 1) // PAGE
    best = None
    for pid in range(NPAGE):
        blk = dbg["kc"][pid, slot0:slot0 + n].float()
        e = float((blk - knr).abs().max())
        if best is None or e < best[0]:
            best = (e, pid)
    print("PAGEFIND " + json.dumps(dict(err=round(best[0], 4), page=best[1],
          lastpg=lastpg, guess=pages[lastpg])), flush=True)
    pages = [best[1] - lastpg + i for i in range(lastpg + 1)]
    kc = dbg["kc"][pages].reshape(-1, NKV, HD)[:G].float()
    vc = dbg["vc"][pages].reshape(-1, NKV, HD)[:G].float()
    qkv = dbg["qkv"][:n].float().reshape(n, NKV, NQ // NKV + 2, HD)
    q = qkv[:, :, :NQ // NKV, :]
    pos = torch.arange(G - n, G, device=q.device)
    c = cos_h[pos].float()[:, None, None, :]
    s = sin_h[pos].float()[:, None, None, :]
    h = HD // 2
    x0, x1 = q[..., :h], q[..., h:]
    qr = torch.cat([x0 * c[..., :h] - x1 * s[..., :h],
                    x1 * c[..., h:] + x0 * s[..., h:]], dim=-1)
    sc = torch.einsum("tgjd,kgd->tgjk", qr, kc) / math.sqrt(HD)
    kpos = torch.arange(G, device=q.device)
    mask = kpos[None, :] <= pos[:, None]
    if win > 0:
        mask = mask & (kpos[None, :] > pos[:, None] - win)
    sc = sc.masked_fill(~mask[:, None, None, :], float("-inf"))
    pr = torch.softmax(sc, dim=-1)
    ref = torch.einsum("tgjk,kgd->tgjd", pr, vc).reshape(n, NQ * HD)
    got = dbg["att"][:n].float()
    err = (got - ref).abs()
    print("SAMPLE got", [round(float(x), 4) for x in got[0, :6]],
          "ref", [round(float(x), 4) for x in ref[0, :6]], flush=True)
    print("CHECK " + json.dumps(dict(
        window=win, ctx=G, n=n,
        max_abs_err=round(float(err.max()), 5),
        mean_abs_err=round(float(err.mean()), 6),
        ref_abs_mean=round(float(ref.abs().mean()), 5),
        got_finite=int(torch.isfinite(got).all().item()))), flush=True)


def check_attention(pk, dbg, cos_h, sin_h):
    """Layer-0 attention of the final step against a fp32 reference."""
    win = int(os.environ.get("CHECK_WINDOW", "0"))
    G = CTX[-1]
    n = G % STEP or STEP
    ind = pk.meta_tensors["paged_kv_indptr_buffer"].cpu().tolist()
    idx = pk.meta_tensors["paged_kv_indices_buffer"].cpu().tolist()
    pages = idx[ind[0]:ind[1]]
    if not pages:
        pages = list(range((G + PAGE - 1) // PAGE))
    # Locate the real page of the last block by matching the new K rows.
    qkv0 = dbg["qkv"][:n].float().reshape(n, NKV, NQ // NKV + 2, HD)
    kn = qkv0[:, :, NQ // NKV, :]
    cpos = torch.arange(G - n, G, device=kn.device)
    cc = cos_h[cpos].float()[:, None, :]
    ss = sin_h[cpos].float()[:, None, :]
    hh = HD // 2
    knr = torch.cat([kn[..., :hh] * cc[..., :hh] - kn[..., hh:] * ss[..., :hh],
                     kn[..., hh:] * cc[..., hh:] + kn[..., :hh] * ss[..., hh:]],
                    dim=-1)
    slot0 = (G - n) % PAGE
    lastpg = (G - 1) // PAGE
    best = None
    for pid in range(NPAGE):
        blk = dbg["kc"][pid, slot0:slot0 + n].float()
        e = float((blk - knr).abs().max())
        if best is None or e < best[0]:
            best = (e, pid)
    print("PAGEFIND " + json.dumps(dict(err=round(best[0], 4), page=best[1],
          lastpg=lastpg, guess=pages[lastpg])), flush=True)
    pages = [best[1] - lastpg + i for i in range(lastpg + 1)]
    kc = dbg["kc"][pages].reshape(-1, NKV, HD)[:G].float()
    vc = dbg["vc"][pages].reshape(-1, NKV, HD)[:G].float()
    qkv = dbg["qkv"][:n].float().reshape(n, NKV, NQ // NKV + 2, HD)
    q = qkv[:, :, :NQ // NKV, :]
    pos = torch.arange(G - n, G, device=q.device)
    c = cos_h[pos].float()[:, None, None, :]
    s = sin_h[pos].float()[:, None, None, :]
    h = HD // 2
    x0, x1 = q[..., :h], q[..., h:]
    qr = torch.cat([x0 * c[..., :h] - x1 * s[..., :h],
                    x1 * c[..., h:] + x0 * s[..., h:]], dim=-1)
    sc = torch.einsum("tgjd,kgd->tgjk", qr, kc) / math.sqrt(HD)
    kpos = torch.arange(G, device=q.device)
    mask = kpos[None, :] <= pos[:, None]
    if win > 0:
        mask = mask & (kpos[None, :] > pos[:, None] - win)
    sc = sc.masked_fill(~mask[:, None, None, :], float("-inf"))
    pr = torch.softmax(sc, dim=-1)
    ref = torch.einsum("tgjk,kgd->tgjd", pr, vc).reshape(n, NQ * HD)
    got = dbg["att"][:n].float()
    err = (got - ref).abs()
    print("SAMPLE got", [round(float(x), 4) for x in got[0, :6]],
          "ref", [round(float(x), 4) for x in ref[0, :6]], flush=True)
    print("CHECK " + json.dumps(dict(
        window=win, ctx=G, n=n,
        max_abs_err=round(float(err.max()), 5),
        mean_abs_err=round(float(err.mean()), 6),
        ref_abs_mean=round(float(ref.abs().mean()), 5),
        got_finite=int(torch.isfinite(got).all().item()))), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
