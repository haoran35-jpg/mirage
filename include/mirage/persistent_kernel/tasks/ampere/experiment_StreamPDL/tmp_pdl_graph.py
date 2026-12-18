#!/usr/bin/env python3
"""one stream, PDL kernels captured into a CUDA graph."""
import math
import os

import torch
from torch.utils.cpp_extension import load

CTX = [4808, 3180, 110, 7433, 34, 374, 6985, 34]
TOKENS = sum(CTX)
EPS = 1e-5
MODELS = [
    dict(name="llama32-1b", H=2048, nq=32, nkv=8, hd=64, inter=8192,
         vocab=128256, layers=16, rope=500000.0),
    dict(name="llama32-3b", H=3072, nq=24, nkv=8, hd=128, inter=8192,
         vocab=128256, layers=28, rope=500000.0),
    dict(name="qwen3-1.7b", H=2048, nq=16, nkv=8, hd=128, inter=6144,
         vocab=151936, layers=28, rope=1000000.0),
    dict(name="qwen3-4b", H=2560, nq=32, nkv=8, hd=128, inter=9728,
         vocab=151936, layers=36, rope=1000000.0),
    dict(name="llama31-8b", H=4096, nq=32, nkv=8, hd=128, inter=14336,
         vocab=128256, layers=32, rope=500000.0),
]

ext = load(
    name="pdl_prefill",
    sources=["/tmp/pdl_prefill.cu"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "--expt-extended-lambda", "-arch=sm_120"],
    extra_ldflags=["-lcuda"],
    verbose=False,
)


def rope_tables(n, hd, theta):
    half = hd // 2
    pair = torch.arange(half, dtype=torch.float32)
    freq = torch.pow(theta, -2.0 * pair / hd)
    ang = torch.arange(n, dtype=torch.float32).unsqueeze(1) * freq.unsqueeze(0)
    c, s = torch.cos(ang), torch.sin(ang)
    return (torch.cat([c, c], 1).to(torch.bfloat16).cuda(),
            torch.cat([s, s], 1).to(torch.bfloat16).cuda())


def W(out, red):
    return torch.randn(out, red, device="cuda", dtype=torch.bfloat16) * (red ** -0.5)


def build(cfg, layers, seed=0):
    H, vocab, inter = cfg["H"], cfg["vocab"], cfg["inter"]
    nq, nkv, hd = cfg["nq"], cfg["nkv"], cfg["hd"]
    qkv = (nq + 2 * nkv) * hd
    torch.manual_seed(seed)
    emb = W(vocab, H)
    nf = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    layers_w = []
    for _ in range(layers):
        layers_w.append(dict(
            n1=torch.randn(H, device="cuda", dtype=torch.bfloat16),
            qkv=W(qkv, H),
            o=W(H, nq * hd),
            n2=torch.randn(H, device="cuda", dtype=torch.bfloat16),
            gu=W(2 * inter, H),
            dn=W(H, inter),
        ))
    return emb, nf, layers_w


def alloc(cfg, n):
    H, vocab, inter = cfg["H"], cfg["vocab"], cfg["inter"]
    nq, nkv, hd = cfg["nq"], cfg["nkv"], cfg["hd"]
    qkv = (nq + 2 * nkv) * hd

    def t(*shape):
        return torch.empty(*shape, device="cuda", dtype=torch.bfloat16)
    return dict(
        h=t(n, H), n1=t(n, H), qkv=t(n, qkv), att=t(n, nq * hd),
        o=t(n, H), n2=t(n, H), gu=t(n, 2 * inter), act=t(n, inter),
        nfin=t(n, H), logits=t(n, vocab),
    )


def run_one(ids, emb, nf, layers_w, cos, sin, buf, cfg, layers, pdl=1):
    s = ids.shape[0]
    ext.embed(ids, emb, buf["h"][:s], pdl)
    h = buf["h"][:s]
    for li in range(layers):
        w = layers_w[li]
        ext.rmsnorm(h, w["n1"], buf["n1"][:s], EPS, pdl)
        ext.gemm(buf["n1"][:s], w["qkv"], buf["qkv"][:s], pdl)
        ext.attn(buf["qkv"][:s], buf["att"][:s], cos, sin, cfg["nq"], cfg["nkv"], cfg["hd"], pdl)
        ext.gemm(buf["att"][:s], w["o"], buf["o"][:s], pdl)
        ext.rmsnorm(buf["o"][:s], w["n2"], buf["n2"][:s], EPS, pdl)
        ext.gemm(buf["n2"][:s], w["gu"], buf["gu"][:s], pdl)
        ext.silu(buf["gu"][:s], buf["act"][:s], pdl)
        ext.gemm(buf["act"][:s], w["dn"], h, pdl)
    ext.rmsnorm(h, nf, buf["nfin"][:s], EPS, pdl)
    ext.gemm(buf["nfin"][:s], emb, buf["logits"][:s], pdl)


def run_all(ids, emb, nf, layers_w, cos, sin, buf, cfg, layers, pdl=1):
    for tok in ids:
        run_one(tok, emb, nf, layers_w, cos, sin, buf, cfg, layers, pdl)


def rope_apply(x, cos, sin, hd):
    h = hd // 2
    x0, x1 = x[..., :h], x[..., h:]
    c = cos[:, None, :].float()
    s = sin[:, None, :].float()
    return torch.cat([x0 * c[..., :h] - x1 * s[..., :h], x1 * c[..., h:] + x0 * s[..., h:]], -1)


def torch_ref(ids, emb, nf, layers_w, cos, sin, cfg, layers):
    H, inter = cfg["H"], cfg["inter"]
    nq, nkv, hd = cfg["nq"], cfg["nkv"], cfg["hd"]
    h = emb[ids].float()
    for li in range(layers):
        w = layers_w[li]
        n1 = torch.nn.functional.rms_norm(h, (H,), w["n1"].float(), EPS)
        qkv = n1 @ w["qkv"].float().T
        s = qkv.shape[0]
        x = qkv.reshape(s, nq + 2 * nkv, hd)
        q = rope_apply(x[:, :nq], cos[:s], sin[:s], hd)
        k = rope_apply(x[:, nq:nq + nkv], cos[:s], sin[:s], hd)
        v = x[:, nq + nkv:].float()
        rep = nq // nkv
        score = torch.einsum("qhd,khd->hqk", q, k.repeat_interleave(rep, 1)) / math.sqrt(hd)
        causal = torch.tril(torch.ones(s, s, device="cuda", dtype=torch.bool))
        score = score.masked_fill(~causal, float("-inf"))
        att = torch.einsum("hqk,khd->qhd", torch.softmax(score, -1), v.repeat_interleave(rep, 1))
        o = att.reshape(s, -1) @ w["o"].float().T
        n2 = torch.nn.functional.rms_norm(o, (H,), w["n2"].float(), EPS)
        gu = n2 @ w["gu"].float().T
        h = (torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]) @ w["dn"].float().T
    nfin = torch.nn.functional.rms_norm(h, (H,), nf.float(), EPS)
    return nfin @ emb.float().T


def gemm_flops(cfg):
    H, inter, vocab, layers = cfg["H"], cfg["inter"], cfg["vocab"], cfg["layers"]
    nq, nkv, hd = cfg["nq"], cfg["nkv"], cfg["hd"]
    qkv = (nq + 2 * nkv) * hd
    per = 2 * qkv * H + 2 * H * (nq * hd) + 2 * (2 * inter) * H + 2 * H * inter
    return per * TOKENS * layers + 2 * TOKENS * vocab * H


def check(cfg, cos, sin):
    emb, nf, lw = build(cfg, 2, seed=1)
    buf = alloc(cfg, 64)
    ids = torch.randint(0, cfg["vocab"], (64,), device="cuda")
    torch.cuda.synchronize()
    run_one(ids, emb, nf, lw, cos, sin, buf, cfg, 2)
    ext.sync()
    ref = torch_ref(ids, emb, nf, lw, cos, sin, cfg, 2)
    err = (buf["logits"].float() - ref).abs().max().item()
    finite = int(torch.isfinite(buf["logits"]).all().item())
    print(f"CHECK2 {cfg['name']} max_abs {err:.5f} finite {finite} err {ext.last_error()}",
          flush=True)
    del emb, nf, lw, buf
    torch.cuda.empty_cache()
    return finite == 1 and err <= 0.5


def gate(cfg, cos, sin):
    emb, nf, lw = build(cfg, 2, seed=1)
    buf = alloc(cfg, 512)
    ids = torch.randint(0, cfg["vocab"], (512,), device="cuda")
    torch.cuda.synchronize()
    run_one(ids, emb, nf, lw, cos, sin, buf, cfg, 2, 0)
    ext.sync()
    ref = torch_ref(ids, emb, nf, lw, cos, sin, cfg, 2)
    e0 = (buf["logits"].float() - ref).abs().max().item()
    run_one(ids, emb, nf, lw, cos, sin, buf, cfg, 2, 1)
    ext.sync()
    e1 = (buf["logits"].float() - ref).abs().max().item()
    ext.capture_begin()
    run_one(ids, emb, nf, lw, cos, sin, buf, cfg, 2, 1)
    ext.capture_end()
    for t in buf.values():
        t.zero_()
    torch.cuda.synchronize()
    ext.graph_replay()
    eg = (buf["logits"].float() - ref).abs().max().item()
    print(f"GATE {cfg['name']} pdl0 {e0:.5f} pdl1 {e1:.5f} graph {eg:.5f}", flush=True)
    ok = math.isfinite(e0) and math.isfinite(eg) and e0 <= 0.5 and eg <= 0.5
    del emb, nf, lw, buf, ref
    torch.cuda.empty_cache()
    return ok


def time_graph(cfg, cos, sin):
    emb, nf, lw = build(cfg, cfg["layers"], seed=0)
    buf = alloc(cfg, max(CTX))
    ids = [torch.randint(0, cfg["vocab"], (n,), device="cuda") for n in CTX]
    torch.cuda.synchronize()
    print(f"eager {cfg['name']}", flush=True)
    run_all(ids, emb, nf, lw, cos, sin, buf, cfg, cfg["layers"], 1)
    ext.sync()
    first = buf["logits"][:CTX[-1]].float().clone()
    torch.cuda.synchronize()
    run_all(ids, emb, nf, lw, cos, sin, buf, cfg, cfg["layers"], 1)
    ext.sync()
    second = buf["logits"][:CTX[-1]].float().clone()
    torch.cuda.synchronize()
    print(f"REF {cfg['name']} first {float(first.abs().mean()):.5f} "
          f"second {float(second.abs().mean()):.5f} "
          f"pass_diff {(first - second).abs().max().item():.5f}", flush=True)
    expect = 8 * (8 * cfg["layers"] + 3)
    print(f"capture {cfg['name']} expect_nodes={expect}", flush=True)
    ext.capture_begin()
    run_all(ids, emb, nf, lw, cos, sin, buf, cfg, cfg["layers"], 1)
    ext.capture_end()
    nodes, edges, prog = ext.graph_info()
    if not ext.graph_ready() or nodes < expect:
        print(f"SKIP {cfg['name']} ready={ext.graph_ready()} nodes={nodes} "
              f"edges={edges} programmatic={prog}", flush=True)
        return
    flops = gemm_flops(cfg)

    def replay(tag):
        print(f"replay warmup {cfg['name']} {tag}", flush=True)
        ext.graph_replay()
        print(f"timed {cfg['name']} {tag}", flush=True)
        host_ns = int(ext.graph_replay())
        got = buf["logits"][:CTX[-1]].float()
        finite = int(torch.isfinite(got).all().item())
        d1 = (got - first).abs().max().item()
        d2 = (got - second).abs().max().item()
        diff = min(d1, d2)
        logit = float(got.abs().mean())
        nodes_i, edges_i, prog_i = ext.graph_info()
        print(f"RESULT {cfg['name']} graph=1 {tag} sm=72 host_ns={host_ns} "
              f"sec={host_ns/1e9:.3f} tflops={flops / (host_ns * 1e3):.4f} "
              f"finite={finite} logit={logit:.5f} vs_first={d1:.5f} vs_second={d2:.5f} "
              f"nodes={nodes_i} edges={edges_i} programmatic={prog_i} flops={flops} "
              f"err={ext.last_error()}", flush=True)
        return diff, finite

    for t in buf.values():
        t.zero_()
    torch.cuda.synchronize()
    diff, finite = replay("pdl")
    if diff > 0 or finite != 1:
        print(f"PDL_GRAPH_MISMATCH {cfg['name']} max_abs {diff:.5f}", flush=True)
        ext.graph_make_serial()
        if ext.graph_ready():
            replay("serial")
    del emb, nf, lw, buf, first, second
    torch.cuda.empty_cache()


def mini(cfg, cos, sin, flag):
    ext.set_force_pdl(flag)
    emb, nf, lw = build(cfg, 2, seed=1)
    buf = alloc(cfg, 64)
    ids = torch.randint(0, cfg["vocab"], (64,), device="cuda")
    torch.cuda.synchronize()
    run_one(ids, emb, nf, lw, cos, sin, buf, cfg, 2)
    ext.sync()
    eager = buf["logits"].float().clone()
    ext.capture_begin()
    run_one(ids, emb, nf, lw, cos, sin, buf, cfg, 2)
    ext.capture_end()
    ext.graph_dump()

    def once(tag):
        for t in buf.values():
            t.zero_()
        torch.cuda.synchronize()
        ext.graph_replay()
        got = buf["logits"].float()
        diff = (got - eager).abs()
        print(f"MINI flag={flag} {tag} max {diff.max().item():.5f} "
              f"ndiff {int((diff > 0).sum().item())} finite {int(torch.isfinite(got).all().item())} "
              f"nodes {ext.graph_info()}", flush=True)
        return diff.max().item()

    mx = once("replay")
    if mx > 0:
        ext.graph_make_serial()
        once("serial")
    del emb, nf, lw, buf, eager
    torch.cuda.empty_cache()


def main():
    touched = ext.sm_touch()
    print(f"SM_TOUCH {touched}", flush=True)
    if touched != 72:
        raise SystemExit(f"SM limit missed, touched {touched}")
    if os.environ.get("PDL_MINI") == "1":
        cfg = MODELS[0]
        cos, sin = rope_tables(8192, cfg["hd"], cfg["rope"])
        mini(cfg, cos, sin, 1)
        mini(cfg, cos, sin, 0)
        return
    if os.environ.get("PDL_MINI") == "2":
        cfg = MODELS[0]
        cos, sin = rope_tables(8192, cfg["hd"], cfg["rope"])
        ext.set_force_pdl(1)
        for name, lengths, layers in (
            ("s128", [128], 2),
            ("s512", [512], 2),
            ("s2048", [2048], 2),
        ):
            emb, nf, lw = build(cfg, layers, seed=0)
            buf = alloc(cfg, max(lengths))
            ids = [torch.randint(0, cfg["vocab"], (n,), device="cuda") for n in lengths]
            torch.cuda.synchronize()
            run_all(ids, emb, nf, lw, cos, sin, buf, cfg, layers)
            ext.sync()
            eager = buf["logits"][:lengths[-1]].float().clone()
            torch.cuda.synchronize()
            ref = torch_ref(ids[0], emb, nf, lw, cos, sin, cfg, layers)
            eref = (eager - ref).abs().max().item()
            print(f"EAGER {name} mean {eager.abs().mean().item():.5f} vs_torch {eref:.5f}",
                  flush=True)
            ext.capture_begin()
            run_all(ids, emb, nf, lw, cos, sin, buf, cfg, layers)
            ext.capture_end()
            ext.graph_dump()
            for t in buf.values():
                t.zero_()
            torch.cuda.synchronize()
            ext.graph_replay()
            got = buf["logits"][:lengths[-1]].float()
            diff = (got - eager).abs()
            gref = (got - ref).abs().max().item()
            print(f"CASE {name} vs_eager {diff.max().item():.5f} vs_torch {gref:.5f} "
                  f"ndiff {int((diff > 0).sum().item())} finite {int(torch.isfinite(got).all().item())} "
                  f"got_mean {got.abs().mean().item():.5f}",
                  flush=True)
            del emb, nf, lw, buf, eager
            torch.cuda.empty_cache()
        return
    if os.environ.get("PDL_MINI") == "4":
        cfg = MODELS[0]
        cos, sin = rope_tables(8192, cfg["hd"], cfg["rope"])

        def mx(a, b):
            m = 0.0
            step = 128
            for i in range(0, a.shape[0], step):
                d = (a[i:i + step].float() - b[i:i + step].float()).abs().max().item()
                if d > m:
                    m = d
            return m

        def one(n, layers, use_torch):
            emb, nf, lw = build(cfg, layers, seed=1)
            buf = alloc(cfg, n)
            ids = torch.randint(0, cfg["vocab"], (n,), device="cuda")
            torch.cuda.synchronize()
            ref = torch_ref(ids, emb, nf, lw, cos, sin, cfg, layers) if use_torch else None
            run_one(ids, emb, nf, lw, cos, sin, buf, cfg, layers, 0)
            ext.sync()
            z = buf["logits"].clone()
            torch.cuda.synchronize()
            run_one(ids, emb, nf, lw, cos, sin, buf, cfg, layers, 1)
            ext.sync()
            p = buf["logits"].clone()
            torch.cuda.synchronize()
            ext.capture_begin()
            run_one(ids, emb, nf, lw, cos, sin, buf, cfg, layers, 1)
            ext.capture_end()
            for t in buf.values():
                t.zero_()
            torch.cuda.synchronize()
            ext.graph_replay()
            g = buf["logits"]
            msg = (f"BIS1 n={n} L={layers} pdl1_pdl0 {mx(p, z):.5f} graph_pdl0 {mx(g, z):.5f}")
            if ref is not None:
                msg += (f" pdl0_torch {mx(z, ref):.5f} pdl1_torch {mx(p, ref):.5f} "
                        f"graph_torch {mx(g, ref):.5f}")
            print(msg, flush=True)
            del emb, nf, lw, buf, z, p, g
            torch.cuda.empty_cache()

        one(2048, 2, True)
        one(4096, 2, True)
        one(7433, 2, False)
        one(4808, 16, False)
        emb, nf, lw = build(cfg, 2, seed=1)
        buf = alloc(cfg, max(CTX))
        ids = [torch.randint(0, cfg["vocab"], (n,), device="cuda") for n in CTX]
        torch.cuda.synchronize()
        run_all(ids, emb, nf, lw, cos, sin, buf, cfg, 2, 0)
        ext.sync()
        z = buf["logits"][:CTX[-1]].float().clone()
        torch.cuda.synchronize()
        ext.capture_begin()
        run_all(ids, emb, nf, lw, cos, sin, buf, cfg, 2, 1)
        ext.capture_end()
        for t in buf.values():
            t.zero_()
        torch.cuda.synchronize()
        ext.graph_replay()
        g = buf["logits"][:CTX[-1]].float()
        ref = torch_ref(ids[-1], emb, nf, lw, cos, sin, cfg, 2)
        print(f"BIS8 graph_pdl0 {mx(g, z):.5f} pdl0_torch {mx(z, ref):.5f} "
              f"graph_torch {mx(g, ref):.5f} nodes {ext.graph_info()}", flush=True)
        return
    if os.environ.get("PDL_MINI") == "5":
        cfg = MODELS[0]
        cos, sin = rope_tables(8192, cfg["hd"], cfg["rope"])

        def mx(a, b):
            m = 0.0
            step = 128
            for i in range(0, a.shape[0], step):
                d = (a[i:i + step].float() - b[i:i + step].float()).abs().max().item()
                if d > m:
                    m = d
            return m

        emb, nf, lw = build(cfg, cfg["layers"], seed=0)
        buf = alloc(cfg, max(CTX))
        ids = [torch.randint(0, cfg["vocab"], (n,), device="cuda") for n in CTX]
        torch.cuda.synchronize()
        run_all(ids, emb, nf, lw, cos, sin, buf, cfg, cfg["layers"], 1)
        ext.sync()
        a = buf["logits"][:CTX[-1]].clone()
        torch.cuda.synchronize()
        run_all(ids, emb, nf, lw, cos, sin, buf, cfg, cfg["layers"], 1)
        ext.sync()
        b = buf["logits"][:CTX[-1]].clone()
        torch.cuda.synchronize()
        print(f"REPEAT eager {mx(a, b):.5f}", flush=True)
        ext.capture_begin()
        run_all(ids, emb, nf, lw, cos, sin, buf, cfg, cfg["layers"], 1)
        ext.capture_end()
        print(f"CAPTURED {ext.graph_info()}", flush=True)
        for t in buf.values():
            t.zero_()
        torch.cuda.synchronize()
        ext.graph_replay()
        g1 = buf["logits"][:CTX[-1]].clone()
        ext.graph_replay()
        g2 = buf["logits"][:CTX[-1]]
        print(f"FULL5 unused", flush=True)
        return
    if os.environ.get("PDL_MINI") == "6":
        cfg = MODELS[1]
        cos, sin = rope_tables(8192, cfg["hd"], cfg["rope"])

        def mx(a, b):
            m = 0.0
            step = 64
            for i in range(0, a.shape[0], step):
                d = (a[i:i + step].float() - b[i:i + step].float()).abs().max().item()
                if d > m:
                    m = d
            return m

        def trial(n, layers):
            emb, nf, lw = build(cfg, layers, seed=1)
            buf = alloc(cfg, n)
            ids = torch.randint(0, cfg["vocab"], (n,), device="cuda")
            torch.cuda.synchronize()
            ref = torch_ref(ids, emb, nf, lw, cos, sin, cfg, layers)
            run_one(ids, emb, nf, lw, cos, sin, buf, cfg, layers, 1)
            ext.sync()
            e = buf["logits"].clone()
            torch.cuda.synchronize()
            ext.capture_begin()
            run_one(ids, emb, nf, lw, cos, sin, buf, cfg, layers, 1)
            ext.capture_end()
            for t in buf.values():
                t.zero_()
            torch.cuda.synchronize()
            ext.graph_replay()
            g = buf["logits"]
            print(f"ADJ n={n} L={layers} eager_graph {mx(e, g):.5f} "
                  f"eager_torch {mx(e, ref):.5f} graph_torch {mx(g, ref):.5f}", flush=True)
            del emb, nf, lw, buf, e, g, ref
            torch.cuda.empty_cache()

        trial(512, 2)
        trial(2048, 2)
        trial(2048, 8)
        return
    if False and os.environ.get("PDL_MINI") == "5":
        print(f"FULL graph_first {mx(g2, a):.5f} graph_second {mx(g2, b):.5f} "
              f"graph_repeat {mx(g2, g1):.5f} "
              f"first_mean {a.float().abs().mean().item():.5f} "
              f"second_mean {b.float().abs().mean().item():.5f} "
              f"graph_mean {g2.float().abs().mean().item():.5f}", flush=True)
        return
    if os.environ.get("PDL_TIME") == "1":
        for cfg in MODELS:
            print(f"model {cfg['name']}", flush=True)
            cos, sin = rope_tables(8192, cfg["hd"], cfg["rope"])
            emb, nf, lw = build(cfg, 2, seed=1)
            buf = alloc(cfg, 1024)
            ids = torch.randint(0, cfg["vocab"], (1024,), device="cuda")
            torch.cuda.synchronize()
            ref = torch_ref(ids, emb, nf, lw, cos, sin, cfg, 2)
            ext.capture_begin()
            run_one(ids, emb, nf, lw, cos, sin, buf, cfg, 2, 1)
            ext.capture_end()
            for t in buf.values():
                t.zero_()
            torch.cuda.synchronize()
            ext.graph_replay()
            gate_err = (buf["logits"].float() - ref).abs().max().item()
            print(f"GATE {cfg['name']} graph_torch {gate_err:.5f}", flush=True)
            del emb, nf, lw, buf, ref
            torch.cuda.empty_cache()
            if not math.isfinite(gate_err) or gate_err > 0.5:
                print(f"SKIP {cfg['name']}", flush=True)
                continue
            emb, nf, lw = build(cfg, cfg["layers"], seed=0)
            buf = alloc(cfg, max(CTX))
            ids = [torch.randint(0, cfg["vocab"], (n,), device="cuda") for n in CTX]
            torch.cuda.synchronize()
            ext.capture_begin()
            run_all(ids, emb, nf, lw, cos, sin, buf, cfg, cfg["layers"], 1)
            ext.capture_end()
            nodes, edges, prog = ext.graph_info()
            ext.graph_replay()
            host_ns = int(ext.graph_replay())
            got = buf["logits"][:CTX[-1]].float()
            flops = gemm_flops(cfg)
            print(f"RESULT {cfg['name']} graph=1 pdl sm=72 host_ns={host_ns} "
                  f"sec={host_ns/1e9:.3f} tflops={flops / (host_ns * 1e3):.4f} "
                  f"finite={int(torch.isfinite(got).all().item())} "
                  f"logit={float(got.abs().mean()):.5f} gate={gate_err:.5f} "
                  f"nodes={nodes} edges={edges} programmatic={prog} flops={flops}",
                  flush=True)
            del emb, nf, lw, buf
            torch.cuda.empty_cache()
        return
    for cfg in MODELS:
        print(f"model {cfg['name']}", flush=True)
        cos, sin = rope_tables(8192, cfg["hd"], cfg["rope"])
        if not check(cfg, cos, sin):
            print(f"SKIP {cfg['name']}", flush=True)
            continue
        time_graph(cfg, cos, sin)


if __name__ == "__main__":
    main()
