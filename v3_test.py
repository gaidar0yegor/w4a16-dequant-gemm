#!/usr/bin/env python3
"""
v3 test — does removing the transpose help? v1 vs v3, measured interleaved.

Measurement discipline: each configuration is measured once per round, rounds alternate, and the
reported number is the **minimum across rounds**. A single sequential sweep lets GPU clock drift
hand a later config an unearned win; interleaving removes that.

Run:  /opt/venv-ml/bin/python v3_test.py
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from w4a16_gemm import (GROUP, pack_int4, pack_int4_kn, quantize_asym_groupwise,
                        unpack_int4_kn, w4a16_gemm)

N = K = 4096

V1_CONFIGS = [("v1", 16, 64, 128, 4, 3)]
V3_CONFIGS = [
    ("v3", 16, 64, 128, 4, 3),
    ("v3", 16, 64, 128, 4, 2),
    ("v3", 16, 32, 128, 4, 3),
    ("v3", 16, 64, 256, 4, 3),
    ("v3", 16, 128, 256, 8, 3),
    ("v3", 32, 64, 128, 4, 3),
]
ROUNDS = 3


def bench(fn, warmup=15, iters=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def copy_bw_gbps(size_mb=512):
    a = torch.empty(int(size_mb * 1024 * 1024 // 2), dtype=torch.float16, device="cuda")
    b = torch.empty_like(a)
    ms = bench(lambda: b.copy_(a), warmup=5, iters=30)
    return 2 * a.numel() * 2 / (ms / 1000) / 1e9


def torch_dequant(q, scale, zero, group=GROUP):
    s = scale.repeat_interleave(group, dim=1)
    z = zero.repeat_interleave(group, dim=1)
    return ((q.float() - z.float()) * s.float()).to(torch.float16)


def main():
    torch.manual_seed(0)
    device = "cuda"
    bw = copy_bw_gbps()
    print(f"GPU {torch.cuda.get_device_name(0)} | copy bandwidth {bw:.1f} GB/s")

    W = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
    q, scale, zero = quantize_asym_groupwise(W)
    packed_a = pack_int4(q)              # [N, K//8]   for v1/v2
    packed_t = pack_int4_kn(q)           # [K//8, N]   for v3

    # --- packing gates, before any timing ------------------------------------
    assert torch.equal(unpack_int4_kn(packed_t, K), q), "transposed pack/unpack round-trip FAILED"
    print("transposed pack/unpack round-trip: OK")

    w_deq = torch_dequant(q, scale, zero)
    b_packed, b_params = N * K // 2, (N * K // GROUP) * 4
    b_fp16 = 2 * N * K

    # --- correctness of v3 on every configuration ----------------------------
    usable = []
    rejected = {}
    for cfg in V3_CONFIGS:
        _, bm, bn, bk, nw, ns = cfg
        ok = True
        for M in (1, 16, 128):
            x = (torch.randn(M, K, device=device, dtype=torch.float16) * 0.02).contiguous()
            ref = F.linear(x, w_deq)
            try:
                out = w4a16_gemm(x, packed_t, scale, zero, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                                 num_warps=nw, num_stages=ns, variant="v3")
            except Exception as e:                                # noqa: BLE001
                rejected[f"v3 BM{bm} BN{bn} BK{bk} w{nw} s{ns}"] = f"{type(e).__name__}: {str(e)[:60]}"
                ok = False
                break
            rel = (out - ref).abs().max().item() / ref.abs().max().item()
            if rel > 2e-2:
                raise SystemExit(f"v3 correctness FAILED at M={M} {cfg}: rel={rel:.2e}")
        if ok:
            usable.append(cfg)
    for name, why in rejected.items():
        print(f"  rejected (not timed): {name} -> {why}")
    print(f"v3 correctness gate: OK on {len(usable)} configs\n")

    out = {"copy_gbps": round(bw, 1), "rounds": ROUNDS, "rows": []}

    for M in (1, 16, 128):
        x = (torch.randn(M, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        b_kernel = b_packed + b_params + M * K * 2 + M * N * 2
        row = {"m": M, "roofline_us": round(b_kernel / (bw * 1e9) * 1e6, 1), "paths": {}}

        # compile everything once before the timed rounds
        todo = V1_CONFIGS + usable
        for variant, bm, bn, bk, nw, ns in todo:
            pk = packed_a if variant in ("v1", "v2") else packed_t
            w4a16_gemm(x, pk, scale, zero, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                       num_warps=nw, num_stages=ns, variant=variant)
        base_fns = {
            "fp16_cublas_unquantized": (lambda: F.linear(x, W), b_fp16),
            "naive_dequant_then_cublas": (lambda: F.linear(x, torch_dequant(q, scale, zero)),
                                          N * K + 2 * N * K + b_params),
        }
        for _ in range(ROUNDS):
            for variant, bm, bn, bk, nw, ns in todo:
                pk = packed_a if variant in ("v1", "v2") else packed_t
                name = f"{variant} BM{bm} BN{bn} BK{bk} w{nw} s{ns}"
                ms = bench(lambda pk=pk, bm=bm, bn=bn, bk=bk, nw=nw, ns=ns, variant=variant:
                           w4a16_gemm(x, pk, scale, zero, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                                      num_warps=nw, num_stages=ns, variant=variant))
                prev = row["paths"].get(name, {}).get("ms")
                if prev is None or ms < prev:
                    row["paths"][name] = {"ms": round(ms, 4)}
            for name, (fn, bytes_moved) in base_fns.items():
                ms = bench(fn)
                prev = row["paths"].get(name, {}).get("ms")
                if prev is None or ms < prev:
                    g = bytes_moved / (ms / 1000) / 1e9
                    row["paths"][name] = {"ms": round(ms, 4), "gbps": round(g, 1),
                                          "pct_of_measured_bw": round(g / bw * 100, 1)}

        for name, v in row["paths"].items():
            g = b_kernel / (v["ms"] / 1000) / 1e9 if name.startswith(("v1", "v3")) else None
            if g:
                v["gbps"] = round(g, 1)
                v["pct_of_measured_bw"] = round(g / bw * 100, 1)
                v["x_vs_fp16"] = round(row["paths"]["fp16_cublas_unquantized"]["ms"] / v["ms"], 2)
        kern = {k: v for k, v in row["paths"].items() if k.startswith(("v1", "v3"))}
        best = min(kern.items(), key=lambda kv: kv[1]["ms"])
        row["best"] = {"config": best[0], **best[1]}
        print(f"M={M:3d} | best {best[0]:30} {best[1]['ms']} ms = {best[1]['pct_of_measured_bw']}% "
              f"of bw, {best[1]['x_vs_fp16']}x vs fp16 cuBLAS | fp16 {row['paths']['fp16_cublas_unquantized']['ms']} ms"
              f" | roofline {row['roofline_us']} µs")
        out["rows"].append(row)

    with open("v3_results.json", "w") as f:
        json.dump(out, f, indent=2)

    lines = [f"measured copy bandwidth **{bw:.1f} GB/s**; best of {ROUNDS} interleaved rounds", "",
             "| M | path | ms | GB/s | % of measured bw | vs fp16 cuBLAS |", "|---:|---|---:|---:|---:|---:|"]
    for row in out["rows"]:
        for name, v in row["paths"].items():
            lines.append(f"| {row['m']} | {name} | {v['ms']} | {v.get('gbps','—')} | "
                         f"{v.get('pct_of_measured_bw','—')} | {v.get('x_vs_fp16','—')} |")
    md = "\n".join(lines)
    with open("v3_results.md", "w") as f:
        f.write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
