#!/usr/bin/env python3
"""
Benchmark the fused int4 kernel against everything that matters, at M = 1 / 16 / 128.

Order of comparison, by how much beating it means:
  fp16 cuBLAS (unquantized)   — the roofline reference: 4x more bytes, so this is the floor
  our fused int4 kernel       — judged by % of measured bandwidth, not by a speedup ratio
  bitsandbytes NF4 GEMV       — the library 4-bit path (different format; speed compared only)
  torch.compile (dequant+GEMM)
  naive dequant -> cuBLAS     — easy to beat, therefore not an achievement on its own

Byte accounting for our kernel is exact and known: packed nibbles + per-group scale/zero + input +
output. That is why it gets a % of bandwidth and bitsandbytes (NF4 adds block scales) does not.

Run:  /opt/venv-ml/bin/python bench_kernel.py
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from w4a16_gemm import GROUP, pack_int4, quantize_asym_groupwise, w4a16_gemm

CONFIGS = [(16, 64, 128), (16, 128, 128), (32, 128, 128), (64, 128, 128), (128, 128, 128)]
N = K = 4096


def bench(fn, warmup=25, iters=100):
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


def main():
    torch.manual_seed(0)
    device = "cuda"
    bw = copy_bw_gbps()
    print(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {__import__('triton').__version__}")
    print(f"measured copy bandwidth: {bw:.1f} GB/s\n")

    W = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
    q, scale, zero = quantize_asym_groupwise(W)
    packed = pack_int4(q)
    w_deq = ((q.float() - zero.repeat_interleave(GROUP, dim=1).float())
             * scale.repeat_interleave(GROUP, dim=1).float()).to(torch.float16)

    b_packed = N * K // 2
    b_params = (N * K // GROUP) * 4            # fp16 scale + fp16 zero per group
    b_naive = N * K + 2 * N * K + b_params    # read uint8 q, write fp16, read fp16
    b_fp16 = 2 * N * K

    # bitsandbytes reference (NF4)
    bnb_pack = bnb_qs = None
    try:
        import bitsandbytes as bnb
        bnb_pack, bnb_qs = bnb.functional.quantize_4bit(
            W, blocksize=64, quant_type="nf4", compress_statistics=True)
        xp = torch.zeros(1, K, device=device, dtype=torch.float16)
        rel = float((bnb.matmul_4bit(xp, bnb_pack, bnb_qs)
                     - F.linear(xp, bnb.functional.dequantize_4bit(bnb_pack, bnb_qs))).abs().max())
        print(f"bitsandbytes NF4 self-check abs_err {rel:.2e} -> {'OK' if rel < 1e-2 else 'REJECTED'}")
        if rel >= 1e-2:
            bnb_pack = None
    except Exception as ex:                                       # noqa: BLE001
        print(f"bitsandbytes unavailable: {type(ex).__name__}: {str(ex)[:90]}")

    out = {"gpu": torch.cuda.get_device_name(0), "copy_gbps": round(bw, 1),
           "shape": [N, K], "group": GROUP,
           "bytes": {"fp16_w": b_fp16, "int4_packed_w": b_packed, "params": b_params,
                     "naive_dequant_linear": b_naive},
           "roofline_us_fp16": round(b_fp16 / (bw * 1e9) * 1e6, 1),
           "rows": []}

    for M in (1, 16, 128):
        x = (torch.randn(M, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        ref = F.linear(x, w_deq)
        b_kernel = b_packed + b_params + M * K * 2 + M * N * 2
        row = {"m": M, "bytes_kernel": b_kernel,
               "roofline_us_kernel": round(b_kernel / (bw * 1e9) * 1e6, 1), "paths": {}}

        def add(name, fn, bytes_moved, iters=100, warmup=25, claim_pct=True, check_ref=False):
            try:
                if check_ref:
                    e = (fn() - ref).abs().max().item() / ref.abs().max().item()
                    if e > 2e-2:
                        row["paths"][name] = {"error": f"correctness {e:.2e}"}
                        return
                ms = bench(fn, warmup=warmup, iters=iters)
            except Exception as ex:                               # noqa: BLE001
                row["paths"][name] = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
                return
            d = {"ms": round(ms, 4)}
            if bytes_moved:
                g = bytes_moved / (ms / 1000) / 1e9
                d["gbps"] = round(g, 1)
                if claim_pct:
                    d["pct_of_measured_bw"] = round(g / bw * 100, 1)
            row["paths"][name] = d

        for bm, bn, bk in CONFIGS:
            if M < bm and bm != 16:      # still measured, to show the cost of an oversized tile
                pass
            add(f"fused_int4_kernel BM={bm} BN={bn} BK={bk}",
                lambda bm=bm, bn=bn, bk=bk: w4a16_gemm(x, packed, scale, zero,
                                                       BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk),
                b_kernel, check_ref=True)

        add("fp16_cublas_unquantized", lambda: F.linear(x, W), b_fp16)
        add("naive_dequant_then_cublas", lambda: F.linear(x, w_deq), b_naive)

        try:
            comp = torch.compile(lambda: F.linear(x, w_deq))
            add("torch_compile_dequant_linear", comp, None, iters=50, warmup=10, claim_pct=False)
        except Exception as ex:                                   # noqa: BLE001
            row["paths"]["torch_compile"] = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}

        if bnb_pack is not None:
            with torch.no_grad():
                add("bnb_nf4_matmul_4bit", lambda: bnb.matmul_4bit(x, bnb_pack, bnb_qs),
                    b_packed, claim_pct=False)
                if M == 1:
                    add("bnb_nf4_gemv_4bit",
                        lambda: bnb.functional.gemv_4bit(x, bnb_pack, state=bnb_qs),
                        b_packed, claim_pct=False)

        best = min((v["ms"], k) for k, v in row["paths"].items()
                   if "ms" in v and k.startswith("fused_int4_kernel"))
        row["best_kernel"] = {"config": best[1], "ms": best[0]}
        for k, v in row["paths"].items():
            if "ms" in v:
                v["x_vs_fp16_cublas"] = round(row["paths"]["fp16_cublas_unquantized"]["ms"] / v["ms"], 2)
                v["x_vs_bnb"] = (round(row["paths"]["bnb_nf4_gemv_4bit"]["ms"] / v["ms"], 2)
                                 if M == 1 and "bnb_nf4_gemv_4bit" in row["paths"] else None)
        out["rows"].append(row)
        print(f"\nM={M}: best kernel {best[1]} at {best[0]} ms "
              f"(roofline for that byte count: {row['roofline_us_kernel']} µs)")

    with open("results_kernel.json", "w") as f:
        json.dump(out, f, indent=2)

    lines = [f"measured copy bandwidth **{bw:.1f} GB/s**", "",
             "| M | path | ms | GB/s | % of measured bw | vs fp16 cuBLAS | vs bnb gemv |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for row in out["rows"]:
        for name, v in row["paths"].items():
            if "ms" in v:
                lines.append(f"| {row['m']} | {name} | {v['ms']} | {v.get('gbps','—')} | "
                             f"{v.get('pct_of_measured_bw','—')} | {v.get('x_vs_fp16_cublas','—')} | "
                             f"{v.get('x_vs_bnb') or '—'} |")
            else:
                lines.append(f"| {row['m']} | {name} | — | — | — | — | ({v.get('error','')[:36]}) |")
    md = "\n".join(lines)
    with open("results_kernel.md", "w") as f:
        f.write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
