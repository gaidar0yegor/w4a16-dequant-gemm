#!/usr/bin/env python3
"""
Final table: one interleaved, best-of-N measurement of every path at M=1 and M=16.

bnb's GEMV measured anywhere between 87 and 164 µs across runs of this session, so a single
sequential sweep cannot be quoted. Here every path is measured once per round, rounds alternate,
and the reported figure is the best round for each path — the fairest way to compare contenders of
very different shapes without letting clock drift pick the winner.

Run:  /opt/venv-ml/bin/python final_table.py
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from w4a16_gemm import GROUP, pack_int4, quantize_asym_groupwise, w4a16_gemm

N = K = 4096
ROUNDS = 5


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


def copy_bw(size_mb=512):
    a = torch.empty(int(size_mb * 1024 * 1024 // 2), dtype=torch.float16, device="cuda")
    b = torch.empty_like(a)
    return 2 * a.numel() * 2 / (bench(lambda: b.copy_(a), 5, 30) / 1000) / 1e9


def torch_dequant(q, scale, zero, group=GROUP):
    s = scale.repeat_interleave(group, dim=1)
    z = zero.repeat_interleave(group, dim=1)
    return ((q.float() - z.float()) * s.float()).to(torch.float16)


def main():
    torch.manual_seed(0)
    dev = "cuda"
    bw = copy_bw()
    print(f"copy bandwidth {bw:.1f} GB/s")

    W = (torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02).contiguous()
    q, scale, zero = quantize_asym_groupwise(W)
    packed = pack_int4(q)
    w_deq = torch_dequant(q, scale, zero)
    b_packed, b_params = N * K // 2, (N * K // GROUP) * 4
    b_naive = N * K + 2 * N * K + b_params

    import bitsandbytes as bnb
    bnb_pack, bnb_qs = bnb.functional.quantize_4bit(W, blocksize=64, quant_type="nf4",
                                                    compress_statistics=True)

    out = {"copy_gbps": round(bw, 1), "rounds": ROUNDS, "rows": []}

    for M in (1, 16):
        x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.02).contiguous()
        b_kernel = b_packed + b_params + M * K * 2 + M * N * 2
        paths = {}
        comp = torch.compile(lambda: F.linear(x, torch_dequant(q, scale, zero)))
        fns = {
            "fused_int4_kernel (v1)": lambda: w4a16_gemm(x, packed, scale, zero, BLOCK_M=16,
                                                        BLOCK_N=64, BLOCK_K=128),
            "bitsandbytes NF4 gemv_4bit": lambda: bnb.functional.gemv_4bit(x, bnb_pack, state=bnb_qs),
            "bitsandbytes NF4 matmul_4bit": lambda: bnb.matmul_4bit(x, bnb_pack, bnb_qs),
            "fp16 cuBLAS (unquantized)": lambda: F.linear(x, W),
            "torch.compile (dequant+GEMM)": comp,
            "naive dequant -> cuBLAS": lambda: F.linear(x, torch_dequant(q, scale, zero)),
        }
        for fn in fns.values():
            fn()
        for _ in range(ROUNDS):
            for name, fn in fns.items():
                ms = bench(fn)
                if name not in paths or ms < paths[name]:
                    paths[name] = ms
        row = {"m": M, "roofline_us": round(b_kernel / (bw * 1e9) * 1e6, 1), "paths": {}}
        for name, ms in paths.items():
            bytes_moved = b_kernel if "fused" in name else (b_naive if "naive" in name or "compile" in name
                                                            else 2 * N * K)
            g = bytes_moved / (ms / 1000) / 1e9
            claim = name.startswith("fused") or name.startswith("fp16")
            row["paths"][name] = {
                "ms": round(ms, 4), "gbps": round(g, 1),
                "pct_of_measured_bw": round(g / bw * 100, 1) if claim else None,
                "x_vs_fused": round(paths["fused_int4_kernel (v1)"] / ms, 2),
            }
        out["rows"].append(row)

    with open("final_table.json", "w") as f:
        json.dump(out, f, indent=2)

    lines = [f"best of {ROUNDS} interleaved rounds; copy bandwidth **{bw:.1f} GB/s**", "",
             "| M | path | ms | GB/s | % of measured bw | vs fused int4 |", "|---:|---|---:|---:|---:|---:|"]
    for row in out["rows"]:
        for name, v in sorted(row["paths"].items(), key=lambda kv: kv[1]["ms"]):
            pct = v["pct_of_measured_bw"]
            lines.append(f"| {row['m']} | {name} | {v['ms']} | {v['gbps']} | "
                         f"{pct if pct is not None else '—'} | {v['x_vs_fused']} |")
    md = "\n".join(lines)
    with open("final_table.md", "w") as f:
        f.write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
