#!/usr/bin/env python3
"""
Sweep the fused int4 kernel and fix the baseline that was measured wrong.

Two things happen here:
  1. v2 of the kernel (fp16 dequant math, zero point folded on the host) is swept over tile
     shapes, warps and pipeline depth, with a correctness gate on every configuration.
  2. The "naive" baseline is timed with the dequantization *inside* the timed region. The first
     version of this benchmark timed only `F.linear` on already-dequantized weights while charging
     the bytes of the whole path — which reported 146% of the measured bandwidth, i.e. a number the
     hardware cannot produce. Nothing is published from that table.

Run:  /opt/venv-ml/bin/python sweep.py
"""

from __future__ import annotations

import json
import traceback

import torch
import torch.nn.functional as F

from w4a16_gemm import GROUP, pack_int4, quantize_asym_groupwise, w4a16_gemm

N = K = 4096

# (variant, BM, BN, BK, warps, stages) — bounded on purpose: each entry is a JIT compile
CONFIGS = [
    ("v1", 16, 64, 128, 4, 3),      # the first attempt, kept as the reference point
    ("v2", 16, 32, 128, 4, 3),
    ("v2", 16, 64, 128, 4, 3),
    ("v2", 16, 64, 128, 4, 4),
    ("v2", 16, 64, 128, 8, 3),
    ("v2", 16, 64, 256, 4, 3),
    ("v2", 16, 128, 128, 8, 3),
    ("v2", 32, 64, 256, 4, 3),
    ("v2", 64, 64, 256, 4, 3),
]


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


def torch_dequant(q, scale, zero, group=GROUP):
    """The naive path: materialises fp32 intermediates and a full fp16 weight tensor."""
    s = scale.repeat_interleave(group, dim=1)
    z = zero.repeat_interleave(group, dim=1)
    return ((q.float() - z.float()) * s.float()).to(torch.float16)


def main():
    torch.manual_seed(0)
    device = "cuda"
    bw = copy_bw_gbps()
    print(f"GPU {torch.cuda.get_device_name(0)} | copy bandwidth {bw:.1f} GB/s\n")

    W = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
    q, scale, zero = quantize_asym_groupwise(W)
    packed = pack_int4(q)
    w_deq = torch_dequant(q, scale, zero)

    b_packed, b_params = N * K // 2, (N * K // GROUP) * 4
    b_fp16 = 2 * N * K
    b_naive = N * K + 2 * N * K + b_params

    bnb_pack = bnb_qs = None
    try:
        import bitsandbytes as bnb
        bnb_pack, bnb_qs = bnb.functional.quantize_4bit(W, blocksize=64, quant_type="nf4",
                                                        compress_statistics=True)
    except Exception as e:                                        # noqa: BLE001
        print(f"bnb unavailable: {e}")

    out = {"copy_gbps": round(bw, 1), "rows": []}

    for M in (1, 16, 128):
        x = (torch.randn(M, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        ref = F.linear(x, w_deq)
        b_kernel = b_packed + b_params + M * K * 2 + M * N * 2
        row = {"m": M, "roofline_us_kernel": round(b_kernel / (bw * 1e9) * 1e6, 1), "paths": {}}

        # ---- baselines, timed correctly this time -------------------------------
        def base(name, fn, bytes_moved, claim=True, iters=100, warmup=25):
            try:
                ms = bench(fn, warmup=warmup, iters=iters)
            except Exception as e:                                # noqa: BLE001
                row["paths"][name] = {"error": f"{type(e).__name__}: {str(e)[:70]}"}
                return
            g = bytes_moved / (ms / 1000) / 1e9
            row["paths"][name] = {"ms": round(ms, 4), "gbps": round(g, 1),
                                  "pct_of_measured_bw": round(g / bw * 100, 1) if claim else None}

        base("fp16_cublas_unquantized", lambda: F.linear(x, W), b_fp16)
        base("naive_dequant_then_cublas", lambda: F.linear(x, torch_dequant(q, scale, zero)), b_naive)
        try:
            comp = torch.compile(lambda: F.linear(x, torch_dequant(q, scale, zero)))
            base("torch_compile_dequant_linear", comp, b_naive, claim=False, iters=50, warmup=10)
        except Exception as e:                                    # noqa: BLE001
            row["paths"]["torch_compile"] = {"error": f"{type(e).__name__}: {str(e)[:70]}"}
        if bnb_pack is not None:
            with torch.no_grad():
                base("bnb_nf4_gemv_4bit", lambda: bnb.functional.gemv_4bit(x, bnb_pack, state=bnb_qs),
                     b_packed, claim=False)

        base_ms = row["paths"]["fp16_cublas_unquantized"]["ms"]

        # ---- kernel sweep --------------------------------------------------------
        for variant, bm, bn, bk, nw, ns in CONFIGS:
            if M < bm and bm > 16:
                continue          # not measured at this M: the tile is pure waste, see notes
            name = f"{variant} BM{bm} BN{bn} BK{bk} w{nw} s{ns}"
            try:
                out_t = w4a16_gemm(x, packed, scale, zero, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                                   num_warps=nw, num_stages=ns, variant=variant)
                err = (out_t - ref).abs().max().item() / ref.abs().max().item()
                if err > 2e-2:
                    row["paths"][name] = {"error": f"correctness rel={err:.2e}"}
                    continue
                ms = bench(lambda bm=bm, bn=bn, bk=bk, nw=nw, ns=ns, variant=variant:
                           w4a16_gemm(x, packed, scale, zero, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                                      num_warps=nw, num_stages=ns, variant=variant))
                g = b_kernel / (ms / 1000) / 1e9
                row["paths"][name] = {"ms": round(ms, 4), "gbps": round(g, 1),
                                      "pct_of_measured_bw": round(g / bw * 100, 1),
                                      "rel_err": round(err, 2),
                                      "x_vs_fp16": round(base_ms / ms, 2)}
            except Exception as e:                                # noqa: BLE001
                row["paths"][name] = {"error": f"{type(e).__name__}: {str(e)[:60]}"}

        ok = {k: v for k, v in row["paths"].items() if k.startswith(("v1 ", "v2 ")) and "ms" in v}
        if ok:
            best = min(ok.items(), key=lambda kv: kv[1]["ms"])
            row["best"] = {"config": best[0], **best[1]}
            print(f"M={M}: best {best[0]} -> {best[1]['ms']} ms, "
                  f"{best[1]['pct_of_measured_bw']}% of bandwidth, "
                  f"{best[1]['x_vs_fp16']}x vs fp16 cuBLAS (roofline {row['roofline_us_kernel']} µs)")
        else:
            print(f"M={M}: no kernel config completed")
        out["rows"].append(row)

    with open("sweep_results.json", "w") as f:
        json.dump(out, f, indent=2)

    lines = [f"measured copy bandwidth **{bw:.1f} GB/s**", "",
             "| M | path | ms | GB/s | % of measured bw | rel err | vs fp16 cuBLAS |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for row in out["rows"]:
        for name, v in row["paths"].items():
            if "ms" in v:
                lines.append(f"| {row['m']} | {name} | {v['ms']} | {v['gbps']} | "
                             f"{v.get('pct_of_measured_bw') if v.get('pct_of_measured_bw') is not None else '—'} | "
                             f"{v.get('rel_err','—')} | {v.get('x_vs_fp16','—')} |")
            else:
                lines.append(f"| {row['m']} | {name} | — | — | — | — | ({v.get('error','')[:34]}) |")
    md = "\n".join(lines)
    with open("sweep_results.md", "w") as f:
        f.write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    try:
        main()
    except Exception:                                             # noqa: BLE001
        traceback.print_exc()
        raise
