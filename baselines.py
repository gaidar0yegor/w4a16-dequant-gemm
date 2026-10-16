#!/usr/bin/env python3
"""
Baselines for a fused int4 (W4A16) dequant+GEMM kernel — measured before the kernel exists.

Decode runs at M=1: the GEMM is dominated by *reading the weights*, not by FLOPs. So the honest
target is not "faster than PyTorch" — it is `bytes / measured_bandwidth`. This script establishes
that target and the baselines it must be judged against.

Baselines, in increasing order of how much beating them means:
  1. dequant -> F.linear (cuBLAS fp16)   : easy to beat, therefore not an achievement on its own
  2. torch.compile of the same path      : byte traffic is NOT knowable from outside — ms only,
                                           no % claimed. Profiling it needs ncu, not arithmetic.
  3. fp16 linear on the *unquantized* W  : the roofline reference; this is the real target
  4. bitsandbytes NF4 4-bit linear       : a real library 4-bit path

Byte counts are written out by hand and the *representation actually used* is what gets counted:
the naive baseline holds q as one uint8 per element, so it is charged 1 byte/element, not the 0.5
of a packed int4. Counting the packed figure for unpacked storage is how a benchmark ends up
reporting more than the hardware can physically do.

Run:  /opt/venv-ml/bin/python baselines.py --m 1,16,128 --n 4096 --k 4096
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

GROUP = 128


# ------------------------------------------------------------------ quant/dequant

def quantize_groupwise(W: torch.Tensor, group: int = GROUP):
    """Asymmetric per-group int4 — AWQ/GPTQ-style layout, unpacked (1 uint8 per element)."""
    N, K = W.shape
    Wg = W.view(N, K // group, group).float()
    mn = Wg.amin(dim=2, keepdim=True)
    mx = Wg.amax(dim=2, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-8)
    zero = -mn / scale
    q = ((Wg - mn) / scale).round().clamp_(0, 15).to(torch.uint8)
    return q.view(N, K), scale.squeeze(2), zero.squeeze(2)


def dequant_groupwise(q, scale, zero, group: int = GROUP, dtype=torch.float16):
    N, K = q.shape
    s = scale.repeat_interleave(group, dim=1)
    z = zero.repeat_interleave(group, dim=1)
    return ((q.float() - z) * s).to(dtype)


# ------------------------------------------------------------------ timing

def bench(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters          # ms


def copy_bandwidth_gbps(size_mb=512):
    a = torch.empty(int(size_mb * 1024 * 1024 // 2), dtype=torch.float16, device="cuda")
    b = torch.empty_like(a)
    ms = bench(lambda: b.copy_(a), warmup=5, iters=30)
    return 2 * a.numel() * 2 / (ms / 1000) / 1e9     # read + write bytes


def us(bytes_moved, bw_bps):
    return bytes_moved / bw_bps * 1e6


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default="1,16,128", help="batch/token counts (decode is M=1)")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--json", default="baselines.json")
    ap.add_argument("--md", default="baselines.md")
    args = ap.parse_args()

    torch.manual_seed(0)
    N, K = args.n, args.k
    device = "cuda"
    bw = copy_bandwidth_gbps()

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch {torch.__version__} | triton {__import__('triton').__version__}")
    print(f"measured copy bandwidth (roofline): {bw:.1f} GB/s\n")

    W = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
    q, scale, zero = quantize_groupwise(W)

    # --- byte accounting, by hand, per path, matching the representation used ----
    b_w_fp16 = N * K * 2                       # reading fp16 weights
    b_w_int4_packed = N * K // 2              # reading packed int4 weights
    b_params = (N * K // GROUP) * (2 + 2)     # scale + zero, fp16 per group
    b_q_unpacked = N * K * 1                  # the naive baseline stores q as uint8/elem

    b_naive = b_q_unpacked + b_w_fp16 + b_w_fp16 + b_params   # read q, write W_deq, read W_deq
    b_dequant_only = b_q_unpacked + b_params + b_w_fp16       # read q + params, write W_deq
    b_target = b_w_int4_packed + b_params                     # what a fused kernel must move

    print(f"weight bytes: fp16 {b_w_fp16/1e6:.1f} MB | int4 packed {b_w_int4_packed/1e6:.1f} MB "
          f"| q as stored by the naive baseline {b_q_unpacked/1e6:.1f} MB | params {b_params/1e6:.2f} MB")
    print(f"roofline at M=1:  fp16 GEMM         {us(b_w_fp16, bw*1e9):7.1f} us   <- reference")
    print(f"                  fused int4 target {us(b_target, bw*1e9):7.1f} us   <- what we aim at")
    print(f"                  dequant only      {us(b_dequant_only, bw*1e9):7.1f} us")
    print(f"                  naive dequant+cuBLAS {us(b_naive, bw*1e9):7.1f} us   <- what ships today\n")

    x = (torch.randn(1, K, device=device, dtype=torch.float16) * 0.02).contiguous()

    # --- optional library baseline ------------------------------------------------
    bnb_pack = bnb_qs = None
    try:
        import bitsandbytes as bnb
        # NF4, block size 64, as bnb's own Linear4bit uses it
        bnb_pack, bnb_qs = bnb.functional.quantize_4bit(
            W, blocksize=64, quant_type="nf4", compress_statistics=True)
        bnb_deq = bnb.functional.dequantize_4bit(bnb_pack, bnb_qs)
        with torch.no_grad():
            y_bnb = bnb.matmul_4bit(x, bnb_pack, bnb_qs)
            ref_bnb = F.linear(x, bnb_deq)
            rel = float((y_bnb - ref_bnb).abs().max() / ref_bnb.abs().max())
        # a baseline that has not proven itself is not a baseline (learned the hard way:
        # the first version of this script timed a 4-bit layer whose weights never loaded)
        if rel < 1e-2:
            print(f"bitsandbytes NF4 baseline: available, self-check rel_err {rel:.2e} -> OK")
        else:
            bnb_pack = None
            print(f"bitsandbytes NF4 baseline: self-check FAILED (rel_err {rel:.2e}), not timed")
    except Exception as e:                                        # noqa: BLE001
        bnb_pack = None
        print(f"bitsandbytes baseline unavailable: {type(e).__name__}: {str(e)[:120]}")

    results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "triton": __import__("triton").__version__, "copy_gbps": round(bw, 1),
               "shape": [N, K], "bytes": {"fp16_w": b_w_fp16, "int4_packed": b_w_int4_packed,
                                          "naive_dequant_linear": b_naive, "fused_target": b_target},
               "roofline_us": {"fp16_gemm": round(us(b_w_fp16, bw*1e9), 1),
                               "fused_int4_target": round(us(b_target, bw*1e9), 1),
                               "naive_dequant_linear": round(us(b_naive, bw*1e9), 1)},
               "rows": []}

    for M in [int(m) for m in args.m.split(",")]:
        x = (torch.randn(M, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        row = {"m": M, "paths": {}}

        def add(name, fn, bytes_moved, iters=100, warmup=20, pct_ok=True):
            try:
                ms = bench(fn, warmup=warmup, iters=iters)
            except Exception as e:                                 # noqa: BLE001
                row["paths"][name] = {"error": f"{type(e).__name__}: {str(e)[:90]}"}
                return
            entry = {"ms": round(ms, 4)}
            if bytes_moved is not None:
                g = bytes_moved / (ms / 1000) / 1e9
                entry["gbps"] = round(g, 1)
                if pct_ok:
                    entry["pct_of_measured_bw"] = round(g / bw * 100, 1)
            row["paths"][name] = entry

        add("dequant_then_linear", lambda: F.linear(x, dequant_groupwise(q, scale, zero)), b_naive)

        # torch.compile: byte traffic unknown from outside -> report ms only, claim no %
        try:
            comp = torch.compile(lambda: F.linear(x, dequant_groupwise(q, scale, zero)))
            add("torch_compile_dequant_linear", comp, None, iters=50, warmup=10)
        except Exception as e:                                     # noqa: BLE001
            row["paths"]["torch_compile_dequant_linear"] = {"error": f"{type(e).__name__}: {e}"}

        add("fp16_linear_unquantized", lambda: F.linear(x, W), b_w_fp16)
        add("dequant_only", lambda: dequant_groupwise(q, scale, zero), b_dequant_only)

        if bnb_pack is not None:
            with torch.no_grad():
                # % of bandwidth deliberately NOT claimed: NF4 adds fp16 block scales + absmax
                # on top of the packed nibbles, so the byte count is not knowable without profiling.
                add("bnb_nf4_matmul_4bit", lambda: bnb.matmul_4bit(x, bnb_pack, bnb_qs),
                    b_w_int4_packed, pct_ok=False)
                if M == 1:
                    add("bnb_nf4_gemv_4bit",
                        lambda: bnb.functional.gemv_4bit(x, bnb_pack, state=bnb_qs),
                        b_w_int4_packed, pct_ok=False)

        base = row["paths"]["dequant_then_linear"]["ms"]
        for v in row["paths"].values():
            if "ms" in v:
                v["x_vs_dequant_then_linear"] = round(base / v["ms"], 2)
                v["us_vs_fp16_gemm"] = round(row["paths"]["fp16_linear_unquantized"]["ms"] * 1000 / (v["ms"] * 1000), 2)
        results["rows"].append(row)

    # quantization error of the int4 format itself (not a kernel check — A2 will need its own)
    quant_err = (F.linear(x, W) - F.linear(x, dequant_groupwise(q, scale, zero))).abs().max().item()
    print(f"int4 format error vs fp16 weights (max abs, output units): {quant_err:.4e}\n")

    with open(args.json, "w") as f:
        json.dump(results, f, indent=2)

    lines = [f"roofline: copy bandwidth **{bw:.1f} GB/s** measured; weights fp16 "
             f"{b_w_fp16/1e6:.1f} MB vs int4 packed {b_w_int4_packed/1e6:.1f} MB → "
             f"fused-int4 target at M=1 is ~{us(b_target, bw*1e9):.0f} µs", "",
             "| M | path | ms | GB/s | % of measured bw | x vs dequant+cuBLAS |",
             "|---:|---|---:|---:|---:|---:|"]
    for row in results["rows"]:
        for name, v in row["paths"].items():
            if "ms" in v:
                lines.append(f"| {row['m']} | {name} | {v['ms']} | {v.get('gbps','—')} | "
                             f"{v.get('pct_of_measured_bw','—')} | {v.get('x_vs_dequant_then_linear','—')} |")
            else:
                lines.append(f"| {row['m']} | {name} | — | — | — | ({v.get('error','')[:40]}) |")
    md = "\n".join(lines)
    with open(args.md, "w") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
