#!/usr/bin/env python3
"""
Diagnose *why* the fused kernel sits at 23% of bandwidth: isolate the dequant from the matmul.

Three measurements with identical tiling (BLOCK_N=64, BLOCK_K=128, num_warps=4):
  A. dequant only        — unpack 8 nibbles per int32, apply scale/zero, store fp16 to memory.
                           No tl.dot anywhere. If this alone costs ~90 µs, the unpack is the cost.
  B. fp16 dot only       — load an already-dequantized fp16 weight tile, tl.dot it. If this is fast
                           (~20 µs, since it reads 4x the bytes of the packed form), the dot with a
                           loaded operand is not the problem.
  C. fused (v1)          — both together, as measured before.

The interesting case is A fast + B fast + C slow: that points at the layout conversion Triton must
perform to hand a computed tile to `tl.dot`, which neither the transpose removal (v3) nor fp16 math
(v2) addressed.

Run:  /opt/venv-ml/bin/python diagnose.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from w4a16_gemm import GROUP, pack_int4, quantize_asym_groupwise, w4a16_gemm

N = K = 4096
BN, BK, NW = 64, 128, 4


@triton.jit
def _dequant_only_kernel(
    bq_ptr, s_ptr, zs_ptr, o_ptr,
    N, K,
    stride_bn, stride_bk, stride_sn, stride_sg, stride_on, stride_ok,
    GROUP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    KP: tl.constexpr = BLOCK_K // 8
    KG: tl.constexpr = BLOCK_K // GROUP
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, KP)
    offs_kg = tl.arange(0, KG)
    nib = tl.arange(0, 8)

    bq_ptrs = bq_ptr + offs_n[:, None] * stride_bn + offs_kp[None, :] * stride_bk
    s_ptrs = s_ptr + offs_n[:, None] * stride_sn + offs_kg[None, :] * stride_sg
    z_ptrs = zs_ptr + offs_n[:, None] * stride_sn + offs_kg[None, :] * stride_sg
    o_ptrs = o_ptr + offs_n[:, None] * stride_on + offs_k[None, :] * stride_ok

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        bq = tl.load(bq_ptrs)
        q = ((bq[:, :, None] >> (nib * 4)[None, None, :]) & 0xF).to(tl.float16)
        q = tl.reshape(q, (BLOCK_N, BLOCK_K))
        sg = tl.load(s_ptrs)
        zg = tl.load(z_ptrs)
        s = tl.reshape(tl.broadcast_to(sg[:, :, None], (BLOCK_N, KG, GROUP)), (BLOCK_N, BLOCK_K))
        zs = tl.reshape(tl.broadcast_to(zg[:, :, None], (BLOCK_N, KG, GROUP)), (BLOCK_N, BLOCK_K))
        tl.store(o_ptrs, q * s - zs, mask=None)
        bq_ptrs += KP * stride_bk
        s_ptrs += KG * stride_sg
        z_ptrs += KG * stride_sg
        o_ptrs += BLOCK_K * stride_ok


@triton.jit
def _fp16_dot_only_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bn, stride_bk, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c = acc.to(tl.float16)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c, mask=m_mask[:, None])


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


def main():
    torch.manual_seed(0)
    dev = "cuda"
    W = (torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02).contiguous()
    q, scale, zero = quantize_asym_groupwise(W)
    packed = pack_int4(q)
    w_deq = ((q.float() - zero.repeat_interleave(GROUP, dim=1).float())
             * scale.repeat_interleave(GROUP, dim=1).float()).to(torch.float16)
    M = 1
    x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 0.02).contiguous()

    # ---- A: dequant only, same tiling, no tl.dot ------------------------------
    out_buf = torch.empty((N, K), device=dev, dtype=torch.float16)
    grid_a = (N // BN,)

    zs_host = (zero.float() * scale.float()).to(torch.float16)   # (q - z)*s == q*s - z*s

    def run_a():
        _dequant_only_kernel[grid_a](
            packed, scale, zs_host, out_buf, N, K,
            packed.stride(0), packed.stride(1), scale.stride(0), scale.stride(1),
            out_buf.stride(0), out_buf.stride(1),
            GROUP=GROUP, BLOCK_N=BN, BLOCK_K=BK, num_warps=NW)

    ms_a = bench(run_a)
    bytes_a = N * K // 2 + (N * K // GROUP) * 4 + N * K * 2      # packed read + write fp16
    print(f"A. dequant only (unpack+scale, store fp16)      {ms_a*1000:8.1f} us   "
          f"{bytes_a/(ms_a/1000)/1e9:6.1f} GB/s  (bytes moved {bytes_a/1e6:.1f} MB)")
    ref_a = (out_buf[:64] - w_deq[:64]).abs().max().item()
    print(f"   (sanity: dequant matches the torch reference within {ref_a:.2e})")

    # ---- B: fp16 dot only, same tiling ---------------------------------------
    c = torch.empty((M, N), device=dev, dtype=torch.float16)
    grid_b = (triton.cdiv(M, 16), N // BN)

    def run_b():
        _fp16_dot_only_kernel[grid_b](
            x, w_deq, c, M, N, K,
            x.stride(0), x.stride(1), w_deq.stride(0), w_deq.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_M=16, BLOCK_N=BN, BLOCK_K=BK, num_warps=NW)

    ms_b = bench(run_b)
    bytes_b = N * K * 2
    print(f"B. fp16 dot only (weights already fp16)         {ms_b*1000:8.1f} us   "
          f"{bytes_b/(ms_b/1000)/1e9:6.1f} GB/s  (bytes moved {bytes_b/1e6:.1f} MB)")
    print(f"   (sanity: matches cuBLAS within "
          f"{(c - F.linear(x, w_deq)).abs().max().item():.2e})")

    # ---- C: both, as published ----------------------------------------------
    ms_c = bench(lambda: w4a16_gemm(x, packed, scale, zero, BLOCK_M=16, BLOCK_N=BN, BLOCK_K=BK,
                                    num_warps=NW, variant="v1"))
    bytes_c = N * K // 2 + (N * K // GROUP) * 4 + M * K * 2 + M * N * 2
    print(f"C. fused (v1, published)                        {ms_c*1000:8.1f} us   "
          f"{bytes_c/(ms_c/1000)/1e9:6.1f} GB/s  (bytes moved {bytes_c/1e6:.1f} MB)")
    print(f"\nA + B = {(ms_a+ms_b)*1000:.1f} us vs C = {ms_c*1000:.1f} us "
          f"-> overlap/serialisation ratio {(ms_c/(ms_a+ms_b)):.2f}")


if __name__ == "__main__":
    main()
