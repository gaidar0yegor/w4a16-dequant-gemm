#!/usr/bin/env python3
"""
Fused asymmetric int4 (W4A16) dequant + GEMM in Triton.

Weights are stored as packed int4 nibbles and unpacked **inside the kernel**, in registers: the
8-bit-per-element representation the naive baseline materialises never exists in global memory.
That is the whole point — at M=1 the GEMM is bandwidth-bound on the weights, so reading 0.5 byte
per element instead of 2 (fp16) or 1 (unpacked uint8) is the win.

Layout (matches the GPTQ/AWQ convention):
  W            [N, K]        fp16 (reference only)
  packed       [N, K//8]     int32 — 8 consecutive k values per word, LSB = smallest k
  scale, zero  [N, K//GROUP] fp16 — asymmetric: w = (q - zero) * scale
  x            [M, K]        fp16
  y            [M, N]        fp16

Constraints for this first version (asserted, not silently assumed):
  K % BLOCK_K == 0, BLOCK_K % GROUP == 0, GROUP % 8 == 0, N % BLOCK_N == 0.

Run `python w4a16_gemm.py` for the correctness gate.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

GROUP = 128


# ------------------------------------------------------------------ host-side packing

def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """[N, K] uint8 in 0..15 -> [N, K//8] int32, LSB holds the lowest k of the group of 8."""
    N, K = q.shape
    assert K % 8 == 0, "K must be a multiple of 8 for packing"
    v = q.to(torch.int32).view(N, K // 8, 8)
    shifts = (torch.arange(8, device=q.device, dtype=torch.int32) * 4)
    return (v << shifts).sum(dim=2).to(torch.int32)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """[N, K//8] int32 -> [N, K] uint8. Reference implementation, torch-side."""
    N, KP = packed.shape
    shifts = (torch.arange(8, device=packed.device, dtype=torch.int32) * 4)
    return ((packed[:, :, None] >> shifts) & 0xF).to(torch.uint8).view(N, KP * 8)


def quantize_asym_groupwise(W: torch.Tensor, group: int = GROUP):
    """fp16 [N, K] -> (q uint8, scale fp16, zero fp16) with per-group asymmetric scaling."""
    N, K = W.shape
    Wg = W.view(N, K // group, group).float()
    mn = Wg.amin(dim=2, keepdim=True)
    mx = Wg.amax(dim=2, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-8)
    zero = -mn / scale
    q = ((Wg - mn) / scale).round().clamp_(0, 15).to(torch.uint8)
    return (q.view(N, K),
            scale.squeeze(2).to(torch.float16),
            zero.squeeze(2).to(torch.float16))


# ------------------------------------------------------------------ kernel

@triton.jit
def _w4a16_gemm_kernel(
    a_ptr, bq_ptr, s_ptr, z_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_sn, stride_sg,
    stride_cm, stride_cn,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    KP: tl.constexpr = BLOCK_K // 8          # packed int32 columns per K-tile
    KG: tl.constexpr = BLOCK_K // GROUP      # scale/zero columns per K-tile
    NIB: tl.constexpr = 8

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, KP)
    offs_kg = tl.arange(0, KG)
    nib = tl.arange(0, NIB)

    m_mask = offs_m < M

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    bq_ptrs = bq_ptr + offs_n[:, None] * stride_bn + offs_kp[None, :] * stride_bk
    s_ptrs = s_ptr + offs_n[:, None] * stride_sn + offs_kg[None, :] * stride_sg
    z_ptrs = z_ptr + offs_n[:, None] * stride_sn + offs_kg[None, :] * stride_sg

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        # --- unpack 8 nibbles per int32, straight into registers -----------------
        bq = tl.load(bq_ptrs)                                        # (BLOCK_N, KP) int32
        q = ((bq[:, :, None] >> (nib * 4)[None, None, :]) & 0xF).to(tl.float32)
        q = tl.reshape(q, (BLOCK_N, BLOCK_K))                       # (BLOCK_N, BLOCK_K)

        # --- bring the per-group scale/zero to per-element shape -----------------
        sg = tl.load(s_ptrs).to(tl.float32)                          # (BLOCK_N, KG)
        zg = tl.load(z_ptrs).to(tl.float32)
        s = tl.reshape(tl.broadcast_to(sg[:, :, None], (BLOCK_N, KG, GROUP)), (BLOCK_N, BLOCK_K))
        z = tl.reshape(tl.broadcast_to(zg[:, :, None], (BLOCK_N, KG, GROUP)), (BLOCK_N, BLOCK_K))

        w = ((q - z) * s).to(tl.float16)

        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)

        a_ptrs += BLOCK_K * stride_ak
        bq_ptrs += KP * stride_bk
        s_ptrs += KG * stride_sg
        z_ptrs += KG * stride_sg

    c = acc.to(tl.float16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=m_mask[:, None])


@triton.jit
def _w4a16_gemm_kernel_v2(
    a_ptr, bq_ptr, s_ptr, zs_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_sn, stride_sg,
    stride_cm, stride_cn,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """v2: dequant entirely in fp16, with the zero point folded on the host.

    (q - z) * s  ==  q * s - (z * s). Precomputing `zs = z*s` turns the per-element work into a
    single FMA, and doing it in fp16 instead of fp32 halves the register traffic. Both matter
    because the first version (v1) was instruction-bound, not bandwidth-bound.
    """
    KP: tl.constexpr = BLOCK_K // 8
    KG: tl.constexpr = BLOCK_K // GROUP
    NIB: tl.constexpr = 8

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, KP)
    offs_kg = tl.arange(0, KG)
    nib = tl.arange(0, NIB)

    m_mask = offs_m < M

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    bq_ptrs = bq_ptr + offs_n[:, None] * stride_bn + offs_kp[None, :] * stride_bk
    s_ptrs = s_ptr + offs_n[:, None] * stride_sn + offs_kg[None, :] * stride_sg
    z_ptrs = zs_ptr + offs_n[:, None] * stride_sn + offs_kg[None, :] * stride_sg

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        bq = tl.load(bq_ptrs)
        q = ((bq[:, :, None] >> (nib * 4)[None, None, :]) & 0xF).to(tl.float16)
        q = tl.reshape(q, (BLOCK_N, BLOCK_K))

        sg = tl.load(s_ptrs)
        zg = tl.load(z_ptrs)
        s = tl.reshape(tl.broadcast_to(sg[:, :, None], (BLOCK_N, KG, GROUP)), (BLOCK_N, BLOCK_K))
        zs = tl.reshape(tl.broadcast_to(zg[:, :, None], (BLOCK_N, KG, GROUP)), (BLOCK_N, BLOCK_K))

        w = q * s - zs

        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)

        a_ptrs += BLOCK_K * stride_ak
        bq_ptrs += KP * stride_bk
        s_ptrs += KG * stride_sg
        z_ptrs += KG * stride_sg

    c = acc.to(tl.float16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=m_mask[:, None])


@triton.jit
def _w4a16_gemm_kernel_v3(
    a_ptr, bqT_ptr, s_ptr, zs_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_kn, stride_nn,
    stride_sn, stride_sg,
    stride_cm, stride_cn,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """v3: weights packed transposed as [K//8, N], so the unpack lands directly in the dot layout.

    v1 measured 22% of the roofline and v2 (fp16 math, folded zero) was *slower* — which says the
    bottleneck is neither the arithmetic nor the casts, it is the layout: v1 computed a
    (BLOCK_N, BLOCK_K) tile and then asked Triton for `tl.trans(w)`, a conversion that goes through
    shared memory on every iteration, and it broadcast the per-group scales across the *inner*
    (contiguous) axis. Here the nibble expansion runs along the K axis of a (BLOCK_K, BLOCK_N) tile,
    the transpose disappears, and the scale broadcast is along a single axis.
    """
    KP: tl.constexpr = BLOCK_K // 8
    KG: tl.constexpr = BLOCK_K // GROUP
    NIB: tl.constexpr = 8

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kp = tl.arange(0, KP)
    offs_kg = tl.arange(0, KG)
    nib = tl.arange(0, NIB)

    m_mask = offs_m < M

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    bq_ptrs = bqT_ptr + offs_kp[:, None] * stride_kn + offs_n[None, :] * stride_nn
    s_ptrs = s_ptr + offs_kg[:, None] * stride_sg + offs_n[None, :] * stride_sn
    z_ptrs = zs_ptr + offs_kg[:, None] * stride_sg + offs_n[None, :] * stride_sn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        bq = tl.load(bq_ptrs)                                   # (KP, BLOCK_N) int32
        q = ((bq[:, None, :] >> (nib * 4)[None, :, None]) & 0xF).to(tl.float16)
        q = tl.reshape(q, (BLOCK_K, BLOCK_N))

        sg = tl.load(s_ptrs)                                    # (KG, BLOCK_N)
        zg = tl.load(z_ptrs)
        s = tl.reshape(tl.broadcast_to(sg[:, None, :], (KG, GROUP, BLOCK_N)), (BLOCK_K, BLOCK_N))
        zs = tl.reshape(tl.broadcast_to(zg[:, None, :], (KG, GROUP, BLOCK_N)), (BLOCK_K, BLOCK_N))

        w = q * s - zs                                          # (BLOCK_K, BLOCK_N), already the dot layout

        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        acc = tl.dot(a, w, acc)

        a_ptrs += BLOCK_K * stride_ak
        bq_ptrs += KP * stride_kn
        s_ptrs += KG * stride_sg
        z_ptrs += KG * stride_sg

    c = acc.to(tl.float16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=m_mask[:, None])


def pack_int4_kn(q: torch.Tensor) -> torch.Tensor:
    """[N, K] uint8 -> [K//8, N] int32, transposed packing for kernel v3.

    Same nibble convention (LSB = lowest k of the group of 8), but the packed words are laid out
    along K first, so the kernel can expand them straight into a (BLOCK_K, BLOCK_N) dot operand
    without a transpose.
    """
    N, K = q.shape
    assert K % 8 == 0
    v = q.t().contiguous().to(torch.int32).view(K // 8, 8, N)
    shifts = (torch.arange(8, device=q.device, dtype=torch.int32) * 4).view(1, 8, 1)
    return (v << shifts).sum(dim=1).to(torch.int32)


def unpack_int4_kn(packed: torch.Tensor, K: int) -> torch.Tensor:
    """[K//8, N] int32 -> [N, K] uint8 (reference, torch-side)."""
    KP, N = packed.shape
    shifts = (torch.arange(8, device=packed.device, dtype=torch.int32) * 4).view(1, 8, 1)
    return ((packed[:, None, :] >> shifts) & 0xF).to(torch.uint8).view(KP * 8, N).t().contiguous()


# ------------------------------------------------------------------ host wrapper

def w4a16_gemm(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
               bias: torch.Tensor | None = None,
               BLOCK_M: int = 16, BLOCK_N: int = 64, BLOCK_K: int = 128,
               num_warps: int = 4, num_stages: int = 3, variant: str = "v1") -> torch.Tensor:
    M, K = x.shape
    # v1/v2 pack weights as [N, K//8]; v3 packs them as [K//8, N] — derive N from the right axis.
    N = packed.shape[1] if variant == "v3" else packed.shape[0]
    assert K % BLOCK_K == 0, f"K={K} must be divisible by BLOCK_K={BLOCK_K}"
    assert BLOCK_K % GROUP == 0, f"BLOCK_K={BLOCK_K} must be a multiple of GROUP={GROUP}"
    assert N % BLOCK_N == 0, f"N={N} must be divisible by BLOCK_N={BLOCK_N}"
    # guard the packing layout explicitly — an inferred N from the wrong axis silently produced a
    # (M, K//8) output instead of (M, N) and cost a debugging round
    assert packed.shape == ((K // 8, N) if variant == "v3" else (N, K // 8)), \
        f"packed shape {tuple(packed.shape)} does not match variant={variant} for N={N}, K={K}"

    x = x.contiguous()
    c = torch.empty((M, N), device=x.device, dtype=torch.float16)
    grid = (triton.cdiv(M, BLOCK_M), N // BLOCK_N)
    if variant == "v3":
        # weights packed transposed as [K//8, N]; no tl.trans in the kernel
        zs = (zero.float() * scale.float()).to(torch.float16)
        _w4a16_gemm_kernel_v3[grid](
            x, packed, scale, zs, c,
            M, N, K,
            x.stride(0), x.stride(1),
            packed.stride(0), packed.stride(1),
            scale.stride(0), scale.stride(1),
            c.stride(0), c.stride(1),
            GROUP=GROUP, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=num_warps, num_stages=num_stages,
        )
    elif variant == "v2":
        # fold the zero point on the host: (q - z) * s == q * s - (z * s)
        zs = (zero.float() * scale.float()).to(torch.float16)
        _w4a16_gemm_kernel_v2[grid](
            x, packed, scale, zs, c,
            M, N, K,
            x.stride(0), x.stride(1),
            packed.stride(0), packed.stride(1),
            scale.stride(0), scale.stride(1),
            c.stride(0), c.stride(1),
            GROUP=GROUP, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=num_warps, num_stages=num_stages,
        )
    else:
        _w4a16_gemm_kernel[grid](
            x, packed, scale, zero, c,
            M, N, K,
            x.stride(0), x.stride(1),
            packed.stride(0), packed.stride(1),
            scale.stride(0), scale.stride(1),
            c.stride(0), c.stride(1),
            GROUP=GROUP, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=num_warps, num_stages=num_stages,
        )
    if bias is not None:
        c = c + bias
    return c


# ------------------------------------------------------------------ correctness gate

def _correctness():
    torch.manual_seed(0)
    device = "cuda"
    N = K = 4096
    W = (torch.randn(N, K, device=device, dtype=torch.float16) * 0.02).contiguous()
    q, scale, zero = quantize_asym_groupwise(W)
    packed = pack_int4(q)

    # packing must round-trip before anything else is trusted
    assert torch.equal(unpack_int4(packed), q), "pack/unpack round-trip failed"
    print("pack/unpack round-trip: OK")

    # dequantized reference (exact same numbers the kernel is supposed to reproduce)
    w_deq = ((q.float() - zero.repeat_interleave(GROUP, dim=1).float())
             * scale.repeat_interleave(GROUP, dim=1).float()).to(torch.float16)

    for M in (1, 16, 64, 128):
        x = (torch.randn(M, K, device=device, dtype=torch.float16) * 0.02).contiguous()
        ref = torch.nn.functional.linear(x, w_deq)
        # BLOCK_K must be a multiple of GROUP in this version; an M=1 row is handled by a masked
        # 16-row tile (tl.dot needs BLOCK_M >= 16), which is why M=1 is tested with BM=16 too.
        for (bm, bn, bk) in ((16, 64, 128), (16, 128, 128), (64, 128, 128), (128, 64, 128)):
            out = w4a16_gemm(x, packed, scale, zero, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
            err = (out - ref).abs().max().item()
            rel = err / ref.abs().max().item()
            ok = "OK " if rel < 2e-2 else "FAIL"
            print(f"  M={M:4d} BM={bm:3d} BN={bn:3d} BK={bk:3d}  max_abs_err={err:.4e}  rel={rel:.2e}  {ok}")
            if rel >= 2e-2:
                raise SystemExit("correctness gate failed — do not benchmark this kernel")


if __name__ == "__main__":
    _correctness()
