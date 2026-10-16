# w4a16-dequant-gemm — phase 1: the baselines

A fused int4 dequant+GEMM kernel is worth writing only if you first know **what it has to beat** and
**what the hardware allows**. This repo is that measurement: the roofline target for the weight-decode
path, and every baseline a hand-written kernel would be judged against — including the library 4-bit
path and `torch.compile`.

No kernel here yet. The kernel comes next, and it will be judged against these numbers, not against
whichever baseline happens to be convenient.

```
GPU    NVIDIA GeForce RTX 3060 Ti (8 GB, sm_86), driver 610.57.04
Stack  torch 2.6.0+cu124 · triton 3.2.0 · bitsandbytes 0.49.2
Shape  N = K = 4096, fp16 activations, int4 (W4A16) weights, group size 128
```

## Why the target is arithmetic, not opinion

Decode is `M = 1`: a single token multiplied by the whole weight matrix. The GEMM is therefore
**memory-bound** — its cost is the bytes of the weights, not the FLOPs. That makes the target
computable before a line of kernel code exists, from the *measured* device bandwidth (a device-to-device
copy in the same process, not the datasheet):

| path | weight bytes | roofline at M=1 (measured 410 GB/s) |
|---|---:|---:|
| fp16 weights | 33.6 MB | **82 µs** ← the reference |
| int4 packed + group params | 8.9 MB | **22 µs** ← what a fused kernel should aim at |
| naive dequant (reads uint8 q, writes fp16, reads fp16) | 50.9 MB | 124 µs |
| naive dequant + cuBLAS | 84.5 MB | 206 µs |

The 448 GB/s figure on the datasheet would have set every one of these 10% lower and made the kernel
look 10% better than it is. The copy benchmark says 410 GB/s; that number is used everywhere below.

## Results

| M | path | ms | GB/s | % of measured bandwidth | vs dequant+cuBLAS |
|---:|---|---:|---:|---:|---:|
| 1 | `dequant_then_linear` (naive PyTorch → cuBLAS) | 1.9067 | 44.3 | 10.8% | 1.00× |
| 1 | `torch_compile` of the same path | 0.2152 | — | not claimed (see below) | 8.86× |
| 1 | `fp16_linear_unquantized` (no quantization at all) | **0.0844** | **397.3** | **97.0%** | 22.59× |
| 1 | `dequant_only` (the dequant pass by itself) | 1.8116 | 28.1 | 6.9% | 1.05× |
| 1 | `bnb_nf4_matmul_4bit` | 0.0958 | 87.6 | not claimed | 19.90× |
| 1 | `bnb_nf4_gemv_4bit` | **0.0873** | 96.1 | not claimed | 21.84× |
| 16 | `dequant_then_linear` | 1.9072 | 44.3 | 10.8% | 1.00× |
| 16 | `torch_compile` | 0.2216 | — | — | 8.61× |
| 16 | `fp16_linear_unquantized` | 0.0908 | 369.5 | 90.3% | 21.00× |
| 16 | `bnb_nf4_matmul_4bit` | 0.2063 | 40.7 | — | 9.24× |
| 128 | `dequant_then_linear` | 1.9600 | 43.1 | 10.5% | 1.00× |
| 128 | `torch_compile` | 0.2733 | — | — | 7.17× |
| 128 | `fp16_linear_unquantized` | 0.1462 | 229.6 | 56.1% | 13.41× |
| 128 | `bnb_nf4_matmul_4bit` | 0.2634 | 31.8 | — | 7.44× |

## What the numbers say

**1. The measurement validates itself.** Predicted fp16 GEMM at M=1: 82 µs. Measured: 84.4 µs, i.e.
97% of the measured copy bandwidth. When a *prediction* from byte counting lands within 3% of the
measurement, the accounting is right — and that is the only reason to trust the 22 µs target for int4.

**2. The baseline that ships is not cuBLAS — it is the dequant pass.** `dequant_only` costs 1.81 ms and
runs at 28 GB/s, **6.9% of the bandwidth the card actually has**. `repeat_interleave`-style dequantization
materialises full-width fp32 intermediates, so the naive path is not bandwidth-bound at all, it is
allocation-bound. The entire fp16 GEMM (0.084 ms) is **22× cheaper than the dequantization people
wrap around it.** Anyone claiming a "4× speedup over the PyTorch baseline" here has measured a badly
written prepass, not a fast kernel.

**3. The real competitors are already close to cuBLAS, and none of them is near the roofline.**
bitsandbytes' NF4 GEMV decodes a 4-bit model in 87 µs — essentially the same time as an fp16 GEMM that
moves 4× the bytes. Read against the 22 µs target, the best available 4-bit path is running at roughly
a **quarter** of what the memory system allows (≈96–102 GB/s of 410). That gap is the actual work; it is
also why "beat the library" is a meaningful claim here and "beat naive PyTorch" is not.

**4. This is a small-M story.** At M=128 the fp16 GEMM falls to 229 GB/s (56%) — a larger batch amortises
the weight read over more tokens, so the GEMM stops being purely bandwidth-bound and the 4× byte
advantage buys correspondingly less. Weight-decode fusion pays exactly where an inference provider's
money is spent: single-request, latency-sensitive decode. Saying that out loud is more useful than
quoting an undifferentiated "4×".

**5. `torch.compile` fuses the dequant and lands 8.9× below the naive path — and still 2.5× behind plain
fp16 cuBLAS.** That is the honest picture of the compiler: it fixes the broken prepass, it does not beat
a well-chosen kernel.

## What this is not

- **Not a kernel.** There is no fused implementation here yet; this repo establishes the target only.
- **Not a claim about percentages for paths whose traffic is not knowable.** The `%` column is left
  empty for `torch.compile` and bitsandbytes on purpose: Inductor may or may not materialise the
  dequantized weight, and NF4 adds fp16 block scales on top of the nibbles. Guessing those byte counts
  is exactly how a benchmark ends up reporting more bandwidth than the hardware has. Profiling them
  needs `ncu`, not arithmetic.
- **Not a comparison across quantization schemes.** The int4 baseline is asymmetric group-wise int4;
  bitsandbytes is NF4. Different formats, different quality; only their speed is compared.
- **Not multi-GPU, not Hopper/Blackwell.** No TMA, no FP8, no warp specialization — one consumer card,
  deliberately, because that is where the constraint is visible.

## Next

The kernel itself: asymmetric group-wise int4 (W4A16), fused dequant inside the GEMM, judged at M=1
against (a) the 22 µs roofline, (b) fp16 cuBLAS at 84 µs, (c) bitsandbytes NF4 at 87 µs — plus a
correctness gate against a dequantize-then-`F.linear` reference, because a fast wrong kernel is worth
less than the slow right one it replaces.

## Reproduce

```bash
/opt/venv-ml/bin/python baselines.py --m 1,16,128 --n 4096 --k 4096
cat baselines.md        # generated table
```

The script prints its own byte accounting per path, so a wrong number is visible as a wrong
accounting rather than a surprising speedup.
