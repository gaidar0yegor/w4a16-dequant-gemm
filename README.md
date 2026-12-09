# w4a16-dequant-gemm

A fused asymmetric-int4 (W4A16) dequant+GEMM in Triton, measured honestly — **and a diagnosis of why it loses**. The kernel is correct on 16 configurations. It does not beat plain fp16 cuBLAS (0.0946 ms vs 0.0843 ms at M=1), and the isolation experiment below shows exactly why: unpacking the nibbles costs more (131.6 µs) than the entire fp16 GEMM that moves 4× the bytes (83.8 µs). Fusion hides ~52% of the serial cost — the term it has to hide is simply too large. That is the useful result: it tells you where the next attempt has to go (Marlin-style, CUDA/CUTLASS level), instead of another tiling parameter.

Two phases, both reproducible from this repo:

- **Phase 1** — the target. What a fused kernel has to beat, and what the memory system allows.
- **Phase 2** — the kernel itself. Correct on 16 configurations, 23% of the measured bandwidth, and
  three optimisation hypotheses falsified by measurement.

```
GPU    NVIDIA GeForce RTX 3060 Ti (8 GB, sm_86), driver 610.57.04
Stack  torch 2.6.0+cu124 · triton 3.2.0 · bitsandbytes 0.49.2
Shape  N = K = 4096, fp16 activations, asymmetric group-wise int4 (group = 128)
```

---

## Phase 2 — the result

Best of 5 interleaved rounds, M = 1 (decode). Measured copy bandwidth: 409.3 GB/s.

| path | ms | GB/s | % of measured bw |
|---|---:|---:|---:|
| fp16 cuBLAS (unquantized, 4× the bytes) | **0.0843** | 398.0 | **97.2** |
| fused int4 kernel, v1 | 0.0946 | 94.4 | 23.1 |
| bitsandbytes NF4 `gemv_4bit` | 0.0952 | ~352.6 | — |
| bitsandbytes NF4 `matmul_4bit` | 0.1019 | ~329.4 | — |
| `torch.compile` (dequant+GEMM) | 0.2127 | ~239.1 | — |
| naive dequant → cuBLAS | 2.2660 | ~22.4 | — |

Read the top row carefully, because it is the whole story: **cuBLAS reads four times as many bytes
and still finishes first.** Our kernel moves 8.9 MB in 94.6 µs; cuBLAS moves 33.6 MB in 84.3 µs. The
4× byte saving never gets a chance to matter.

At M=16 the order changes slightly and stays just as unflattering: fp16 cuBLAS 0.0909 ms,
bitsandbytes GEMV 0.0938 ms, our kernel 0.0983 ms (22.8% of bandwidth).

`~` marks figures computed against an *assumed* byte count: NF4 carries fp16 block scales on top of
the nibbles, and Inductor may or may not materialise the dequantized weight. Those transfers are not
knowable from outside the process, so they are marked rather than claimed.

Correctness: the kernel matches a `dequantize → F.linear` reference with relative error 3.1e-4 at
M=1 and exactly 0 at M≥64, on 16 tile/warp/stage configurations, before any timing was taken.

## The isolation experiment: why it loses

Three kernels with identical tiling (`diagnose.py`):

| | what it does | time | bytes moved | GB/s |
|---|---|---:|---:|---:|
| **A** | dequant only — unpack nibbles, apply scale/zero, store fp16. No `tl.dot`. | 131.6 µs | 42.5 MB | 322.7 |
| **B** | fp16 dot only — weights loaded already-dequantized. | 83.8 µs | 33.6 MB | **400.2 (97.8% of copy bw)** |
| **C** | fused (v1, published above) | 103.7 µs | 8.9 MB | 86.1 |

- **B proves the GEMM machinery is fine.** Fed a loaded fp16 operand, the tiled kernel runs at 97.8%
  of the measured copy bandwidth — the same place cuBLAS lives.
- **A is the problem.** Unpacking 16.7 M nibbles and applying per-group scale/zero costs more time
  (131.6 µs) than the entire fp16 GEMM that moves 4× the bytes (83.8 µs).
- **C shows the fusion works but cannot win.** `A + B` serially would be 215.4 µs; the fused kernel
  does both in 103.7 µs — it hides ~52% of the serial cost. Fusion is doing its job. The term it has
  to hide is simply too large.

**Conclusion: this kernel is bound by unpack arithmetic, not by memory.** The roofline target of
21.8 µs is unreachable in this formulation on this hardware and toolchain — not because the idea is
wrong, but because the per-element path from packed nibbles to a dot operand costs more than the
bytes it saves.

## The three hypotheses that measurement killed

Each was a reasonable guess. Each was tested, and each was wrong:

1. **"Do the dequant in fp16 instead of fp32 and fold the zero point on the host"** (`zs = z·s`, one
   FMA per element instead of subtract-then-multiply) → 130 µs, **slower** than v1's 95 µs. So it is
   neither the arithmetic precision nor the scalar op count.
2. **"Remove the `tl.trans`"** — repack the weights transposed (`pack_int4_kn`, `[K//8, N]`) so the
   unpack lands directly in the dot operand layout → 108 µs, **slower** than 95 µs. The transpose was
   not the cost.
3. **"More parallelism / deeper pipelining"** — BLOCK_N 128→64→32 (64 → 128 → 256 programs), more
   stages, wider K tiles. All slower. `BM16 BN128 BK256 w8 s3` does not even fit: 114 688 bytes of
   shared memory against a 101 376 limit.

What is left is the thing Triton cannot express: constructing the MMA operand *from the packed
nibbles directly* — Marlin-style, with `ldmatrix`-fed int4 operands and mixed-input MMA — instead of
unpacking into fp16 registers and then letting Triton convert the layout for `tl.dot`. That is a
CUDA/CUTLASS-level change, not a tiling parameter.

## Methodology notes (what caught what)

- **One script was removed rather than kept.** The first performance harness (`bench_kernel.py`,
  since deleted) timed `F.linear` on already-dequantized weights while charging the byte count of the
  entire dequant+GEMM path, and duly reported **145.9% of the measured bandwidth**. It is superseded
  by `final_table.py`, where the dequantization sits inside the timed region. A benchmark that
  publishes an impossible number once should not be left in the tree as an example.
- **The correctness gate caught a real bug before any timing.** In the v3 path, `N` was inferred from
  the wrong axis for a `[K//8, N]` packing, so the kernel produced a `(M, K//8)` output instead of
  `(M, N)`. The gate refused to benchmark it; the fix came with an explicit shape assertion.
- **A sanity check caught a second one.** The dequant-only probe was fed `zero` where it expected
  `zero·scale` and disagreed with the reference by 10.1 instead of 1e-4. Both errors were found by
  checks, not by luck — which is the entire argument for putting the gate before the stopwatch.
- **bitsandbytes' GEMV measured between 87 and 164 µs across runs of this session**, so no single
  sequential sweep can be quoted. The table above is best-of-5 *interleaved* rounds; a sequential
  sweep would have handed the win to whichever path happened to run on a warmer clock.

## Phase 1 — the target and the baselines

Decode is M=1: a single token multiplied by the whole weight matrix, so the GEMM is memory-bound and
the ceiling is computable before any code exists, from the measured copy bandwidth (not the
datasheet, which is 10% optimistic here).

| path | weight bytes | roofline at M=1 |
|---|---:|---:|
| fp16 weights | 33.6 MB | 82 µs ← the reference |
| int4 packed + group params | 8.9 MB | **22 µs** ← the target |
| naive dequant (uint8 q → fp16 → read back) | 84.5 MB | 206 µs |

The prediction validated itself: 82 µs predicted for the fp16 GEMM, 84.3 µs measured (97% of the
measured bandwidth). That is why the 22 µs target could be trusted — and it is also why the
kernel's 94.6 µs is a genuine failure rather than an accounting artifact.

The baseline that actually ships is not cuBLAS, it is the dequant pass around it: 1.81 ms at 28 GB/s,
**6.9% of the card's bandwidth**, because `repeat_interleave`-style dequantization materialises
full-width fp32 intermediates. The whole fp16 GEMM is 22× cheaper than the dequantization people
wrap around it.

`torch.compile` fuses that prepass and lands 8.9× below the naive path — and still 2.5× behind plain
fp16 cuBLAS. It fixes the broken prepass; it does not beat a well-chosen kernel.

## What this is not

- **Not a win.** There is no speedup to advertise. The kernel loses to a plain fp16 GEMM that moves
  four times more data, and it ties with bitsandbytes' GEMV.
- **Not a claim about the `%` for paths whose traffic is not knowable.** The column is left empty for
  `torch.compile` and bitsandbytes on purpose: Guessing those byte counts is exactly how a benchmark
  ends up reporting more bandwidth than the hardware has. Profiling them needs `ncu`, not arithmetic.
- **Not a comparison across quantization schemes.** The int4 baseline is asymmetric group-wise int4;
  bitsandbytes is NF4. Different formats, different quality; only their speed is compared.
- **Not multi-GPU, not Hopper/Blackwell.** No TMA, no FP8, no int4 tensor-core path — the toolchain
  here does not expose one.
- **Not the last word.** This shows a fused W4A16 GEMM cannot reach the roofline *via this
  formulation in Triton 3.2 on sm_86*. It says nothing about Marlin-style CUDA kernels, which is
  precisely where the next attempt would go.

## Reproduce

```bash
/opt/venv-ml/bin/python baselines.py     # phase 1: roofline target + baselines
/opt/venv-ml/bin/python w4a16_gemm.py    # correctness gate (16 configs, before any timing)
/opt/venv-ml/bin/python final_table.py   # phase 2: best-of-5 interleaved head-to-head
/opt/venv-ml/bin/python diagnose.py      # the isolation experiment: A dequant, B dot, C fused
```

Generated outputs: `baselines.md`, `v3_results.md`, `sweep_results.md`, `final_table.md`, and the
matching `.json` files with the raw numbers. The scripts print their own byte accounting per path,
so a wrong number shows up as a wrong accounting rather than a surprising speedup.
