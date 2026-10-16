best of 5 interleaved rounds; measured copy bandwidth **409.3 GB/s**

| M | path | ms | GB/s | % of measured bw | vs fused int4 |
|---:|---|---:|---:|---:|---:|
| 1 | fp16 cuBLAS (unquantized) | 0.0843 | 398.0 | 97.2 | 1.12 |
| 1 | fused_int4_kernel (v1) | 0.0946 | 94.4 | 23.1 | 1.0 |
| 1 | bitsandbytes NF4 gemv_4bit | 0.0952 | ~352.6 | — | 0.99 |
| 1 | bitsandbytes NF4 matmul_4bit | 0.1019 | ~329.4 | — | 0.93 |
| 1 | torch.compile (dequant+GEMM) | 0.2127 | ~239.1 | — | 0.44 |
| 1 | naive dequant -> cuBLAS | 2.266 | ~22.4 | — | 0.04 |
| 16 | fp16 cuBLAS (unquantized) | 0.0909 | 369.1 | 90.2 | 1.08 |
| 16 | bitsandbytes NF4 gemv_4bit | 0.0938 | ~357.5 | — | 1.05 |
| 16 | fused_int4_kernel (v1) | 0.0983 | 93.4 | 22.8 | 1.0 |
| 16 | bitsandbytes NF4 matmul_4bit | 0.2073 | ~161.9 | — | 0.47 |
| 16 | torch.compile (dequant+GEMM) | 0.2191 | ~232.1 | — | 0.45 |
| 16 | naive dequant -> cuBLAS | 2.2742 | ~22.4 | — | 0.04 |

`~` marks a figure computed against an *assumed* byte count: NF4 stores fp16 block scales
on top of the nibbles, and Inductor may or may not materialise the dequantized weight. Those
transfers are not knowable from outside the process, so they are marked rather than claimed.
