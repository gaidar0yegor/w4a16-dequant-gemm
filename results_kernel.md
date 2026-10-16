measured copy bandwidth **409.4 GB/s**

| M | path | ms | GB/s | % of measured bw | vs fp16 cuBLAS | vs bnb gemv |
|---:|---|---:|---:|---:|---:|---:|
| 1 | fused_int4_kernel BM=16 BN=64 BK=128 | 0.1038 | 86.1 | 21.0 | 0.81 | 0.86 |
| 1 | fused_int4_kernel BM=16 BN=128 BK=128 | 0.1419 | 62.9 | 15.4 | 0.59 | 0.63 |
| 1 | fused_int4_kernel BM=32 BN=128 BK=128 | 0.1674 | 53.3 | 13.0 | 0.5 | 0.53 |
| 1 | fused_int4_kernel BM=64 BN=128 BK=128 | 0.2467 | 36.2 | 8.8 | 0.34 | 0.36 |
| 1 | fused_int4_kernel BM=128 BN=128 BK=128 | — | — | — | — | (OutOfResources: out of resource: sha) |
| 1 | fp16_cublas_unquantized | 0.0844 | 397.3 | 97.0 | 1.0 | 1.05 |
| 1 | naive_dequant_then_cublas | 0.0851 | 597.4 | 145.9 | 0.99 | 1.04 |
| 1 | torch_compile_dequant_linear | 0.0855 | — | — | 0.99 | 1.04 |
| 1 | bnb_nf4_matmul_4bit | 0.104 | 80.6 | — | 0.81 | 0.85 |
| 1 | bnb_nf4_gemv_4bit | 0.0888 | 94.5 | — | 0.95 | 1.0 |
| 16 | fused_int4_kernel BM=16 BN=64 BK=128 | 0.1085 | 84.6 | 20.7 | 0.87 | — |
| 16 | fused_int4_kernel BM=16 BN=128 BK=128 | 0.1422 | 64.5 | 15.8 | 0.67 | — |
| 16 | fused_int4_kernel BM=32 BN=128 BK=128 | 0.1848 | 49.7 | 12.1 | 0.51 | — |
| 16 | fused_int4_kernel BM=64 BN=128 BK=128 | 0.3039 | 30.2 | 7.4 | 0.31 | — |
| 16 | fused_int4_kernel BM=128 BN=128 BK=128 | — | — | — | — | (OutOfResources: out of resource: sha) |
| 16 | fp16_cublas_unquantized | 0.0949 | 353.6 | 86.4 | 1.0 | — |
| 16 | naive_dequant_then_cublas | 0.0949 | 536.1 | 130.9 | 1.0 | — |
| 16 | torch_compile_dequant_linear | 0.0963 | — | — | 0.99 | — |
| 16 | bnb_nf4_matmul_4bit | 0.2079 | 40.4 | — | 0.46 | — |
| 128 | fused_int4_kernel BM=16 BN=64 BK=128 | 0.7135 | 15.4 | 3.8 | 0.2 | — |
| 128 | fused_int4_kernel BM=16 BN=128 BK=128 | 0.9265 | 11.9 | 2.9 | 0.16 | — |
| 128 | fused_int4_kernel BM=32 BN=128 BK=128 | 0.643 | 17.1 | 4.2 | 0.23 | — |
| 128 | fused_int4_kernel BM=64 BN=128 BK=128 | 0.5396 | 20.4 | 5.0 | 0.27 | — |
| 128 | fused_int4_kernel BM=128 BN=128 BK=128 | — | — | — | — | (OutOfResources: out of resource: sha) |
| 128 | fp16_cublas_unquantized | 0.1457 | 230.4 | 56.3 | 1.0 | — |
| 128 | naive_dequant_then_cublas | 0.1461 | 348.1 | 85.0 | 1.0 | — |
| 128 | torch_compile_dequant_linear | 0.1504 | — | — | 0.97 | — |
| 128 | bnb_nf4_matmul_4bit | 0.2659 | 31.5 | — | 0.55 | — |
