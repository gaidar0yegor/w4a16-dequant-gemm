roofline: copy bandwidth **409.4 GB/s** measured; weights fp16 33.6 MB vs int4 packed 8.4 MB → fused-int4 target at M=1 is ~22 µs

| M | path | ms | GB/s | % of measured bw | x vs dequant+cuBLAS |
|---:|---|---:|---:|---:|---:|
| 1 | dequant_then_linear | 1.9067 | 44.3 | 10.8 | 1.0 |
| 1 | torch_compile_dequant_linear | 0.2152 | — | — | 8.86 |
| 1 | fp16_linear_unquantized | 0.0844 | 397.3 | 97.0 | 22.59 |
| 1 | dequant_only | 1.8116 | 28.1 | 6.9 | 1.05 |
| 1 | bnb_nf4_matmul_4bit | 0.0958 | 87.6 | — | 19.9 |
| 1 | bnb_nf4_gemv_4bit | 0.0873 | 96.1 | — | 21.84 |
| 16 | dequant_then_linear | 1.9072 | 44.3 | 10.8 | 1.0 |
| 16 | torch_compile_dequant_linear | 0.2216 | — | — | 8.61 |
| 16 | fp16_linear_unquantized | 0.0908 | 369.5 | 90.3 | 21.0 |
| 16 | dequant_only | 1.8108 | 28.1 | 6.9 | 1.05 |
| 16 | bnb_nf4_matmul_4bit | 0.2063 | 40.7 | — | 9.24 |
| 128 | dequant_then_linear | 1.96 | 43.1 | 10.5 | 1.0 |
| 128 | torch_compile_dequant_linear | 0.2733 | — | — | 7.17 |
| 128 | fp16_linear_unquantized | 0.1462 | 229.6 | 56.1 | 13.41 |
| 128 | dequant_only | 1.8129 | 28.1 | 6.9 | 1.08 |
| 128 | bnb_nf4_matmul_4bit | 0.2634 | 31.8 | — | 7.44 |
