# pam-da3mv — kernel benchmarks

RTX 5070 Ti (sm_120), CUDA 12.8. Kernel numbers are the best of 20 runs (`da3mv_kbench`); end-to-end numbers were taken while the PAM live and replay servers were using the same GPU.

## Kernels (DA3-LARGE shapes, K = 8 views, 504 × 378)

| Op | Shape | Time | Throughput |
|---|---|---|---|
| GEMM qkv | 7784 × 3072 × 1024 | 0.83 ms | 59 TFLOPS |
| GEMM fc1 (+ GELU) | 7784 × 4096 × 1024 | 1.11 ms | 59 TFLOPS |
| GEMM fc2 (+ LayerScale residual) | 7784 × 1024 × 4096 | 0.88 ms | 74 TFLOPS |
| GEMM proj | 7784 × 1024 × 1024 | 0.29 ms | 57 TFLOPS |
| conv 3×3 refine | 108 × 144, 256 → 256 | 0.34 ms | 54 TFLOPS |
| conv 3×3 output_conv1 | 216 × 288, 256 → 128 | 0.59 ms | 62 TFLOPS |
| conv 3×3 output_conv2 | 378 × 504, 128 → 32 | 0.37 ms | 38 TFLOPS |
| flash attention, all views | 1 × 16 heads × 7784 tokens | 3.3 ms | 75 TFLOPS |
| flash attention, per view | 8 × 16 heads × 973 tokens | 0.47 ms | 66 TFLOPS |

## Changes (before → after)

| Change | Before | After |
|---|---|---|
| Flash attention: WMMA with scores / O in shared memory → FA2-style `mma.sync` (Q, S, P, O in registers, `ldmatrix.trans` for V, cp.async double buffer) | 29 TFLOPS (7784 tokens), 22 TFLOPS (973) | 79 TFLOPS, 67 TFLOPS |
| GEMM: cuBLAS + separate bias / residual kernels → own `mma.sync` 128 × 128 × 32, 4-stage cp.async, bias · GELU · ReLU · LayerScale-residual · add epilogues | 5 views 159 ms (cuBLAS + cuDNN, no graph) | 57–74 TFLOPS; no cuBLAS / cuDNN in the binary |
| GEMM loader: per-chunk address math → per-row precomputed pointers, conv as template (implicit GEMM) | — | same throughput, conv path without runtime branch |
| Narrow-N tile (BN = 32 / 64) for output_conv2 / tiny heads | 0.89 ms (16 TFLOPS) | 0.37 ms (38 TFLOPS) |
| DualDPT UV position embedding: per-element sin/cos kernel → precomputed fp16 table added in the GEMM / resize epilogue | 5 kernels / view | 0 kernels |
| Whole network → one CUDA graph per K; keyframes preprocessed once into a device ring buffer | 704 kernel / copy launches per batch (LARGE, K = 8) | 3 + K host calls per batch (one graph launch) |
| Streaming: cache per-view tokens of keyframes (blocks before `alt_start`), encode only the current frame, DPT head only for the current frame | batch best K = 4 83 ms, K = 8 170 ms | step best K = 4 53 ms (−37 %), K = 8 129 ms (−24 %); bit-identical depth |
