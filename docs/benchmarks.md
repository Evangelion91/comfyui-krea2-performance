# Benchmark results

The [KSampler comparison](ksampler.md) separates the ComfyUI changes from the Kitchen kernel using matched builds. It also checks the default BF16 path with the released Kitchen wheel.

## FP32-weighted RMSNorm in Comfy Kitchen

[Kitchen #372](https://github.com/Comfy-Org/comfy-kitchen/pull/372) reads FP16 activations directly, reduces and weights each row in FP32, then writes FP16. The reference is `F.rms_norm(x.float(), (x.shape[-1],), weight, 1e-5).to(x.dtype)`. Both layouts below have the same number of elements. The strided input comes from transposing heads and tokens.

| Input | PyTorch → fused, ms | Extra peak allocation, MiB | Bitwise checks |
| --- | ---: | ---: | --- |
| Contiguous `[1,19678,6144]` | 1.752 → 0.336 | 924.1 → 230.6 | Direct call and both graph replays passed |
| Strided `[1,48,19678,128]` | 2.242 → 0.338 | 1389.6 → 230.6 | Direct call and both graph replays passed |

These are per-operation measurements on a GeForce RTX 5090, Windows, PyTorch 2.14.1+cu130 and the native PyTorch allocator. Peak allocation is the increase in `torch.cuda.max_memory_allocated()` over live inputs, including the output. Whole-workflow memory savings depend on which operation sets the peak.

The [probe](../benchmarks/rmsnorm.py) asserts CUDA dispatch, warms both paths, then times six batches per path with CUDA events (ABBA × 3, ten calls per batch). It compares FP16 bit patterns against PyTorch and changes the input before each CUDA Graph replay. The table shows the [alignment-checked revision](rmsnorm-372-alignment.json). [Earlier runs](rmsnorm-372.json) used the same native binary and a different Python dispatch check. Timings varied across sessions. Allocations and bitwise results were stable on these aligned inputs.

**Why alignment matters.** A contiguous FP32 slice can begin four bytes after the start of a vector. [PyTorch's CUDA implementation](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L1162-L1198) checks the weight address when choosing a reduction. Keeping the same values but shifting the storage by 1, 2 or 3 FP32 elements changed 27 output elements at width 128 and 94 at width 6144 in this probe. The previous dispatch disagreed with PyTorch at those positions. The revised dispatch uses PyTorch for misaligned weights and keeps CUDA at offsets 0 and 4.

The [layout check](../benchmarks/rmsnorm_layouts.py) covers that controlled comparison and 132 cases spanning strides, offsets, magnitudes, epsilon and dtype. The revised operation matched every output bit in 72 CUDA cases and 60 fallbacks. [Per-case results and the before/after comparison](rmsnorm-372-alignment.json)

**Why epsilon matters.** Fast math can flush a subnormal FP32 epsilon to zero. On all-zero rows that produced NaNs at both widths for ε = 2⁻¹⁴⁹ and 2⁻¹²⁷. The dispatcher now sends these calls to PyTorch. The separate 16-case check matched the reference bit for bit, including the boundary at 2⁻¹²⁶ and the standard 1e-5. The latter two still used CUDA.

To reproduce, use [Kitchen #372 at a0cde97](https://github.com/Comfy-Org/comfy-kitchen/commit/a0cde97685fdb9691d0c5217634eb0f6fd01c1da) built for SM120. Run from this repository with the built package installed, or add `--kitchen PATH` for the directory containing the built `comfy_kitchen` package. These checks need no model weights or ComfyUI server.

```sh
python benchmarks/rmsnorm.py --output rmsnorm.json
python benchmarks/rmsnorm_layouts.py --output layouts.json
```

## Earlier upstream KSampler comparison

[ComfyUI #18014](https://github.com/Comfy-Org/ComfyUI/pull/18014) and [Comfy Kitchen #372](https://github.com/Comfy-Org/comfy-kitchen/pull/372) contain the shared RMSNorm and Krea text-reuse work. Six same-seed configurations compared clean upstream with the revised code. Decoded RGB matched on 14 of 14 pairs. The largest INT8 ConvRot case (1920×2560, eight Euler steps, RTX 5090) measured 13.005 → 12.304 s for KSampler. A repeat on the published commit measured 12.508 s. Both used the proposed Kitchen kernel. With released Kitchen 0.2.42 on both sides, the same case measured 13.782 → 13.555 s. These timings exclude VAE and encoding. [Per-seed times, RGB hashes, dispatch counts and software revisions](ksampler-pr18014.json)

## Earlier full-request benchmarks

The following local series used one GeForce RTX 5090 (32 GB), Windows 11 Pro, driver 621.14, 1920×2560, batch 1 and eight Euler steps. The checkpoint was the Comfy-Org Krea 2 Turbo FP8 scaled release. Machine-readable data includes each measured frame, dispatch counts for the packaged binary, and hardware-counter coverage for the research series. [Per-frame data](benchmark-data.json) · [Experiment matrix in Russian](experiments.ru.md)

## Packaged build

The ordinary timing series covered POST `/prompt` through ComfyUI's WebSocket `execution_success` after PNG save. The benchmark then retrieved the PNG, decoded it as RGB, and compared SHA-256 per paired seed and repeat. This retrieval and validation were outside the timing window. Each mode ran in its own server process with identical flags. The accelerator mode included the optional fast VAE-to-PNG path. Both modes used the same FP16 compute and accumulation and stock SageAttention launch flags.

| Workload | Stock frames (s) | Accelerated frames (s) | Median change | Decoded RGB |
| --- | --- | --- | --- | --- |
| Two LoRA, 3 warm-ups per mode | 20.778 / 22.220 / 22.301 / 21.425 | 14.985 / 14.979 / 15.005 / 15.118 | 21.822 → 14.995 s (31.3%) | 4/4 paired matches |
| Bicycle bell, 2 warm-ups per mode | 21.614 / 21.629 | 14.972 / 14.947 | 21.622 → 14.959 s (30.8%) | 2/2 paired matches |

The two-LoRA series ran stock first. The bicycle bell ran acceleration first. Each accelerated frame registered 224 QKV, 224 FC1, 224 Sage and 672 tuned FP16 calls. The packed FC1 retained the E4M3 weight codes and FP16 reference output rounding. The additional generic MXFP8 projection dispatcher registered zero calls for these graphs. The public bicycle-bell graph has no LoRA dependency. [API workflow](../examples/bicycle-bell-api.json)

## Research build

The earlier research build already had several optimizations in its control. Its final pair added fused Q preparation and direct E4M3 input to the fused FC1 kernel. The two-LoRA test graph and RGB reference were the same across the packaged and research runs. The packaged build reproduced the research reference hashes for both seeds. Performance results below refer to the original research runtime.

| Series | Research control | Fused Q and FC1 input | Decoded RGB |
| --- | ---: | ---: | --- |
| Request to saved PNG, ordinary series | 12.806 s | **12.543 s** | 8/8 measured frames matched the reference |
| Request to saved PNG, NVML GPM series | 12.758 s | 12.520 s | 8/8 measured frames matched the reference |
| Tensor Active, full request | 73.50% | **74.87%** | Same NVML GPM series |
| Tensor Active, sampler window | 76.42% | **77.46%** | Same NVML GPM series |

Times are medians of four measured frames per mode. The hardware percentages are means of per-frame interval averages. The driver reported `NVML_GPM_METRIC_ANY_TENSOR_UTIL`, sampled roughly every 150 ms. The full window includes end-to-end request time. The sampler window covers the model's eight sampling steps. [NVIDIA NVML GPM metrics](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlGpmEnums.html)

The target was 10 s and 95% Tensor Active at 1920×2560 with exact RGB. The remaining gap was 2.54 s and 20.13 percentage points. A later research run gave a 12.456 s exact median and encountered GPU timeouts in two instrumented attempts. Sparse and lower-precision experiments sometimes came in under 10 s and changed decoded pixels. [Experiment matrix](experiments.ru.md)

## External reference at 2048×2048

| GPU and pipeline | Time | Measurement |
| --- | ---: | --- |
| RTX 5090, earlier local research build | 11.71 s | Median of four warm requests through PNG, with two LoRA |
| RTX 5090, Sogni Labs | 18.9 s | GPU render time, one warm render at 2048×2048 |
| RTX PRO 6000 Blackwell Server Edition, public ComfyUI benchmark | 13.74 s | Median of ten warm FP8 scaled renders |

All three used eight steps. The graphs, runtimes, and timing boundaries differ. A same-graph 1920×2560 comparison on RTX PRO 6000 remains unmeasured. [Sogni test method](https://blog.sogni.ai/blogs/flux-3-image-klein-vs-turbo-models/#how-we-tested) · [Public RTX PRO 6000 benchmark](https://www.reddit.com/r/StableDiffusion/comments/1uva117/krea_2_turbo_comfyui_speed_benchmark_8_model/)
