# What changes Krea 2 sampling time?

This comparison isolates [ComfyUI #18014](https://github.com/Comfy-Org/ComfyUI/pull/18014) and [Comfy Kitchen #372](https://github.com/Comfy-Org/comfy-kitchen/pull/372) on one GeForce RTX 5090. It uses standard ComfyUI nodes. The standalone accelerator in this repository was absent.

## 1920×2560 with the INT8 ConvRot checkpoint

Each cell is the median of 16 warm KSampler calls in four fresh processes. All four variants ran with the same prompt, FP16 UNet, FP16 accumulation, SageAttention, eight Euler steps, CFG 1 and batch size one. Timing stops before VAE decode.

| CUDA Graphs | A · Both upstream | B · ComfyUI PR | D · Kitchen PR | C · Both PRs | D → C |
| --- | ---: | ---: | ---: | ---: | ---: |
| On | 12.950 s | 12.873 s | 12.936 s | **11.908 s** | 7.9% less time |
| Off | 14.856 s | 14.782 s | 14.462 s | **13.709 s** | 5.2% less time |

**How to read the comparison**

- **A → B** changes ComfyUI with the same upstream Kitchen binary. This measures text reuse and modulation without the new CUDA operation.
- **D → C** changes ComfyUI with the same proposed Kitchen binary. Only the revised ComfyUI calls the new operation. This is the comparison to use when reviewing the ComfyUI patch with its optional dependency present.
- **B → C** changes Kitchen with exactly the same ComfyUI code. **A → D** checks whether simply changing the installed library affects unmodified ComfyUI.

With the optional operation available, the ComfyUI PR saved 1.028 s with CUDA Graphs and 0.753 s without them. The larger change came from calling the new operation. Compare B and C to see its contribution.

### How much did runs vary?

The table below gives the smallest and largest difference between paired process medians, in seconds, across four blocks. Each block contains all four variants. Positive values mean the second variant saved time. The ranges show repeatability on one machine.

| CUDA Graphs | A → B | B → C | D → C | A → C |
| --- | ---: | ---: | ---: | ---: |
| On | −2.525 to +0.645 | +0.938 to +1.744 | −0.791 to +1.067 | −0.782 to +1.583 |
| Off | −0.786 to +1.362 | −0.138 to +1.834 | −0.054 to +1.367 | +0.843 to +1.391 |

With Kitchen #372, C was faster than D in 6 of the eight blocks. With Kitchen main, B was faster than A in 5 of eight. The longest individual call took 15.665 s. All measured calls are included.

The desktop remained in use. The launcher checked ComfyUI's queue and sampled total GPU utilization before each process. It did not track other applications or video decoding during each sample. Differences under one percent are smaller than the observed run-to-run variation. None of the shifts in timing can be attributed to a specific application from these logs.

<details>
<summary>Process medians in block order</summary>

| CUDA Graphs | Block | Order | A (s) | B (s) | D (s) | C (s) | D − C (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| On | 1 | ABDC | 13.491 | 12.846 | 12.916 | 11.908 | +1.007 |
| On | 2 | BCAD | 12.951 | 12.865 | 12.941 | 11.911 | +1.031 |
| On | 3 | CDBA | 12.948 | 12.878 | 12.946 | 11.880 | +1.067 |
| On | 4 | DACB | 12.951 | 15.477 | 12.942 | 13.733 | −0.791 |
| Off | 1 | DACB | 15.100 | 15.132 | 15.076 | 13.709 | +1.367 |
| Off | 2 | CDBA | 14.910 | 14.850 | 15.105 | 14.067 | +1.037 |
| Off | 3 | BCAD | 12.924 | 13.709 | 12.884 | 11.875 | +1.009 |
| Off | 4 | ABDC | 14.163 | 12.801 | 12.885 | 12.939 | −0.054 |

All four processes in each block used the same CUDA Graph setting. A positive D − C means the PR took less time. The machine was also driving a Windows desktop. Timings shifted during the series. These runs measure the patch within each setting and cannot isolate the effect of turning CUDA Graphs on or off.

</details>

## Other samplers, precision and defaults

Both sides of every row use the **same Kitchen binary**. The first two rows use released Kitchen 0.2.43 and the default ComfyUI launch settings. Both selected BF16 and PyTorch attention. The remaining rows use the build from Kitchen #372 and FP16 execution. CUDA Graphs were off in this table.

| Case | Size | Sampler | Attention | Master | PR | Latent + RGB |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Released Kitchen, BF16 | 1920×2560 | Euler × 8 | PyTorch | 19.137 s | 19.781 s | 8/8 |
| Released Kitchen, BF16, short text | 1024×1024 | Euler × 8 | PyTorch | 2.317 s | 2.289 s | 8/8 |
| INT8 ConvRot, CFG 2 | 768×768 | Euler × 4 | Sage | 1.618 s | 1.536 s | 2/2 |
| INT8 ConvRot | 1024×768 | Heun × 4 | Sage | 1.661 s | 1.482 s | 8/8 |
| INT8 ConvRot | 1024×768 | DPM++ 2M × 6 | Sage | 1.446 s | 1.285 s | 8/8 |
| FP8 scaled | 1024×1536 | Euler × 8 | Sage | 5.192 s | 4.744 s | 8/8 |
| FP8 scaled | 2048×2048 | Euler × 8 | PyTorch | 20.359 s | 19.419 s | 8/8 |

At CFG 2, ComfyUI combined the positive and negative branches into one batch. The control and PR both ran text fusion four times. No prepared text was used. In single-branch inference, text fusion ran once on the PR. The Heun case has four scheduler steps and seven model evaluations.

### What happens with default settings?

The default BF16 path did not call the FP16 kernel. In the first two pairs, both versions went from about 20.7 s to 17.8 s. Their process medians differed by 21 ms in one direction and 7 ms in the other. Pooling the two timing regimes produces a much larger difference. **No consistent speedup on BF16.** Each version was faster in three of six process pairs. The median paired difference was under 1 ms. Pooling all 24 calls per version gave 19.682 → 19.093 s.

<details>
<summary>All six BF16 process pairs at 1920×2560</summary>

E is upstream ComfyUI. F is the ComfyUI PR. Both use released Kitchen 0.2.43. Pairs 1–2 are the original full-size row above. After observing the timing change, I ran four additional pairs in a fixed order. Each process measured seeds 101–104. A positive value means the PR took less time. In pair 3 the GPU load check delayed the second process by about three minutes. Both measurements are included.

| Pair | Order | Upstream (s) | PR (s) | Time saved (s) |
| ---: | --- | ---: | ---: | ---: |
| 1 | EF | 20.677 | 20.697 | −0.021 |
| 2 | FE | 17.764 | 17.758 | +0.007 |
| 3 | FE | 19.914 | 23.834 | −3.920 |
| 4 | EF | 19.629 | 19.559 | +0.071 |
| 5 | EF | 18.891 | 18.896 | −0.005 |
| 6 | FE | 19.721 | 18.257 | +1.464 |

[Additional measurements and paired summary](ksampler-default-repeat.json)

</details>

## Pixel and dispatch checks

All **130 paired measurements** with a fixed Kitchen binary matched both the raw latent bytes and the 8-bit RGB pixels. This counts 260 timed samples from 66 processes. The 132 warm-ups are excluded. The four large variants also matched across both CUDA Graph settings.

- The timer uses wall time with CUDA synchronization before and after the standard KSampler node. VAE decode follows the timer. The verifier hashes contiguous latent bytes and the decoded RGB image after clipping and truncating to 8 bits per channel. There is no PNG step.
- Only the first excluded warm-up instruments backend calls. With CUDA Graphs, each large probe recorded 28 captures and 196 replays. In C, Python observed 236 native RMSNorm calls during the graph-enabled probe and 908 with graphs off. Graph replays bypass the Python counters.
- The main comparison uses the [ComfyUI base](https://github.com/Comfy-Org/ComfyUI/commit/6e6edc6617abd25c22ee730eee65404aa7dd7236), [ComfyUI candidate](https://github.com/Comfy-Org/ComfyUI/commit/67644898f9b0171df38c709717f71d9b4fafd833), [Kitchen base](https://github.com/Comfy-Org/comfy-kitchen/commit/88e7d9d6681723cc962a662be08fdf5b956c4d8e) and [Kitchen candidate](https://github.com/Comfy-Org/comfy-kitchen/commit/a0cde97685fdb9691d0c5217634eb0f6fd01c1da). Both CUDA extensions were built locally with NVCC 13.0.88 for SM120. The report records module hashes.
- [Main data](ksampler-graphs.json) and [additional cases](ksampler-scope.json) include per-process times in seed order, warm-up times, model hashes, dispatch counts and per-seed output hashes. The [checks](../tests/test_ksampler.py) recompute medians and verify pairings. The [RMSNorm measurements](benchmarks.md) cover memory use and kernel latency separately.

## Measurement design

Windows, driver 621.14, Python 3.13.14, PyTorch 2.14.1+cu130, comfy-aimdo 0.6.2, dynamic VRAM and `cudaMallocAsync`. No LoRAs or previews. The FP16 profile disables Kitchen Triton. The Sage rows use SageAttention 2.2.0. Sampling uses the simple schedule throughout.

The [bicycle bell prompt](../examples/bicycle-bell-api.json) produced 478 tokens. The short case uses 19 tokens. In each process, seeds 301 and 302 warm up the model. Measured seeds are 101 through 104, except for the CFG 2 check with 101 and 102. A repeated seed is a repeated timing observation, not an additional distinct image.

The four blocks with graphs enabled run in the order `ABDC · BCAD · CDBA · DACB`. Without graphs, the order is `DACB · CDBA · BCAD · ABDC`. Within each mode, every variant occupies each position once and follows every other variant once within a block. Other four-process cases alternate which variant goes first in the two pairs. All medians pool the measured times for one variant and one setting.

Across the measured runs the model compiler reported zero allocation breaks. The comparison covers one GPU, driver and software configuration. It does not establish bitwise agreement across different GPUs or versions of PyTorch.

### Earlier runs

[First series](ksampler-initial.json) and [intermediate series](ksampler-intermediate.json) preserve preceding revisions and timings. In the first series the same C configuration measured 11.989 s, then 13.389 s with graphs in a later block. In the intermediate series, CPU testing overlapped part of the run and the compiler reported two allocation breaks with graphs off. The two slow observations remain in that dataset. Its short-prompt rows repeat the original four processes. These earlier runs are excluded from the tables above.

## Check conditioning on CPU

[The CPU comparison](../benchmarks/check_conditioning.py) loads the original and revised Krea model classes side by side in the same ComfyUI runtime. It compares small models with identical synthetic weights. It alternates text embeddings, batches two branches, changes reference-image handling and installs temporary hooks before and after cache creation. It checks outputs at zero tolerance in FP32, BF16 and FP16 with 3, 19 and 478 text tokens.

With the ComfyUI dependencies installed, run the following command from the benchmark repository. No checkpoints or GPU are needed.

```sh
python benchmarks/check_conditioning.py --master "$MASTER" --pr "$PR"
```

The [manual workflow](../.github/workflows/ci.yml) verifies checkout identities, runs the comparison and focused tests on CPU, and compiles the new CUDA source for six Linux targets. The GPU measurements above were run separately on the RTX 5090.

## Reproduce the GPU measurements

Use the model files listed in the [report](ksampler-graphs.json) under a common ComfyUI models directory. Supply the two ComfyUI source directories and the parent directories of the two built `comfy_kitchen` packages. An installed Kitchen package can be used by omitting `--kitchen`. Checkpoints, model weights and CUDA builds stay local. The runner reads the text, CLIP and VAE inputs from the example. It selects the diffusion checkpoint and sampler settings from the chosen case.

```sh
python benchmarks/ksampler.py --source "$MASTER" --kitchen "$KITCHEN" --models "$MODELS" --graphs --out A
python benchmarks/ksampler.py --source "$PR" --kitchen "$KITCHEN" --models "$MODELS" --graphs --require-pr --out B
python benchmarks/ksampler.py --source "$MASTER" --kitchen "$KITCHEN_PR" --models "$MODELS" --graphs --require-native --out D
python benchmarks/ksampler.py --source "$PR" --kitchen "$KITCHEN_PR" --models "$MODELS" --graphs --require-pr --require-native --out C
python benchmarks/compare_ksampler.py A/result.json B/result.json
python benchmarks/compare_ksampler.py D/result.json C/result.json
python benchmarks/compare_ksampler.py B/result.json C/result.json --allow-kitchen-change
```

Repeat with new output directories in the block orders above. Omit `--graphs` in every command for the plain FP16 case. The comparator rejects mismatched seeds, settings or outputs. Comparing different Kitchen binaries requires `--allow-kitchen-change`.

For the released wheel, use A and B with the same installed release and replace `--graphs` with `--stock`. Add `--case convrot-short` for the short prompt. For other rows, use D and C with the patched Kitchen binary and replace `--graphs` on both sides.

| Case | Arguments |
| --- | --- |
| Combined CFG | `--case convrot-cfg --seeds 101,102` |
| Heun | `--case convrot-heun` |
| DPM++ 2M | `--case convrot-dpm` |
| FP8 scaled, portrait | `--case fp8-euler` |
| FP8 scaled, square | `--case fp8-square --pytorch` |

These scripts target the pinned revisions. They call the node methods directly, without running a server. `--check-queue` optionally checks an existing local ComfyUI on port 8188 between samples and stops if other work is pending.
