# Krea 2 Performance for ComfyUI

[![CI](https://github.com/Evangelion91/comfyui-krea2-performance/actions/workflows/ci.yml/badge.svg)](https://github.com/Evangelion91/comfyui-krea2-performance/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Evangelion91/comfyui-krea2-performance?include_prereleases)](https://github.com/Evangelion91/comfyui-krea2-performance/releases)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)

An opt-in ComfyUI accelerator for **Krea 2 Turbo FP8 scaled on GeForce RTX 5090**. It fuses work around the dense transformer, uses shape-tuned CUDA kernels, and provides a benchmark that checks decoded pixels against stock ComfyUI.

For the upstream changes in [ComfyUI #18014](https://github.com/Comfy-Org/ComfyUI/pull/18014) and [Comfy Kitchen #372](https://github.com/Comfy-Org/comfy-kitchen/pull/372), see the [KSampler comparison with and without CUDA Graphs](docs/ksampler.md). It uses the official INT8 ConvRot checkpoint and runs independently of this plug-in.

## Results on RTX 5090

| Configuration | Control | Accelerator | RGB check |
| --- | ---: | ---: | --- |
| Packaged plug-in, 1920×2560, 8 steps, 2 LoRA | 21.82 s | **15.00 s** | 4/4 paired RGB matches |
| Packaged plug-in, 1920×2560, 8 steps, public example | 21.62 s | **14.96 s** | 2/2 paired RGB matches |
| Earlier research build, same resolution and step count | 12.81 s | **12.54 s** | 8/8 measured RGB matches to the research reference |

The packaged build cut the paired median by **31%**. Timings cover a warm request through VAE decode and the saved PNG. The research build reached **74.87% Tensor Active** across the request and **77.46%** during sampling in a separate run. Each row uses its own control. [Benchmark protocol and per-frame data](docs/benchmarks.md) · [136-experiment matrix in Russian](docs/experiments.ru.md)

## Supported profile

| Component | Validated configuration |
| --- | --- |
| Platform | Windows x64, RTX 5090 (SM120), NVIDIA driver 621.14 |
| ComfyUI | 0.44.0 at commit `63e5bf594339f676b4b15e072529873e3448409e` |
| Runtime | Python 3.13.14, PyTorch 2.14.1+cu130, comfy-kitchen 0.2.41, comfy-aimdo 0.6.0, triton-windows 3.9.0.post30, SageAttention 2.2.0 for CUDA 13 |
| Checkpoint | `krea2_turbo_fp8_scaled.safetensors` with FP16 compute |
| Sample | Batch 1, text to image, Euler / simple, 8 steps, CFG 1, denoise 1 |
| Shapes | Validated release at 1920×2560. The dispatcher also recognizes 2048×2048. Both use 478 conditioning tokens after ComfyUI strips its template prefix. |

The launch preset is intended for a dedicated Krea 2 ComfyUI instance. The sampler uses stock ComfyUI for unsupported shapes and spends the first eligible request warming the model. Packed MLP weights use roughly 5.25 GiB of additional VRAM. The reference workstation has a 32 GB GPU.

## Install on Windows

Use a CUDA-enabled ComfyUI installation with a matching SageAttention wheel and Triton. The reference wheel is `sageattention-2.2.0+cu130torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl`. It targets the CUDA 13 PyTorch family. [ComfyUI revision](https://github.com/Comfy-Org/ComfyUI/tree/63e5bf594339f676b4b15e072529873e3448409e) · [SageAttention Windows wheel release](https://github.com/woct0rdho/SageAttention/releases/tag/v2.2.0-windows.post6) · [Triton for Windows](https://github.com/woct0rdho/triton-windows)

Install Visual Studio 2022 Build Tools with the C++ x64 workload and CUDA Toolkit 13.0. From the ComfyUI directory, set `$ComfyPython` to the path of its Python executable.

```powershell
$ComfyPython = (Resolve-Path '..\python_embeded\python.exe').Path
git clone --branch v0.1.0 https://github.com/Evangelion91/comfyui-krea2-performance.git custom_nodes/comfyui-krea2-performance
& .\custom_nodes\comfyui-krea2-performance\scripts\build.ps1 -Python $ComfyPython
```

The build uses `CUDA_PATH`. Set it to Toolkit 13.0 or pass `-CudaRoot` explicitly. The script checks the SHA-256 of the pinned NVIDIA cuBLASLt 13.8.0.4 SDK archive and extracted library. Pass `-CublasArchive` with the same archive for an offline build. [NVIDIA CUDA redistributables manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.3.json)

Download the following checkpoint files into this ComfyUI installation. The weights have their own terms. [Krea 2 model card and terms](https://huggingface.co/Comfy-Org/Krea-2)

| Directory under `models/` | File |
| --- | --- |
| `diffusion_models/` | [krea2_turbo_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Krea-2/blob/588feaf955b08b9ac4723eeb751752ab045dba71/diffusion_models/krea2_turbo_fp8_scaled.safetensors) |
| `text_encoders/` | [qwen3vl_4b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Krea-2/blob/588feaf955b08b9ac4723eeb751752ab045dba71/text_encoders/qwen3vl_4b_fp8_scaled.safetensors) |
| `vae/` | [qwen_image_vae.safetensors](https://huggingface.co/Comfy-Org/Krea-2/blob/588feaf955b08b9ac4723eeb751752ab045dba71/vae/qwen_image_vae.safetensors) |

## Run and verify

From the ComfyUI directory, launch with the same flags in both benchmark modes. Run the benchmark in another terminal. Confirm the ComfyUI queue is idle before each series.

```powershell
$env:KREA2_ACCEL = '1'
$env:KREA2_ACCEL_FAST_IO = '1'
& $ComfyPython main.py --listen 127.0.0.1 --port 8188 --cache-classic --disable-xformers --preview-method none --fp16-unet --use-sage-attention --fast fp16_accumulation
```

`KREA2_ACCEL_FAST_IO` is optional. It moves RGB conversion to the GPU and uses a lossless uncompressed PNG for supported stock VAE → SaveImage graphs. Set it to `0` for graphs that expect stock VAE output placement or compressed PNG files.

From the plug-in directory, install the small benchmark dependencies. For the baseline, first start ComfyUI with both environment variables set to `0`. Restart with both set to `1` before running the second command.

```powershell
python -m pip install -r benchmarks/requirements.txt
New-Item -ItemType Directory -Path results -Force
```

```powershell
python benchmarks/benchmark.py --workflow examples/bicycle-bell-api.json --seeds 101 102 --warmups 3 --repeats 2 --label baseline --output results/baseline.json
```

```powershell
python benchmarks/benchmark.py --workflow examples/bicycle-bell-api.json --seeds 101 102 --warmups 3 --repeats 2 --label optimized --output results/optimized.json --against results/baseline.json --require-backend
```

The example is an API workflow with a public still-life prompt. The benchmark alternates seeds, detects cached sample requests, verifies dispatch counters, and fails if paired decoded RGB hashes disagree. Answering `GET /krea2-accel/stats` with a higher `samples` count and positive `qkv`, `fc1`, `sage`, and `fp16` counts confirms that the targeted paths ran.

## Implementation

- Fused E4M3 QKV and SwiGLU gate/up projections preserve the reference rounding and use the packed weights across requests.
- The dense Sage path keeps 12 native K/V heads, fuses Q preparation, and uses a double-buffered CUDA load with fused output layout conversion.
- Shape-tuned cuBLASLt and exact RMSNorm/scale/residual operations replace local hot spots. Text projections are reused when conditioning is unchanged.

The shape checks depend on internal ComfyUI APIs. Ports to another checkpoint, shape, or ComfyUI revision should include a paired render and kernel-dispatch check. [Contributing](CONTRIBUTING.md)

Original project code is GPL-3.0-only. Vendored SageAttention and FlashInfer portions retain their Apache-2.0 notices. [License](LICENSE) · [Third-party notices](NOTICE.md)
