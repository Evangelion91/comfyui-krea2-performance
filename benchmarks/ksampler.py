"""Run one arm of the Krea 2 PR comparison in a fresh process, without a server or PNGs."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

WORKFLOW = Path(__file__).resolve().parents[1] / "examples" / "bicycle-bell-api.json"
SHORT_PROMPT = "A red bicycle bell on a workbench in an old repair shop."
WARMUPS = (301, 302)
CASES = {
    # Checkpoint suffix, width, height, steps, CFG, sampler
    "convrot-euler": ("int8_convrot", 1920, 2560, 8, 1.0, "euler"),
    "convrot-short": ("int8_convrot", 1024, 1024, 8, 1.0, "euler"),
    "convrot-cfg": ("int8_convrot", 768, 768, 4, 2.0, "euler"),
    "convrot-heun": ("int8_convrot", 1024, 768, 4, 1.0, "heun"),
    "convrot-dpm": ("int8_convrot", 1024, 768, 6, 1.0, "dpmpp_2m"),
    "fp8-euler": ("fp8_scaled", 1024, 1536, 8, 1.0, "euler"),
    "fp8-square": ("fp8_scaled", 2048, 2048, 8, 1.0, "euler"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ComfyUI source directory")
    parser.add_argument("--kitchen", type=Path, help="Directory containing the built comfy_kitchen package")
    parser.add_argument("--deps", type=Path, help="Optional directory containing comfy_aimdo")
    parser.add_argument("--models", type=Path, required=True, help="ComfyUI models directory")
    parser.add_argument(
        "--workflow", type=Path, default=WORKFLOW, help="Source for text, CLIP and VAE inputs"
    )
    parser.add_argument("--out", type=Path, required=True, help="New directory for this arm")
    parser.add_argument("--case", choices=CASES, default="convrot-euler")
    parser.add_argument("--seeds", default="101,102,103,104")
    parser.add_argument("--stock", action="store_true", help="Use ComfyUI's default precision and attention")
    parser.add_argument("--graphs", action="store_true", help="Enable diffusion_graphs")
    parser.add_argument("--pytorch", action="store_true", help="Use PyTorch attention in the FP16 profile")
    parser.add_argument("--require-pr", action="store_true", help="Expect ComfyUI #18014")
    parser.add_argument("--require-native", action="store_true", help="Expect a CUDA build with Kitchen #372")
    parser.add_argument("--check-queue", action="store_true", help="Yield to other work on localhost:8188")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so dispatch and output checks are active.")
    if args.stock and (args.pytorch or args.graphs):
        parser.error("--stock leaves attention and CUDA Graphs at their defaults")
    try:
        args.seeds = [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("Expected comma-separated integer seeds")
    if len(set(args.seeds)) != len(args.seeds) or set(args.seeds).intersection(WARMUPS):
        parser.error("Use unique seeds and reserve 301 and 302 for warm-ups")
    return args


def check_queue(enabled):
    if not enabled:
        return
    with build_opener(ProxyHandler({})).open("http://127.0.0.1:8188/queue", timeout=2) as response:
        queue = json.load(response)
    if queue.get("queue_running") or queue.get("queue_pending"):
        raise SystemExit("Another local workflow needs the GPU. Dropping this run.")


def setup(args):
    for name in ("source", "kitchen", "deps", "models", "workflow", "out"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    args.out.mkdir(parents=True, exist_ok=False)
    os.chdir(args.source)
    sys.path[:0] = [str(d) for d in (args.source, args.kitchen, args.deps) if d]
    sys.argv = [str(args.source / "main.py")]
    if not args.stock:
        sys.argv += ["--fp16-unet", "--fast", "fp16_accumulation"]
        if args.graphs:
            sys.argv.append("diffusion_graphs")
        sys.argv += [
            "--use-pytorch-cross-attention" if args.pytorch else "--use-sage-attention",
            "--disable-triton-backend",
        ]
    for name in ("input", "output", "temp", "user"):
        directory = args.out / name
        directory.mkdir()
        sys.argv.extend([f"--{name}-directory", str(directory)])
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")

    # Import the allocator before torch, as in ComfyUI's normal startup.
    import comfy.options

    comfy.options.enable_args_parsing()
    import cuda_malloc  # noqa: F401
    import main  # noqa: F401


def instrument(stack, counts, owner, attr, key):
    original = getattr(owner, attr)

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        if key != "cached_text" or result is not None:
            counts[key] += 1
        return result

    stack.enter_context(patch.object(owner, attr, counted))


def run(args):
    check_queue(args.check_queue)
    setup(args)
    import comfy.ldm.krea2.model as krea
    import comfy.ldm.modules.attention as attn
    import comfy.memory_management as mm
    import comfy.model_prefetch as prefetch
    import comfy_aimdo.control
    import comfy_kitchen as ck
    import folder_paths
    import nodes
    import numpy as np
    import torch
    from comfy import model_base
    from comfy_kitchen.backends import cuda

    for module in (nodes, krea, model_base):
        assert Path(module.__file__).resolve().is_relative_to(args.source)
    if args.kitchen:
        for module in (ck, cuda._C):
            assert Path(module.__file__).resolve().is_relative_to(args.kitchen)
    if args.deps:
        assert Path(comfy_aimdo.control.__file__).resolve().is_relative_to(args.deps)
    assert hasattr(model_base, "Krea2TextCondition") == args.require_pr
    assert hasattr(cuda._C, "fp32_rms_norm") == args.require_native
    assert args.stock or torch.backends.cuda.matmul.allow_fp16_accumulation
    if args.graphs and torch.cuda.get_allocator_backend() != "cudaMallocAsync":
        raise RuntimeError("The published graph profile uses cudaMallocAsync. Check allocator overrides.")

    graph = json.loads(args.workflow.read_text(encoding="utf-8-sig"))
    text = SHORT_PROMPT if args.case == "convrot-short" else graph["4"]["inputs"]["text"]
    for category in ("diffusion_models", "text_encoders", "vae"):
        folder_paths.add_model_folder_path(category, str(args.models / category), is_default=True)
    suffix, w, h, steps, cfg, algo = CASES[args.case]
    checkpoint = "krea2_turbo_" + suffix + ".safetensors"
    check_queue(args.check_queue)
    with torch.inference_mode():
        (clip,) = nodes.CLIPLoader().load_clip(**graph["2"]["inputs"])
        (pos,) = nodes.CLIPTextEncode().encode(clip, text)
        (neg,) = nodes.ConditioningZeroOut().zero_out(pos)
        (vae,) = nodes.VAELoader().load_vae(**graph["3"]["inputs"])
        (model,) = nodes.UNETLoader().load_unet(checkpoint, "default")
        (latent,) = nodes.EmptyLatentImage().generate(width=w, height=h, batch_size=1)
        sampler, decoder = nodes.KSampler(), nodes.VAEDecode()
        report = {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "sampler": algo,
            "schedule": "simple",
            "cfg": cfg,
            "width": w,
            "height": h,
            "steps": steps,
            "checkpoint": checkpoint,
            "clip": graph["2"]["inputs"],
            "vae": graph["3"]["inputs"],
            "prompt_sha256": sha256(text.encode()).hexdigest(),
            "prompt_tokens": pos[0][0].shape[1],
            "attention": attn.optimized_attention.__name__,
            "diffusion_graphs": args.graphs,
            "aimdo_active": mm.aimdo_enabled,
            "pr": args.require_pr,
            "native_available": args.require_native,
            "allocator": torch.cuda.get_allocator_backend(),
            "stock": args.stock,
            "inference_dtype": str(model.model.get_dtype_inference()),
            "cuda_extension_sha256": sha256(Path(cuda._C.__file__).read_bytes()).hexdigest(),
            "fp16_accumulation": torch.backends.cuda.matmul.allow_fp16_accumulation,
            "warmups": [],
            "rows": [],
        }
        print("RUN", report, flush=True)
        for seed in (*WARMUPS, *args.seeds):
            check_queue(args.check_queue)
            # Patch only the first excluded warm-up. CUDA Graph replays bypass the Python counters.
            with ExitStack() as stack:
                if seed == WARMUPS[0]:
                    counts = {
                        "text_fusions": 0,
                        "native_rms": 0,
                        "cached_text": 0,
                        "graph_replays": 0,
                        "graph_captures": 0,
                        "sage_calls": 0,
                    }
                    if args.require_native:
                        instrument(stack, counts, cuda._C, "fp32_rms_norm", "native_rms")
                    instrument(stack, counts, krea.TextFusionTransformer, "forward", "text_fusions")
                    if hasattr(attn, "sageattn"):
                        instrument(stack, counts, attn, "sageattn", "sage_calls")
                    if args.require_pr:
                        instrument(stack, counts, model_base.Krea2TextCondition, "concat", "cached_text")
                    instrument(stack, counts, torch.cuda.CUDAGraph, "replay", "graph_replays")
                    instrument(stack, counts, torch.cuda.CUDAGraph, "capture_end", "graph_captures")
                    report["dispatch"] = counts
                torch.cuda.synchronize()
                start = perf_counter()
                (result,) = sampler.sample(
                    model, seed, steps, cfg, algo, "simple", pos, neg, latent, denoise=1.0
                )
                torch.cuda.synchronize()
                seconds = perf_counter() - start

            row = {
                "seed": seed,
                "time_s": seconds,
                "malloc_breaks": prefetch.MALLOC_GRAPH_BREAKS,
                "graphs_live": sum(hasattr(b, "_comfy_graph") for b in model.model.diffusion_model.blocks),
            }
            prefetch.cleanup_prefetch_queues()
            check_queue(args.check_queue)
            row["latent_sha256"] = sha256(
                result["samples"].detach().contiguous().view(torch.uint8).cpu().numpy()
            ).hexdigest()
            (image,) = decoder.decode(vae, result)
            assert image.shape == (1, h, w, 3), image.shape
            arr = image[0].cpu().numpy()
            assert np.isfinite(arr).all()
            rgb = np.clip(255.0 * arr, 0, 255).astype(np.uint8, order="C")
            row["rgb_sha256"] = sha256(rgb).hexdigest()
            prefetch.cleanup_prefetch_queues()
            report["warmups" if seed in WARMUPS else "rows"].append(row)
            print("ROW", row, flush=True)
            del image, result, arr, rgb

    if args.graphs:
        assert counts["graph_replays"] > 0 and counts["graph_captures"] > 0
    if args.require_native and args.require_pr and report["inference_dtype"] == "torch.float16":
        assert counts["native_rms"] > 0
    if not args.stock and not args.pytorch:
        assert counts["sage_calls"] > 0
    report["median_s"] = median(row["time_s"] for row in report["rows"])
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("DISPATCH", counts, "MEDIAN", report["median_s"], flush=True)


if __name__ == "__main__":
    run(parse_args())
