"""Opt-in dispatch for the measured Krea 2 Turbo FP8 sampling profile."""

from contextvars import ContextVar
from functools import wraps
import logging
from threading import RLock
from weakref import WeakKeyDictionary

from aiohttp import web
import comfy.model_base
import comfy.samplers
from comfy.cli_args import args
from comfy_kitchen.tensor import fp8
from server import PromptServer
import torch

from . import attention, fc1_fusion, native, pointwise
from .lt13 import Backend, SAMPLE_ROWS


log = logging.getLogger(__name__)
active_render = ContextVar("krea2_accel_render", default=None)
_sample = comfy.samplers.KSampler.sample
_linear = torch.nn.functional.linear
_fp8_mm = fp8._fp8_scaled_mm
_warmed = WeakKeyDictionary()
_text_outputs = WeakKeyDictionary()
_sample_lock = RLock()
_stats = {"enabled": False, "samples": 0, "last": {}}
_backend = None
LATENT_SIZES = {(320, 240), (256, 256)}


class Render:
    def __init__(self, blocks, text_session):
        self.rms_next_blocks = blocks
        self.prepared_qkv = None
        self.text_cache = {}
        self.text_session_cache = text_session
        self.matrices = {}
        self.half_plans = {}
        self.workspaces = {}
        self.unsupported = set()
        self.mx = self.fp16 = self.qkv = self.fc1 = self.sage = 0
        self.fc1_packs = self.fused_calls = self.rms_modulation_calls = 0
        self.rms_modulation_fp8_calls = self.rms_next_calls = 0
        self.text_hits = self.text_session_hits = 0

    def workspace(self, stream):
        if stream not in self.workspaces:
            self.workspaces[stream] = torch.empty(32 << 20, device=stream[0], dtype=torch.uint8)
        return self.workspaces[stream]

    def matmul(self, a, b, scale_a, scale_b, bias, out_dtype):
        m, k = a.shape
        n = b.shape[1]
        if (
            m not in SAMPLE_ROWS or k != 6144 or n not in (1536, 6144, 16384)
            or not a.is_cuda or a.dtype != torch.float8_e4m3fn or b.dtype != a.dtype
            or out_dtype != torch.float16 or scale_a.numel() != 1 or scale_b.numel() != 1
            or scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32
            or any(tensor.device != a.device for tensor in (b, scale_a, scale_b))
            or b.stride() != (1, k) or bias is not None
        ):
            return _fp8_mm(a, b, scale_a, scale_b, bias, out_dtype)

        stream = a.device, torch.cuda.current_stream(a.device).cuda_stream
        key = stream, m, n, k
        if key in self.unsupported:
            return _fp8_mm(a, b, scale_a, scale_b, bias, out_dtype)
        if key not in self.matrices:
            try:
                self.matrices[key] = _backend.fp8_plan(a, b, bias, self.workspace(stream))
            except RuntimeError as exc:
                if not any(status in str(exc) for status in ("status -1;", "status 15;", "status 7;")):
                    raise
                self.unsupported.add(key)
                log.info("Using the Comfy Kitchen projection for shape %s", (m, n, k))
                return _fp8_mm(a, b, scale_a, scale_b, bias, out_dtype)

        out = torch.empty((m, n), device=a.device, dtype=out_dtype)
        self.matrices[key](a.contiguous(), b, scale_a * scale_b, bias, out)
        self.mx += 1
        return out

    def close(self):
        for device in {key[0] for key in self.workspaces}:
            torch.cuda.synchronize(device)
        for plan in (*self.matrices.values(), *self.half_plans.values()):
            plan.close()

    def counters(self):
        return {
            "qkv": self.qkv, "fc1": self.fc1, "sage": self.sage, "fp16": self.fp16,
            "mxfp8": self.mx, "rms": self.rms_modulation_calls, "rms_fp8": self.rms_modulation_fp8_calls,
            "residual": self.rms_next_calls, "fc1_packs": self.fc1_packs,
            "text_cache_hits": self.text_hits, "cross_request_text_hits": self.text_session_hits,
        }


def fp8_dispatch(a, b, scale_a, scale_b, bias=None, out_dtype=None):
    render = active_render.get()
    if render is None or torch.compiler.is_compiling():
        return _fp8_mm(a, b, scale_a, scale_b, bias, out_dtype)
    return render.matmul(a, b, scale_a, scale_b, bias, out_dtype)


@wraps(_linear)
def linear(x, weight, bias=None):
    render = active_render.get()
    if (
        render is None or torch.compiler.is_compiling() or torch.is_grad_enabled()
        or not torch.backends.cuda.matmul.allow_fp16_accumulation
        or type(x) is not torch.Tensor or type(weight) not in (torch.Tensor, torch.nn.Parameter)
        or not x.is_cuda or weight.device != x.device or x.dtype != torch.float16 or weight.dtype != x.dtype
        or x.ndim not in (2, 3) or weight.ndim != 2 or bias is not None
        or not x.is_contiguous() or not weight.is_contiguous()
        or x.shape[-2] not in SAMPLE_ROWS or x.numel() // x.shape[-1] != x.shape[-2]
        or weight.shape[0] != 6144 or weight.shape[1] not in (6144, 16384) or x.shape[-1] != weight.shape[1]
    ):
        return _linear(x, weight, bias)
    stream = x.device, torch.cuda.current_stream(x.device).cuda_stream
    shape = x.shape[-2], weight.shape[0], weight.shape[1]
    key = stream, shape
    if key not in render.half_plans:
        render.half_plans[key] = _backend.fp16_plan(*shape, render.workspace(stream))
    plan = render.half_plans[key]
    if not plan.available:
        return _linear(x, weight, bias)
    render.fp16 += 1
    return plan.linear(x, weight, stream[1])


def eligible_blocks(sampler, noise, positive, cfg):
    base = getattr(sampler.model, "model", None)
    if not isinstance(base, comfy.model_base.Krea2):
        return ()
    if (
        sampler.sampler != "euler" or sampler.scheduler != "simple" or sampler.steps != 8
        or cfg != 1 or sampler.denoise != 1.0
        or noise.ndim not in (4, 5) or noise.shape[0] != 1 or noise.shape[1] != 16
        or tuple(noise.shape[-2:]) not in LATENT_SIZES or (noise.ndim == 5 and noise.shape[2] != 1)
        or torch.device(sampler.device).type != "cuda" or torch.cuda.get_device_capability(sampler.device) != (12, 0)
    ):
        return ()
    if not isinstance(positive, (list, tuple)) or len(positive) != 1:
        return ()
    context, options = positive[0]
    if not isinstance(context, torch.Tensor) or context.ndim != 3 or context.shape[1] != 478:
        return ()
    if any(key in options for key in ("reference_latents", "ref_latents", "area", "mask", "control")):
        return ()
    transformer_options = sampler.model_options.get("transformer_options", {})
    if transformer_options.get("patches") or transformer_options.get("patches_replace"):
        return ()
    blocks = tuple(base.diffusion_model.blocks)
    if len(blocks) != 28 or not all(
        fc1_fusion.supports_unit_fp8(block.mlp)
        and all(fc1_fusion.supports_layer(layer) for layer in (block.attn.wq, block.attn.wk, block.attn.wv))
        for block in blocks
    ):
        return ()
    return blocks


@wraps(_sample)
def sample(self, noise, positive, negative, cfg, *args, **kwargs):
    blocks = eligible_blocks(self, noise, positive, cfg)
    if not blocks:
        return _sample(self, noise, positive, negative, cfg, *args, **kwargs)

    model = self.model
    with _sample_lock:
        signature = model.patches_uuid, self.device
        if _warmed.get(model) != signature or not model.loaded_size():
            _text_outputs.pop(model, None)
            result = _sample(self, noise, positive, negative, cfg, *args, **kwargs)
            _warmed[model] = signature
            log.info("Krea 2 Performance completed the stock warmup")
            return result

        entry = _text_outputs.get(model)
        if entry is None or entry[0] != signature:
            entry = (signature, {})
            _text_outputs[model] = entry
        render = Render(blocks, entry[1])
        token = active_render.set(render)
        try:
            with fc1_fusion.apply(model, render), attention.apply(model, render):
                result = _sample(self, noise, positive, negative, cfg, *args, **kwargs)
        finally:
            active_render.reset(token)
            render.close()
        counters = render.counters()
        _stats.update(samples=_stats["samples"] + 1, last=counters)
        log.info("Krea 2 Performance dispatch %s", counters)
        return result


def install(*, fast_io=False):
    global _backend
    if _stats["enabled"]:
        return
    if not torch.cuda.is_available() or not any(
        torch.cuda.get_device_capability(device) == (12, 0) for device in range(torch.cuda.device_count())
    ):
        raise RuntimeError("an SM120 CUDA device is required")
    if not args.use_sage_attention or not args.fp16_unet or not torch.backends.cuda.matmul.allow_fp16_accumulation:
        raise RuntimeError("start ComfyUI with --fp16-unet --use-sage-attention --fast fp16_accumulation")
    native.preflight()
    _backend = Backend()
    if fast_io:
        from .fast_io import install as install_fast_io

        install_fast_io()

    @PromptServer.instance.routes.get("/krea2-accel/stats")
    async def stats(_request):
        return web.json_response(_stats)

    pointwise.install(active_render)
    torch.nn.functional.linear = linear
    fp8._fp8_scaled_mm = fp8_dispatch
    comfy.samplers.KSampler.sample = sample
    _stats["enabled"] = True
    log.info("Krea 2 Performance enabled on the supported Windows SM120 profile")
