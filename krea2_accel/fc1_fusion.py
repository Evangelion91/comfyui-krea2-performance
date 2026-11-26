"""Unit-scale MXFP8 gate/up projections with the stock FP16 SwiGLU rounding."""

from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache, wraps
from weakref import WeakKeyDictionary

from comfy.ops import CastBiasWeightContext
from comfy.quant_ops import QuantizedTensor, TensorCoreFP8E4M3Layout
import torch
import torch.nn.functional as F

from .native import library


FP8_LAYOUTS = ("TensorCoreFP8Layout", "TensorCoreFP8E4M3Layout")
_packed_by_model = WeakKeyDictionary()


@lru_cache(maxsize=1)
def fc1_kernel():
    run = library("krea-fc1.dll").run_fc1
    run.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 3 + [ct.c_void_p]
    run.restype = ct.c_int
    return run


def supports_layer(layer):
    return (
        getattr(layer, "layout_type", None) in FP8_LAYOUTS
        and getattr(layer, "input_scale", None) is None
        and getattr(layer, "pre_quant_scale", None) is None
        and not getattr(layer, "_full_precision_mm", True)
        and not getattr(layer, "comfy_force_cast_weights", False)
        and not layer.weight_function
        and not layer.bias_function
    )


def supports_unit_fp8(module):
    return all(supports_layer(layer) for layer in (module.gate, module.up))


def prepare(gate, up, quantized, dtype):
    with (
        CastBiasWeightContext(gate, quantized, offloadable=True, compute_dtype=dtype, want_requant=True) as (a, bias_a),
        CastBiasWeightContext(up, quantized, offloadable=True, compute_dtype=dtype, want_requant=True) as (b, bias_b),
    ):
        if bias_a is not None or bias_b is not None or not all(
            isinstance(w, QuantizedTensor)
            and w._qdata.shape == (16384, 6144)
            and w._qdata.dtype == torch.float8_e4m3fn
            and w._params.scale.numel() == 1
            for w in (a, b)
        ):
            raise RuntimeError("Krea 2 FC1 expected bias-free, per-tensor E4M3 weights")
        codes = torch.stack([w._qdata.view(torch.uint8).reshape(2048, 8, 6144) for w in (a, b)], dim=1)
        scales = torch.stack([w._params.scale.reshape(()) for w in (a, b)])
    return codes.reshape(32768, 6144), scales.repeat_interleave(8).repeat(2048)


@contextmanager
def apply(model, render):
    entry = _packed_by_model.get(model)
    if entry is None or entry[0] != model.patches_uuid:
        entry = (model.patches_uuid, {})
        _packed_by_model[model] = entry
    packed = entry[1]
    resources, units, patched = {}, {}, []
    run = fc1_kernel()

    def wrap(module):
        forward = module.forward

        @wraps(forward)
        def fused(x):
            prequantized = x.dtype == torch.float8_e4m3fn
            dtype = torch.float16 if prequantized else x.dtype
            if (
                x.ndim != 3 or x.shape[0] != 1 or x.shape[1] not in (16862, 19678)
                or x.shape[2] != 6144 or dtype != torch.float16 or not x.is_cuda
                or not x.is_contiguous() or not supports_unit_fp8(module)
            ):
                return forward(x)

            rows = x.shape[1]
            view = x.view(rows, 6144)
            gate, up = module.gate, module.up
            if prequantized:
                if x.device not in units:
                    units[x.device] = torch.ones((), dtype=torch.float32, device=x.device)
                params = TensorCoreFP8E4M3Layout.Params(scale=units[x.device], orig_dtype=dtype, orig_shape=tuple(view.shape))
                qt = QuantizedTensor(view, gate.layout_type, params)
            else:
                qt = QuantizedTensor.from_float(view, gate.layout_type)

            if (x.device, rows) not in resources:
                domain = torch.arange(65536, device=x.device, dtype=torch.int32).to(torch.int16)
                table = F.silu(domain.view(torch.float16))
                ones = torch.ones(rows, dtype=torch.float32, device=x.device)
                sms = torch.cuda.get_device_properties(x.device).multi_processor_count
                resources[x.device, rows] = table, ones, sms
            table, ones, sms = resources[x.device, rows]

            key = (module, x.device)
            if key not in packed:
                packed[key] = prepare(gate, up, qt, dtype)
                render.fc1_packs += 1
            weight, scales = packed[key]
            if not prequantized:
                scales = qt._params.scale * scales
            output = torch.empty((1, rows, 16384), dtype=dtype, device=x.device)
            status = run(qt._qdata.data_ptr(), weight.data_ptr(), table.data_ptr(), ones.data_ptr(),
                         scales.data_ptr(), output.data_ptr(), rows, sms, 1,
                         torch.cuda.current_stream(x.device).cuda_stream)
            if status:
                raise RuntimeError(f"Krea 2 fused FC1 returned CUDA status {status}")
            render.fc1 += 1
            return module.down(output)

        return fused

    try:
        for block in model.model.diffusion_model.blocks:
            module = block.mlp
            patched.append((module, module.__dict__.get("forward")))
            module.forward = wrap(module)
        yield
    finally:
        for module, original in patched:
            if original is None:
                del module.forward
            else:
                module.forward = original
