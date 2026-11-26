"""Fused Krea QKV and compact dense SageAttention for the tested token shapes."""

from contextlib import ExitStack, contextmanager
import ctypes as ct
from functools import lru_cache, wraps

from comfy.ldm.krea2 import model as krea
from comfy.ops import CastBiasWeightContext
from comfy.quant_ops import QuantizedTensor, TensorCoreFP8E4M3Layout
from sageattention.quant import _fused, per_channel_fp8, per_warp_int8
import torch
import torch.nn.functional as F

from . import rms
from .native import library


class KernelArguments(ct.Structure):
    _fields_ = ([(name, ct.c_void_p) for name in ('q', 'k', 'v', 'output', 'q_scale', 'k_scale', 'v_scale')]
                + [(name, ct.c_uint32) for name in ('length', 'heads', 'kv_heads', 'q_row', 'q_head',
                                                     'k_row', 'k_head', 'v_head', 'v_channel')]
                + [('softmax_scale', ct.c_float)])


@lru_cache(maxsize=1)
def qkv_kernel():
    run = library("krea-qkv.dll").run_qkv
    run.argtypes = [ct.c_void_p] * 8 + [ct.c_int] * 3 + [ct.c_void_p]
    run.restype = ct.c_int
    return run


def projections(module, x, sms, prepared=None, unit_scales=None):
    layers = (module.wq, module.wk, module.wv)
    if not all(layer.layout_type == layers[0].layout_type
               and getattr(layer, 'pre_quant_scale', None) is None and getattr(layer, 'input_scale', None) is None
               and not layer._full_precision_mm and not getattr(layer, 'comfy_force_cast_weights', False)
               and not layer.weight_function and not layer.bias_function for layer in layers):
        return None
    rows = x.shape[1]
    if prepared is None:
        quantized = QuantizedTensor.from_float(x.view(rows, 6144), layers[0].layout_type)
    else:
        if layers[0].layout_type not in ('TensorCoreFP8Layout', 'TensorCoreFP8E4M3Layout'):
            return None
        if x.device not in unit_scales:
            unit_scales[x.device] = torch.ones((), dtype=torch.float32, device=x.device)
        view = prepared.view(rows, 6144)
        params = TensorCoreFP8E4M3Layout.Params(
            scale=unit_scales[x.device], orig_dtype=x.dtype, orig_shape=tuple(view.shape))
        quantized = QuantizedTensor(view, layers[0].layout_type, params)
    if quantized._qdata.dtype != torch.float8_e4m3fn:
        return None
    with ExitStack() as scope:
        pairs = [scope.enter_context(CastBiasWeightContext(layer, quantized, offloadable=True,
                                                           compute_dtype=x.dtype, want_requant=True))
                 for layer in layers]
        if not all(bias is None and isinstance(weight, QuantizedTensor)
                   and weight._qdata.shape == (width, 6144) and weight._qdata.dtype == torch.float8_e4m3fn
                   and weight._qdata.is_contiguous() and weight._params.scale.numel() == 1
                   for (weight, bias), width in zip(pairs, (6144, 1536, 1536))):
            return None
        weights = [weight for weight, _ in pairs]
        scales = quantized._params.scale * torch.stack([weight._params.scale.reshape(()) for weight in weights])
        output = [torch.empty((1, rows, width), dtype=x.dtype, device=x.device) for width in (6144, 1536, 1536)]
        pointers = [c.data_ptr() for c in (quantized._qdata, *(w._qdata for w in weights), scales, *output)]
        status = qkv_kernel()(*pointers, rows, sms, 8 if rows == 19678 else 64,
                              torch.cuda.current_stream(x.device).cuda_stream)
        if status:
            raise RuntimeError(f'QKV CUDA launch failed with status {status}')
        return output


def prepare(q, k, v, mean, query_scale=None):
    if query_scale is None:
        q8, qs, k8, ks = per_warp_int8(q, k, mean, BLKQ=128, WARPQ=32, BLKK=64, tensor_layout='HND')
    else:
        q8, qs = q, query_scale
        k8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)
        ks = torch.empty((*k.shape[:2], (k.shape[2] + 63) // 64), dtype=torch.float32, device=k.device)
        _fused.quant_per_block_int8_fuse_sub_mean_cuda(k, mean.squeeze(2), k8, ks, 64, 1)
    v8, vs, _ = per_channel_fp8(v, tensor_layout='HND', scale_max=2.25, smooth_v=False)
    return q8, k8, v8, qs, ks, vs


@lru_cache(maxsize=1)
def mean_kernel():
    run = library("key-mean.dll").run_key_mean
    run.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p]
    run.restype = ct.c_int
    return run


def native_mean(k):
    length = k.shape[2]
    assert k.shape == (1, 12, length, 128) and length in (16862, 19678)
    assert k.dtype == torch.float16 and k.is_cuda and k.is_contiguous()
    workspace = torch.empty((12, 43, 128), dtype=torch.float32, device=k.device)
    output = torch.empty((1, 12, 1, 128), dtype=k.dtype, device=k.device)
    status = mean_kernel()(k.data_ptr(), workspace.data_ptr(), output.data_ptr(), length,
                           torch.cuda.current_stream(k.device).cuda_stream)
    if status:
        raise RuntimeError(f'Krea key reduction returned CUDA status {status}')
    return output


@lru_cache(maxsize=1)
def postprocess_kernel():
    run = library("sage-postprocess.dll").launch_sage_postprocess
    run.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]
    run.restype = ct.c_int
    return run


def postprocess_output(attended, gate, table):
    output = torch.empty_like(gate)
    stream = torch.cuda.current_stream(gate.device).cuda_stream
    status = postprocess_kernel()(attended.data_ptr(), gate.data_ptr(), table.data_ptr(),
                                  output.data_ptr(), attended.shape[2], 0, stream)
    if status:
        raise RuntimeError(f'Sage output postprocessing returned CUDA status {status}')
    return output


@lru_cache(maxsize=1)
def sage_kernel():
    run = library("sage-prefetch.dll").run_sage
    run.argtypes = [ct.POINTER(KernelArguments), ct.c_int, ct.c_void_p]
    run.restype = ct.c_int
    return run


def attend(q8, k8, v8, qs, ks, vs):
    output = torch.empty(q8.shape, dtype=torch.float16, device=q8.device)
    args = KernelArguments(
        q8.data_ptr(), k8.data_ptr(), v8.data_ptr(), output.data_ptr(),
        qs.data_ptr(), ks.data_ptr(), vs.data_ptr(), q8.shape[-2], q8.shape[1], k8.shape[1],
        q8.stride(-2), q8.stride(1), k8.stride(-2), k8.stride(1), v8.stride(1), v8.stride(2), 128 ** -0.5,
    )
    status = sage_kernel()(ct.byref(args), 0, torch.cuda.current_stream(q8.device).cuda_stream)
    if status:
        raise RuntimeError(f"Krea 2 SageAttention returned CUDA status {status}")
    return output


@contextmanager
def apply(model, render):
    patched = []
    multiprocessors, sigmoid_tables, unit_scales = {}, {}, {}

    def wrap(module):
        forward = module.forward

        @wraps(forward)
        def optimized(x, freqs=None, mask=None, transformer_options={}):
            if (
                mask is not None or transformer_options.get("patches") or transformer_options.get("patches_replace")
                or torch.compiler.is_compiling() or torch.is_grad_enabled()
                or x.ndim != 3 or x.shape[0] != 1 or x.shape[1] not in (16862, 19678) or x.shape[2] != 6144
                or x.dtype != torch.float16 or not x.is_cuda or not x.is_contiguous()
                or (module.heads, module.kvheads, module.headdim) != (48, 12, 128)
            ):
                return forward(x, freqs, mask, transformer_options)

            if x.device not in multiprocessors:
                multiprocessors[x.device] = torch.cuda.get_device_properties(x.device).multi_processor_count
            precomputed = render.prepared_qkv
            prepared = precomputed[1] if precomputed is not None and precomputed[0] is x else None
            values = projections(module, x, multiprocessors[x.device], prepared, unit_scales)
            if values is None:
                return forward(x, freqs, mask, transformer_options)
            render.qkv += 1

            gate = module.gate(x)
            q, k, v = (t.unflatten(-1, (-1, 128)).transpose(1, 2) for t in values)
            rotated = rms.rotate(q, k, module.qknorm, freqs, quantize_query=True)
            if rotated is None:
                q, k = module.qknorm(q, k)
                if freqs is not None:
                    q, k = krea.apply_rope(q, k, freqs)
                query_scale = None
            else:
                q, k, query_scale = rotated

            attended = attend(*prepare(q, k, v, native_mean(k.contiguous()), query_scale))
            render.sage += 1
            if gate.is_contiguous() and gate.shape == x.shape and gate.dtype == x.dtype and gate.data_ptr() % 16 == 0:
                if gate.device not in sigmoid_tables:
                    codes = torch.arange(65536, device=gate.device, dtype=torch.int32).to(torch.int16)
                    sigmoid_tables[gate.device] = torch.sigmoid(codes.view(torch.float16))
                out = postprocess_output(attended, gate, sigmoid_tables[gate.device])
            else:
                out = attended.transpose(1, 2).reshape_as(x) * F.sigmoid(gate)
            return module.wo(out)

        return optimized

    try:
        for block in model.model.diffusion_model.blocks:
            module = block.attn
            patched.append((module, module.__dict__.get("forward")))
            module.forward = wrap(module)
        yield
    finally:
        for module, original in patched:
            if original is None:
                del module.forward
            else:
                module.forward = original
