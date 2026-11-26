"""FP32 RMS statistics with FP16 inputs and outputs for Krea's SM120 profile."""
import ctypes as ct
from functools import lru_cache

import torch
import comfy.model_management

from .native import library


_library = library("rms.dll")
_launch = _library.launch_rms
_launch.restype = ct.c_int
_launch.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 5 + [
    ct.c_float, ct.c_void_p
]


def supported(x):
    if torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.float16:
        return False
    if x.ndim not in (3, 4) or x.shape[0] != 1 or x.shape[-1] not in (128, 6144):
        return False
    # Each lane loads four half values. The kernel uses signed 32-bit offsets.
    return (
        x.stride(-1) == 1 and x.data_ptr() % 8 == 0
        and all(stride % 4 == 0 for stride in x.stride()[-3:-1])
        and 0 < x.numel() < 2**31
        and max(x.stride()[-3:-1]) < 2**31
        and sum((n - 1) * stride for n, stride in zip(x.shape, x.stride())) < 2**31
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    )


def normalize(module, x):
    heads, length, width = x.shape[-3:]
    weight = comfy.model_management.cast_to(module.scale, dtype=torch.float32, device=x.device)
    weight = (weight + 1.0).contiguous()
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    with torch.cuda.device(x.device):
        status = _launch(
            x.data_ptr(), weight.data_ptr(), output.data_ptr(), heads, length, width,
            x.stride(-3), x.stride(-2), module.eps,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    if status:
        raise RuntimeError(f"Krea RMSNorm CUDA launch failed with status {status}")
    return output


@lru_cache(maxsize=1)
def rotary_kernel():
    dll = _library
    launch = dll.launch_rms_rotary_variant
    launch.restype = ct.c_int
    launch.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4 + [ct.c_float, ct.c_int, ct.c_void_p]
    return launch


@lru_cache(maxsize=1)
def rotary_query_kernel():
    dll = _library
    launch = dll.launch_rms_rotary_query
    launch.restype = ct.c_int
    launch.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 4 + [ct.c_float, ct.c_int, ct.c_void_p]
    return launch


def rotate(q, k, qknorm, freqs, quantize_query=False):
    length = q.shape[-2]
    if (freqs is None or freqs.device != q.device or freqs.dtype != torch.float32 or not freqs.is_contiguous()
            or freqs.data_ptr() % 16 or freqs.shape != (1, 1, length, 64, 2, 2)
            or q.shape != (1, 48, length, 128) or k.shape != (1, 12, length, 128)
            or not supported(q) or not supported(k)):
        return None
    outputs = []
    query_scale = None
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream(q.device).cuda_stream
        for x, module in ((q, qknorm.qnorm), (k, qknorm.knorm)):
            weight = comfy.model_management.cast_to(module.scale, dtype=torch.float32, device=x.device)
            weight = (weight + 1.0).contiguous()
            if quantize_query and x is q:
                output = torch.empty(q.shape, dtype=torch.int8, device=q.device)
                scale_stride = ((length + 127) // 128) * 4
                query_scale = torch.empty((1, q.shape[1], scale_stride), dtype=torch.float32, device=q.device)
                status = rotary_query_kernel()(q.data_ptr(), weight.data_ptr(), freqs.data_ptr(),
                                               output.data_ptr(), query_scale.data_ptr(), q.shape[1],
                                               length, q.stride(1), q.stride(2), module.eps, 1, stream)
            else:
                output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                status = rotary_kernel()(x.data_ptr(), weight.data_ptr(), output.data_ptr(),
                                         freqs.data_ptr(), x.shape[1], length,
                                         x.stride(1), x.stride(2), module.eps, 5, stream)
            if status:
                raise RuntimeError(f'Krea fused RMSNorm and RoPE returned CUDA status {status}')
            outputs.append(output)
    return (*outputs, query_scale)


@lru_cache(maxsize=1)
def modulation_kernel():
    launch = _library.launch_rms_modulation
    launch.restype = ct.c_int
    launch.argtypes = [ct.c_void_p] * 8 + [ct.c_int, ct.c_float, ct.c_void_p]
    return launch


@lru_cache(maxsize=1)
def fp8_modulation_kernel():
    dll = _library
    launch = dll.launch_rms_modulation_fp8
    launch.restype = ct.c_int
    launch.argtypes = [ct.c_void_p] * 8 + [ct.c_int, ct.c_float, ct.c_void_p]
    return launch


@lru_cache(maxsize=1)
def rms_qkv_kernel():
    launch = library("rms-qkv.dll").launch_rms_qkv
    launch.restype = ct.c_int
    launch.argtypes = [ct.c_void_p] * 9 + [ct.c_int, ct.c_float, ct.c_void_p]
    return launch


def modulate(render, module, x, scale, shift, update=None, gate=None, quantize=False, qkv_fp8=False):
    if x.ndim != 3 or x.shape[-1] != 6144 or not x.is_contiguous() or not supported(x):
        return None
    if scale.numel() != 6144 or shift.numel() != 6144:
        return None
    operands = (scale, shift)
    if update is not None:
        if gate is None or gate.numel() != 6144 or update.shape != x.shape:
            return None
        operands += (update, gate)
    if any(t.device != x.device or t.dtype != x.dtype or not t.is_contiguous() or t.data_ptr() % 8
           for t in operands):
        return None

    weight = comfy.model_management.cast_to(module.scale, dtype=torch.float32, device=x.device)
    weight = (weight + 1.0).contiguous()
    output = torch.empty_like(x, dtype=torch.float8_e4m3fn if quantize else x.dtype)
    residual = torch.empty_like(x) if update is not None else None
    args = (x.data_ptr(), weight.data_ptr(), output.data_ptr())
    qkv = None
    if qkv_fp8:
        qkv = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        launch = rms_qkv_kernel()
        args += (qkv.data_ptr(),)
    else:
        launch = fp8_modulation_kernel() if quantize else modulation_kernel()
    with torch.cuda.device(x.device):
        status = launch(*args, scale.data_ptr(), shift.data_ptr(),
                        update.data_ptr() if residual is not None else None,
                        gate.data_ptr() if residual is not None else None,
                        residual.data_ptr() if residual is not None else None,
                        x.shape[1], module.eps, torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError(f"Krea RMSNorm modulation returned CUDA status {status}")
    render.rms_modulation_calls += 1
    render.rms_modulation_fp8_calls += quantize
    return output, residual, qkv
