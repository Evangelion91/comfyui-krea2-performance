"""Fused FP16 operations and repeated text conditioning within one Krea render."""
from dataclasses import dataclass
from functools import wraps

import torch
import triton
import triton.language as tl

from torch.nn.modules import module as nn_hooks

from comfy.ldm.krea2 import model as krea
from . import fc1_fusion, rms


@triton.jit
def mul_add(x, a, b, out, size: tl.constexpr, channels: tl.constexpr,
            residual: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    channel = i % channels
    valid = i < size
    x_value = tl.load(x + i, valid, 0).to(tl.float32)
    multiplier = tl.load(a + channel).to(tl.float32)
    if residual:
        transformed = tl.load(b + i, valid, 0).to(tl.float32)
        values = (multiplier * transformed).to(tl.float16).to(tl.float32) + x_value
    else:
        shift = tl.load(b + channel).to(tl.float32)
        values = (x_value * multiplier).to(tl.float16).to(tl.float32) + shift
    tl.store(out + i, values, valid)


def apply(render, x, multiplier, offset, residual=False):
    channels = x.shape[-1]
    if (
        x.ndim != 3 or x.shape[0] != 1
        or any(t.dtype != torch.float16 or t.device != x.device or not t.is_contiguous()
               for t in (x, multiplier, offset))
        or multiplier.numel() != channels
        or offset.numel() != (x.numel() if residual else channels)
    ):
        return x + multiplier * offset if residual else x * multiplier + offset
    output = torch.empty_like(x)
    mul_add[(triton.cdiv(x.numel(), 1024),)](
        x, multiplier, offset, output, x.numel(), channels, residual, 1024,
        enable_fp_fusion=False,
    )
    render.fused_calls += 1
    return output


@dataclass(frozen=True, slots=True)
class _PendingFFN:
    residual: torch.Tensor
    gate: torch.Tensor
    update: torch.Tensor
    next_block: torch.nn.Module

    def materialize(self, render):
        if render is None:
            return self.residual + self.gate * self.update
        return apply(render, self.residual, self.gate, self.update, True)


def _has_forward_hooks(module):
    return bool(module._forward_pre_hooks or module._forward_hooks
                or module._backward_pre_hooks or module._backward_hooks)


def install(active_render):
    stock_block = krea.SingleStreamBlock.forward
    stock_text = krea.TextFusionTransformer.forward
    stock_rms = krea.RMSNorm.forward

    @wraps(stock_rms)
    def rms_forward(self, x):
        if active_render.get() is not None and not torch.compiler.is_compiling() and rms.supported(x):
            return rms.normalize(self, x)
        return stock_rms(self, x)

    @wraps(stock_block)
    def block(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
        render = active_render.get()
        pending = x if isinstance(x, _PendingFFN) else None
        if pending is not None:
            x = pending.residual
        if (
            render is None or torch.compiler.is_compiling() or not x.is_cuda
            or x.dtype != torch.float16 or timestep_zero_index is not None
        ):
            if pending is not None:
                x = pending.materialize(render)
            return stock_block(self, x, vec, freqs, mask, timestep_zero_index, transformer_options)

        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        prescale = 1 + prescale
        blocks = render.rms_next_blocks
        index = transformer_options.get('block_index', -1)
        fuse_qkv = (bool(blocks) and isinstance(index, int) and 0 <= index < len(blocks)
                    and self is blocks[index] and x.ndim == 3 and x.shape[1] in (16862, 19678)
                    and mask is None and not torch.is_grad_enabled()
                    and not transformer_options.get('patches') and not transformer_options.get('patches_replace'))
        if pending is not None and (not fuse_qkv or pending.next_block is not self):
            x, pending = pending.materialize(render), None
        pre_mod = rms.modulate(render, self.prenorm, x, prescale, preshift,
                               update=pending.update if pending is not None else None,
                               gate=pending.gate if pending is not None else None, qkv_fp8=fuse_qkv)
        if pre_mod is None:
            if pending is not None:
                x = pending.materialize(render)
            pre = apply(render, self.prenorm(x), prescale, preshift)
            qkv = None
        else:
            pre, residual, qkv = pre_mod
            if residual is not None:
                x = residual
                render.rms_next_calls += 1
        if qkv is None:
            attended = self.attn(pre, freqs, mask, transformer_options=transformer_options)
        else:
            previous = render.prepared_qkv
            render.prepared_qkv = (pre, qkv)
            try:
                attended = self.attn(pre, freqs, mask, transformer_options=transformer_options)
            finally:
                render.prepared_qkv = previous
            del qkv
        postscale = 1 + postscale
        post_fp8 = (x.shape[1] in (16862, 19678)
                    and fc1_fusion.supports_unit_fp8(self.mlp))
        post_mod = rms.modulate(render, self.postnorm, x, postscale, postshift, attended, pregate,
                                quantize=post_fp8)
        if post_mod is not None:
            post, x, _ = post_mod
        else:
            x = apply(render, x, pregate, attended, True)
            post = apply(render, self.postnorm(x), postscale, postshift)
        update = self.mlp(post)
        if fuse_qkv and index + 1 < len(blocks):
            successor = blocks[index + 1]
            if (type(successor) is krea.SingleStreamBlock and 'forward' not in successor.__dict__
                    and not (_has_forward_hooks(self) or _has_forward_hooks(successor)
                             or nn_hooks._global_forward_hooks or nn_hooks._global_forward_pre_hooks
                             or nn_hooks._global_backward_hooks or nn_hooks._global_backward_pre_hooks)):
                return _PendingFFN(x, postgate, update, successor)
        return apply(render, x, postgate, update, True)

    @wraps(stock_text)
    def text(self, x, mask=None, transformer_options={}):
        render = active_render.get()
        if (
            render is None or torch.compiler.is_compiling() or mask is not None
            or transformer_options.get("patches") or transformer_options.get("patches_replace")
        ):
            return stock_text(self, x, mask, transformer_options)
        previous = render.text_cache.get(self)
        if previous is not None and torch.equal(previous[0], x):
            render.text_hits += 1
            return previous[1]
        session = render.text_session_cache
        if session is not None:
            previous = session.get(self)
            if (previous is not None and previous[0].device == x.device and previous[0].dtype == x.dtype
                    and tuple(previous[0].shape) == tuple(x.shape) and torch.equal(previous[0], x)):
                render.text_cache[self] = previous
                render.text_session_hits += 1
                return previous[1]
        result = stock_text(self, x, mask, transformer_options)
        render.text_cache[self] = x.clone(), result
        if session is not None:
            session[self] = render.text_cache[self]
        return result

    krea.SingleStreamBlock.forward = block
    krea.TextFusionTransformer.forward = text
    krea.RMSNorm.forward = rms_forward
