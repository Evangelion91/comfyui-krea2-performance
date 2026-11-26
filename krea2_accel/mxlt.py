"""A unit-scale MXFP8 plan with PyTorch-owned workspace."""
import ctypes as ct

import torch
from comfy_kitchen.float_utils import to_blocked

P = ct.c_void_p
U = ct.c_uint64


def unit_scales(device, rows, k):
    return to_blocked(torch.full(
        (rows, (k + 31)//32), 127, dtype=torch.uint8, device=device
    ), flatten=False)


class Plan:
    def __init__(self, a, b, bias, workspace, *, backend, device_scalars=True):
        m, k = a.shape
        n = b.shape[1]
        self.scale_a = unit_scales(a.device, m, k)
        self.scale_b = unit_scales(a.device, n, k)
        self.handle = P()
        self.workspace = workspace
        self.backend = backend
        status = backend.prepare_mx(
            ct.byref(self.handle), m, n, k, int(bias is not None and bias.dtype == torch.bfloat16), self.scale_a.data_ptr(),
            self.scale_b.data_ptr(), None if bias is None else bias.data_ptr(), workspace.numel(), int(device_scalars)
        )
        if status:
            raise RuntimeError(f"cuBLASLt MXFP8 plan status {status}; shape {(m,n,k)}")
        self.device_scalars = device_scalars
        self.zero = torch.zeros((), device=a.device, dtype=torch.float32) if device_scalars else ct.c_float(0)

    def __call__(self, a, b, alpha, bias, out):
        ap = alpha.data_ptr() if self.device_scalars else ct.byref(alpha)
        bp = self.zero.data_ptr() if self.device_scalars else ct.byref(self.zero)
        status = self.backend.run_mx(
            self.handle, a.data_ptr(), b.data_ptr(), ap, bp,
            None if bias is None else bias.data_ptr(), out.data_ptr(),
            self.workspace.data_ptr(), self.workspace.numel(), torch.cuda.current_stream(a.device).cuda_stream
        )
        if status:
            raise RuntimeError(f"cuBLASLt MXFP8 execution status {status}")
        return out

    def close(self):
        if self.handle:
            self.backend.destroy_mx(self.handle)
            self.handle = P()
