"""Load the tuned Windows cuBLASLt independently of PyTorch's bundled DLL."""
import ctypes as ct

import torch

from .mxlt import Plan, P, U
from .native import DLL_DIR, library


FP8_ALGORITHMS = {
    16862: {1536: 2, 16384: 2},
    19678: {1536: 4, 6144: 2},
}
SAMPLE_ROWS = tuple(FP8_ALGORITHMS)


def load_library(name):
    dll = library(name + ".dll")
    dll.configure.argtypes = [ct.c_wchar_p]
    status = dll.configure(str(DLL_DIR / "cublasLt64_13_8.dll"))
    if status:
        raise RuntimeError(f"{name} could not load cuBLASLt 13.8 ({status})")
    return dll


class Backend:
    def __init__(self):
        self.mx = load_library("mx")
        self.half = load_library("half")
        self.mx.prepare_mx.argtypes = [ct.POINTER(P), U, U, U, ct.c_int, P, P, P, ct.c_size_t, ct.c_int]
        self.mx.run_mx.argtypes = [P, P, P, P, P, P, P, P, ct.c_size_t, P]
        self.mx.destroy_mx.argtypes = [P]
        self.mx.destroy_mx.restype = None
        self.mx.mx_candidates.argtypes = [P]
        self.mx.mx_select.argtypes = [P, ct.c_int]
        self.mx.mx_select.restype = None
        self.half.prepare.argtypes = [ct.POINTER(P), ct.c_int, ct.c_int, ct.c_int, ct.c_size_t]
        self.half.run.argtypes = [P, ct.c_int, P, P, P, P, ct.c_size_t, P]
        self.half.destroy_half.argtypes = [P]
        self.half.destroy_half.restype = None

    def fp8_plan(self, a, b, bias, workspace):
        plan = Plan(a, b, bias, workspace, backend=self.mx)
        if bias is None:
            candidate = FP8_ALGORITHMS[a.shape[0]].get(b.shape[1], 0)
            if candidate < self.mx.mx_candidates(plan.handle):
                self.mx.mx_select(plan.handle, candidate)
        return plan

    def fp16_plan(self, m, n, k, workspace):
        return HalfPlan(self.half, m, n, k, workspace)


class HalfPlan:
    def __init__(self, dll, m, n, k, workspace):
        self.dll = dll
        self.handle = P()
        self.workspace = workspace
        self.available = dll.prepare(ct.byref(self.handle), m, n, k, workspace.numel()) > 0

    def linear(self, x, weight, stream):
        output = torch.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)
        status = self.dll.run(
            self.handle, 0, x.data_ptr(), weight.data_ptr(), output.data_ptr(),
            self.workspace.data_ptr(), self.workspace.numel(), stream,
        )
        if status:
            raise RuntimeError(f"cuBLASLt 13.8 FP16 linear failed with status {status}")
        return output

    def close(self):
        if self.handle:
            self.dll.destroy_half(self.handle)
            self.handle = P()
