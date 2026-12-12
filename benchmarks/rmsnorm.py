"""Verify the CUDA dispatch, rounding and peak allocation of Kitchen PR #372."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--kitchen", type=Path, help="Optional directory containing the built comfy_kitchen package")
parser.add_argument("--output", type=Path, help="Save a JSON report in addition to stdout")
args = parser.parse_args()
if not __debug__:
    parser.error('Run without -O so dispatch and output checks are active.')
if args.kitchen:
    sys.path.insert(0, str(args.kitchen.resolve()))

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
import comfy_kitchen as ck  # noqa: E402
from comfy_kitchen.backends import cuda  # noqa: E402


def stats(fn):
    # Measure extra allocation above live inputs, including the returned tensor.
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start.record()
    for _ in range(10):
        fn()
    end.record()
    end.synchronize()
    return (start.elapsed_time(end) / 10, (torch.cuda.max_memory_allocated() - initial) / 2**20)


@torch.inference_mode()
def measure(shape):
    x = torch.randn(shape, device="cuda", dtype=torch.float16)
    if x.ndim == 4:
        x = x.transpose(1, 2)
    weight = torch.rand(x.shape[-1], device=x.device, dtype=torch.float32) + 0.3
    eps = 1e-5

    def reference():
        return F.rms_norm(x.float(), (x.shape[-1],), weight, eps).to(x.dtype)

    def native():
        return ck.fp32_rms_norm(x, weight, eps)

    with ck.use_backend("cuda"):
        backend = ck.registry.get_capable_backend("fp32_rms_norm", dict(x=x, weight=weight, eps=eps))
        assert backend == "cuda"
        assert torch.equal(native().view(torch.int16), reference().view(torch.int16))
        for _ in range(5):
            reference()
            native()
        samples = {reference: [], native: []}
        for fn in (reference, native, native, reference) * 3:
            samples[fn].append(stats(fn))
        result = dict(shape=list(x.shape), stride=list(x.stride()), backend=backend, bits_equal=True)
        for fn in (reference, native):
            times, peaks = zip(*samples[fn])
            result[fn.__name__] = dict(ms=round(median(times), 4), extra_peak_mib=round(median(peaks), 3),
                                       batches_ms=[round(t, 4) for t in times])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                native()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = native()
        # New values on every replay catch accidental reuse of the captured output.
        for _ in range(2):
            x.normal_()
            graph.replay()
            assert torch.equal(output.view(torch.int16), reference().view(torch.int16))
        result["matching_replays"] = 2
        return result


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (12, 0)
    if args.kitchen:
        assert Path(cuda._C.__file__).resolve().is_relative_to(args.kitchen.resolve())
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                platform=platform.system(), allocator=torch.cuda.get_allocator_backend(),
                extension_sha256=hashlib.sha256(Path(cuda._C.__file__).read_bytes()).hexdigest())
    torch.manual_seed(372)
    meta["results"] = [measure(s) for s in ((1, 19678, 6144), (1, 19678, 48, 128))]
    print(json.dumps(meta, indent=2))
    if args.output:
        args.output.write_text(json.dumps(meta, indent=2) + "\n")
