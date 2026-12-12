"""Reproduce the SM120 RMSNorm alignment and layout checks without model weights."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch


def check(kitchen):
    if kitchen:
        sys.path.insert(0, str(kitchen))
    import comfy_kitchen as ck
    import torch
    from comfy_kitchen.backends import cuda

    if kitchen:
        assert Path(cuda._C.__file__).resolve().is_relative_to(kitchen)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("The dispatch expectations in this check require SM120.")

    def reference(x, weight, eps):
        return torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), weight, eps).to(x.dtype).contiguous()

    def difference(a, b):
        assert a.dtype == b.dtype and a.shape == b.shape
        return int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))

    offsets = []
    layouts = []
    with (
        torch.inference_mode(),
        patch.object(cuda._C, "fp32_rms_norm", wraps=cuda._C.fp32_rms_norm) as native,
    ):
        # Hold all weight values fixed. Only the starting address varies.
        torch.manual_seed(372)
        for width in (128, 6144):
            x = torch.randn(1, 4096 if width == 128 else 322, width, device="cuda", dtype=torch.float16)
            original = torch.rand(width, device="cuda", dtype=torch.float32) + 0.3
            gold = reference(x, original, 1e-5)
            for offset in range(5):
                w = torch.empty(width + offset, device="cuda", dtype=torch.float32)[offset:]
                w.copy_(original)
                assert w.is_contiguous() and torch.equal(w, original)
                expected = reference(x, w, 1e-5)
                native.reset_mock()
                actual = ck.fp32_rms_norm(x, w, 1e-5)
                offsets.append(
                    dict(
                        width=width,
                        offset=offset,
                        addr_mod_16=w.data_ptr() % 16,
                        native_calls=native.call_count,
                        changed_reference=difference(expected, gold),
                        changed_ck=difference(actual, gold),
                        differs=difference(actual, expected),
                    )
                )
                assert native.call_count == int(w.data_ptr() % 16 == 0) and not offsets[-1]["differs"], (
                    offsets[-1]
                )

        def verify(x, weight, eps, case, eligible):
            expected = reference(x, weight, eps)
            native.reset_mock()
            actual = ck.fp32_rms_norm(x, weight, eps)
            assert actual.is_contiguous()
            layouts.append(
                dict(
                    layout=case,
                    width=x.shape[-1],
                    rows=x.numel() // x.shape[-1],
                    eps=eps,
                    native=native.called,
                    expected_native=eligible,
                    bit_differences=difference(expected, actual),
                )
            )
            assert native.call_count == int(eligible) and not layouts[-1]["bit_differences"], layouts[-1]

        torch.manual_seed(20261212)
        with torch.cuda.stream(torch.cuda.Stream()):
            for width in (128, 6144):
                for eps in (1e-5, 1e-6, 1e-3):
                    w = torch.randn(width, device="cuda", dtype=torch.float32)
                    rows = 2049 if width == 128 else 161
                    x = torch.randn(1, rows, 2, width, device="cuda", dtype=torch.float16)
                    verify(x, w, eps, "contiguous", True)
                    verify(x.transpose(1, 2), w, eps, "transpose", True)
                    verify(x[0, :, 0, :].unsqueeze(0), w, eps, "padded", True)
                    verify(x[0, 0, 0].expand(2, 31, width), w, eps, "expanded", True)
                    verify(x[0, 0, 0], w, eps, "vector", True)
                    verify(x[0, :, 0, :], w, eps, "noncontiguous_2d", False)
                    verify(x.transpose(1, 2).expand(2, -1, -1, -1), w, eps, "multi_batch_strided", False)
                    verify(x.bfloat16(), w, eps, "bf16", False)
                    for offset in (1, 2, 3, 4):
                        weight = torch.randn(width + offset, device="cuda")[offset:]
                        verify(x, weight, eps, f"weight_offset_{offset}", offset == 4)
                        padded = torch.randn(1, 2, rows, width + 4, device="cuda", dtype=torch.float16)
                        verify(
                            padded[..., offset : offset + width],
                            w,
                            eps,
                            f"input_offset_{offset}",
                            offset == 4,
                        )
                    for scale in (0.0, 1e-5, 1e-2, 1.0, 1e4):
                        verify((x * scale).clamp_(-65504, 65504), w, eps, f"scale_{scale}", True)
                    verify(x, torch.randn(2 * width, device="cuda")[::2], eps, "noncontiguous_weight", False)

        # Compare NaN bit patterns as well as finite values. Scalar diagnostics
        # are strings so the report remains valid JSON for infinite epsilon.
        epsilon = []
        torch.manual_seed(372)
        for width in (128, 6144):
            x = torch.zeros(3, width, device="cuda", dtype=torch.float16)
            x[1].fill_(2.0**-24)
            x[2].normal_()
            weight = torch.ones(width, device=x.device, dtype=torch.float32)
            for eps in (0.0, 2.0**-149, 2.0**-127, 2.0**-126, 1e-5, -(2.0**-127), 1e-50, float("inf")):
                expected = reference(x, weight, eps)
                native.reset_mock()
                actual = ck.fp32_rms_norm(x, weight, eps)
                epsilon.append(
                    dict(
                        width=width,
                        eps=str(eps),
                        native=native.call_count,
                        zero_ref=str(expected[0, 0].item()),
                        zero_ck=str(actual[0, 0].item()),
                        different=int(
                            (~torch.isclose(actual, expected, rtol=0, atol=0, equal_nan=True)).sum()
                        ),
                        bit_differences=difference(expected, actual),
                    )
                )
                assert native.call_count == int(not 0 < abs(eps) < 2.0**-126), epsilon[-1]
                assert not epsilon[-1]["bit_differences"], epsilon[-1]
    return {"offsets_after": offsets, "layouts": layouts, "epsilon_after": epsilon}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitchen", type=Path, help="Directory containing the built comfy_kitchen package")
    parser.add_argument("--output", type=Path, help="Optional JSON file for all layout and offset results")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so dispatch and output checks are active.")
    report = check(args.kitchen.resolve() if args.kitchen else None)
    for group, rows in report.items():
        print(f"{group} passed {len(rows)} cases")
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2)
            output.write("\n")
