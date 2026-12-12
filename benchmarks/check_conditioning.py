"""Compare Krea 2 model outputs for cached, batched and reference-image conditioning on CPU."""

import argparse
import importlib.util
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch


def check(master, pr):
    if not __debug__ or master == pr:
        raise ValueError("Use two distinct source trees and run without -O.")
    sys.path.insert(0, str(pr))
    import comfy.cli_args

    comfy.cli_args.args.cpu = True
    import torch
    from comfy.ldm.krea2 import model
    from comfy.model_base import Krea2TextCondition
    from comfy.samplers import cond_cat, cond_equal_size
    from torch import nn

    assert Path(model.__file__).resolve().is_relative_to(pr)
    spec = importlib.util.spec_from_file_location("upstream_krea", master / "comfy/ldm/krea2/model.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    # Keep the actual layers and attention code, using a small model and synthetic weights.
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        config = dict(
            features=32,
            tdim=32,
            txtdim=32,
            heads=2,
            kvheads=1,
            multiplier=2,
            layers=2,
            channels=4,
            txtlayers=3,
            txtheads=2,
            txtkvheads=1,
            operations=nn,
            dtype=dtype,
        )
        baseline = old.SingleStreamDiT(**config).eval()
        candidate = model.SingleStreamDiT(**config).eval()
        with torch.no_grad():
            for p in baseline.parameters():
                p.normal_(std=0.075)
        candidate.load_state_dict(baseline.state_dict())

        tensor = partial(torch.randn, device=cpu, dtype=dtype)

        with torch.inference_mode():
            for size, tokens in [((6, 8), 3), ((7, 5), 19), ((4, 4), 478)]:
                x = tensor(1, 4, *size)
                txt = tensor(1, tokens, config["txtlayers"] * config["txtdim"])
                with patch.object(
                    candidate.txtfusion, "forward", wraps=candidate.txtfusion.forward
                ) as fusion:
                    first = Krea2TextCondition(txt, candidate, cpu, dtype)
                    second = first._copy_with(tensor(*txt.shape))
                    assert cond_equal_size({"txt": first}, {"txt": second})
                    for branch in (first, second, first):
                        for method in (None, "index", "index_timestep_zero"):
                            t = torch.rand(1)
                            options = {}
                            if method:
                                options = dict(ref_latents=[tensor(1, 4, 3, 5)], ref_latents_method=method)
                            prepared = cond_cat([{"txt": branch.process_cond(1)}], device=cpu)["txt"]
                            expected = baseline(x, t, branch.cond, **options)
                            result = candidate(x, t, branch.cond, krea2_prepared_text=prepared, **options)
                            assert torch.isfinite(expected).all()
                            torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    assert fusion.call_count == 2
                    combined = cond_cat([{"txt": first}, {"txt": second}], device=cpu)
                    assert combined["txt"] is None
                    pair = (torch.cat((x, x)), torch.rand(2), torch.cat((first.cond, second.cond)))
                    actual = candidate(*pair, krea2_prepared_text=combined["txt"])
                    torch.testing.assert_close(actual, baseline(*pair), rtol=0, atol=0)
                    assert fusion.call_count == 3
                    # A late transformer patch must force the original per-call path.
                    t = torch.rand(1)
                    options = {"patches": {"post_input": [lambda value: value]}}
                    actual = candidate(
                        x, t, txt, transformer_options=options, krea2_prepared_text=second.prepared
                    )
                    torch.testing.assert_close(
                        actual, baseline(x, t, txt, transformer_options=options), rtol=0, atol=0
                    )
                    assert fusion.call_count == 4

                    # Plugins can install a pre-hook after the condition has already been prepared.
                    def replace_context(module, args, kwargs):
                        return args, {**kwargs, "context": -kwargs["context"]}

                    with candidate.register_forward_pre_hook(replace_context, with_kwargs=True):
                        actual = candidate(x, t, context=txt, krea2_prepared_text=first.prepared)
                        torch.testing.assert_close(actual, baseline(x, t, -txt), rtol=0, atol=0)
                    assert fusion.call_count == 5
                    actual = candidate(x, t, context=txt, krea2_prepared_text=first.prepared)
                    torch.testing.assert_close(actual, baseline(x, t, txt), rtol=0, atol=0)
                    assert fusion.call_count == 5

                    # Sampling callbacks can also change text fusion between denoising steps.
                    targets = (candidate.txtfusion.projector, baseline.txtfusion.projector)

                    def negate(module, args, output, targets=targets):
                        if module in targets:
                            return -output

                    with_cached_text = partial(
                        candidate, x, t, context=txt, krea2_prepared_text=first.prepared
                    )
                    delayed = Krea2TextCondition(txt, candidate, cpu, dtype)

                    with (
                        candidate.txtfusion.projector.register_forward_hook(negate),
                        baseline.txtfusion.projector.register_forward_hook(negate),
                    ):
                        torch.testing.assert_close(with_cached_text(), baseline(x, t, txt), rtol=0, atol=0)
                    with nn.modules.module.register_module_forward_hook(negate):
                        assert delayed.concat([]) is None and delayed.prepared is None
                        torch.testing.assert_close(with_cached_text(), baseline(x, t, txt), rtol=0, atol=0)
                    assert fusion.call_count == 7
                    torch.testing.assert_close(with_cached_text(), baseline(x, t, txt), rtol=0, atol=0)
                    assert fusion.call_count == 7
                    prepared = delayed.concat([])
                    assert prepared is not None and delayed.concat([]) is prepared
                    actual = candidate(x, t, context=txt, krea2_prepared_text=prepared)
                    torch.testing.assert_close(actual, baseline(x, t, txt), rtol=0, atol=0)
                    assert fusion.call_count == 8
                print(dtype, size, tokens, "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", required=True, type=Path)
    parser.add_argument("--pr", required=True, type=Path)
    args = parser.parse_args()
    check(args.master.resolve(), args.pr.resolve())
