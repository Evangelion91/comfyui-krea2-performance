"""Check two completed KSampler reports, pairing by seed and excluding warm-ups."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

SETTINGS = (
    "gpu",
    "torch",
    "cuda",
    "sampler",
    "schedule",
    "cfg",
    "width",
    "height",
    "steps",
    "checkpoint",
    "clip",
    "vae",
    "prompt_sha256",
    "prompt_tokens",
    "attention",
    "diffusion_graphs",
    "aimdo_active",
    "allocator",
    "stock",
    "inference_dtype",
    "fp16_accumulation",
)


def by_seed(report):
    rows = {r["seed"]: r for r in report["rows"]}
    if not rows or len(rows) != len(report["rows"]):
        raise ValueError("Missing or repeated measured seeds")
    if set(rows).intersection(row["seed"] for row in report["warmups"]):
        raise ValueError("Warm-up seed in measurements")
    for seed, row in rows.items():
        if not math.isfinite(row["time_s"]) or row["time_s"] <= 0:
            raise ValueError(f"Invalid timing for seed {seed}")
        for key in ("rgb_sha256", "latent_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", row[key]):
                raise ValueError(f"Invalid {key} for seed {seed}")
    return rows


def compare(control, candidate, allow_kitchen_change=False):
    keys = SETTINGS if allow_kitchen_change else SETTINGS + ("native_available", "cuda_extension_sha256")
    for key in keys:
        if control[key] != candidate[key]:
            raise ValueError(f"Different {key} in the two runs")
    a, b = by_seed(control), by_seed(candidate)
    if a.keys() != b.keys():
        raise ValueError("Measured seeds differ")
    for seed in a:
        for key in ("rgb_sha256", "latent_sha256"):
            if a[seed][key] != b[seed][key]:
                raise ValueError(f"{key} mismatch at seed {seed}")
    baseline, revised = (median(row["time_s"] for row in arm.values()) for arm in (a, b))
    return {
        "matching_rgb_and_latent_seeds": sorted(a),
        "control_median_s": baseline,
        "candidate_median_s": revised,
        "speedup": baseline / revised,
        "time_saved_pct": 100 * (1 - revised / baseline),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--allow-kitchen-change", action="store_true", help="Compare different Kitchen builds"
    )
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in (args.control, args.candidate)]
    try:
        print(json.dumps(compare(*reports, args.allow_kitchen_change), indent=2))
    except (ValueError, KeyError) as error:
        parser.error(str(error))
