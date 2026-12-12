import copy
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path
from statistics import median

script = Path(__file__).resolve().parents[1] / "benchmarks" / "compare_ksampler.py"
spec = importlib.util.spec_from_file_location("compare_ksampler", script)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
compare = check.compare


def report():
    return {
        **dict.fromkeys(check.SETTINGS, "test"),
        "native_available": False,
        "cuda_extension_sha256": "a" * 64,
        "warmups": [{"seed": 301, "time_s": 1000}],
        "rows": [
            {"seed": seed, "time_s": seed, "rgb_sha256": str(seed) * 64, "latent_sha256": "b" * 64}
            for seed in (2, 4)
        ],
    }


class SamplerComparisonTests(unittest.TestCase):
    def test_seed_pairing_and_warmup_exclusion(self):
        a, b = report(), report()
        b["rows"].reverse()
        for row in b["rows"]:
            row["time_s"] /= 2
        result = compare(a, b)
        self.assertEqual(result["matching_rgb_and_latent_seeds"], [2, 4])
        self.assertEqual(result["control_median_s"], 3)
        self.assertEqual(result["speedup"], 2)

    def test_mismatch_and_invalid_measurements(self):
        a = report()
        for key, bad in (
            ("latent_sha256", "f" * 64),
            ("rgb_sha256", "d" * 64),
            ("seed", 3),
            ("seed", 301),
            ("seed", 4),
            ("time_s", float("nan")),
        ):
            with self.subTest(key=key, bad=bad):
                b = copy.deepcopy(a)
                b["rows"][0][key] = bad
                with self.assertRaises(ValueError):
                    compare(a, b)

    def test_kitchen_swap_requires_explicit_request(self):
        a, b = report(), report()
        b["cuda_extension_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "cuda_extension"):
            compare(a, b)
        self.assertEqual(compare(a, b, allow_kitchen_change=True)["speedup"], 1)
        b["attention"] = "changed"
        with self.assertRaisesRegex(ValueError, "attention"):
            compare(a, b, allow_kitchen_change=True)

    def test_default_repeat_uses_the_same_checkpoint_and_pairs_adjacent_processes(self):
        docs = script.parents[1] / "docs"
        initial = json.loads((docs / "ksampler-scope.json").read_text(encoding="utf-8"))
        extra = json.loads((docs / "ksampler-default-repeat.json").read_text(encoding="utf-8"))
        for key in ("comfy", "kitchen", "runner_sha256"):
            self.assertEqual(extra[key], initial[key])
        first = initial["cases"]["default_full"]
        for key in ("settings", "seeds", "cuda_extension_sha256"):
            self.assertEqual(extra[key], first[key])
        runs = first["runs_in_order"] + extra["additional_processes"]
        self.assertEqual("".join(r["arm"] for r in runs), "EFFEFEEFEFFE")
        for r in runs:
            for field in ("latent_sha256", "rgb_sha256"):
                self.assertEqual(r[field], runs[0][field])
            self.assertEqual(r["malloc_breaks"], [0] * 4)
            self.assertEqual(len(r["warmups_s"]), 2)
            self.assertEqual(len(r["times_s"]), 4)
            self.assertAlmostEqual(r["median_s"], median(r["times_s"]), delta=1e-6)
            self.assertEqual(r["warmup_dispatch"]["native_rms"], 0)
            self.assertEqual(r["warmup_dispatch"]["text_fusions"], 1 if r["arm"] == "F" else 8)
        changes = []
        for i, pair in zip(range(0, 12, 2), extra["paired_processes"], strict=True):
            values = {r["arm"]: r["median_s"] for r in runs[i : i + 2]}
            self.assertEqual(pair["order"], "".join(values))
            self.assertEqual((pair["master_s"], pair["pr_s"]), (values["E"], values["F"]))
            changes.append(values["E"] - values["F"])
            self.assertAlmostEqual(pair["saved_s"], changes[-1], delta=1e-6)
        self.assertEqual(extra["wins"], sum(d > 0 for d in changes))
        self.assertAlmostEqual(extra["median_paired_saving_s"], median(changes), delta=1e-6)
        for arm in "EF":
            times = [t for r in runs if r["arm"] == arm for t in r["times_s"]]
            self.assertEqual(len(times), 24)
            self.assertAlmostEqual(extra["pooled_median_s"][arm], median(times), delta=1e-6)

    def test_published_runs_match_by_seed(self):
        docs = script.parents[1] / "docs"
        data = json.loads((docs / "ksampler-graphs.json").read_text(encoding="utf-8"))
        original = json.loads((docs / "ksampler-initial.json").read_text(encoding="utf-8"))
        intermediate = json.loads((docs / "ksampler-intermediate.json").read_text(encoding="utf-8"))
        norm = json.loads((docs / "rmsnorm-372-alignment.json").read_text(encoding="utf-8"))
        self.assertEqual(data["cuda_extension_sha256"], original["cuda_extension_sha256"])
        self.assertEqual(data["model_sha256"], original["model_sha256"])
        self.assertEqual(intermediate["comfy"], original["comfy"])
        self.assertNotEqual(data["comfy"]["tree"], original["comfy"]["tree"])
        self.assertEqual(intermediate["kitchen"], norm["alignment_source"])
        self.assertNotEqual(data["kitchen"]["tree"], intermediate["kitchen"]["tree"])
        self.assertEqual(data["kitchen"], norm["source"])
        self.assertEqual(data["comfy"]["trunk"], original["comfy"]["trunk"])
        self.assertEqual(intermediate["cases"]["fp16_plain"]["compiler_breaks"], 2)
        self.assertEqual(
            intermediate["cases"]["fp16_plain"]["runs_in_order"][0]["malloc_breaks"], [0, 1, 1, 0]
        )
        runner_bytes = (script.parent / "ksampler.py").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(data["runner_sha256"], hashlib.sha256(runner_bytes).hexdigest())
        self.assertEqual(data["cuda_extension_sha256"]["C"], norm["run"]["extension_sha256"])
        first = {
            "fp16_graphs": "ABCCBA",
            "fp16_plain": "ABCCBA",
            "same_kitchen_graphs": "DCCD",
            "same_kitchen_plain": "CDDC",
        }
        revised = {"fp16_graphs": "ABDCBCADCDBADACB", "fp16_plain": "DACBCDBABCADABDC"}
        self.check_runs(original, first)
        self.check_runs(intermediate, {"fp16_graphs": "ABCDDCBA", "fp16_plain": "CDABBADC"})
        self.check_runs(data, revised)
        for order in revised.values():
            for position in range(4):
                self.assertEqual(set(order[position::4]), set("ABCD"))
            self.assertEqual(len({order[i : i + 2] for i in range(16) if i % 4 != 3}), 12)
        for case, group in data["cases"].items():
            for previous in (original, intermediate):
                earlier = previous["cases"][case]
                self.assertEqual(group["settings"], earlier["settings"])
                for field in ("latent_sha256", "rgb_sha256"):
                    self.assertEqual(group["runs_in_order"][0][field], earlier["runs_in_order"][0][field])

    def check_runs(self, data, large):
        reference = data["cases"]["fp16_graphs"]
        self.assertEqual(data["cuda_extension_sha256"]["A"], data["cuda_extension_sha256"]["B"])
        self.assertEqual(data["cuda_extension_sha256"]["C"], data["cuda_extension_sha256"]["D"])
        self.assertEqual(data["cuda_extension_sha256"]["E"], data["cuda_extension_sha256"]["F"])
        self.assertNotEqual(data["cuda_extension_sha256"]["B"], data["cuda_extension_sha256"]["C"])
        orders = {"default_short": "EFFE", "combined_cfg": "DC", **large}
        self.assertEqual(set(data["cases"]), set(orders))
        for case, order in orders.items():
            with self.subTest(case=case):
                group = data["cases"][case]
                runs = group["runs_in_order"]
                self.assertEqual("".join(run["arm"] for run in runs), order)
                self.assertEqual(
                    group["seeds"], [101, 102] if case == "combined_cfg" else [101, 102, 103, 104]
                )
                if case in large:
                    same_settings = {**reference["settings"], "diffusion_graphs": case.endswith("_graphs")}
                    self.assertEqual(group["settings"], same_settings)
                    for field in ("rgb_sha256", "latent_sha256"):
                        self.assertEqual(runs[0][field], reference["runs_in_order"][0][field])
                times = {}
                for run in runs:
                    self.assertEqual(len(run["warmups_s"]), 2)
                    times.setdefault(run["arm"], []).extend(run["times_s"])
                    self.assertEqual(len(run["times_s"]), len(group["seeds"]))
                    self.assertAlmostEqual(median(run["times_s"]), run["median_s"], delta=1e-6)
                    probe = run["warmup_dispatch"]
                    graphs = group["settings"]["diffusion_graphs"]
                    rms = 236 if graphs else 228 if case == "combined_cfg" else 908
                    self.assertEqual(probe["native_rms"], rms if run["arm"] == "C" else 0)
                    self.assertEqual(probe["graph_replays"], 196 if graphs else 0)
                    self.assertEqual(probe["graph_captures"], 28 if graphs else 0)
                    cached = run["arm"] in ("B", "C", "F") and group["settings"]["cfg"] == 1
                    steps = group["settings"]["steps"]
                    self.assertEqual(probe["text_fusions"], 1 if cached else steps)
                    self.assertEqual(probe["cached_text"], steps if cached else 0)
                    for field in ("rgb_sha256", "latent_sha256"):
                        self.assertEqual(len(run[field]), len(group["seeds"]))
                        self.assertEqual(run[field], runs[0][field])
                        for digest in run[field]:
                            self.assertRegex(digest, r"^[0-9a-f]{64}$")
                for arm, values in times.items():
                    self.assertAlmostEqual(median(values), group["median_s"][arm], delta=1e-6)

    def test_graph_results_match_previous_decoded_rgb(self):
        docs = script.parents[1] / "docs"
        previous = json.loads((docs / "ksampler-pr18014.json").read_text(encoding="utf-8"))
        current = json.loads((docs / "ksampler-graphs.json").read_text(encoding="utf-8"))
        control = previous["native_matrix"]["convrot-euler"]["control"]["rows"]
        graph = current["cases"]["fp16_graphs"]
        actual = dict(zip(graph["seeds"], graph["runs_in_order"][0]["rgb_sha256"], strict=True))
        self.assertEqual(actual, {row["seed"]: row["rgb_sha256"] for row in control})

    def test_same_binary_sampler_and_default_pairs(self):
        docs = script.parents[1] / "docs"
        main = json.loads((docs / "ksampler-graphs.json").read_text(encoding="utf-8"))
        scope = json.loads((docs / "ksampler-scope.json").read_text(encoding="utf-8"))
        earlier = json.loads((docs / "ksampler-pr18014.json").read_text(encoding="utf-8"))
        for key in ("comfy", "kitchen", "runner_sha256", "environment"):
            self.assertEqual(scope[key], main[key])
        for name, digest in main["model_sha256"].items():
            self.assertEqual(scope["model_sha256"][name], digest)
        expected = {
            # order, sampler, steps, width, height, attention
            "default_full": ("EFFE", "euler", 8, 1920, 2560, "attention_pytorch"),
            "convrot-heun": ("DCCD", "heun", 4, 1024, 768, "attention_sage"),
            "convrot-dpm": ("CDDC", "dpmpp_2m", 6, 1024, 768, "attention_sage"),
            "fp8-euler": ("DCCD", "euler", 8, 1024, 1536, "attention_sage"),
            "fp8-square": ("CDDC", "euler", 8, 2048, 2048, "attention_pytorch"),
        }
        self.assertEqual(set(scope["cases"]), set(expected))
        for name, group in scope["cases"].items():
            with self.subTest(case=name):
                order, sampler, steps, width, height, attention = expected[name]
                settings = group["settings"]
                stock = name == "default_full"
                self.assertEqual(settings["stock"], stock)
                self.assertEqual(settings["inference_dtype"], "torch.bfloat16" if stock else "torch.float16")
                self.assertFalse(settings["diffusion_graphs"])
                self.assertEqual(settings["fp16_accumulation"], not stock)
                self.assertEqual(
                    settings["prompt_sha256"], main["cases"]["fp16_plain"]["settings"]["prompt_sha256"]
                )
                self.assertEqual(settings["prompt_tokens"], 478)
                self.assertEqual(settings["sampler"], sampler)
                self.assertEqual(settings["steps"], steps)
                self.assertEqual((settings["width"], settings["height"]), (width, height))
                self.assertEqual(settings["attention"], attention)
                self.assertEqual(group["seeds"], [101, 102, 103, 104])
                trials = group["runs_in_order"]
                self.assertEqual("".join(t["arm"] for t in trials), order)
                times = {}
                for trial in trials:
                    arm = trial["arm"]
                    self.assertEqual(group["cuda_extension_sha256"], main["cuda_extension_sha256"][arm])
                    self.assertEqual(len(trial["warmups_s"]), 2)
                    self.assertEqual(len(trial["times_s"]), 4)
                    self.assertAlmostEqual(trial["median_s"], median(trial["times_s"]), delta=1e-6)
                    times.setdefault(arm, []).extend(trial["times_s"])
                    for field in ("latent_sha256", "rgb_sha256"):
                        self.assertEqual(trial[field], trials[0][field])
                        self.assertEqual(len(trial[field]), 4)
                        for digest in trial[field]:
                            self.assertRegex(digest, r"^[0-9a-f]{64}$")
                    probe = trial["warmup_dispatch"]
                    self.assertEqual(probe["native_rms"] > 0, arm == "C")
                    calls = 2 * steps - 1 if sampler == "heun" else steps
                    self.assertEqual(probe["text_fusions"], 1 if arm in "CF" else calls)
                    self.assertEqual(probe["cached_text"], calls if arm in "CF" else 0)
                for arm, values in times.items():
                    self.assertAlmostEqual(group["median_s"][arm], median(values), delta=1e-6)
                if not stock:
                    prior = earlier["native_matrix"][name]["control"]["rows"]
                    lookup = dict(zip(group["seeds"], trials[0]["rgb_sha256"], strict=True))
                    self.assertEqual(
                        group["matches_historical_rgb"],
                        {str(r["seed"]): lookup[r["seed"]] == r["rgb_sha256"] for r in prior},
                    )
