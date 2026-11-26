import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest

import aiohttp
from PIL import Image, PngImagePlugin

script_path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
spec = importlib.util.spec_from_file_location("benchmark_cli", script_path)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def fixture_workflow():
    return {
        "1": {"class_type": "KSampler", "inputs": {"seed": 4, "steps": 8}},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "fixture"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "Synthetic prompt"}},
    }


class WorkflowTests(unittest.TestCase):
    def test_frame_only_changes_seed_and_prefix(self):
        workflow = fixture_workflow()
        changed = benchmark.frame_workflow(workflow, "1", "2", 100, "benchmark-fixture")
        expected = fixture_workflow()
        expected["1"]["inputs"]["seed"] = 100
        expected["2"]["inputs"]["filename_prefix"] = "benchmark-fixture"
        self.assertEqual(changed, expected)
        self.assertEqual(workflow, fixture_workflow())

    def test_graph_hash_normalizes_seed_prefix_and_key_order(self):
        workflow = fixture_workflow()
        changed = benchmark.frame_workflow(workflow, "1", "2", 100, "new-prefix")
        reordered = dict(reversed(list(changed.items())))
        expected = benchmark.graph_signature(workflow, "1", "2")
        self.assertEqual(benchmark.graph_signature(reordered, "1", "2"), expected)
        changed["1"]["inputs"]["steps"] = 9
        self.assertNotEqual(benchmark.graph_signature(changed, "1", "2"), expected)

    def test_rejects_duplicate_sampler_nodes(self):
        workflow = fixture_workflow()
        workflow["4"] = copy.deepcopy(workflow["1"])
        with self.assertRaisesRegex(benchmark.BenchmarkError, "one KSampler"):
            benchmark.graph_nodes(workflow)

    def test_warmups_stay_outside_measured_seed_set_even_at_wraparound(self):
        seeds = (0, 2**64 - 1)
        self.assertEqual(list(benchmark.warmup_seeds(seeds, 2)), [1, 2])


class ImageTests(unittest.TestCase):
    def test_decoded_rgb_ignores_metadata_and_alpha(self):
        expected = (2, 1, hashlib.sha256(bytes([1, 2, 3, 4, 5, 6])).hexdigest())
        for alpha, metadata in ((8, "fixture one"), (12, "fixture two")):
            with self.subTest(alpha=alpha):
                image = Image.new("RGBA", (2, 1))
                image.putdata([(1, 2, 3, alpha), (4, 5, 6, alpha)])
                info = PngImagePlugin.PngInfo()
                info.add_text("fixture", metadata)
                buffer = io.BytesIO()
                image.save(buffer, "PNG", pnginfo=info)
                self.assertEqual(benchmark.image_signature(buffer.getvalue()), expected)

    def test_image_must_be_original_png(self):
        buffer = io.BytesIO()
        Image.new("RGB", (1, 1)).save(buffer, "JPEG")
        with self.assertRaisesRegex(benchmark.BenchmarkError, "PNG"):
            benchmark.image_signature(buffer.getvalue())

    def test_history_selects_successful_save_output_and_rejects_stale_output(self):
        row = {"filename": "benchmark-fixture_00001_.png", "subfolder": "", "type": "output"}
        job = {
            "status": {"status_str": "success", "completed": True},
            "outputs": {"2": {"images": [row]}},
        }
        self.assertEqual(benchmark.output_image(job, "2", "benchmark-fixture"), row)
        with self.assertRaisesRegex(benchmark.BenchmarkError, "SaveImage"):
            benchmark.output_image(job, "2", "other-fixture")
        job["status"]["completed"] = False
        with self.assertRaisesRegex(benchmark.BenchmarkError, "history"):
            benchmark.output_image(job, "2", "benchmark-fixture")


class WebSocketTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def events(*packets):
        for event, data in packets:
            yield aiohttp.WSMessage(
                aiohttp.WSMsgType.TEXT, json.dumps({"type": event, "data": data}), ""
            )

    async def test_completes_only_for_matching_prompt(self):
        messages = self.events(
            ("execution_success", {"prompt_id": "unrelated"}),
            ("executing", {"prompt_id": "wanted", "node": "1"}),
            ("execution_interrupted", {"prompt_id": "unrelated"}),
            ("execution_success", {"prompt_id": "wanted"}),
        )
        self.assertIsInstance(await benchmark.completion_time(messages, "wanted", "1"), float)

    async def test_cached_sampler_or_other_jobs_sampler_does_not_count(self):
        messages = self.events(
            ("executing", {"prompt_id": "unrelated", "node": "1"}),
            ("execution_cached", {"prompt_id": "wanted", "nodes": ["1"]}),
            ("executing", {"prompt_id": "wanted", "node": "2"}),
            ("execution_success", {"prompt_id": "wanted"}),
        )
        with self.assertRaisesRegex(benchmark.BenchmarkError, "KSampler"):
            await benchmark.completion_time(messages, "wanted", "1")


class BackendTests(unittest.TestCase):
    def test_requires_new_sample_and_all_eligible_paths(self):
        last = {"qkv": 128, "fc1": 224, "sage": 128, "fp16": 0}
        stats = {"enabled": True, "samples": 9, "last": {**last, "private": "discard me"}}
        self.assertEqual(
            benchmark.backend_evidence(stats, 8), {"samples": 9, "sample_delta": 1, "last": last}
        )
        with self.assertRaisesRegex(benchmark.BenchmarkError, "sample count"):
            benchmark.backend_evidence(stats, 9)
        stats["last"]["sage"] = 0
        with self.assertRaisesRegex(benchmark.BenchmarkError, "sage"):
            benchmark.backend_evidence(stats, 8)


def fixture_report(mode="baseline"):
    frames = [
        {"seed": 7, "repeat": 1, "seconds": 6.0, "width": 3, "height": 2, "rgb_sha256": "a" * 64},
        {"seed": 9, "repeat": 1, "seconds": 8.0, "width": 3, "height": 2, "rgb_sha256": "b" * 64},
        {"seed": 7, "repeat": 2, "seconds": 2.0, "width": 3, "height": 2, "rgb_sha256": "a" * 64},
        {"seed": 9, "repeat": 2, "seconds": 4.0, "width": 3, "height": 2, "rgb_sha256": "b" * 64},
    ]
    return benchmark.make_report(mode, "c" * 64, 1, [7, 9], 2, frames, False)


class ReportTests(unittest.TestCase):
    def test_report_includes_medians(self):
        report = fixture_report()
        self.assertEqual(report["median_seconds"], 5.0)
        self.assertEqual(report["median_seconds_by_seed"], {"7": 4.0, "9": 6.0})

    def test_compares_seed_repeat_pairs_even_if_rows_reordered(self):
        baseline = fixture_report()
        candidate = fixture_report("candidate")
        candidate["frames"].reverse()
        self.assertEqual(benchmark.compare_reports(baseline, candidate), [])

    def test_fails_invalid_graph_or_missing_pair(self):
        baseline = fixture_report()
        candidate = fixture_report("candidate")
        candidate["graph_sha256"] = "d" * 64
        with self.assertRaisesRegex(benchmark.BenchmarkError, "graph SHA-256"):
            benchmark.compare_reports(baseline, candidate)
        candidate["graph_sha256"] = baseline["graph_sha256"]
        candidate["frames"].pop()
        with self.assertRaisesRegex(benchmark.BenchmarkError, "seed and repeat"):
            benchmark.compare_reports(baseline, candidate)

    def test_fails_cross_report_pixel_change_and_repeat_instability(self):
        baseline = fixture_report()
        candidate = fixture_report("candidate")
        candidate["frames"][2]["rgb_sha256"] = "f" * 64
        failures = benchmark.compare_reports(baseline, candidate)
        self.assertTrue(any("RGB mismatch" in error and "seed 7 repeat 2" in error for error in failures))
        self.assertTrue(any("Candidate" in error and "repeat 1" in error for error in failures))
        baseline["frames"][2]["rgb_sha256"] = "f" * 64
        failures = benchmark.compare_reports(baseline, candidate)
        self.assertTrue(any("Baseline" in error and "repeat 1" in error for error in failures))
        self.assertTrue(any("Candidate" in error and "repeat 1" in error for error in failures))


if __name__ == "__main__":
    unittest.main()
