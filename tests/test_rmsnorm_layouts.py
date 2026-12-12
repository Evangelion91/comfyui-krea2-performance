import json
import unittest
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parents[1] / "docs"


class RMSNormEvidenceTests(unittest.TestCase):
    def test_subnormal_epsilon_and_zero_rows(self):
        data = json.loads((DOCS / "rmsnorm-372-alignment.json").read_text(encoding="utf-8"))
        self.assertNotEqual(data["alignment_source"]["tree"], data["source"]["tree"])
        self.assertEqual(data["alignment_run"]["extension_sha256"], data["run"]["extension_sha256"])
        failed = set()
        self.assertEqual(len(data["epsilon_after"]), 16)
        for old, new in zip(data["epsilon_before"], data["epsilon_after"], strict=True):
            for key in ("width", "eps", "zero_ref"):
                self.assertEqual(old[key], new[key])
            eps = float(new["eps"])
            if old["bit_differences"]:
                failed.add((old["width"], eps))
                self.assertEqual((old["zero_ref"], old["zero_ck"]), ("0.0", "nan"))
            self.assertEqual(new["native"], int(not 0 < abs(eps) < 2.0**-126))
            self.assertEqual(new["zero_ck"], new["zero_ref"])
            self.assertEqual(new["bit_differences"], 0)
        self.assertEqual(failed, {(width, eps) for width in (128, 6144) for eps in (2.0**-149, 2.0**-127)})

    def test_alignment_and_replays(self):
        data = json.loads((DOCS / "rmsnorm-372-alignment.json").read_text(encoding="utf-8"))
        original = json.loads((DOCS / "rmsnorm-372.json").read_text(encoding="utf-8"))
        self.assertEqual(data["before"], original["source"])
        self.assertNotEqual(data["before"]["tree"], data["source"]["tree"])
        self.assertEqual(data["run"]["extension_sha256"], original["first_run"]["extension_sha256"])
        self.assertEqual(len(data["run"]["results"]), 2)
        for result in data["run"]["results"]:
            self.assertTrue(result["bits_equal"])
            self.assertEqual(result["matching_replays"], 2)
            self.assertEqual(result["backend"], "cuda")
            for path in ("reference", "native"):
                samples = result[path]["batches_ms"]
                self.assertEqual(len(samples), 6)
                self.assertAlmostEqual(median(samples), result[path]["ms"], delta=0.0001)

        seen = set()
        for old, new in zip(data["offsets_before"], data["offsets_after"], strict=True):
            for key in ("width", "offset", "addr_mod_16", "changed_reference"):
                self.assertEqual(old[key], new[key])
            seen.add((new["width"], new["offset"]))
            self.assertEqual(new["addr_mod_16"], 4 * new["offset"] % 16)
            self.assertEqual(new["native_calls"], int(new["addr_mod_16"] == 0))
            self.assertEqual(new["differs"], 0)
            self.assertEqual(new["changed_ck"], new["changed_reference"])
            self.assertEqual(old["differs"] > 0, bool(old["addr_mod_16"]))
        self.assertEqual(seen, {(width, offset) for width in (128, 6144) for offset in range(5)})

        self.assertEqual(len(data["layouts"]), 132)
        self.assertEqual(sum(row["native"] for row in data["layouts"]), 72)
        for row in data["layouts"]:
            self.assertEqual(row["native"], row["expected_native"])
            self.assertEqual(row["bit_differences"], 0)
