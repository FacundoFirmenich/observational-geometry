"""Local unit and integration checks for the deposited mathematical verifiers."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import subprocess
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
from portable_io import create_output

class VerificationTests(unittest.TestCase):
    def test_create_output_refuses_existing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new"
            self.assertEqual(create_output(out), out.resolve())
            with self.assertRaises(FileExistsError):
                create_output(out)

    def test_protect_scientific_inputs(self):
        with self.assertRaises(ValueError):
            create_output(ROOT / "verification" / "forbidden")

    def test_published_input_checksums(self):
        for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
            expected, path = line.split("  ", 1)
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)

    def test_exact_finite_catalogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "finite"
            subprocess.run([sys.executable, str(ROOT / "verification/verify_finite_complement.py"),
                            "--output-dir", str(out)], check=True, capture_output=True)
            data = json.loads((out / "finite_complement_checks.json").read_text())
            self.assertEqual(data["status"], "PASS")
            self.assertEqual(data["null_design"]["scalar_free_design_rank"], 19)
            self.assertEqual([x["newton_inverse_infinity_norm"] for x in data["temporal_catalogue"]],
                             [2, 4, 8, 16, 32, 64])

    def test_exact_local_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "local"
            subprocess.run([sys.executable, str(ROOT / "verification/verify_local_revisions.py"), str(out)],
                           check=True, capture_output=True)
            data = json.loads((out / "local_revisions_checks.json").read_text())
            self.assertEqual(data["status"], "PASS")
            self.assertTrue(data["exact_wedge_denominator_cancellation"])
            self.assertEqual(data["relative_area_noise_leading_coefficient"], "616/5")
            self.assertEqual([x["ricci_scalar_first_cosmic_derivative_at_vertex"] for x in data["flrw"]],
                             ["-8/3", "4/3"])

if __name__ == "__main__":
    unittest.main()
