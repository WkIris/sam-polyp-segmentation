import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ops.package_loose_candidate import publish


class LooseCandidatePackageTest(unittest.TestCase):
    def test_below_gate_returns_without_touching_sealed_archive_or_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "confirm.json").write_text(json.dumps({
                "phase": "confirm", "stress": {"classification": "below_gate"},
            }), encoding="utf-8")
            exports = root / "absent_exports"

            result = publish(root, exports, root / "absent_base", root / "absent_data")

            self.assertEqual(result, {"classification": "below_gate", "zip": None})
            self.assertFalse(exports.exists())

    def test_pressure_candidate_requires_all_three_confirmation_seeds(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "confirm.json").write_text(json.dumps({
                "phase": "confirm", "stress": {"classification": "pressure_only", "confirmation": {
                    "status": "passes", "seed_scores": {"42": {}},
                }},
            }), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "three"):
                publish(root, root / "exports", root / "base", root / "data")


if __name__ == "__main__":
    unittest.main()
