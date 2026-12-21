import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audit_exports import inventory


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "output1.txt"
        self.data.write_text("1\n0\n230\n0\n1 1\n")

    def test_missing_video(self):
        row, = inventory(self.root)
        self.assertEqual(row["rows_per_block"], 2)
        self.assertEqual(row["count_check"], "unverified")

    def test_bad_footer(self):
        self.data.write_text("1\n0\n9 1\n")
        with self.assertRaisesRegex(ValueError, "footer"):
            list(inventory(self.root))

    @patch("audit_exports.probe")
    def test_two_encodings_and_errors(self, probe):
        for ext in (".avi", "_h264.mp4"):
            (self.root / ("output1" + ext)).touch()
        probe.side_effect = [dict(frames=2, decoder_messages=True), dict(frames=3)]
        first, second = inventory(self.root)
        self.assertTrue(first["decoder_messages"])
        self.assertEqual(first["count_check"], "match")
        self.assertEqual(second["count_check"], "mismatch")

    def test_summary_without_target(self):
        row, = inventory(self.root, summarize=True)
        self.assertEqual(row["target"], "unknown")
        self.assertEqual(row["a_median"], 0.5)
        self.assertEqual(row["b_median"], 115)
        self.assertEqual(row["b_zeros"], 1)
        self.assertNotIn("a_median", next(inventory(self.root)))

    def test_nonfinite_value(self):
        self.data.write_text("nan\n0\n0 1\n")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            list(inventory(self.root, summarize=True))
