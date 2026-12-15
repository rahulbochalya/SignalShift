"""Isolated synthetic traffic. Never write to the configured service database."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase, main
from unittest.mock import patch
from drift import Monitor

DATA = json.loads(Path(__file__).with_name("transfer.json").read_text())


class DriftChecks(TestCase):
    @patch("drift.time", return_value=100*3600)
    def test_window(self, clock):
        m = Monitor(DATA)
        def weighted():
            return m.snapshot()["methods"]["Weighted"]
        for _ in range(999):
            m.record("Weighted", 1, 0)
        self.assertEqual(weighted()["status"], "insufficient_data")
        m.record("Weighted", 1, 0)
        self.assertEqual(weighted()["status"], "alert")
        self.assertGreater(weighted()["total_variation"], .95)
        self.assertEqual(m.snapshot()["methods"]["All labels"]["samples"], 0)
        clock.return_value += 24*3600
        self.assertEqual(weighted()["samples"], 0)
        self.assertIsNone(weighted()["mean_score"])
        m.db.close()

    def test_reference(self):
        m = Monitor(DATA)
        for cell, count in enumerate(m.weights):
            for _ in range(round(count*5000/sum(m.weights))):
                m.record("Weighted", *divmod(cell, m.width))
        result = m.snapshot()["methods"]["Weighted"]
        self.assertEqual(result["status"], "below_threshold")
        self.assertLess(result["total_variation"], .005)
        self.assertAlmostEqual(result["mean_score"], result["reference_mean_score"], places=4)
        m.db.close()

    def test_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/"test.db")
            m = Monitor(DATA, path)
            m.record("Weighted", 0, 1)
            m.db.close()
            m = Monitor(DATA, path)
            self.assertEqual(m.snapshot()["methods"]["Weighted"]["samples"], 1)
            m.db.close()
            m = Monitor(dict(DATA, revision=2), path)
            self.assertEqual(m.snapshot()["methods"]["Weighted"]["samples"], 0)
            m.db.close()


if __name__ == "__main__":
    main()
