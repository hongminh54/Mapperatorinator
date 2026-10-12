"""Standalone estimator tests; no model downloads, GPU, or torch required."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


PATH = Path(__file__).resolve().parents[1] / "osuT5/osuT5/inference/single_bpm.py"
SPEC = importlib.util.spec_from_file_location("single_bpm", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
fit_single_bpm = MODULE.fit_single_bpm


class SingleBpmTests(unittest.TestCase):
    def test_regular_grid_and_negative_offset(self):
        times = -125 + np.arange(600) * 500
        fit = fit_single_bpm(times, times[::4])
        self.assertAlmostEqual(fit.ms_per_beat, 500)
        self.assertAlmostEqual(fit.offset, -125)

    def test_decimal_bpm_on_long_song(self):
        mpb = 60000 / 174.5
        times = np.round(83 + np.arange(2000) * mpb)
        fit = fit_single_bpm(times, times[::4])
        self.assertAlmostEqual(60000 / fit.ms_per_beat, 174.5, places=3)
        self.assertLess(fit.p95_error, 1)

    def test_duplicates_missing_beats_and_short_extras(self):
        times = 250 + np.arange(600) * 500.0
        damaged = np.delete(times, [11, 12, 50, 100, 300])
        damaged = np.concatenate((damaged, times[::20], times[30::70] + 75, times[40::90] + 325))
        fit = fit_single_bpm(damaged[::-1], times[::4])
        self.assertAlmostEqual(fit.ms_per_beat, 500, places=3)
        self.assertLess(fit.p95_error, 1)

    def test_jitter_and_outliers(self):
        rng = np.random.default_rng(42)
        times = 100 + np.arange(800) * 400 + rng.normal(0, 2, 800)
        times[100::100] += 80
        fit = fit_single_bpm(times, leniency=20)
        self.assertAlmostEqual(fit.ms_per_beat, 400, places=2)
        self.assertLess(fit.median_error, 3)

    def test_insufficient_evidence(self):
        for times in ([], [0], [0, 500], [0, 0, 0], [float('nan'), 0, 500]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                fit_single_bpm(times)

    def test_real_tempo_change_is_reported_as_error(self):
        times = np.concatenate((np.arange(200) * 500, 100000 + np.arange(200) * 520))
        fit = fit_single_bpm(times)
        self.assertGreater(fit.ms_per_beat, 500)
        self.assertLess(fit.ms_per_beat, 520)
        self.assertGreater(fit.p95_error, 20)


if __name__ == "__main__":
    unittest.main()
