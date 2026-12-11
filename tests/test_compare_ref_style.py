"""Sanity: generated extrema-style stats should resemble OFS-like refs."""

from __future__ import annotations

import unittest

import numpy as np

from backend.funscript import FunscriptConfig, FunscriptGenerator
from backend.offline_generate import funscript_stats


class RefStyleSimilarityTests(unittest.TestCase):
    def _synthetic_stroke_curve(self, seconds=60.0, hz=1.8, sr=20.0):
        curve = []
        n = int(seconds * sr)
        for i in range(n):
            t = i * (1000.0 / sr)
            v = 0.5 + 0.4 * np.sin(2 * np.pi * hz * (t / 1000.0))
            curve.append({
                "at": t,
                "value": float(v),
                "energy": 0.2,
                "texture": 40.0,
                "active": True,
                "contact": True,
            })
        return curve

    def test_extrema_from_contact_matches_ref_like_metrics(self):
        """Stroke extrema: full amp + ~hundreds ms median dt (OFS-like)."""
        curve = self._synthetic_stroke_curve()
        out = FunscriptGenerator(FunscriptConfig(invert=False)).generate_stroke_extrema(curve)[
            "actions"
        ]
        st = funscript_stats(out)
        # untitled.ref ballpark: med|dpos|=99, med_dt~280
        self.assertEqual(st["median_abs_dpos"], 99)
        self.assertGreaterEqual(st["pos_max"] - st["pos_min"], 90)
        self.assertGreater(st["median_dt_ms"], 100)
        self.assertLess(st["median_dt_ms"], 600)
        # Dense enough vs refine-from-continuous (which under-detected peaks)
        self.assertGreater(st["n"], 150)


if __name__ == "__main__":
    unittest.main()
