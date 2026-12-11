"""Tests: body↔object contact curve and tempo-safe funscript generation."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np

from backend.funscript import FunscriptConfig, FunscriptGenerator
from backend.object_tracker import (
    ObjectRoi,
    ObjectTrackResult,
    extract_contact_object_curve,
)


@dataclass
class _Frame:
    frame_idx: int
    timestamp_ms: float
    landmarks: list


@dataclass
class _Pose:
    frames: list
    fps: float = 20.0
    frame_count: int = 0
    duration_ms: float = 0.0
    width: int = 100
    height: int = 100


def _lms_blank():
    return [{"x": 0.0, "y": 0.0, "visibility": 0.0} for _ in range(33)]


def _set(lms, idx, x, y, vis=0.95):
    lms[idx] = {"x": x, "y": y, "visibility": vis}


class ContactCurveTests(unittest.TestCase):
    def _object_track(self, n=100, dt=50.0):
        frames = []
        for i in range(n):
            frames.append({
                "at": i * dt,
                "cx": 0.5,
                "cy": 0.55,
                "w": 0.14,
                "h": 0.22,
                "ok": True,
            })
        return ObjectTrackResult(
            mode="static",
            degraded=False,
            frames=frames,
            start_cx=0.5,
            start_cy=0.55,
            roi=ObjectRoi(0.43, 0.44, 0.14, 0.22),
        )

    def test_uses_nearest_body_part_not_fixed_limb(self):
        """Left hand near object should drive the curve even if right is far."""
        ot = self._object_track(60)
        pose_frames = []
        for i in range(60):
            lms = _lms_blank()
            # right wrist far
            _set(lms, 16, 0.1, 0.1)
            # left wrist on object, stroking
            y = 0.48 + 0.08 * np.sin(2 * np.pi * i / 10)
            _set(lms, 15, 0.5, float(y))
            pose_frames.append(_Frame(i, i * 50.0, lms))
        curve = extract_contact_object_curve(_Pose(pose_frames), ot)
        self.assertGreater(len(curve), 20)
        contact = [p for p in curve if p["contact"]]
        self.assertGreater(len(contact), 15)
        vals = [p["value"] for p in contact]
        self.assertGreater(max(vals) - min(vals), 0.15)

    def test_no_contact_when_body_far(self):
        ot = self._object_track(40)
        pose_frames = []
        for i in range(40):
            lms = _lms_blank()
            _set(lms, 15, 0.05, 0.05)
            _set(lms, 16, 0.95, 0.05)
            pose_frames.append(_Frame(i, i * 50.0, lms))
        curve = extract_contact_object_curve(_Pose(pose_frames), ot)
        self.assertTrue(curve)
        self.assertEqual(sum(1 for p in curve if p["contact"]), 0)

    def test_hips_near_object_do_not_count_as_contact(self):
        """Torso landmarks sit near genital ROI but are not stroking contact."""
        ot = self._object_track(40)
        pose_frames = []
        for i in range(40):
            lms = _lms_blank()
            # hips almost on object center — must NOT trigger contact
            _set(lms, 23, 0.48, 0.52)
            _set(lms, 24, 0.52, 0.52)
            # hands far away
            _set(lms, 15, 0.1, 0.1)
            _set(lms, 16, 0.9, 0.1)
            pose_frames.append(_Frame(i, i * 50.0, lms))
        curve = extract_contact_object_curve(_Pose(pose_frames), ot)
        self.assertEqual(sum(1 for p in curve if p["contact"]), 0)


class ContactFunscriptTests(unittest.TestCase):
    def test_absolute_shaft_full_amplitude_extrema(self):
        """v2 must stay full 0↔99 (continuous mid-range is unusable on devices)."""
        curve = []
        for i in range(int(20 * 20)):
            t = i * 50.0
            phase = 2 * np.pi * 1.5 * (t / 1000.0)
            curve.append({
                "at": t,
                "value": 0.5 + 0.45 * np.sin(phase),
                "energy": 0.06,
                "texture": 40.0,
                "active": True,
                "contact": True,
            })
        fs = FunscriptGenerator(FunscriptConfig(invert=True)).generate_absolute_shaft(curve)
        acts = fs["actions"]
        from backend.offline_generate import funscript_stats
        st = funscript_stats(acts)
        self.assertEqual(st["median_abs_dpos"], 99)
        self.assertGreaterEqual(st["pos_max"] - st["pos_min"], 90)
        self.assertGreaterEqual(st["pct_extreme"], 90.0)

    def test_absolute_shaft_keeps_fast_section_dense(self):
        """High-energy half gets denser extrema than slow half."""
        curve = []
        for i in range(200):
            t = i * 40.0
            hz = 3.0 if i < 100 else 0.6
            phase = 2 * np.pi * hz * (t / 1000.0)
            curve.append({
                "at": t,
                "value": 0.5 + 0.45 * np.sin(phase),
                "energy": 0.08 if i < 100 else 0.01,
                "texture": 40.0,
                "active": True,
                "contact": True,
            })
        fs = FunscriptGenerator(FunscriptConfig(invert=True)).generate_absolute_shaft(curve)
        acts = fs["actions"]
        fast = [a for a in acts if a["at"] < 4000]
        slow = [a for a in acts if a["at"] >= 4000]
        self.assertGreater(len(fast), len(slow) * 0.85)
        self.assertEqual(max(a["pos"] for a in acts) - min(a["pos"] for a in acts), 99)

    def test_continuous_preserves_stroke_tempo(self):
        """Fast sine contact → dense actions; median dt should track half-period."""
        sr = 20.0
        dt = 1000.0 / sr
        curve = []
        # 2 Hz stroke → half-cycle 250ms
        for i in range(int(8 * sr)):
            t = i * dt
            phase = 2 * np.pi * 2.0 * (t / 1000.0)
            curve.append({
                "at": t,
                "value": 0.5 + 0.35 * np.sin(phase),
                "energy": abs(0.35 * 2 * np.pi * 2.0 * np.cos(phase) / sr),
                "texture": 40.0,
                "active": True,
                "contact": True,
            })
        gen = FunscriptGenerator(FunscriptConfig(invert=False))
        fs = gen.generate_contact_continuous(curve)
        acts = fs["actions"]
        self.assertGreater(len(acts), 30)
        dts = [acts[i + 1]["at"] - acts[i]["at"] for i in range(len(acts) - 1)]
        med = sorted(dts)[len(dts) // 2]
        self.assertLess(med, 200)
        pos = [a["pos"] for a in acts]
        self.assertGreaterEqual(max(pos) - min(pos), 70)

    def test_silence_outside_contact_no_amplitude_spam(self):
        curve = []
        for i in range(100):
            contact = 30 <= i < 70
            curve.append({
                "at": i * 50.0,
                "value": 0.5 + (0.3 * np.sin(i / 3) if contact else 0.0),
                "energy": 0.2 if contact else 0.0,
                "texture": 40.0 if contact else 20.0,
                "active": contact,
                "contact": contact,
            })
        fs = FunscriptGenerator(FunscriptConfig(invert=False)).generate_contact_continuous(curve)
        acts = fs["actions"]
        idle = [a for a in acts if a["at"] < 1400 or a["at"] >= 3600]
        swings = sum(
            1 for i in range(len(idle) - 1)
            if abs(idle[i]["pos"] - idle[i + 1]["pos"]) >= 20
            and abs(idle[i]["at"] - idle[i + 1]["at"]) < 800
        )
        self.assertLess(swings, 3)
        active = [a for a in acts if 1500 <= a["at"] < 3500]
        self.assertGreater(len(active), 5)
        self.assertGreaterEqual(max(a["pos"] for a in active) - min(a["pos"] for a in active), 50)


if __name__ == "__main__":
    unittest.main()
