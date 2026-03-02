import json
import numpy as np
from scipy.signal import savgol_filter
from typing import Optional
from dataclasses import dataclass


@dataclass
class FunscriptConfig:
    sample_rate_ms: int = 100          # one action every N ms
    smoothing_window: int = 15         # Savitzky-Golay window (must be odd)
    smoothing_poly: int = 3            # polynomial order
    range_min: int = 0
    range_max: int = 99
    invert: bool = True                # invert Y (screen coords → funscript)
    normalize: bool = True             # auto-normalize to full range


class FunscriptGenerator:
    def __init__(self, config: Optional[FunscriptConfig] = None):
        self.config = config or FunscriptConfig()

    def generate(self, tracking_curve: list[dict]) -> dict:
        """Generate funscript from tracking curve.
        tracking_curve: list of {at: ms, value: 0.0-1.0}
        Returns funscript dict ready for JSON export."""
        if not tracking_curve:
            return self._empty_funscript()

        times = np.array([p["at"] for p in tracking_curve])
        values = np.array([p["value"] for p in tracking_curve])

        if self.config.invert:
            values = 1.0 - values

        if self.config.normalize:
            v_min, v_max = values.min(), values.max()
            if v_max - v_min > 1e-6:
                values = (values - v_min) / (v_max - v_min)
            else:
                values = np.full_like(values, 0.5)

        if len(values) >= self.config.smoothing_window >= 4:
            window = self.config.smoothing_window
            if window % 2 == 0:
                window += 1
            window = min(window, len(values))
            if window % 2 == 0:
                window -= 1
            if window >= 4 and self.config.smoothing_poly < window:
                values = savgol_filter(values, window, self.config.smoothing_poly)
                values = np.clip(values, 0.0, 1.0)

        positions = values * (self.config.range_max - self.config.range_min) + self.config.range_min
        positions = np.round(positions).astype(int)
        positions = np.clip(positions, self.config.range_min, self.config.range_max)

        actions = self._subsample(times, positions)

        return {
            "version": "1.0",
            "inverted": False,
            "range": self.config.range_max - self.config.range_min,
            "actions": actions,
            "metadata": {
                "creator": "FS-Generator",
                "type": "auto-generated",
            }
        }

    def _subsample(self, times: np.ndarray, positions: np.ndarray) -> list[dict]:
        """Subsample to target sample rate, keeping significant changes."""
        if len(times) == 0:
            return []

        actions = [{"at": int(times[0]), "pos": int(positions[0])}]
        last_added_time = times[0]

        for i in range(1, len(times)):
            time_diff = times[i] - last_added_time
            if time_diff >= self.config.sample_rate_ms:
                actions.append({"at": int(times[i]), "pos": int(positions[i])})
                last_added_time = times[i]

        if times[-1] - last_added_time > 10:
            actions.append({"at": int(times[-1]), "pos": int(positions[-1])})

        return actions

    def apply_manual_edits(self, funscript: dict, edits: list[dict]) -> dict:
        """Apply manual point edits from the timeline editor.
        edits: list of {at: ms, pos: 0-99, action: 'add'|'move'|'delete'}"""
        actions = list(funscript["actions"])

        for edit in edits:
            action_type = edit.get("action", "move")
            at = edit["at"]

            if action_type == "delete":
                actions = [a for a in actions if abs(a["at"] - at) > 10]

            elif action_type == "add":
                actions.append({"at": int(at), "pos": int(edit["pos"])})

            elif action_type == "move":
                closest = min(actions, key=lambda a: abs(a["at"] - at), default=None)
                if closest and abs(closest["at"] - at) < 200:
                    closest["at"] = int(edit.get("new_at", at))
                    closest["pos"] = int(edit["pos"])

        actions.sort(key=lambda a: a["at"])
        funscript["actions"] = actions
        return funscript

    def export_json(self, funscript: dict) -> str:
        return json.dumps(funscript, indent=2)

    def _empty_funscript(self) -> dict:
        return {
            "version": "1.0",
            "inverted": False,
            "range": 90,
            "actions": [],
        }


def auto_detect_best_landmark(tracking_result, simplified_groups: dict) -> str:
    """Analyze all landmark groups and return the one with most Y-axis movement."""
    from backend.pose_tracker import PoseTracker

    best_group = "feet"
    best_variance = 0.0

    for group_key, group_info in simplified_groups.items():
        curve = PoseTracker.extract_tracking_curve(
            tracking_result, group_info["landmarks"], axis="y"
        )
        if len(curve) < 10:
            continue
        values = [p["value"] for p in curve]
        variance = np.var(values)
        if variance > best_variance:
            best_variance = variance
            best_group = group_key

    return best_group
