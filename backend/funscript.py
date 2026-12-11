import json
import numpy as np
from scipy.signal import savgol_filter, find_peaks, butter, filtfilt
from typing import Optional
from dataclasses import dataclass


@dataclass
class FunscriptConfig:
    smoothing_window: int = 15         # pre-smooth noise (Savitzky-Golay, must be odd)
    smoothing_poly: int = 3
    range_min: int = 0
    range_max: int = 99
    invert: bool = True                # invert Y (screen coords → funscript)
    peak_min_distance_ms: int = 150    # minimum ms between peaks
    peak_prominence: float = 0.02      # min prominence for peak detection (0-1 scale)
    highpass_cutoff: float = 0.1       # Hz, remove slow drift below this
    stroke_amplify: float = 1.0        # amplification factor for small movements


class FunscriptGenerator:
    def __init__(self, config: Optional[FunscriptConfig] = None):
        self.config = config or FunscriptConfig()

    def generate(self, tracking_curve: list[dict]) -> dict:
        """Generate funscript from tracking curve using peak/valley detection.
        tracking_curve: list of {at: ms, value: 0.0-1.0}"""
        if not tracking_curve or len(tracking_curve) < 10:
            return self._empty_funscript()

        times = np.array([p["at"] for p in tracking_curve])
        values = np.array([p["value"] for p in tracking_curve])

        if self.config.invert:
            values = 1.0 - values

        avg_dt = np.median(np.diff(times))
        if avg_dt <= 0:
            avg_dt = 33.3
        sample_rate = 1000.0 / avg_dt

        values = self._remove_drift(values, sample_rate)
        values = self._smooth(values)
        values = self._normalize_full_range(values)

        actions = self._extract_peaks_valleys(times, values, sample_rate)

        if len(actions) < 2:
            actions = self._fallback_uniform(times, values)

        return {
            "version": "1.0",
            "inverted": False,
            "range": self.config.range_max - self.config.range_min,
            "actions": actions,
            "metadata": {
                "creator": "FS-Generator",
                "type": "peak-valley",
            }
        }

    def generate_continuous(
        self,
        tracking_curve: list[dict],
        max_dt_ms: float = 100.0,
        percentile_clip: bool = True,
    ) -> dict:
        """Map smoothed relative/absolute curve to funscript without peak remapping.
        Preserves motion shape and amplitude (normalized to range)."""
        if not tracking_curve or len(tracking_curve) < 2:
            return self._empty_funscript()

        times = np.array([p["at"] for p in tracking_curve], dtype=float)
        values = np.array([p["value"] for p in tracking_curve], dtype=float)

        if self.config.invert:
            values = -values

        values = self._smooth(values)
        values = self._normalize_percentile(values) if percentile_clip else self._normalize_full_range(values)

        if self.config.stroke_amplify != 1.0:
            center = 0.5
            values = center + (values - center) * self.config.stroke_amplify
            values = np.clip(values, 0.0, 1.0)

        rng_min = self.config.range_min
        rng_max = self.config.range_max
        rng_span = rng_max - rng_min

        positions = np.round(values * rng_span + rng_min).astype(int)
        positions = np.clip(positions, rng_min, rng_max)

        actions = self._downsample_continuous(times, positions, max_dt_ms=max_dt_ms)

        return {
            "version": "1.0",
            "inverted": False,
            "range": rng_span,
            "actions": actions,
            "metadata": {
                "creator": "FS-Generator",
                "type": "continuous",
            },
        }

    def _normalize_percentile(self, values: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
        """Normalize using percentiles to reduce outlier influence."""
        v_lo = float(np.percentile(values, lo))
        v_hi = float(np.percentile(values, hi))
        span = v_hi - v_lo
        if span < 1e-8:
            return self._normalize_full_range(values)
        normalized = (values - v_lo) / span
        return np.clip(normalized, 0.0, 1.0)

    def _downsample_continuous(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        max_dt_ms: float = 100.0,
        min_delta_pos: int = 1,
    ) -> list[dict]:
        """Keep samples when position changes or time gap exceeds max_dt_ms."""
        if len(times) == 0:
            return []

        actions = [{"at": int(times[0]), "pos": int(positions[0])}]
        last_at = times[0]
        last_pos = int(positions[0])

        for i in range(1, len(times) - 1):
            t = times[i]
            pos = int(positions[i])
            if abs(pos - last_pos) >= min_delta_pos or (t - last_at) >= max_dt_ms:
                actions.append({"at": int(t), "pos": pos})
                last_at = t
                last_pos = pos

        last_t = int(times[-1])
        last_p = int(positions[-1])
        if not actions or actions[-1]["at"] != last_t:
            actions.append({"at": last_t, "pos": last_p})
        elif actions[-1]["pos"] != last_p:
            actions[-1]["pos"] = last_p

        return actions

    def _remove_drift(self, values: np.ndarray, sample_rate: float) -> np.ndarray:
        """High-pass filter to remove slow positional drift, keeping only oscillations."""
        cutoff = self.config.highpass_cutoff
        nyq = sample_rate / 2.0

        if cutoff >= nyq * 0.9:
            cutoff = nyq * 0.4

        if len(values) < 30 or sample_rate < 2:
            return values - np.mean(values)

        try:
            b, a = butter(2, cutoff / nyq, btype='high')
            filtered = filtfilt(b, a, values, padlen=min(len(values) - 1, 3 * max(len(a), len(b))))
            return filtered
        except Exception:
            return values - np.convolve(values, np.ones(int(sample_rate * 2)) / int(sample_rate * 2), mode='same')

    def _smooth(self, values: np.ndarray) -> np.ndarray:
        """Savitzky-Golay smoothing to reduce noise while preserving peaks."""
        window = self.config.smoothing_window
        if window % 2 == 0:
            window += 1
        window = min(window, len(values))
        if window % 2 == 0:
            window -= 1
        if window < 5 or self.config.smoothing_poly >= window:
            return values
        return savgol_filter(values, window, self.config.smoothing_poly)

    def _normalize_full_range(self, values: np.ndarray) -> np.ndarray:
        """Normalize to 0-1 using the full range, with optional amplification."""
        v_min, v_max = values.min(), values.max()
        span = v_max - v_min
        if span < 1e-8:
            return np.full_like(values, 0.5)

        normalized = (values - v_min) / span

        if self.config.stroke_amplify != 1.0:
            center = 0.5
            normalized = center + (normalized - center) * self.config.stroke_amplify
            normalized = np.clip(normalized, 0.0, 1.0)

        return normalized

    def _extract_peaks_valleys(self, times: np.ndarray, values: np.ndarray,
                                sample_rate: float) -> list[dict]:
        """Find peaks and valleys. Map peak→high, valley→low with local
        amplitude scaling so even small oscillations produce visible strokes."""
        min_distance_samples = max(1, int(self.config.peak_min_distance_ms / 1000.0 * sample_rate))

        peaks, peak_props = find_peaks(
            values,
            distance=min_distance_samples,
            prominence=self.config.peak_prominence,
        )

        valleys, valley_props = find_peaks(
            -values,
            distance=min_distance_samples,
            prominence=self.config.peak_prominence,
        )

        extrema = []
        if len(peak_props.get('prominences', [])) > 0:
            for i, idx in enumerate(peaks):
                extrema.append((int(times[idx]), values[idx], 'peak', peak_props['prominences'][i]))
        else:
            for idx in peaks:
                extrema.append((int(times[idx]), values[idx], 'peak', 0.1))

        if len(valley_props.get('prominences', [])) > 0:
            for i, idx in enumerate(valleys):
                extrema.append((int(times[idx]), values[idx], 'valley', valley_props['prominences'][i]))
        else:
            for idx in valleys:
                extrema.append((int(times[idx]), values[idx], 'valley', 0.1))

        extrema.sort(key=lambda x: x[0])

        if not extrema:
            return []

        rng_min = self.config.range_min
        rng_max = self.config.range_max
        rng_mid = (rng_min + rng_max) / 2

        all_prominences = [e[3] for e in extrema]
        max_prom = max(all_prominences) if all_prominences else 1.0
        if max_prom < 1e-8:
            max_prom = 1.0

        actions = []
        for t_ms, val, etype, prominence in extrema:
            strength = min(1.0, (prominence / max_prom) ** 0.5)
            min_stroke = 0.4
            stroke_range = min_stroke + (1.0 - min_stroke) * strength

            if etype == 'peak':
                pos = int(round(rng_mid + (rng_max - rng_mid) * stroke_range))
            else:
                pos = int(round(rng_mid - (rng_mid - rng_min) * stroke_range))

            pos = max(rng_min, min(rng_max, pos))
            actions.append({"at": t_ms, "pos": pos})

        if actions and actions[0]["at"] > int(times[0]) + 50:
            actions.insert(0, {"at": int(times[0]), "pos": int(rng_mid)})

        if actions and actions[-1]["at"] < int(times[-1]) - 50:
            actions.append({"at": int(times[-1]), "pos": int(rng_mid)})

        return actions

    def _fallback_uniform(self, times: np.ndarray, values: np.ndarray) -> list[dict]:
        """Fallback: uniform sampling when peak detection finds too few points."""
        rng_min = self.config.range_min
        rng_max = self.config.range_max
        rng_span = rng_max - rng_min

        step = max(1, len(times) // 200)
        actions = []
        for i in range(0, len(times), step):
            pos = int(round(values[i] * rng_span + rng_min))
            pos = max(rng_min, min(rng_max, pos))
            actions.append({"at": int(times[i]), "pos": pos})

        if int(times[-1]) != actions[-1]["at"]:
            pos = int(round(values[-1] * rng_span + rng_min))
            actions.append({"at": int(times[-1]), "pos": max(rng_min, min(rng_max, pos))})

        return actions

    def apply_manual_edits(self, funscript: dict, edits: list[dict]) -> dict:
        """Apply manual point edits from the timeline editor."""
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
    """Analyze all landmark groups and pick the one with most oscillation energy."""
    from backend.pose_tracker import PoseTracker

    best_group = "feet"
    best_energy = 0.0

    for group_key, group_info in simplified_groups.items():
        curve = PoseTracker.extract_tracking_curve(
            tracking_result, group_info["landmarks"], axis="y"
        )
        if len(curve) < 20:
            continue
        values = np.array([p["value"] for p in curve])

        diff = np.diff(values)
        energy = np.sum(diff ** 2)
        if energy > best_energy:
            best_energy = energy
            best_group = group_key

    return best_group
