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

    def generate_stroke_extrema(self, tracking_curve: list[dict]) -> dict:
        """Full-amplitude 0↔99 while stroking; silence without contact.

        Contact = sustained vertical oscillation in the ROI curve (not
        per-frame flow flags — those punched holes mid-stroke). Black intro
        and flat no-touch stretches hold position.
        """
        if not tracking_curve or len(tracking_curve) < 10:
            return self._empty_funscript()

        times = np.array([p["at"] for p in tracking_curve], dtype=float)
        values = np.array([p["value"] for p in tracking_curve], dtype=float)
        energy = np.array([float(p.get("energy", 0.0)) for p in tracking_curve], dtype=float)
        texture = np.array(
            [float(p.get("texture", 50.0)) for p in tracking_curve], dtype=float
        )
        # Explicit limb↔object distance gate when present
        has_contact_key = any(
            ("contact" in p) or ("active" in p) for p in tracking_curve[: min(20, len(tracking_curve))]
        )
        contact_flag = np.array(
            [
                bool(p.get("contact", p.get("active", True)))
                for p in tracking_curve
            ],
            dtype=bool,
        )

        avg_dt = float(np.median(np.diff(times))) if len(times) > 1 else 33.3
        if avg_dt <= 0:
            avg_dt = 33.3
        sample_rate = 1000.0 / avg_dt

        values = self._smooth(values)
        values = self._rolling_detrend(values, sample_rate)
        if self.config.invert:
            values = -values
        detect = self._rolling_zscore(values, sample_rate)

        osc_active = self._build_contact_mask(
            values, energy, texture, sample_rate
        )
        if has_contact_key:
            # Silence when limb far from object; require some motion while near
            close = max(1, int(round(0.35 * sample_rate)))
            contact_s = np.convolve(
                contact_flag.astype(int),
                np.ones(close * 2 + 1, dtype=int),
                mode="same",
            ) > 0
            active = contact_s & osc_active
            # If contact but osc mask too harsh, keep contact where energy moves
            e_thr = max(0.002, float(np.percentile(energy[contact_s], 40)) * 0.15) if np.any(contact_s) else 0.01
            active = contact_s & (osc_active | (energy >= e_thr))
            active = self._drop_short_runs(
                active, max(2, int(round(0.2 * sample_rate)))
            )
        else:
            active = osc_active
        detect_masked = detect.copy()
        detect_masked[~active] = 0.0

        e_p70 = float(np.percentile(energy[active], 70)) if np.any(active) else 0.0
        base_ms = min(float(self.config.peak_min_distance_ms), 110.0)
        fast_ms = 70.0
        min_distance = max(1, int(base_ms / 1000.0 * sample_rate))
        min_distance_fast = max(1, int(fast_ms / 1000.0 * sample_rate))

        cleaned = self._collect_alternating_extrema(
            detect_masked, min_distance_fast, prominences=(0.35, 0.55, 0.8)
        )
        cleaned = [(i, k) for i, k in cleaned if active[i]]
        cleaned = self._alternating_extrema(detect_masked, cleaned)
        cleaned = self._fill_extrema_gaps_active(
            detect_masked,
            times,
            cleaned,
            active,
            energy,
            min_distance=min_distance,
            min_distance_fast=min_distance_fast,
            energy_fast=max(e_p70, 1e-6),
            max_gap_ms=380.0,
            max_gap_fast_ms=220.0,
        )

        rng_min = self.config.range_min
        rng_max = self.config.range_max
        actions = self._extrema_actions_with_holds(
            times, cleaned, active, rng_min, rng_max
        )

        if len(actions) < 2:
            actions = [
                {"at": int(times[0]), "pos": int(rng_min)},
                {"at": int(times[-1]), "pos": int(rng_min)},
            ]

        actions = self._sanitize_action_list(actions)
        actions = self._collapse_flat_runs(actions)

        return {
            "version": "1.0",
            "inverted": False,
            "range": rng_max - rng_min,
            "actions": actions,
            "metadata": {
                "creator": "FS-Generator",
                "type": "stroke-extrema",
            },
        }

    @staticmethod
    def _collapse_flat_runs(actions: list[dict]) -> list[dict]:
        """Drop consecutive same-pos midpoints; keep first of each run and the end."""
        if len(actions) < 2:
            return actions
        out = [actions[0]]
        for a in actions[1:-1]:
            if a["pos"] == out[-1]["pos"]:
                continue
            out.append(a)
        last = actions[-1]
        if last["pos"] == out[-1]["pos"]:
            out[-1] = {"at": last["at"], "pos": last["pos"]}
        else:
            out.append(last)
        return out

    def generate_absolute_shaft(self, tracking_curve: list[dict]) -> dict:
        """Full-amplitude 0↔99 timed to absolute shaft tip/base.

        Unlike continuous mid-range scripts (weak on devices), this keeps
        OFS-style extrema at 0/99. Peaks fire when the hand is near the tip,
        valleys near the base — using the global shaft curve (no per-bout
        z-score stretch that shifts phase). Fast energy → denser beats.
        """
        if not tracking_curve or len(tracking_curve) < 10:
            return self._empty_funscript()

        times = np.array([p["at"] for p in tracking_curve], dtype=float)
        values = np.array([p["value"] for p in tracking_curve], dtype=float)
        energy = np.array(
            [float(p.get("energy", 0.0)) for p in tracking_curve], dtype=float
        )
        texture = np.array(
            [float(p.get("texture", 50.0)) for p in tracking_curve], dtype=float
        )
        contact_flag = np.array(
            [bool(p.get("contact", p.get("active", True))) for p in tracking_curve],
            dtype=bool,
        )

        avg_dt = float(np.median(np.diff(times))) if len(times) > 1 else 33.3
        if avg_dt <= 0:
            avg_dt = 33.3
        sample_rate = 1000.0 / avg_dt

        # Light smooth on absolute shaft (0=tip, 1=base) — no detrend/zscore
        light = FunscriptGenerator(
            FunscriptConfig(smoothing_window=7, smoothing_poly=2)
        )
        shaft = np.clip(light._smooth(values), 0.0, 1.0)
        # tip high for peak detection when invert (device top = tip)
        detect = (1.0 - shaft) if self.config.invert else shaft.copy()

        osc_active = self._build_contact_mask(shaft, energy, texture, sample_rate)
        close = max(1, int(round(0.35 * sample_rate)))
        contact_s = (
            np.convolve(contact_flag.astype(int), np.ones(close * 2 + 1, dtype=int), mode="same")
            > 0
        )
        e_thr = (
            max(0.002, float(np.percentile(energy[contact_s], 40)) * 0.15)
            if np.any(contact_s)
            else 0.01
        )
        active = contact_s & (osc_active | (energy >= e_thr))
        active = self._drop_short_runs(active, max(2, int(round(0.15 * sample_rate))))

        detect_masked = detect.copy()
        detect_masked[~active] = 0.0

        e_p70 = float(np.percentile(energy[active], 70)) if np.any(active) else 0.0
        # Faster than v1 so quick strokes are not muffled
        min_distance = max(1, int(90.0 / 1000.0 * sample_rate))
        min_distance_fast = max(1, int(55.0 / 1000.0 * sample_rate))

        cleaned = self._collect_alternating_extrema(
            detect_masked, min_distance_fast, prominences=(0.04, 0.08, 0.15, 0.25)
        )
        cleaned = [(i, k) for i, k in cleaned if active[i]]
        cleaned = self._alternating_extrema(detect_masked, cleaned)
        cleaned = self._fill_extrema_gaps_active(
            detect_masked,
            times,
            cleaned,
            active,
            energy,
            min_distance=min_distance,
            min_distance_fast=min_distance_fast,
            energy_fast=max(e_p70, 1e-6),
            max_gap_ms=320.0,
            max_gap_fast_ms=150.0,
        )

        # Snap extrema to true tip/base on the absolute shaft (reduces phase shift)
        snapped: list[tuple[int, str]] = []
        snap_r = max(1, int(round(0.08 * sample_rate)))
        for idx, kind in cleaned:
            lo, hi = max(0, idx - snap_r), min(len(detect) - 1, idx + snap_r)
            if kind == "peak":
                j = lo + int(np.argmax(detect[lo : hi + 1]))
            else:
                j = lo + int(np.argmin(detect[lo : hi + 1]))
            if active[j]:
                snapped.append((j, kind))
            else:
                snapped.append((idx, kind))
        cleaned = self._alternating_extrema(detect_masked, snapped)

        rng_min = self.config.range_min
        rng_max = self.config.range_max
        actions = self._extrema_actions_with_holds(
            times, cleaned, active, rng_min, rng_max
        )
        if len(actions) < 2:
            actions = [
                {"at": int(times[0]), "pos": int(rng_min)},
                {"at": int(times[-1]), "pos": int(rng_min)},
            ]
        actions = self._sanitize_action_list(actions)
        actions = self._collapse_flat_runs(actions)

        return {
            "version": "1.0",
            "inverted": False,
            "range": rng_max - rng_min,
            "actions": actions,
            "metadata": {
                "creator": "FS-Generator",
                "type": "absolute-shaft-extrema",
                "funscript_variant": "v2",
            },
        }

    def generate_contact_continuous(self, tracking_curve: list[dict]) -> dict:
        """Tempo-preserving script from contact-relative Y.

        Follows the actual motion while in contact (no forced 0↔99 beats that
        invent wrong stroke rate). Outside contact → hold last position.
        Amplitude stretched per contact bout via percentiles.
        """
        if not tracking_curve or len(tracking_curve) < 10:
            return self._empty_funscript()

        times = np.array([p["at"] for p in tracking_curve], dtype=float)
        values = np.array([p["value"] for p in tracking_curve], dtype=float)
        contact = np.array(
            [bool(p.get("contact", p.get("active", True))) for p in tracking_curve],
            dtype=bool,
        )

        values = self._smooth(values)
        if self.config.invert:
            values = 1.0 - values

        # Normalize only inside contact runs so idle does not crush amplitude
        norm = np.full_like(values, 0.5)
        n = len(values)
        i = 0
        while i < n:
            if not contact[i]:
                i += 1
                continue
            j = i
            while j < n and contact[j]:
                j += 1
            seg = values[i:j]
            if len(seg) >= 5:
                lo = float(np.percentile(seg, 5))
                hi = float(np.percentile(seg, 95))
                span = hi - lo
                if span < 1e-6:
                    norm[i:j] = 0.5
                else:
                    norm[i:j] = np.clip((seg - lo) / span, 0.0, 1.0)
            elif len(seg) > 0:
                norm[i:j] = np.clip(seg, 0.0, 1.0)
            i = j

        # Hold across non-contact
        held = norm.copy()
        last = float(norm[0])
        for k in range(n):
            if contact[k]:
                last = float(norm[k])
            held[k] = last

        if self.config.stroke_amplify != 1.0:
            held = np.clip(0.5 + (held - 0.5) * self.config.stroke_amplify, 0.0, 1.0)

        rng_min = self.config.range_min
        rng_max = self.config.range_max
        positions = np.round(held * (rng_max - rng_min) + rng_min).astype(int)
        positions = np.clip(positions, rng_min, rng_max)

        actions = self._downsample_continuous(
            times, positions, max_dt_ms=80.0, min_delta_pos=2
        )
        # Ensure bookends
        if actions and actions[0]["at"] > int(times[0]) + 50:
            actions.insert(0, {"at": int(times[0]), "pos": int(positions[0])})
        if actions and actions[-1]["at"] < int(times[-1]) - 50:
            actions.append({"at": int(times[-1]), "pos": int(positions[-1])})

        # Strictly increasing timestamps (players reject unsorted scripts)
        actions = self._sanitize_action_list(actions)

        return {
            "version": "1.0",
            "inverted": False,
            "range": 100,
            "actions": actions,
        }

    @staticmethod
    def _sanitize_action_list(actions: list[dict]) -> list[dict]:
        cleaned = []
        for a in actions:
            try:
                at = int(round(float(a["at"])))
                pos = int(round(float(a["pos"])))
            except Exception:
                continue
            cleaned.append({"at": at, "pos": int(np.clip(pos, 0, 100))})
        cleaned.sort(key=lambda x: x["at"])
        out: list[dict] = []
        for a in cleaned:
            if out and a["at"] == out[-1]["at"]:
                out[-1]["pos"] = a["pos"]
                continue
            if out and a["at"] < out[-1]["at"]:
                continue
            out.append(a)
        return out

    def _build_contact_mask(
        self,
        values: np.ndarray,
        energy: np.ndarray,
        texture: np.ndarray,
        sample_rate: float,
    ) -> np.ndarray:
        """True while there is stroking contact; False for black / no-touch.

        Uses rolling oscillation of Y (hand stroking) — much more stable than
        flickering per-frame flow `active` bits.
        """
        n = len(values)
        if n == 0:
            return np.zeros(0, dtype=bool)

        # ~0.6s window: one slow stroke half-cycle still shows variance
        win = max(7, int(round(0.6 * sample_rate)) | 1)
        kernel = np.ones(win, dtype=float) / win
        mu = np.convolve(values, kernel, mode="same")
        var = np.convolve((values - mu) ** 2, kernel, mode="same")
        roll_std = np.sqrt(np.maximum(var, 0.0))

        e_win = max(5, int(round(0.35 * sample_rate)) | 1)
        e_ker = np.ones(e_win, dtype=float) / e_win
        e_smooth = np.convolve(energy, e_ker, mode="same")

        # Black / empty ROI
        blank = texture < 6.5

        # Adaptive floor: below this = no contact (flat hold / away)
        # Keep low enough that weaker mid-strokes stay ON.
        if np.any(~blank):
            std_ref = float(np.percentile(roll_std[~blank], 40))
        else:
            std_ref = float(np.percentile(roll_std, 40))
        std_thr = max(0.004, std_ref * 0.22)

        if np.any(~blank):
            e_ref = float(np.percentile(e_smooth[~blank], 35))
        else:
            e_ref = float(np.percentile(e_smooth, 35))
        e_thr = max(0.05, e_ref * 0.18)

        stroking = (roll_std >= std_thr) | (e_smooth >= e_thr)
        active = stroking & (~blank)

        # Stickiness: fill brief dips inside a stroke bout (~0.45s)
        close = max(1, int(round(0.45 * sample_rate)))
        padded = np.convolve(
            active.astype(int), np.ones(close * 2 + 1, dtype=int), mode="same"
        )
        active = (padded > 0) & (~blank)

        # Drop only very short blips (<250ms) — noise, not real contact
        min_run = max(2, int(round(0.25 * sample_rate)))
        return self._drop_short_runs(active, min_run)

    @staticmethod
    def _drop_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
        out = mask.copy()
        n = len(out)
        i = 0
        while i < n:
            if not out[i]:
                i += 1
                continue
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_len:
                out[i:j] = False
            i = j
        return out

    def _fill_extrema_gaps_active(
        self,
        values: np.ndarray,
        times: np.ndarray,
        cleaned: list[tuple[int, str]],
        active: np.ndarray,
        energy: np.ndarray,
        min_distance: int,
        min_distance_fast: int,
        energy_fast: float,
        max_gap_ms: float = 380.0,
        max_gap_fast_ms: float = 220.0,
    ) -> list[tuple[int, str]]:
        """Gap-fill inside active contact only; faster motion → tighter gaps."""
        if len(cleaned) < 2:
            return cleaned

        out: list[tuple[int, str]] = [cleaned[0]]
        for a, b in zip(cleaned, cleaned[1:]):
            i0, k0 = a
            i1, k1 = b
            # If the span crosses idle, don't invent strokes across it
            if not np.all(active[i0 : i1 + 1]):
                out.append(b)
                continue

            gap_ms = float(times[i1] - times[i0])
            e_mid = float(np.median(energy[i0 : i1 + 1]))
            fast = e_mid >= energy_fast
            gap_lim = max_gap_fast_ms if fast else max_gap_ms
            md = min_distance_fast if fast else min_distance
            span = float(np.max(values[i0 : i1 + 1]) - np.min(values[i0 : i1 + 1]))

            if gap_ms <= gap_lim or span < 0.2 or i1 - i0 < md * 2:
                out.append(b)
                continue

            n_insert = max(2, int(np.ceil(gap_ms / gap_lim)))
            if k0 != k1 and n_insert % 2 == 1:
                n_insert += 1
            if k0 == k1 and n_insert % 2 == 0:
                n_insert += 1
            n_insert = min(n_insert, max(1, (i1 - i0) // max(1, md) - 1))
            kind = "valley" if k0 == "peak" else "peak"
            for s in range(1, n_insert + 1):
                j = i0 + int(round((i1 - i0) * (s / (n_insert + 1))))
                rad = max(1, md)
                lo = max(i0 + 1, j - rad)
                hi = min(i1 - 1, j + rad)
                if hi <= lo or not active[j]:
                    continue
                if kind == "peak":
                    j = lo + int(np.argmax(values[lo : hi + 1]))
                else:
                    j = lo + int(np.argmin(values[lo : hi + 1]))
                if active[j]:
                    out.append((j, kind))
                kind = "valley" if kind == "peak" else "peak"
            out.append(b)

        return self._alternating_extrema(values, out)

    def _extrema_actions_with_holds(
        self,
        times: np.ndarray,
        cleaned: list[tuple[int, str]],
        active: np.ndarray,
        rng_min: int,
        rng_max: int,
    ) -> list[dict]:
        """Emit 0/99 on extrema; hold last pos across idle/black stretches."""
        actions: list[dict] = []
        hold_pos = rng_min

        # Leading idle (black intro): park at bottom
        if len(times) and not active[0]:
            actions.append({"at": int(times[0]), "pos": int(hold_pos)})

        for idx, kind in cleaned:
            pos = int(rng_max if kind == "peak" else rng_min)
            hold_pos = pos
            actions.append({"at": int(times[idx]), "pos": pos})

        # Mark idle segment boundaries as holds so devices don't lerp strokes
        # across no-contact gaps between stroke clusters
        if cleaned:
            for a, b in zip(cleaned, cleaned[1:]):
                i0, i1 = a[0], b[0]
                if i1 <= i0 + 1:
                    continue
                if np.all(active[i0 : i1 + 1]):
                    continue
                # first inactive after a
                inactive = np.where(~active[i0 + 1 : i1])[0]
                if len(inactive) == 0:
                    continue
                j = i0 + 1 + int(inactive[0])
                pos_hold = int(rng_max if a[1] == "peak" else rng_min)
                t_hold = int(times[j])
                if not actions or actions[-1]["at"] != t_hold:
                    # insert chronologically later — rebuild sorted at end
                    actions.append({"at": t_hold, "pos": pos_hold})

        if len(times):
            end_pos = hold_pos
            if not active[-1]:
                end_pos = hold_pos
            if not actions or actions[-1]["at"] != int(times[-1]):
                actions.append({"at": int(times[-1]), "pos": int(end_pos)})

        actions.sort(key=lambda a: a["at"])
        # Dedup same timestamp
        dedup: list[dict] = []
        for a in actions:
            if dedup and dedup[-1]["at"] == a["at"]:
                dedup[-1] = a
            else:
                dedup.append(a)
        return dedup

    def _rolling_detrend(self, values: np.ndarray, sample_rate: float) -> np.ndarray:
        """Subtract slow baseline (~2s) without wiping stroke oscillations."""
        win = max(5, int(round(sample_rate * 2.0)) | 1)
        if len(values) < win:
            return values - float(np.mean(values))
        kernel = np.ones(win, dtype=float) / win
        baseline = np.convolve(values, kernel, mode="same")
        return values - baseline

    def _rolling_zscore(self, values: np.ndarray, sample_rate: float) -> np.ndarray:
        """Local z-score so quieter sections still produce detectable turns."""
        win = max(9, int(round(sample_rate * 1.5)) | 1)
        if len(values) < win:
            std = float(np.std(values)) or 1.0
            return (values - float(np.mean(values))) / std
        kernel = np.ones(win, dtype=float) / win
        mu = np.convolve(values, kernel, mode="same")
        var = np.convolve((values - mu) ** 2, kernel, mode="same")
        std = np.sqrt(np.maximum(var, 1e-8))
        return (values - mu) / (std + 1e-6)

    def _collect_alternating_extrema(
        self,
        values: np.ndarray,
        min_distance: int,
        prominences: tuple[float, ...] = (0.02, 0.04),
    ) -> list[tuple[int, str]]:
        """Merge peak detections across prominences, keep alternating extremes."""
        peak_idxs: set[int] = set()
        valley_idxs: set[int] = set()
        for prom in prominences:
            p, _ = find_peaks(values, distance=min_distance, prominence=prom)
            v, _ = find_peaks(-values, distance=min_distance, prominence=prom)
            peak_idxs.update(int(i) for i in p)
            valley_idxs.update(int(i) for i in v)

        extrema = [(i, "peak") for i in peak_idxs] + [(i, "valley") for i in valley_idxs]
        extrema.sort(key=lambda x: x[0])
        return self._alternating_extrema(values, extrema)

    def _alternating_extrema(
        self, values: np.ndarray, extrema: list[tuple[int, str]]
    ) -> list[tuple[int, str]]:
        cleaned: list[tuple[int, str]] = []
        for idx, kind in extrema:
            if cleaned and cleaned[-1][1] == kind:
                prev_idx, _ = cleaned[-1]
                if kind == "peak":
                    if values[idx] >= values[prev_idx]:
                        cleaned[-1] = (idx, kind)
                else:
                    if values[idx] <= values[prev_idx]:
                        cleaned[-1] = (idx, kind)
                continue
            cleaned.append((idx, kind))
        return cleaned

    def _fill_extrema_gaps(
        self,
        values: np.ndarray,
        times: np.ndarray,
        cleaned: list[tuple[int, str]],
        min_distance: int,
        max_gap_ms: float = 400.0,
    ) -> list[tuple[int, str]]:
        """In long gaps, insert an alternating chain of local turns.

        Inserting a single opposite point between peak→valley used to be merged
        away (two valleys in a row). Place evenly spaced alternating extrema
        instead whenever the window still has motion.
        """
        if len(cleaned) < 2:
            return cleaned

        out: list[tuple[int, str]] = [cleaned[0]]
        for a, b in zip(cleaned, cleaned[1:]):
            i0, k0 = a
            i1, k1 = b
            gap_ms = float(times[i1] - times[i0])
            span = float(np.max(values[i0 : i1 + 1]) - np.min(values[i0 : i1 + 1]))

            if gap_ms <= max_gap_ms or span < 0.15 or i1 - i0 < min_distance * 2:
                out.append(b)
                continue

            # peak→valley needs an even chain (V,P,...,P) or the final
            # valley merges with endpoint and the gap never shrinks.
            n_insert = max(2, int(np.ceil(gap_ms / max_gap_ms)))
            if k0 != k1 and n_insert % 2 == 1:
                n_insert += 1
            if k0 == k1 and n_insert % 2 == 0:
                n_insert += 1
            n_insert = min(n_insert, max(1, (i1 - i0) // max(1, min_distance) - 1))
            kind = "valley" if k0 == "peak" else "peak"
            for s in range(1, n_insert + 1):
                # Target index along the gap
                j = i0 + int(round((i1 - i0) * (s / (n_insert + 1))))
                # Snap to local max/min in a small neighborhood
                rad = max(1, min_distance)
                lo = max(i0 + 1, j - rad)
                hi = min(i1 - 1, j + rad)
                if hi <= lo:
                    continue
                if kind == "peak":
                    j = lo + int(np.argmax(values[lo : hi + 1]))
                else:
                    j = lo + int(np.argmin(values[lo : hi + 1]))
                out.append((j, kind))
                kind = "valley" if kind == "peak" else "peak"
            out.append(b)

        return self._alternating_extrema(values, out)

    def generate_continuous(
        self,
        tracking_curve: list[dict],
        max_dt_ms: float = 100.0,
        percentile_clip: bool = True,
        roi_scaled: bool = False,
    ) -> dict:
        """Map smoothed curve to funscript without peak remapping.

        roi_scaled=True: values are already 0-1 inside the ROI box (top→bottom).
        Do NOT min-max stretch — the rectangle defines amplitude.
        """
        if not tracking_curve or len(tracking_curve) < 2:
            return self._empty_funscript()

        times = np.array([p["at"] for p in tracking_curve], dtype=float)
        values = np.array([p["value"] for p in tracking_curve], dtype=float)

        values = self._smooth(values)

        if roi_scaled:
            # Keep absolute ROI mapping; only clip after smooth overshoot
            values = np.clip(values, 0.0, 1.0)
            if self.config.invert:
                values = 1.0 - values
        elif percentile_clip:
            # Full 0-100% from observed hand motion (MTFG-style normalize)
            values = self._normalize_percentile(values)
            if self.config.invert:
                values = 1.0 - values
        else:
            values = self._normalize_full_range(values)
            if self.config.invert:
                values = 1.0 - values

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
                "type": "roi-amplitude" if roi_scaled else "hand-roi-normalized",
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
