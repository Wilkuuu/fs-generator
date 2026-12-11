"""Offline: video → pose + object track + contact funscript → final.funscript."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from backend.funscript import FunscriptConfig, FunscriptGenerator
from backend.object_tracker import (
    ObjectRoi,
    extract_contact_object_curve,
    track_object,
)
from backend.pose_tracker import PoseTracker

log = logging.getLogger("fs-generator.offline")


def estimate_object_roi_from_pose(
    tracking_result,
    pad_w: float = 0.16,
    pad_h: float = 0.24,
) -> ObjectRoi:
    """Estimate penis/dildo box from the *stroking locus*, not raw hips.

    Hip midpoint alone is often left of the shaft (camera angle). Pure hand
    midpoints would make hands \"always in contact\". Instead collect hand
    positions only on frames with strong vertical hand motion below the hips
    — that is where contact actually happens — and size the box around that
    cluster. Fall back to hips+offset when motion samples are scarce.
    """
    hips_x, hips_y = [], []
    # (x, y, |dy|) per visible hand landmark below hips
    motion_samples: list[tuple[float, float, float]] = []
    prev_hand_y: dict[int, float] = {}

    for frame in tracking_result.frames:
        if not frame.landmarks or len(frame.landmarks) < 25:
            continue
        hx, hy = [], []
        for hid in (23, 24):
            lm = frame.landmarks[hid]
            if lm["visibility"] > 0.4:
                hx.append(lm["x"])
                hy.append(lm["y"])
        if not hx:
            continue
        hxm, hym = sum(hx) / len(hx), sum(hy) / len(hy)
        hips_x.append(hxm)
        hips_y.append(hym)

        for hid in (15, 16, 17, 18, 19, 20, 21, 22):
            lm = frame.landmarks[hid]
            if lm["visibility"] <= 0.5:
                continue
            if lm["y"] < hym - 0.02:
                continue
            y = float(lm["y"])
            prev = prev_hand_y.get(hid)
            prev_hand_y[hid] = y
            if prev is None:
                continue
            dy = abs(y - prev)
            if dy >= 0.012:
                motion_samples.append((float(lm["x"]), y, dy))

    if hips_x:
        hip_cx = float(np.median(hips_x))
        hip_cy = float(np.median(hips_y)) + 0.12
    else:
        hip_cx, hip_cy = 0.5, 0.58

    if len(motion_samples) >= 80:
        arr = np.array(motion_samples)
        # Weight by motion magnitude so fast strokes dominate the locus
        w = arr[:, 2]
        w = w / max(float(w.sum()), 1e-9)
        cx = float(np.sum(arr[:, 0] * w))
        cy = float(np.sum(arr[:, 1] * w))
        # Keep near hips vertically; allow horizontal pull to shaft
        cy = 0.35 * hip_cy + 0.65 * cy
        cx = 0.25 * hip_cx + 0.75 * cx
        # Adaptive box from stroke-locus spread
        sx = float(np.std(arr[:, 0]))
        sy = float(np.std(arr[:, 1]))
        pad_w = float(np.clip(max(pad_w, 2.5 * sx), 0.12, 0.28))
        pad_h = float(np.clip(max(pad_h, 2.8 * sy), 0.16, 0.36))
    else:
        cx, cy = hip_cx, hip_cy

    x = float(np.clip(cx - pad_w / 2, 0.0, 1.0 - pad_w))
    y = float(np.clip(cy - pad_h / 2, 0.0, 1.0 - pad_h))
    return ObjectRoi(x=x, y=y, w=pad_w, h=pad_h)


def funscript_stats(actions: list[dict]) -> dict:
    if len(actions) < 2:
        return {"n": len(actions)}
    pos = [a["pos"] for a in actions]
    dpos = [abs(pos[i + 1] - pos[i]) for i in range(len(pos) - 1)]
    dts = [actions[i + 1]["at"] - actions[i]["at"] for i in range(len(actions) - 1)]
    return {
        "n": len(actions),
        "duration_ms": actions[-1]["at"] - actions[0]["at"],
        "pos_min": min(pos),
        "pos_max": max(pos),
        "median_abs_dpos": sorted(dpos)[len(dpos) // 2],
        "median_dt_ms": sorted(dts)[len(dts) // 2],
        "pct_extreme": 100.0 * sum(1 for p in pos if p <= 5 or p >= 94) / len(pos),
    }


def generate_for_video(
    video_path: Path,
    out_path: Path,
    use_heavy: bool = False,
    track_fps: float = 8.0,
    pose_cache: Path | None = None,
) -> dict:
    import pickle

    cache = pose_cache or (video_path.parent / ".fs_pose_cache.pkl")
    pose = None
    if cache.exists():
        try:
            log.info("Loading pose cache: %s", cache)
            pose = pickle.loads(cache.read_bytes())
        except Exception as e:
            log.warning("Pose cache unreadable (%s) — reprocessing", e)

    if pose is None:
        log.info("Pose processing: %s", video_path)
        tracker = PoseTracker(use_heavy=use_heavy)

        def on_pose(frame_idx, total, landmarks, ts):
            if frame_idx % 200 == 0:
                pct = 100.0 * frame_idx / max(total, 1)
                log.info("Pose %.1f%% (%d/%d)", pct, frame_idx, total)

        pose = tracker.process_video(str(video_path), video_id="offline", on_progress=on_pose)
        try:
            cache.write_bytes(pickle.dumps(pose, protocol=pickle.HIGHEST_PROTOCOL))
            log.info("Wrote pose cache: %s", cache)
        except Exception as e:
            log.warning("Could not write pose cache: %s", e)

    log.info("Pose done: %d frames, %.1fs", pose.frame_count, pose.duration_ms / 1000.0)

    roi = estimate_object_roi_from_pose(pose)
    log.info("Estimated object ROI: %s", roi)

    # Seed object track around first strong hand-close moment
    seed_ms = 0.0
    for frame in pose.frames:
        if not frame.landmarks or len(frame.landmarks) < 17:
            continue
        l, r = frame.landmarks[15], frame.landmarks[16]
        if l["visibility"] > 0.5 and r["visibility"] > 0.5:
            if abs(l["x"] - r["x"]) < 0.15 and abs(l["y"] - r["y"]) < 0.15:
                seed_ms = float(frame.timestamp_ms)
                break
    log.info("Object track seed @ %.1f ms", seed_ms)

    def on_obj(cur, total, pct):
        if int(pct) % 10 == 0:
            log.info("Object track %.0f%%", pct)

    obj = track_object(
        str(video_path),
        roi,
        start_time_ms=seed_ms,
        on_progress=on_obj,
        target_track_fps=track_fps,
    )
    log.info("Object track: mode=%s degraded=%s", obj.mode, obj.degraded)

    curve = extract_contact_object_curve(pose, obj, contact_pad=0.35)
    contact_frac = sum(1 for p in curve if p["contact"]) / max(len(curve), 1)
    log.info("Contact curve: %d pts, contact_frac=%.2f", len(curve), contact_frac)

    gen = FunscriptGenerator(FunscriptConfig(invert=True, stroke_amplify=1.15))
    # v1: OFS-style peak/valley (full 0↔99 beats) — keep as fallback
    fs_v1 = gen.generate_stroke_extrema(curve)
    # v2: absolute shaft map tip→99 / base→0 + dense fast sections
    fs_v2 = gen.generate_absolute_shaft(curve)
    continuous = gen.generate_contact_continuous(curve)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    v1_path = out_path.with_name(out_path.stem + ".v1.funscript")
    v2_path = out_path.with_name(out_path.stem + ".v2.funscript")

    # Preserve existing final as emergency v1 once; never overwrite that fallback
    if not v1_path.exists():
        if out_path.exists():
            v1_path.write_text(out_path.read_text())
            log.info("Preserved previous final as fallback: %s", v1_path)
        else:
            v1_path.write_text(json.dumps(fs_v1, indent=2))
            log.info("Wrote fallback %s", v1_path)
    else:
        log.info("Keeping existing fallback: %s", v1_path)

    v2_path.write_text(json.dumps(fs_v2, indent=2))
    # Keep primary final as v1-style extrema (safe default); v2 is experimental
    if not out_path.exists() and v1_path.exists():
        out_path.write_text(v1_path.read_text())
    elif not out_path.exists():
        out_path.write_text(json.dumps(fs_v1, indent=2))
    cont_path = out_path.with_name(out_path.stem + ".continuous.funscript")
    cont_path.write_text(json.dumps(continuous, indent=2))

    stats_v1 = funscript_stats(fs_v1["actions"])
    stats = funscript_stats(fs_v2["actions"])
    log.info("Kept primary final (v1-style); fallback=%s stats=%s", v1_path, stats_v1)
    log.info("Wrote %s (v2 absolute extrema) stats=%s", v2_path, stats)
    return {
        "funscript": fs_v1,
        "funscript_v2": fs_v2,
        "stats": stats_v1,
        "stats_v2": stats,
        "roi": roi.__dict__,
        "contact_frac": contact_frac,
        "continuous_path": str(cont_path),
        "v1_path": str(v1_path),
        "v2_path": str(v2_path),
        "curve": curve,
    }


def _refine_to_extrema(continuous: dict, curve: list[dict] | None = None) -> dict:
    """Peak/valley 0↔99 only inside contact; hold across no-contact gaps."""
    from scipy.signal import find_peaks, savgol_filter

    acts = continuous.get("actions") or []
    if len(acts) < 10:
        return continuous
    times = np.array([a["at"] for a in acts], dtype=float)
    pos = np.array([a["pos"] for a in acts], dtype=float)

    # Contact mask on action timeline (default True if unknown)
    if curve:
        c_t = np.array([p["at"] for p in curve], dtype=float)
        c_v = np.array([1.0 if p.get("contact") else 0.0 for p in curve], dtype=float)
        contact_on_acts = np.interp(times, c_t, c_v) >= 0.5
    else:
        contact_on_acts = np.ones(len(times), dtype=bool)

    grid = np.arange(times[0], times[-1], 40.0)
    pos_i = np.interp(grid, times, pos)
    contact_g = np.interp(grid, times, contact_on_acts.astype(float)) >= 0.5

    win = min(11, len(pos_i) // 2 * 2 - 1)
    if win >= 5:
        pos_i = savgol_filter(pos_i, win, 3)

    # Local motion gate — flat holds (no contact) must not become strokes
    ker = np.ones(7) / 7.0
    mu = np.convolve(pos_i, ker, mode="same")
    var = np.convolve((pos_i - mu) ** 2, ker, mode="same")
    moving = np.sqrt(np.maximum(var, 0.0)) >= 3.0
    active = contact_g & moving

    span = float(pos_i.max() - pos_i.min())
    p = (pos_i - pos_i.min()) / max(span, 1e-6)
    p_masked = p.copy()
    p_masked[~active] = np.nan

    min_dist = max(1, int(120 / 40))
    # find_peaks does not like nan — fill inactive with local hold
    p_fill = p.copy()
    last = float(p[0])
    for i in range(len(p_fill)):
        if active[i]:
            last = float(p[i])
        else:
            p_fill[i] = last

    peaks, _ = find_peaks(p_fill, distance=min_dist, prominence=0.06)
    valleys, _ = find_peaks(-p_fill, distance=min_dist, prominence=0.06)
    peaks = [i for i in peaks if active[i]]
    valleys = [i for i in valleys if active[i]]

    ext = sorted(
        [(int(grid[i]), "peak") for i in peaks]
        + [(int(grid[i]), "valley") for i in valleys]
    )
    cleaned: list[tuple[int, str]] = []
    for t, k in ext:
        if cleaned and cleaned[-1][1] == k:
            continue
        cleaned.append((t, k))

    # Gap-fill ONLY when the whole gap is active contact+motion
    out_ext: list[tuple[int, str]] = [cleaned[0]] if cleaned else []
    for a, b in zip(cleaned, cleaned[1:]):
        gap = b[0] - a[0]
        ia = int(np.argmin(np.abs(grid - a[0])))
        ib = int(np.argmin(np.abs(grid - b[0])))
        if ia > ib:
            ia, ib = ib, ia
        gap_active = bool(np.mean(active[ia : ib + 1]) > 0.7) if ib > ia else False
        if gap <= 420 and gap_active:
            out_ext.append(b)
            continue
        if not gap_active or gap <= 420:
            # no-contact / idle bridge: do not invent strokes
            out_ext.append(b)
            continue
        n = max(2, int(np.ceil(gap / 350)))
        if a[1] != b[1] and n % 2 == 1:
            n += 1
        if a[1] == b[1] and n % 2 == 0:
            n += 1
        kind = "valley" if a[1] == "peak" else "peak"
        for s in range(1, n + 1):
            tt = a[0] + int(round((b[0] - a[0]) * (s / (n + 1))))
            gi = int(np.argmin(np.abs(grid - tt)))
            if not active[gi]:
                continue
            lo, hi = max(0, gi - 3), min(len(grid) - 1, gi + 3)
            if kind == "peak":
                gi = lo + int(np.argmax(p_fill[lo : hi + 1]))
            else:
                gi = lo + int(np.argmin(p_fill[lo : hi + 1]))
            if active[gi]:
                out_ext.append((int(grid[gi]), kind))
            kind = "valley" if kind == "peak" else "peak"
        out_ext.append(b)

    cleaned2: list[tuple[int, str]] = []
    for t, k in out_ext:
        if cleaned2 and cleaned2[-1][1] == k:
            continue
        cleaned2.append((t, k))

    actions = [{"at": int(t), "pos": 99 if k == "peak" else 0} for t, k in cleaned2]

    # Explicit holds at contact→idle edges so devices don't lerp across silence
    if curve:
        prev_c = False
        hold_pos = 0
        edge_holds = []
        for pt in curve:
            c = bool(pt.get("contact"))
            if prev_c and not c:
                edge_holds.append({"at": int(pt["at"]), "pos": hold_pos})
            if c:
                # approximate hold as last action pos near this time
                hold_pos = 99  # will be overwritten by nearest action below
            prev_c = c
        # map hold_pos from nearest prior action
        if actions:
            for h in edge_holds:
                prior = [a for a in actions if a["at"] <= h["at"]]
                if prior:
                    h["pos"] = prior[-1]["pos"]
            actions.extend(edge_holds)

    if actions and actions[0]["at"] > int(times[0]) + 50:
        actions.insert(0, {"at": int(times[0]), "pos": actions[0]["pos"]})
    if actions and actions[-1]["at"] < int(times[-1]) - 50:
        actions.append({"at": int(times[-1]), "pos": actions[-1]["pos"]})
    actions = _sanitize_actions(actions)
    return {
        "version": "1.0",
        "inverted": False,
        "range": 100,
        "actions": actions,
    }


def _sanitize_actions(actions: list[dict]) -> list[dict]:
    """Players reject unsorted / duplicate timestamps."""
    cleaned = []
    for a in actions:
        try:
            at = int(round(float(a["at"])))
            pos = int(round(float(a["pos"])))
        except Exception:
            continue
        cleaned.append({"at": at, "pos": max(0, min(100, pos))})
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


def compare_to_refs(generated: dict, ref_paths: list[Path]) -> list[dict]:
    rows = [{"name": "generated", **generated}]
    for p in ref_paths:
        if not p.exists():
            continue
        fs = json.loads(p.read_text())
        rows.append({"name": p.name, **funscript_stats(fs.get("actions", []))})
    return rows


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--heavy", action="store_true")
    ap.add_argument("--compare", nargs="*", type=Path, default=None)
    args = ap.parse_args(argv)

    video = args.video
    out = args.output or (video.parent / "final.funscript")
    result = generate_for_video(video, out, use_heavy=args.heavy)

    compare = args.compare
    if compare is None:
        compare = [
            video.parent / "untitled.funscript",
            video.parent / "Whos' my good boy_ _ Gentle dom JOI.funscript",
        ]
    rows = compare_to_refs(result["stats"], compare)
    print("\n=== Comparison ===")
    for r in rows:
        print(
            f"{r['name']}: n={r.get('n')} med|dpos|={r.get('median_abs_dpos')} "
            f"med_dt={r.get('median_dt_ms')} pos={r.get('pos_min')}-{r.get('pos_max')} "
            f"extreme%={r.get('pct_extreme')}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
