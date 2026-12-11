"""Object ROI tracking and relative limb↔object curve extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Callable, Optional

import cv2
import numpy as np

from backend.pose_tracker import TrackingResult

log = logging.getLogger("fs-generator")


class TemplateTracker:
    """Simple template-matching tracker as fallback when OpenCV CSRT/KCF missing."""

    def __init__(self):
        self.template = None
        self.bbox = None  # x, y, w, h
        self.frame_shape = None

    def init(self, frame, bbox):
        x, y, w, h = [int(v) for v in bbox]
        x, y = max(0, x), max(0, y)
        h_frame, w_frame = frame.shape[:2]
        w = min(w, w_frame - x)
        h = min(h, h_frame - y)
        self.bbox = (x, y, w, h)
        self.template = frame[y:y + h, x:x + w].copy()
        self.frame_shape = frame.shape
        return True

    def update(self, frame):
        if self.template is None or self.template.size == 0:
            return False, self.bbox

        x, y, w, h = self.bbox
        pad = max(w, h)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(frame.shape[1], x + w + pad)
        y1 = min(frame.shape[0], y + h + pad)
        search = frame[y0:y1, x0:x1]
        if search.shape[0] < h or search.shape[1] < w:
            return False, self.bbox

        res = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.35:
            return False, self.bbox

        nx = x0 + max_loc[0]
        ny = y0 + max_loc[1]
        self.bbox = (nx, ny, w, h)
        # Mild template refresh
        patch = frame[ny:ny + h, nx:nx + w]
        if patch.shape[:2] == self.template.shape[:2]:
            self.template = cv2.addWeighted(self.template, 0.9, patch, 0.1, 0)
        return True, self.bbox


def _create_tracker():
    """Prefer CSRT, then KCF, then template matching."""
    creators = []
    if hasattr(cv2, "TrackerCSRT_create"):
        creators.append(cv2.TrackerCSRT_create)
    if hasattr(cv2, "legacy"):
        if hasattr(cv2.legacy, "TrackerCSRT_create"):
            creators.append(cv2.legacy.TrackerCSRT_create)
        if hasattr(cv2.legacy, "TrackerKCF_create"):
            creators.append(cv2.legacy.TrackerKCF_create)
    if hasattr(cv2, "TrackerKCF_create"):
        creators.append(cv2.TrackerKCF_create)

    for create in creators:
        try:
            return create()
        except Exception:
            continue
    return TemplateTracker()


@dataclass
class ObjectRoi:
    x: float  # normalized 0-1 top-left
    y: float
    w: float
    h: float


@dataclass
class ObjectTrackResult:
    mode: str  # "static" | "moving" | "hand-flow"
    degraded: bool
    frames: list = field(default_factory=list)  # {at, cx, cy, w, h, ok}
    start_cx: float = 0.5
    start_cy: float = 0.5
    # Optical-flow hand point path (normalized), used for 0-100% amplitude
    points: list = field(default_factory=list)  # {at, x, y, ok}
    roi: Optional[ObjectRoi] = None


def _norm_roi_to_pixels(roi: ObjectRoi, width: int, height: int) -> tuple[int, int, int, int]:
    x = int(round(roi.x * width))
    y = int(round(roi.y * height))
    w = max(2, int(round(roi.w * width)))
    h = max(2, int(round(roi.h * height)))
    x = max(0, min(width - 2, x))
    y = max(0, min(height - 2, y))
    w = min(w, width - x)
    h = min(h, height - y)
    return x, y, w, h


def _pixels_to_norm(bx: float, by: float, bw: float, bh: float,
                    width: int, height: int) -> tuple[float, float, float, float, float, float]:
    """Return (x, y, w, h, cx, cy) in normalized 0-1 coords."""
    return (
        bx / width,
        by / height,
        bw / width,
        bh / height,
        (bx + bw / 2) / width,
        (by + bh / 2) / height,
    )


def _extract_template(frame, bbox):
    x, y, w, h = [int(v) for v in bbox]
    x, y = max(0, x), max(0, y)
    h_f, w_f = frame.shape[:2]
    w = min(w, w_f - x)
    h = min(h, h_f - y)
    if w < 4 or h < 4:
        return None, (x, y, max(w, 1), max(h, 1))
    return frame[y:y + h, x:x + w].copy(), (x, y, w, h)


def _match_template(frame, template, bbox, search_scale: float = 2.5, min_score: float = 0.42):
    """Re-find template near last bbox. Returns (ok, bbox, score)."""
    if template is None or template.size == 0:
        return False, bbox, 0.0
    x, y, w, h = [int(v) for v in bbox]
    pad = int(max(w, h) * search_scale)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(frame.shape[1], x + w + pad)
    y1 = min(frame.shape[0], y + h + pad)
    search = frame[y0:y1, x0:x1]
    th, tw = template.shape[:2]
    if search.shape[0] < th or search.shape[1] < tw:
        return False, bbox, 0.0
    # Match on grayscale for stability
    if len(search.shape) == 3:
        search_g = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        tmpl_g = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if len(template.shape) == 3 else template
    else:
        search_g, tmpl_g = search, template
    res = cv2.matchTemplate(search_g, tmpl_g, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < min_score:
        return False, bbox, float(max_val)
    nx, ny = x0 + max_loc[0], y0 + max_loc[1]
    return True, (nx, ny, tw, th), float(max_val)


def track_object(
    video_path: str,
    roi: ObjectRoi,
    start_time_ms: float = 0.0,
    static_threshold: float = 0.02,
    max_interp_gap_ms: float = 500.0,
    on_progress: Optional[Callable] = None,
    target_track_fps: float = 3.0,
) -> ObjectTrackResult:
    """Track ROI across the video with CSRT + periodic template re-lock.

    Template matching re-anchors when CSRT fails or drifts, so the penis/dildo
    box is not lost over long clips.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise ValueError("Video has no frames")

    stride = max(1, int(round(fps / max(1.0, target_track_fps))))
    start_frame = int(round((start_time_ms / 1000.0) * fps))
    start_frame = max(0, min(frame_count - 1, start_frame))

    px, py, pw, ph = _norm_roi_to_pixels(roi, width, height)
    start_cx = (px + pw / 2) / width
    start_cy = (py + ph / 2) / height
    nx0, ny0, nw0, nh0, _, _ = _pixels_to_norm(px, py, pw, ph, width, height)

    raw: list[Optional[dict]] = [None] * frame_count

    # Frames before ROI time: hold start bbox
    for i in range(start_frame):
        at_ms = (i / fps) * 1000.0
        raw[i] = {
            "at": round(at_ms, 1),
            "cx": round(start_cx, 5),
            "cy": round(start_cy, 5),
            "w": round(nw0, 5),
            "h": round(nh0, 5),
            "ok": True,
        }

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise ValueError("Cannot read start frame for object ROI")

    seed_bbox = (px, py, pw, ph)
    template, seed_bbox = _extract_template(frame, seed_bbox)
    anchor_template = template.copy() if template is not None else None
    cur_bbox = seed_bbox
    tracker = _create_tracker()
    tracker.init(frame, cur_bbox)

    at0 = (start_frame / fps) * 1000.0
    raw[start_frame] = {
        "at": round(at0, 1),
        "cx": round(start_cx, 5),
        "cy": round(start_cy, 5),
        "w": round(nw0, 5),
        "h": round(nh0, 5),
        "ok": True,
    }

    targets = list(range(start_frame + stride, frame_count, stride))
    if not targets or targets[-1] != frame_count - 1:
        last = frame_count - 1
        if last > start_frame and (not targets or targets[-1] != last):
            targets.append(last)

    work_total = max(1, len(targets))
    log.info(
        "Object track start: frames=%d start=%d stride=%d samples=%d (~%.1f track-fps)",
        frame_count, start_frame, stride, work_total + 1, fps / stride,
    )
    if on_progress:
        on_progress(0, work_total, 0.0)

    nw, nh = nw0, nh0
    last_report = -1
    prev = start_frame
    relock_every = max(3, int(round(2.0 * fps / stride)))  # ~2s
    fail_streak = 0

    for ti, target in enumerate(targets):
        for _ in range(prev + 1, target):
            if not cap.grab():
                break
        ret, frame = cap.read()
        if not ret:
            break

        at_ms = (target / fps) * 1000.0
        ok, bbox = tracker.update(frame)
        score = 1.0
        if ok:
            bx, by, bw, bh = [int(v) for v in bbox]
            # Reject insane size jumps (tracker latch onto wrong region)
            size_ratio = (bw * bh) / max(pw * ph, 1)
            if size_ratio < 0.35 or size_ratio > 3.0:
                ok = False
            else:
                cur_bbox = (bx, by, bw, bh)

        need_relock = (not ok) or (ti % relock_every == 0) or fail_streak > 0
        if need_relock and anchor_template is not None:
            mok, mbbox, score = _match_template(
                frame, anchor_template, cur_bbox, search_scale=3.0, min_score=0.40
            )
            if not mok and template is not None:
                mok, mbbox, score = _match_template(
                    frame, template, cur_bbox, search_scale=3.5, min_score=0.38
                )
            if mok:
                cur_bbox = mbbox
                ok = True
                # Re-init CSRT on re-lock so it doesn't keep drifting
                tracker = _create_tracker()
                tracker.init(frame, cur_bbox)
                fail_streak = 0
                # Mild living-template update
                new_t, _ = _extract_template(frame, cur_bbox)
                if new_t is not None and template is not None and new_t.shape == template.shape:
                    template = cv2.addWeighted(template, 0.85, new_t, 0.15, 0)
            elif not ok:
                fail_streak += 1
        elif ok:
            fail_streak = 0
            # Occasional living template refresh when score would be ok
            if ti % relock_every == 1:
                new_t, _ = _extract_template(frame, cur_bbox)
                if new_t is not None and template is not None and new_t.shape == template.shape:
                    template = cv2.addWeighted(template, 0.92, new_t, 0.08, 0)

        if ok:
            bx, by, bw, bh = cur_bbox
            _, _, nw, nh, ncx, ncy = _pixels_to_norm(bx, by, bw, bh, width, height)
            raw[target] = {
                "at": round(at_ms, 1),
                "cx": round(ncx, 5),
                "cy": round(ncy, 5),
                "w": round(nw, 5),
                "h": round(nh, 5),
                "ok": True,
            }
        else:
            # Hold last good box rather than jumping to 0,0
            _, _, nw, nh, ncx, ncy = _pixels_to_norm(*cur_bbox, width, height)
            raw[target] = {
                "at": round(at_ms, 1),
                "cx": round(ncx, 5),
                "cy": round(ncy, 5),
                "w": round(nw, 5),
                "h": round(nh, 5),
                "ok": False,
            }

        pct = ((ti + 1) / work_total) * 100.0
        report_bucket = int(pct // 2)
        if report_bucket != last_report:
            last_report = report_bucket
            log.info(
                "Object track progress: sample %d/%d frame=%d (%.1f%%)",
                ti + 1, work_total, target, pct,
            )
            if on_progress:
                on_progress(ti + 1, work_total, pct)

        prev = target

    cap.release()

    # Fill unstored frames by interpolation between stored samples
    stored_idx = [i for i, f in enumerate(raw) if f is not None]
    if not stored_idx:
        cap_err = ValueError("Object tracking produced no samples")
        raise cap_err

    for a, b in zip(stored_idx, stored_idx[1:]):
        if b == a + 1:
            continue
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            at_ms = (i / fps) * 1000.0
            raw[i] = {
                "at": round(at_ms, 1),
                "cx": round(raw[a]["cx"] + t * (raw[b]["cx"] - raw[a]["cx"]), 5),
                "cy": round(raw[a]["cy"] + t * (raw[b]["cy"] - raw[a]["cy"]), 5),
                "w": round(raw[a]["w"] + t * (raw[b]["w"] - raw[a]["w"]), 5),
                "h": round(raw[a]["h"] + t * (raw[b]["h"] - raw[a]["h"]), 5),
                "ok": raw[a]["ok"] and raw[b]["ok"],
            }

    last_good = raw[stored_idx[-1]]
    for i in range(frame_count):
        if raw[i] is None:
            at_ms = (i / fps) * 1000.0
            raw[i] = {
                "at": round(at_ms, 1),
                "cx": last_good["cx"],
                "cy": last_good["cy"],
                "w": last_good["w"],
                "h": last_good["h"],
                "ok": False,
            }

    frames, degraded = _repair_gaps(raw, max_interp_gap_ms)
    log.info(
        "Object track done: mode-pending samples=%d degraded_gaps=%s",
        len(frames), degraded,
    )
    if on_progress:
        on_progress(work_total, work_total, 100.0)

    ok_centers = [(f["cx"], f["cy"]) for f in frames if f.get("ok")]
    mode = "moving"
    if ok_centers:
        displacements = [
            np.hypot(cx - start_cx, cy - start_cy) for cx, cy in ok_centers
        ]
        if float(np.median(displacements)) < static_threshold:
            mode = "static"
            for f in frames:
                f["cx"] = round(start_cx, 5)
                f["cy"] = round(start_cy, 5)
                f["ok"] = True
            degraded = False

    return ObjectTrackResult(
        mode=mode,
        degraded=degraded,
        frames=frames,
        start_cx=start_cx,
        start_cy=start_cy,
        roi=roi,
    )


def _repair_gaps(raw: list[dict], max_interp_gap_ms: float) -> tuple[list[dict], bool]:
    """Interpolate short gaps; hold last for long gaps. Mark degraded if any long gap."""
    n = len(raw)
    good_idx = [i for i, f in enumerate(raw) if f.get("ok")]
    degraded = False

    if not good_idx:
        return raw, True

    out = [dict(f) for f in raw]

    first = good_idx[0]
    for i in range(first):
        out[i]["cx"] = out[first]["cx"]
        out[i]["cy"] = out[first]["cy"]
        out[i]["w"] = out[first]["w"]
        out[i]["h"] = out[first]["h"]
        out[i]["ok"] = False

    for a, b in zip(good_idx, good_idx[1:]):
        if b == a + 1:
            continue
        gap_ms = out[b]["at"] - out[a]["at"]
        if gap_ms <= max_interp_gap_ms:
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                out[i]["cx"] = round(out[a]["cx"] + t * (out[b]["cx"] - out[a]["cx"]), 5)
                out[i]["cy"] = round(out[a]["cy"] + t * (out[b]["cy"] - out[a]["cy"]), 5)
                out[i]["w"] = round(out[a]["w"] + t * (out[b]["w"] - out[a]["w"]), 5)
                out[i]["h"] = round(out[a]["h"] + t * (out[b]["h"] - out[a]["h"]), 5)
                out[i]["ok"] = False
        else:
            degraded = True
            for i in range(a + 1, b):
                out[i]["cx"] = out[a]["cx"]
                out[i]["cy"] = out[a]["cy"]
                out[i]["w"] = out[a]["w"]
                out[i]["h"] = out[a]["h"]
                out[i]["ok"] = False

    last = good_idx[-1]
    for i in range(last + 1, n):
        out[i]["cx"] = out[last]["cx"]
        out[i]["cy"] = out[last]["cy"]
        out[i]["w"] = out[last]["w"]
        out[i]["h"] = out[last]["h"]
        out[i]["ok"] = False
        degraded = True

    return out, degraded


def seed_point_from_landmarks(
    tracking_result: TrackingResult,
    landmark_ids: list[int],
    time_ms: float,
    roi: ObjectRoi,
    visibility_threshold: float = 0.3,
) -> tuple[float, float]:
    """Pick seed (x,y) norm: landmark inside ROI if possible, else ROI center."""
    if not tracking_result.frames:
        return roi.x + roi.w / 2, roi.y + roi.h / 2

    frame = min(
        tracking_result.frames,
        key=lambda f: abs(f.timestamp_ms - time_ms),
    )
    xs, ys = [], []
    if frame.landmarks:
        for lm_id in landmark_ids:
            if lm_id < len(frame.landmarks):
                lm = frame.landmarks[lm_id]
                if lm["visibility"] > visibility_threshold:
                    xs.append(lm["x"])
                    ys.append(lm["y"])
    if xs:
        sx, sy = sum(xs) / len(xs), sum(ys) / len(ys)
        # Prefer landmark if roughly near ROI; otherwise ROI center
        if (roi.x - 0.05) <= sx <= (roi.x + roi.w + 0.05) and \
           (roi.y - 0.05) <= sy <= (roi.y + roi.h + 0.05):
            return sx, sy
    return roi.x + roi.w / 2, roi.y + roi.h / 2


def track_hand_in_roi(
    video_path: str,
    roi: ObjectRoi,
    seed_xy: tuple[float, float],
    start_time_ms: float = 0.0,
    on_progress: Optional[Callable] = None,
    target_track_fps: float = 20.0,
) -> ObjectTrackResult:
    """Track vertical motion inside a fixed ROI via dense optical flow.

    Always covers the full video from frame 0 (start_time_ms ignored for range;
    kept for API compat). Integrates mean Vy only when vertical motion dominates
    horizontal — pure lateral hits must not invent stroke peaks.
    """
    del seed_xy  # ROI-mean flow; seed unused
    _ = start_time_ms  # drawing time is not the track start
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise ValueError("Video has no frames")

    stride = max(1, int(round(fps / max(1.0, target_track_fps))))
    start_frame = 0
    px, py, pw, ph = _norm_roi_to_pixels(roi, width, height)

    # Work on a downscaled ROI patch for speed/stability
    max_patch_w = 160
    scale = min(1.0, max_patch_w / max(pw, 1))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise ValueError("Cannot read start frame for ROI flow track")

    def _roi_gray(bgr):
        patch = bgr[py:py + ph, px:px + pw]
        if patch.size == 0:
            return None
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if scale < 0.999:
            gray = cv2.resize(
                gray,
                (max(8, int(pw * scale)), max(8, int(ph * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return gray

    prev_gray = _roi_gray(frame)
    if prev_gray is None:
        cap.release()
        raise ValueError("Empty ROI patch")

    # Integrated vertical position in ROI-normalized units (0..1 scale of ROI height)
    pos_y = 0.5
    cx = roi.x + roi.w / 2.0
    points: list[Optional[dict]] = [None] * frame_count

    def _store(
        idx: int,
        y_norm_in_roi: float,
        ok: bool = True,
        energy: float = 0.0,
        texture: float = 0.0,
        active: bool = False,
    ):
        # Map ROI-relative 0..1 to absolute frame y for overlay/compat
        y_abs = roi.y + float(np.clip(y_norm_in_roi, 0.0, 1.0)) * roi.h
        points[idx] = {
            "at": round((idx / fps) * 1000.0, 1),
            "x": round(cx, 5),
            "y": round(y_abs, 5),
            "ok": ok,
            "energy": round(float(energy), 4),
            "texture": round(float(texture), 3),
            "active": bool(active),
        }

    tex0 = float(np.std(prev_gray))
    _store(0, pos_y, False, energy=0.0, texture=tex0, active=False)

    targets = list(range(start_frame + stride, frame_count, stride))
    if not targets or targets[-1] != frame_count - 1:
        last = frame_count - 1
        if last > start_frame and (not targets or targets[-1] != last):
            targets.append(last)

    work_total = max(1, len(targets))
    log.info(
        "ROI dense-flow track start: frames=%d start=%d stride=%d samples=%d",
        frame_count, start_frame, stride, work_total,
    )
    if on_progress:
        on_progress(0, work_total, 0.0)

    # Farneback params — robust mean motion in ROI
    fb_params = dict(
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    prev = start_frame
    last_report = -1
    degraded = False
    patch_h = float(prev_gray.shape[0])
    # Min |Vy| in scaled-patch pixels to count as real vertical stroke motion
    min_vy_px = max(0.35, 0.008 * patch_h)

    for ti, target in enumerate(targets):
        for _ in range(prev + 1, target):
            if not cap.grab():
                break
        ret, frame = cap.read()
        if not ret:
            break

        gray = _roi_gray(frame)
        if gray is None or gray.shape != prev_gray.shape:
            degraded = True
            _store(target, pos_y, False, energy=0.0, texture=0.0, active=False)
            prev = target
            continue

        texture = float(np.std(gray))
        mean_lum = float(np.mean(gray))
        # Black / empty frame (intro, cut): no hand to track
        is_blank = texture < 6.0 or mean_lum < 10.0

        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, **fb_params)
        vy = flow[..., 1]
        mag = np.sqrt(flow[..., 0] ** 2 + vy ** 2)
        mask = mag > 0.12
        moving = int(np.count_nonzero(mask))
        if moving < 15:
            mean_vy = float(np.mean(vy))
            degraded = True
        else:
            mean_vy = float(np.mean(vy[mask]))

        energy = abs(mean_vy)
        # Integrate whenever the frame isn't blank — contact/idle is decided
        # later from oscillation of the curve (per-frame gates caused holes).
        if is_blank or energy < min_vy_px * 0.08:
            delta = 0.0
            ok = False
            active = False
        else:
            delta = mean_vy / max(patch_h, 1.0)
            ok = True
            active = True

        pos_y = float(np.clip(pos_y + delta, -0.25, 1.25))

        _store(target, pos_y, ok, energy=energy, texture=texture, active=active)
        prev_gray = gray
        prev = target

        pct = ((ti + 1) / work_total) * 100.0
        bucket = int(pct // 2)
        if bucket != last_report:
            last_report = bucket
            log.info("ROI flow progress: %d/%d (%.1f%%)", ti + 1, work_total, pct)
            if on_progress:
                on_progress(ti + 1, work_total, pct)

    cap.release()

    stored = [i for i, p in enumerate(points) if p is not None]
    for a, b in zip(stored, stored[1:]):
        if b == a + 1:
            continue
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            pa, pb = points[a], points[b]
            points[i] = {
                "at": round((i / fps) * 1000.0, 1),
                "x": round(cx, 5),
                "y": round(pa["y"] + t * (pb["y"] - pa["y"]), 5),
                "ok": pa["ok"] and pb["ok"],
                "energy": round(pa.get("energy", 0.0) * (1 - t) + pb.get("energy", 0.0) * t, 4),
                "texture": round(pa.get("texture", 0.0) * (1 - t) + pb.get("texture", 0.0) * t, 3),
                "active": bool(pa.get("active") and pb.get("active")),
            }
    last = points[stored[-1]]
    for i in range(frame_count):
        if points[i] is None:
            points[i] = {
                "at": round((i / fps) * 1000.0, 1),
                "x": last["x"],
                "y": last["y"],
                "ok": False,
                "energy": 0.0,
                "texture": last.get("texture", 0.0),
                "active": False,
            }

    frames = []
    for i in range(frame_count):
        frames.append({
            "at": round((i / fps) * 1000.0, 1),
            "cx": round(cx, 5),
            "cy": round(roi.y + roi.h / 2, 5),
            "w": round(roi.w, 5),
            "h": round(roi.h, 5),
            "ok": True,
        })

    if on_progress:
        on_progress(work_total, work_total, 100.0)

    return ObjectTrackResult(
        mode="roi-dense-flow",
        degraded=degraded,
        frames=frames,
        start_cx=cx,
        start_cy=roi.y + roi.h / 2,
        points=points,
        roi=roi,
    )


# Only effectors that actually stroke — NOT hips/knees/elbows (always "near"
# the genital ROI and caused false contact / script during idle).
CONTACT_LANDMARK_IDS = [
    15, 16, 17, 18, 19, 20, 21, 22,  # wrists + hands
    27, 28, 29, 30, 31, 32,  # feet / heels / foot index
]


def extract_contact_object_curve(
    tracking_result: TrackingResult,
    object_track: ObjectTrackResult,
    landmark_ids: Optional[list[int]] = None,
    visibility_threshold: float = 0.5,
    contact_pad: float = 0.35,
) -> list[dict]:
    """Stroke signal from hand/foot landmarks actually on the object.

    Contact = landmark inside an expanded object AABB AND recent vertical
    motion (idle hand resting near the box is not contact). Pad is relative
    to half-size (0.35 ≈ +35% beyond the tracked box edge).
    """
    if tracking_result is None or not tracking_result.frames:
        return []
    obj_frames = object_track.frames
    if not obj_frames:
        return []
    ids = landmark_ids if landmark_ids else CONTACT_LANDMARK_IDS

    obj_times = np.array([f["at"] for f in obj_frames], dtype=float)
    # Stabilize shaft geometry so tip/base mapping does not drift frame-to-frame
    raw_cy = np.array([float(f["cy"]) for f in obj_frames], dtype=float)
    raw_oh = np.array([max(float(f["h"]), 1e-6) for f in obj_frames], dtype=float)
    raw_cx = np.array([float(f["cx"]) for f in obj_frames], dtype=float)
    raw_ow = np.array([max(float(f["w"]), 1e-6) for f in obj_frames], dtype=float)
    stab_win = min(51, max(5, (len(raw_cy) // 40) | 1))
    if stab_win % 2 == 0:
        stab_win += 1
    if len(raw_cy) >= stab_win:
        ker = np.ones(stab_win, dtype=float) / stab_win
        stab_cy = np.convolve(raw_cy, ker, mode="same")
        stab_oh = np.convolve(raw_oh, ker, mode="same")
        stab_cx = np.convolve(raw_cx, ker, mode="same")
        stab_ow = np.convolve(raw_ow, ker, mode="same")
    else:
        stab_cy, stab_oh, stab_cx, stab_ow = raw_cy, raw_oh, raw_cx, raw_ow

    raw_rows: list[dict] = []
    last_value: Optional[float] = None

    for frame_data in tracking_result.frames:
        idx = int(np.argmin(np.abs(obj_times - frame_data.timestamp_ms)))
        obj = obj_frames[idx]
        cx, cy = float(stab_cx[idx]), float(stab_cy[idx])
        ow, oh = float(stab_ow[idx]), float(stab_oh[idx])
        top = cy - oh / 2.0
        # Contact box: half-size + pad beyond tracked edges
        ex_w = ow * (0.5 + contact_pad)
        ex_h = oh * (0.5 + contact_pad)
        x0, x1 = cx - ex_w, cx + ex_w
        y0, y1 = cy - ex_h, cy + ex_h

        near: list[tuple[float, float, float]] = []
        if frame_data.landmarks:
            for lm_id in ids:
                if lm_id >= len(frame_data.landmarks):
                    continue
                lm = frame_data.landmarks[lm_id]
                if lm["visibility"] <= visibility_threshold:
                    continue
                x, y = float(lm["x"]), float(lm["y"])
                if x0 <= x <= x1 and y0 <= y <= y1:
                    dist = float(np.hypot(x - cx, y - cy))
                    near.append((dist, x, y))

        in_box = bool(near) and bool(obj.get("ok", True))
        limb_y: Optional[float] = None
        if not in_box:
            # Hold last shaft position — do not invent a new tip/base mapping
            rel = last_value if last_value is not None else 0.5
            energy = 0.0
        else:
            near.sort(key=lambda t: t[0])
            use = near[:3]
            limb_y = sum(p[2] for p in use) / len(use)
            # Provisional object-relative; replaced by global tip/base calib below
            rel = float(np.clip((limb_y - top) / oh, 0.0, 1.0))
            energy = abs(rel - last_value) if last_value is not None else 0.0
            last_value = float(rel)

        raw_rows.append({
            "at": float(frame_data.timestamp_ms),
            "value": float(rel),
            "limb_y": limb_y,
            "energy": float(energy),
            "in_box": in_box,
        })

    # Second pass: require sustained in-box + motion (drops resting/idle near ROI)
    n = len(raw_rows)
    if n == 0:
        return []
    energies = np.array([r["energy"] for r in raw_rows], dtype=float)
    in_box = np.array([r["in_box"] for r in raw_rows], dtype=bool)
    # ~300ms energy window
    dts = np.diff([r["at"] for r in raw_rows])
    med_dt = float(np.median(dts)) if len(dts) else 40.0
    win = max(3, int(round(300.0 / max(med_dt, 1.0))) | 1)
    ker = np.ones(win, dtype=float) / win
    e_smooth = np.convolve(energies, ker, mode="same")
    box_frac = np.convolve(in_box.astype(float), ker, mode="same")
    e_thr = max(0.008, float(np.percentile(e_smooth[in_box], 30)) * 0.5) if np.any(in_box) else 0.01

    contact_mask = np.array([
        bool(box_frac[i] >= 0.55 and e_smooth[i] >= e_thr and in_box[i])
        for i in range(n)
    ], dtype=bool)

    # One global tip/base from hand Y while contacting — tip→0, base→1.
    # Fixed for the whole video so sections do not "shift" relative to each other.
    contact_ys = [
        float(raw_rows[i]["limb_y"])
        for i in range(n)
        if contact_mask[i] and raw_rows[i]["limb_y"] is not None
    ]
    if len(contact_ys) >= 30:
        tip_y = float(np.percentile(contact_ys, 5))
        base_y = float(np.percentile(contact_ys, 95))
        span = max(base_y - tip_y, 1e-4)
    else:
        tip_y, span = 0.0, 1.0

    curve: list[dict] = []
    last_shaft: Optional[float] = None
    for i, r in enumerate(raw_rows):
        contact = bool(contact_mask[i])
        if contact and r["limb_y"] is not None:
            shaft = float(np.clip((float(r["limb_y"]) - tip_y) / span, 0.0, 1.0))
            last_shaft = shaft
        else:
            shaft = last_shaft if last_shaft is not None else float(r["value"])
        curve.append({
            "at": r["at"],
            "value": shaft,
            "energy": r["energy"],
            "texture": 45.0 if contact else 12.0,
            "active": contact,
            "contact": contact,
        })
    return curve


def extract_limb_object_curve(
    tracking_result: TrackingResult,
    object_track: ObjectTrackResult,
    landmark_ids: list[int],
    visibility_threshold: float = 0.3,
    contact_pad: float = 0.65,
) -> list[dict]:
    """Relative Y for explicit landmark list (legacy helper)."""
    return extract_contact_object_curve(
        tracking_result,
        object_track,
        landmark_ids=landmark_ids or CONTACT_LANDMARK_IDS,
        visibility_threshold=visibility_threshold,
        contact_pad=contact_pad,
    )


def extract_relative_curve(
    tracking_result: Optional[TrackingResult],
    object_track: ObjectTrackResult,
    landmark_ids: list[int],
    visibility_threshold: float = 0.3,
) -> list[dict]:
    """Legacy ROI hand-flow curve, or limb↔object if no flow points."""
    if object_track.points:
        roi = object_track.roi
        if roi is None and object_track.frames:
            f0 = object_track.frames[0]
            roi = ObjectRoi(
                x=f0["cx"] - f0["w"] / 2,
                y=f0["cy"] - f0["h"] / 2,
                w=f0["w"],
                h=f0["h"],
            )
        if roi is None:
            return []
        roi_top = roi.y
        roi_h = max(roi.h, 1e-6)
        curve = []
        for p in object_track.points:
            if p is None:
                continue
            val = (p["y"] - roi_top) / roi_h
            curve.append({
                "at": p["at"],
                "value": float(val),
                "energy": float(p.get("energy", 0.0)),
                "texture": float(p.get("texture", 0.0)),
                "active": bool(p.get("active", False)),
            })
        return curve

    if tracking_result is None:
        return []
    return extract_limb_object_curve(
        tracking_result, object_track, landmark_ids, visibility_threshold
    )


def object_path_for_overlay(object_track: ObjectTrackResult, stride: int = 3) -> list[dict]:
    """Compact path for frontend overlay."""
    frames = object_track.frames
    if stride < 1:
        stride = 1
    path = []
    for i in range(0, len(frames), stride):
        f = frames[i]
        path.append({
            "t": f["at"],
            "x": round(f["cx"] - f["w"] / 2, 5),
            "y": round(f["cy"] - f["h"] / 2, 5),
            "w": f["w"],
            "h": f["h"],
            "ok": f["ok"],
        })
    if frames and (len(frames) - 1) % stride != 0:
        f = frames[-1]
        path.append({
            "t": f["at"],
            "x": round(f["cx"] - f["w"] / 2, 5),
            "y": round(f["cy"] - f["h"] / 2, 5),
            "w": f["w"],
            "h": f["h"],
            "ok": f["ok"],
        })
    return path


def roi_cache_key(
    roi: ObjectRoi,
    roi_time_ms: float,
    landmark_ids: Optional[list[int]] = None,
) -> str:
    lm = ",".join(str(i) for i in (landmark_ids or []))
    # v5: CSRT + template re-lock; contact-body curve
    return (
        f"v5obj|{roi.x:.5f},{roi.y:.5f},{roi.w:.5f},{roi.h:.5f}"
        f"@{round(roi_time_ms, 1)}#{lm}"
    )
