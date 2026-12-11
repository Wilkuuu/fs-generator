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
    mode: str  # "static" | "moving"
    degraded: bool
    frames: list = field(default_factory=list)  # {at, cx, cy, w, h, ok}
    start_cx: float = 0.5
    start_cy: float = 0.5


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


def track_object(
    video_path: str,
    roi: ObjectRoi,
    start_time_ms: float = 0.0,
    static_threshold: float = 0.02,
    max_interp_gap_ms: float = 500.0,
    on_progress: Optional[Callable] = None,
    target_track_fps: float = 8.0,
) -> ObjectTrackResult:
    """Track ROI across the video. May collapse to static anchor.

    Uses frame stride (~target_track_fps) and interpolates between tracked
    samples so long clips stay responsive.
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

    tracker = _create_tracker()
    tracker.init(frame, (px, py, pw, ph))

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

    log.info(
        "Object track start: frames=%d start=%d stride=%d samples=%d (~%.1f track-fps)",
        frame_count, start_frame, stride, len(targets) + 1, fps / stride,
    )
    if on_progress:
        on_progress(start_frame, frame_count, 0.0)

    nw, nh = nw0, nh0
    last_report = -1
    prev = start_frame
    for ti, target in enumerate(targets):
        # Advance with grab() (decode skipped) then one read+update
        for _ in range(prev + 1, target):
            if not cap.grab():
                break
        ret, frame = cap.read()
        if not ret:
            break

        at_ms = (target / fps) * 1000.0
        ok, bbox = tracker.update(frame)
        if ok:
            bx, by, bw, bh = bbox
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
            raw[target] = {
                "at": round(at_ms, 1),
                "cx": 0.0,
                "cy": 0.0,
                "w": round(nw, 5),
                "h": round(nh, 5),
                "ok": False,
            }

        pct = (target / frame_count) * 100.0
        report_bucket = int(pct // 5)
        if report_bucket != last_report:
            last_report = report_bucket
            log.info("Object track progress: %d/%d (%.1f%%)", target, frame_count, pct)
            if on_progress:
                on_progress(target, frame_count, pct)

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
        on_progress(frame_count, frame_count, 100.0)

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


def extract_relative_curve(
    tracking_result: TrackingResult,
    object_track: ObjectTrackResult,
    landmark_ids: list[int],
    visibility_threshold: float = 0.3,
) -> list[dict]:
    """Build relative curve: mean(landmark_y) - object_cy per pose frame."""
    obj_frames = object_track.frames
    if not obj_frames:
        return []

    obj_times = np.array([f["at"] for f in obj_frames], dtype=float)

    curve = []
    last_value: Optional[float] = None

    for frame_data in tracking_result.frames:
        if not frame_data.landmarks:
            if last_value is not None:
                curve.append({"at": frame_data.timestamp_ms, "value": last_value})
            continue

        values = []
        for lm_id in landmark_ids:
            if lm_id < len(frame_data.landmarks):
                lm = frame_data.landmarks[lm_id]
                if lm["visibility"] > visibility_threshold:
                    values.append(lm["y"])

        if not values:
            if last_value is not None:
                curve.append({"at": frame_data.timestamp_ms, "value": last_value})
            continue

        limb_y = sum(values) / len(values)
        idx = int(np.argmin(np.abs(obj_times - frame_data.timestamp_ms)))
        obj_cy = obj_frames[idx]["cy"]

        rel = limb_y - obj_cy
        last_value = rel
        curve.append({"at": frame_data.timestamp_ms, "value": rel})

    return curve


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


def roi_cache_key(roi: ObjectRoi, roi_time_ms: float) -> str:
    return (
        f"{roi.x:.5f},{roi.y:.5f},{roi.w:.5f},{roi.h:.5f}@{round(roi_time_ms, 1)}"
    )
