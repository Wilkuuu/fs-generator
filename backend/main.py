import os
import uuid
import json
import asyncio
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

logger = logging.getLogger("fs-generator")
logging.basicConfig(level=logging.INFO)

from backend.pose_tracker import PoseTracker, TrackingResult, SIMPLIFIED_GROUPS, LANDMARK_NAMES
from backend.funscript import FunscriptGenerator, FunscriptConfig, auto_detect_best_landmark
from backend.object_tracker import (
    ObjectRoi,
    track_object,
    extract_limb_object_curve,
    extract_contact_object_curve,
    object_path_for_overlay,
    roi_cache_key,
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="FS-Generator", version="0.1.0")

sessions: dict[str, dict] = {}


class ObjectRoiModel(BaseModel):
    x: float
    y: float
    w: float
    h: float


class GenerateRequest(BaseModel):
    landmark_group: Optional[str] = None
    landmark_ids: Optional[list[int]] = None
    axis: str = "y"
    mode: str = "landmark"  # "landmark" | "relative" | "object-relative"
    object_roi: Optional[ObjectRoiModel] = None
    roi_time_ms: float = 0.0
    smoothing_window: int = 15
    smoothing_poly: int = 3
    invert: bool = True
    range_min: int = 0
    range_max: int = 99
    peak_min_distance_ms: int = 150
    peak_prominence: float = 0.02
    highpass_cutoff: float = 0.1
    stroke_amplify: float = 1.0


class EditRequest(BaseModel):
    edits: list[dict]


class TrackObjectRequest(BaseModel):
    object_roi: ObjectRoiModel
    roi_time_ms: float = 0.0
    landmark_ids: Optional[list[int]] = None
    landmark_group: Optional[str] = None


def _resolve_landmark_ids(session: dict, landmark_ids, landmark_group) -> list[int]:
    result = session.get("tracking_result")
    if landmark_ids:
        return landmark_ids
    if landmark_group and landmark_group in SIMPLIFIED_GROUPS:
        return SIMPLIFIED_GROUPS[landmark_group]["landmarks"]
    if result:
        best = auto_detect_best_landmark(result, SIMPLIFIED_GROUPS)
        return SIMPLIFIED_GROUPS[best]["landmarks"]
    return [16]  # right wrist fallback


def _start_object_track_job(
    session: dict,
    video_id: str,
    roi: ObjectRoi,
    roi_time_ms: float,
    landmark_ids: Optional[list[int]] = None,
) -> dict:
    """Launch CSRT object track (penis/dildo ROI) for full video.

    roi_time_ms = seed frame where the user drew the box; tracking covers
    the whole clip (pre-seed frames hold the initial bbox).
    """
    lm_ids = landmark_ids or []
    cache_key = roi_cache_key(roi, roi_time_ms, lm_ids or None)
    existing = session.get("object_track")
    if session.get("object_track_key") == cache_key and existing is not None:
        return {
            "status": "done",
            "cached": True,
            "percent": 100.0,
            "mode": existing.mode,
        }

    progress = session.get("object_track_progress") or {}
    if (
        progress.get("status") == "running"
        and session.get("object_track_key_pending") == cache_key
    ):
        return {"status": "running", "cached": False, "percent": progress.get("percent", 0.0)}

    session["object_track_key_pending"] = cache_key
    session["object_track_progress"] = {
        "status": "running",
        "frame": 0,
        "total": 0,
        "percent": 0.0,
    }

    logger.info(
        "Starting object (penis/dildo) track for %s (roi_time_ms=%.1f)",
        video_id, roi_time_ms,
    )

    def on_obj_progress(frame_idx, total_frames, percent):
        session["object_track_progress"] = {
            "status": "running",
            "frame": int(frame_idx),
            "total": int(total_frames),
            "percent": round(float(percent), 1),
        }

    def job():
        try:
            result = track_object(
                session["filepath"],
                roi,
                start_time_ms=roi_time_ms,
                on_progress=on_obj_progress,
                target_track_fps=8.0,
            )
            session["object_track"] = result
            session["object_track_key"] = cache_key
            session["object_track_key_pending"] = None
            session["object_track_progress"] = {
                "status": "done",
                "frame": session["object_track_progress"].get("total", 0),
                "total": session["object_track_progress"].get("total", 0),
                "percent": 100.0,
                "mode": result.mode,
                "degraded": result.degraded,
            }
            logger.info(
                "Object track finished for %s mode=%s degraded=%s",
                video_id, result.mode, result.degraded,
            )
            return result
        except Exception as e:
            logger.exception("Object track failed for %s", video_id)
            session["object_track_key_pending"] = None
            session["object_track_progress"] = {
                "status": "error",
                "frame": 0,
                "total": 0,
                "percent": 0.0,
                "message": str(e),
            }
            raise

    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, job)
    return {"status": "running", "cached": False, "percent": 0.0}


# --- API Routes ---

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix or ".mp4"
    filename = f"{video_id}{ext}"
    filepath = UPLOAD_DIR / filename

    with open(filepath, "wb") as f:
        content = await file.read()
        f.write(content)

    sessions[video_id] = {
        "filepath": str(filepath),
        "filename": file.filename,
        "tracking_result": None,
        "funscript": None,
        "object_track": None,
        "object_track_key": None,
        "object_track_key_pending": None,
        "object_track_progress": None,
    }

    return {"video_id": video_id, "filename": file.filename}


@app.get("/api/video/{video_id}")
async def get_video(video_id: str):
    session = sessions.get(video_id)
    if not session:
        raise HTTPException(404, "Video not found")
    return FileResponse(session["filepath"], media_type="video/mp4")


@app.get("/api/landmarks-info")
async def get_landmarks_info():
    return {
        "landmark_names": LANDMARK_NAMES,
        "simplified_groups": {
            k: {"landmarks": v["landmarks"], "label": v["label"]}
            for k, v in SIMPLIFIED_GROUPS.items()
        },
    }


@app.websocket("/api/ws/process/{video_id}")
async def process_video_ws(websocket: WebSocket, video_id: str):
    await websocket.accept()
    session = sessions.get(video_id)
    if not session:
        await websocket.send_json({"type": "error", "message": "Video not found"})
        await websocket.close()
        return

    tracker = PoseTracker(use_heavy=False)
    loop = asyncio.get_event_loop()

    progress_queue = asyncio.Queue()

    def on_progress(frame_idx, total_frames, landmarks, timestamp_ms):
        try:
            progress_queue.put_nowait({
                "type": "progress",
                "frame": frame_idx,
                "total": total_frames,
                "percent": round((frame_idx / total_frames) * 100, 1) if total_frames else 0,
                "timestamp_ms": round(timestamp_ms, 1),
                "landmarks": landmarks[:33] if landmarks else [],
            })
        except asyncio.QueueFull:
            pass

    async def send_progress():
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(progress_queue.get(), timeout=0.5)
                    await websocket.send_json(msg)
                except asyncio.TimeoutError:
                    continue
                except WebSocketDisconnect:
                    break
        except Exception:
            pass

    progress_task = asyncio.create_task(send_progress())

    try:
        logger.info(f"Starting processing for video {video_id}: {session['filepath']}")
        result: TrackingResult = await loop.run_in_executor(
            None,
            lambda: tracker.process_video(
                session["filepath"],
                video_id,
                on_progress=on_progress,
            )
        )
        session["tracking_result"] = result
        logger.info(f"Processing complete: {len(result.frames)} frames tracked")

        await asyncio.sleep(0.3)
        progress_task.cancel()

        best_group = auto_detect_best_landmark(result, SIMPLIFIED_GROUPS)

        summary = {
            "type": "complete",
            "fps": result.fps,
            "frame_count": result.frame_count,
            "duration_ms": result.duration_ms,
            "width": result.width,
            "height": result.height,
            "total_tracked_frames": len(result.frames),
            "suggested_group": best_group,
        }
        await websocket.send_json(summary)

    except WebSocketDisconnect:
        logger.warning("WebSocket disconnected during processing")
        progress_task.cancel()
    except Exception as e:
        logger.exception(f"Error during processing: {e}")
        progress_task.cancel()
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.post("/api/generate/{video_id}")
async def generate_funscript(video_id: str, req: GenerateRequest):
    session = sessions.get(video_id)
    if not session:
        raise HTTPException(404, "Video not found")

    result = session.get("tracking_result")
    lm_ids: list[int] = []
    if req.landmark_ids:
        lm_ids = req.landmark_ids
    elif req.landmark_group and req.landmark_group in SIMPLIFIED_GROUPS:
        lm_ids = SIMPLIFIED_GROUPS[req.landmark_group]["landmarks"]
    elif result is not None:
        best = auto_detect_best_landmark(result, SIMPLIFIED_GROUPS)
        lm_ids = SIMPLIFIED_GROUPS[best]["landmarks"]

    config = FunscriptConfig(
        smoothing_window=req.smoothing_window,
        smoothing_poly=req.smoothing_poly,
        invert=req.invert,
        range_min=req.range_min,
        range_max=req.range_max,
        peak_min_distance_ms=req.peak_min_distance_ms,
        peak_prominence=req.peak_prominence,
        highpass_cutoff=req.highpass_cutoff,
        stroke_amplify=req.stroke_amplify,
    )
    generator = FunscriptGenerator(config)

    object_path = None
    object_mode = None
    object_degraded = False

    use_object = req.mode in ("object-relative", "relative") or req.object_roi is not None
    if use_object:
        if not req.object_roi:
            raise HTTPException(400, "object_roi required (zaznacz penis/dildo)")
        if req.object_roi.w <= 0 or req.object_roi.h <= 0:
            raise HTTPException(400, "object_roi must have positive w/h")
        if result is None:
            raise HTTPException(
                409,
                "Pose (MediaPipe) jeszcze niegotowe — poczekaj na przetworzenie ciała",
            )
        if not lm_ids:
            lm_ids = [16]  # right wrist

        roi = ObjectRoi(
            x=req.object_roi.x,
            y=req.object_roi.y,
            w=req.object_roi.w,
            h=req.object_roi.h,
        )
        cache_key = roi_cache_key(roi, req.roi_time_ms, lm_ids or None)
        object_track = session.get("object_track")
        if session.get("object_track_key") != cache_key or object_track is None:
            progress = session.get("object_track_progress") or {}
            if progress.get("status") == "running":
                raise HTTPException(
                    409,
                    "Object tracking still running — wait for progress to finish",
                )
            raise HTTPException(
                409,
                "Object track missing — call /api/track-object first",
            )

        # Body contact with object (any nearby landmark), tempo-preserving path
        curve = extract_contact_object_curve(result, object_track)
        if len(curve) < 10:
            raise HTTPException(
                400,
                "Za mało punktów kontakt↔obiekt — sprawdź ROI penisa/dildo i pose",
            )
        funscript = generator.generate_stroke_extrema(curve)
        object_path = object_path_for_overlay(object_track)
        object_mode = object_track.mode
        object_degraded = object_track.degraded
    else:
        if result is None:
            raise HTTPException(
                400,
                "Brak pose — wgraj wideo i poczekaj na MediaPipe albo zaznacz ROI obiektu",
            )
        curve = PoseTracker.extract_tracking_curve(result, lm_ids, axis=req.axis)
        funscript = generator.generate(curve)

    session["funscript"] = funscript

    response = {
        "funscript": funscript,
        "raw_curve": curve[::3] if len(curve) > 1000 else curve,
    }
    if object_path is not None:
        response["object_path"] = object_path
        response["object_mode"] = object_mode
        response["object_degraded"] = object_degraded
    return response


@app.post("/api/track-object/{video_id}")
async def track_object_endpoint(video_id: str, req: TrackObjectRequest):
    """Start CSRT track of penis/dildo ROI (seed at roi_time_ms, full clip)."""
    session = sessions.get(video_id)
    if not session:
        raise HTTPException(404, "Video not found")
    if not session.get("filepath"):
        raise HTTPException(400, "No video file in session")
    if req.object_roi.w <= 0 or req.object_roi.h <= 0:
        raise HTTPException(400, "object_roi must have positive w/h")

    roi = ObjectRoi(
        x=req.object_roi.x,
        y=req.object_roi.y,
        w=req.object_roi.w,
        h=req.object_roi.h,
    )
    lm_ids: list[int] = []
    if req.landmark_ids or req.landmark_group:
        lm_ids = _resolve_landmark_ids(session, req.landmark_ids, req.landmark_group)
    return _start_object_track_job(session, video_id, roi, req.roi_time_ms, lm_ids)


@app.get("/api/pose-status/{video_id}")
async def pose_status(video_id: str):
    session = sessions.get(video_id)
    if not session:
        raise HTTPException(404, "Video not found")
    result = session.get("tracking_result")
    if result is None:
        return {"status": "pending", "ready": False}
    return {
        "status": "done",
        "ready": True,
        "fps": result.fps,
        "frame_count": result.frame_count,
        "duration_ms": result.duration_ms,
    }


@app.get("/api/object-track-progress/{video_id}")
async def object_track_progress(video_id: str):
    session = sessions.get(video_id)
    if not session:
        raise HTTPException(404, "Video not found")
    progress = session.get("object_track_progress")
    if not progress:
        return {"status": "idle", "frame": 0, "total": 0, "percent": 0.0}
    return progress


@app.post("/api/edit/{video_id}")
async def edit_funscript(video_id: str, req: EditRequest):
    session = sessions.get(video_id)
    if not session or not session.get("funscript"):
        raise HTTPException(400, "No funscript generated yet")

    generator = FunscriptGenerator()
    funscript = generator.apply_manual_edits(session["funscript"], req.edits)
    session["funscript"] = funscript
    return {"funscript": funscript}


@app.get("/api/export/{video_id}")
async def export_funscript(video_id: str):
    session = sessions.get(video_id)
    if not session or not session.get("funscript"):
        raise HTTPException(400, "No funscript to export")

    original_name = Path(session["filename"]).stem
    export_name = f"{original_name}.funscript"

    return JSONResponse(
        content=session["funscript"],
        headers={"Content-Disposition": f'attachment; filename="{export_name}"'},
    )


@app.get("/api/frame-landmarks/{video_id}/{frame_idx}")
async def get_frame_landmarks(video_id: str, frame_idx: int):
    session = sessions.get(video_id)
    if not session or not session.get("tracking_result"):
        raise HTTPException(400, "Video not processed")

    result: TrackingResult = session["tracking_result"]
    for frame in result.frames:
        if frame.frame_idx == frame_idx:
            return {"landmarks": frame.landmarks, "timestamp_ms": frame.timestamp_ms}

    closest = min(result.frames, key=lambda f: abs(f.frame_idx - frame_idx), default=None)
    if closest:
        return {"landmarks": closest.landmarks, "timestamp_ms": closest.timestamp_ms}

    raise HTTPException(404, "Frame not found")


@app.get("/api/all-landmarks/{video_id}")
async def get_all_landmarks(video_id: str):
    """Return compact landmark data for overlay rendering."""
    session = sessions.get(video_id)
    if not session or not session.get("tracking_result"):
        raise HTTPException(400, "Video not processed")

    result: TrackingResult = session["tracking_result"]
    compact = []
    for frame in result.frames:
        if frame.landmarks:
            compact.append({
                "t": frame.timestamp_ms,
                "lm": [[lm["x"], lm["y"], lm["visibility"]] for lm in frame.landmarks],
            })
    return {"fps": result.fps, "frames": compact}


@app.middleware("http")
async def no_cache_static(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/js/") or path.startswith("/css/") or path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
