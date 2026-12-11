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
    extract_relative_curve,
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
    mode: str = "landmark"  # "landmark" | "relative"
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
    if not session or not session.get("tracking_result"):
        raise HTTPException(400, "Video not processed yet")

    result: TrackingResult = session["tracking_result"]

    if req.landmark_ids:
        lm_ids = req.landmark_ids
    elif req.landmark_group and req.landmark_group in SIMPLIFIED_GROUPS:
        lm_ids = SIMPLIFIED_GROUPS[req.landmark_group]["landmarks"]
    else:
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

    if req.mode == "relative":
        if not req.object_roi:
            raise HTTPException(400, "object_roi required for relative mode")
        if req.object_roi.w <= 0 or req.object_roi.h <= 0:
            raise HTTPException(400, "object_roi must have positive w/h")

        roi = ObjectRoi(
            x=req.object_roi.x,
            y=req.object_roi.y,
            w=req.object_roi.w,
            h=req.object_roi.h,
        )
        cache_key = roi_cache_key(roi, req.roi_time_ms)
        object_track = session.get("object_track")
        if session.get("object_track_key") != cache_key or object_track is None:
            logger.info(
                "Starting object track for %s (roi_time_ms=%.1f)",
                video_id, req.roi_time_ms,
            )
            session["object_track_progress"] = {
                "status": "running",
                "frame": 0,
                "total": result.frame_count,
                "percent": 0.0,
            }

            def on_obj_progress(frame_idx, total_frames, percent):
                session["object_track_progress"] = {
                    "status": "running",
                    "frame": frame_idx,
                    "total": total_frames,
                    "percent": round(percent, 1),
                }

            loop = asyncio.get_event_loop()
            try:
                object_track = await loop.run_in_executor(
                    None,
                    lambda: track_object(
                        session["filepath"],
                        roi,
                        start_time_ms=req.roi_time_ms,
                        on_progress=on_obj_progress,
                    ),
                )
            except Exception:
                session["object_track_progress"] = {
                    "status": "error",
                    "frame": 0,
                    "total": result.frame_count,
                    "percent": 0.0,
                }
                raise
            session["object_track"] = object_track
            session["object_track_key"] = cache_key
            session["object_track_progress"] = {
                "status": "done",
                "frame": result.frame_count,
                "total": result.frame_count,
                "percent": 100.0,
                "mode": object_track.mode,
            }
            logger.info(
                "Object track finished for %s mode=%s degraded=%s",
                video_id, object_track.mode, object_track.degraded,
            )

        curve = extract_relative_curve(result, object_track, lm_ids)
        funscript = generator.generate_continuous(curve)
        object_path = object_path_for_overlay(object_track)
        object_mode = object_track.mode
        object_degraded = object_track.degraded
    else:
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


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
