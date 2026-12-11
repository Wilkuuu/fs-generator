const POSE_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 7],
    [0, 4], [4, 5], [5, 6], [6, 8],
    [9, 10],
    [11, 12],
    [11, 13], [13, 15],
    [12, 14], [14, 16],
    [15, 17], [15, 19], [15, 21],
    [16, 18], [16, 20], [16, 22],
    [11, 23], [12, 24],
    [23, 24],
    [23, 25], [25, 27],
    [24, 26], [26, 28],
    [27, 29], [29, 31],
    [28, 30], [30, 32],
];

export class VideoPlayer {
    constructor(videoEl, canvasEl, seekEl) {
        this.video = videoEl;
        this.canvas = canvasEl;
        this.ctx = canvasEl.getContext('2d');
        this.seekBar = seekEl;

        this.allLandmarks = null;
        this.activeLandmarkIds = [];
        this.onTimeUpdate = null;
        this.onLandmarkClick = null;
        this.onRoiSelected = null;

        this.drawingRoi = false;
        this._roiDrag = null; // {x0,y0,x1,y1} screen
        this.objectRoi = null; // {x,y,w,h,timeMs} normalized
        this.objectPath = null; // [{t,x,y,w,h,ok}]

        this._setupEvents();
    }

    _setupEvents() {
        this.video.addEventListener('timeupdate', () => {
            this._drawOverlay();
            if (this.onTimeUpdate) {
                this.onTimeUpdate(this.video.currentTime, this.video.duration);
            }
        });

        this.video.addEventListener('loadedmetadata', () => {
            this._resizeCanvas();
        });

        window.addEventListener('resize', () => this._resizeCanvas());

        this.canvas.addEventListener('click', (e) => this._handleCanvasClick(e));
        this.canvas.addEventListener('mousedown', (e) => this._onRoiMouseDown(e));
        this.canvas.addEventListener('mousemove', (e) => this._onRoiMouseMove(e));
        this.canvas.addEventListener('mouseup', (e) => this._onRoiMouseUp(e));
        this.canvas.addEventListener('mouseleave', (e) => {
            if (this._roiDrag) this._onRoiMouseUp(e);
        });
    }

    loadVideo(url) {
        this.video.src = url;
        this.video.load();
    }

    play() { this.video.play(); }
    pause() { this.video.pause(); }

    togglePlay() {
        if (this.video.paused) this.video.play();
        else this.video.pause();
    }

    seek(timeSeconds) {
        this.video.currentTime = timeSeconds;
    }

    get currentTime() { return this.video.currentTime; }
    get duration() { return this.video.duration || 0; }
    get paused() { return this.video.paused; }

    setLandmarkData(data) {
        this.allLandmarks = data;
    }

    setActiveLandmarks(ids) {
        this.activeLandmarkIds = ids;
        this._drawOverlay();
    }

    enableLandmarkClick(enabled) {
        this.canvas.classList.toggle('clickable', enabled && !this.drawingRoi);
    }

    setDrawingRoi(enabled) {
        this.drawingRoi = enabled;
        this.canvas.classList.toggle('drawing-roi', enabled);
        // Keep pointer-events on while drawing ROI or selecting landmarks
        this.canvas.classList.toggle('clickable', enabled || !!this.onLandmarkClick);
        if (!enabled) this._roiDrag = null;
        this._drawOverlay();
    }

    setObjectRoi(roi) {
        this.objectRoi = roi;
        this._drawOverlay();
    }

    clearObjectRoi() {
        this.objectRoi = null;
        this.objectPath = null;
        this._roiDrag = null;
        this._drawOverlay();
    }

    setObjectPath(path) {
        this.objectPath = path;
        this._drawOverlay();
    }

    _resizeCanvas() {
        const rect = this.video.getBoundingClientRect();
        this.canvas.width = rect.width;
        this.canvas.height = rect.height;
        this._drawOverlay();
    }

    _videoLayout() {
        const videoW = this.video.videoWidth;
        const videoH = this.video.videoHeight;
        if (!videoW || !videoH) return null;
        const videoRect = this.video.getBoundingClientRect();
        const scale = Math.min(videoRect.width / videoW, videoRect.height / videoH);
        const offsetX = (videoRect.width - videoW * scale) / 2;
        const offsetY = (videoRect.height - videoH * scale) / 2;
        return { videoW, videoH, scale, offsetX, offsetY, videoRect };
    }

    _screenToNorm(sx, sy) {
        const layout = this._videoLayout();
        if (!layout) return null;
        const { videoW, videoH, scale, offsetX, offsetY } = layout;
        const x = (sx - offsetX) / (videoW * scale);
        const y = (sy - offsetY) / (videoH * scale);
        return {
            x: Math.max(0, Math.min(1, x)),
            y: Math.max(0, Math.min(1, y)),
        };
    }

    _normRectToScreen(x, y, w, h) {
        const layout = this._videoLayout();
        if (!layout) return null;
        const { videoW, videoH, scale, offsetX, offsetY } = layout;
        return {
            x: offsetX + x * videoW * scale,
            y: offsetY + y * videoH * scale,
            w: w * videoW * scale,
            h: h * videoH * scale,
        };
    }

    _getCurrentFrameLandmarks() {
        if (!this.allLandmarks || !this.allLandmarks.frames.length) return null;
        const timeMs = this.video.currentTime * 1000;
        let closest = this.allLandmarks.frames[0];
        let minDiff = Math.abs(closest.t - timeMs);

        for (const frame of this.allLandmarks.frames) {
            const diff = Math.abs(frame.t - timeMs);
            if (diff < minDiff) {
                minDiff = diff;
                closest = frame;
            }
            if (frame.t > timeMs + 100) break;
        }
        return closest.lm;
    }

    _getObjectBoxAtTime(timeMs) {
        if (!this.objectPath || !this.objectPath.length) return null;
        let closest = this.objectPath[0];
        let minDiff = Math.abs(closest.t - timeMs);
        for (const box of this.objectPath) {
            const diff = Math.abs(box.t - timeMs);
            if (diff < minDiff) {
                minDiff = diff;
                closest = box;
            }
            if (box.t > timeMs + 100) break;
        }
        return closest;
    }

    _drawOverlay() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;
        ctx.clearRect(0, 0, w, h);

        const layout = this._videoLayout();
        if (!layout) return;

        const { videoW, videoH, scale, offsetX, offsetY } = layout;
        const toScreen = (x, y) => [
            offsetX + x * videoW * scale,
            offsetY + y * videoH * scale,
        ];

        const landmarks = this._getCurrentFrameLandmarks();
        if (landmarks && landmarks.length > 0) {
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = 'rgba(100, 255, 218, 0.4)';
            for (const [a, b] of POSE_CONNECTIONS) {
                if (a >= landmarks.length || b >= landmarks.length) continue;
                const [ax, ay, avis] = landmarks[a];
                const [bx, by, bvis] = landmarks[b];
                if (avis < 0.3 || bvis < 0.3) continue;

                const [sx, sy] = toScreen(ax, ay);
                const [ex, ey] = toScreen(bx, by);
                ctx.beginPath();
                ctx.moveTo(sx, sy);
                ctx.lineTo(ex, ey);
                ctx.stroke();
            }

            for (let i = 0; i < landmarks.length; i++) {
                const [x, y, vis] = landmarks[i];
                if (vis < 0.3) continue;
                const [sx, sy] = toScreen(x, y);

                const isActive = this.activeLandmarkIds.includes(i);
                const radius = isActive ? 5 : 3;

                ctx.beginPath();
                ctx.arc(sx, sy, radius, 0, Math.PI * 2);
                if (isActive) {
                    ctx.fillStyle = '#e94560';
                    ctx.strokeStyle = '#fff';
                    ctx.lineWidth = 2;
                    ctx.fill();
                    ctx.stroke();
                } else {
                    ctx.fillStyle = 'rgba(100, 255, 218, 0.6)';
                    ctx.fill();
                }
            }
        }

        // Tracked object box at current time
        const tracked = this._getObjectBoxAtTime(this.video.currentTime * 1000);
        if (tracked) {
            const box = this._normRectToScreen(tracked.x, tracked.y, tracked.w, tracked.h);
            if (box) {
                ctx.strokeStyle = tracked.ok === false ? 'rgba(255, 217, 61, 0.9)' : 'rgba(233, 69, 96, 0.95)';
                ctx.lineWidth = 2;
                ctx.setLineDash([6, 4]);
                ctx.strokeRect(box.x, box.y, box.w, box.h);
                ctx.setLineDash([]);
            }
        } else if (this.objectRoi) {
            const box = this._normRectToScreen(
                this.objectRoi.x, this.objectRoi.y, this.objectRoi.w, this.objectRoi.h
            );
            if (box) {
                ctx.strokeStyle = 'rgba(233, 69, 96, 0.85)';
                ctx.fillStyle = 'rgba(233, 69, 96, 0.12)';
                ctx.lineWidth = 2;
                ctx.fillRect(box.x, box.y, box.w, box.h);
                ctx.strokeRect(box.x, box.y, box.w, box.h);
            }
        }

        // Live drag rectangle
        if (this._roiDrag) {
            const { x0, y0, x1, y1 } = this._roiDrag;
            const rx = Math.min(x0, x1);
            const ry = Math.min(y0, y1);
            const rw = Math.abs(x1 - x0);
            const rh = Math.abs(y1 - y0);
            ctx.strokeStyle = 'rgba(100, 255, 218, 0.95)';
            ctx.fillStyle = 'rgba(100, 255, 218, 0.15)';
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 3]);
            ctx.fillRect(rx, ry, rw, rh);
            ctx.strokeRect(rx, ry, rw, rh);
            ctx.setLineDash([]);
        }
    }

    _canvasPoint(e) {
        const rect = this.canvas.getBoundingClientRect();
        return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    }

    _onRoiMouseDown(e) {
        if (!this.drawingRoi) return;
        e.preventDefault();
        this.pause();
        const p = this._canvasPoint(e);
        this._roiDrag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
        this._drawOverlay();
    }

    _onRoiMouseMove(e) {
        if (!this.drawingRoi || !this._roiDrag) return;
        const p = this._canvasPoint(e);
        this._roiDrag.x1 = p.x;
        this._roiDrag.y1 = p.y;
        this._drawOverlay();
    }

    _onRoiMouseUp(e) {
        if (!this.drawingRoi || !this._roiDrag) return;
        const { x0, y0, x1, y1 } = this._roiDrag;
        this._roiDrag = null;

        const n0 = this._screenToNorm(Math.min(x0, x1), Math.min(y0, y1));
        const n1 = this._screenToNorm(Math.max(x0, x1), Math.max(y0, y1));
        if (!n0 || !n1) {
            this._drawOverlay();
            return;
        }

        const w = n1.x - n0.x;
        const h = n1.y - n0.y;
        if (w < 0.01 || h < 0.01) {
            this._drawOverlay();
            return;
        }

        const roi = {
            x: n0.x,
            y: n0.y,
            w,
            h,
            timeMs: this.video.currentTime * 1000,
        };
        this.objectRoi = roi;
        this.objectPath = null;
        this.setDrawingRoi(false);
        if (this.onRoiSelected) this.onRoiSelected(roi);
        this._drawOverlay();
    }

    _handleCanvasClick(e) {
        if (this.drawingRoi) return;
        if (!this.onLandmarkClick) return;
        const landmarks = this._getCurrentFrameLandmarks();
        if (!landmarks) return;

        const { x: clickX, y: clickY } = this._canvasPoint(e);
        const layout = this._videoLayout();
        if (!layout) return;
        const { videoW, videoH, scale, offsetX, offsetY } = layout;

        let closestIdx = -1;
        let closestDist = Infinity;

        for (let i = 0; i < landmarks.length; i++) {
            const [x, y, vis] = landmarks[i];
            if (vis < 0.3) continue;
            const sx = offsetX + x * videoW * scale;
            const sy = offsetY + y * videoH * scale;
            const dist = Math.hypot(clickX - sx, clickY - sy);
            if (dist < closestDist && dist < 30) {
                closestDist = dist;
                closestIdx = i;
            }
        }

        if (closestIdx >= 0) {
            this.onLandmarkClick(closestIdx);
        }
    }
}
