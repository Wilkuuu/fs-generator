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
    }

    enableLandmarkClick(enabled) {
        this.canvas.classList.toggle('clickable', enabled);
    }

    _resizeCanvas() {
        const rect = this.video.getBoundingClientRect();
        this.canvas.width = rect.width;
        this.canvas.height = rect.height;
        this._drawOverlay();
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

    _drawOverlay() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;
        ctx.clearRect(0, 0, w, h);

        const landmarks = this._getCurrentFrameLandmarks();
        if (!landmarks || landmarks.length === 0) return;

        const videoRect = this.video.getBoundingClientRect();
        const videoW = this.video.videoWidth;
        const videoH = this.video.videoHeight;
        if (!videoW || !videoH) return;

        const scale = Math.min(videoRect.width / videoW, videoRect.height / videoH);
        const offsetX = (videoRect.width - videoW * scale) / 2;
        const offsetY = (videoRect.height - videoH * scale) / 2;

        const toScreen = (x, y) => [
            offsetX + x * videoW * scale,
            offsetY + y * videoH * scale,
        ];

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

    _handleCanvasClick(e) {
        if (!this.onLandmarkClick) return;
        const landmarks = this._getCurrentFrameLandmarks();
        if (!landmarks) return;

        const rect = this.canvas.getBoundingClientRect();
        const clickX = e.clientX - rect.left;
        const clickY = e.clientY - rect.top;

        const videoW = this.video.videoWidth;
        const videoH = this.video.videoHeight;
        const videoRect = this.video.getBoundingClientRect();
        const scale = Math.min(videoRect.width / videoW, videoRect.height / videoH);
        const offsetX = (videoRect.width - videoW * scale) / 2;
        const offsetY = (videoRect.height - videoH * scale) / 2;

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
