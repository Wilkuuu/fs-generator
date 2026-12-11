import { VideoPlayer } from './videoPlayer.js';
import { Timeline } from './timeline.js';
import * as api from './api.js';

class App {
    constructor() {
        this.videoId = null;
        this.landmarksInfo = null;
        this.suggestedGroup = null;
        this.currentFunscript = null;
        this.videoFilename = null;
        this.objectRoi = null;
        this.poseReady = false;
        this.posePromise = null;

        this.player = new VideoPlayer(
            document.getElementById('video-player'),
            document.getElementById('pose-overlay'),
            document.getElementById('video-seek'),
        );

        this.timeline = new Timeline(document.getElementById('timeline-canvas'));

        this._cacheElements();
        this._bindEvents();
        this._loadLandmarksInfo();
    }

    _cacheElements() {
        this.uploadOverlay = document.getElementById('upload-overlay');
        this.processingOverlay = document.getElementById('processing-overlay');
        this.workspace = document.getElementById('workspace');
        this.dropZone = document.getElementById('drop-zone');
        this.fileInput = document.getElementById('file-input');
        this.progressFill = document.getElementById('progress-fill');
        this.progressText = document.getElementById('progress-text');
        this.processingInfo = document.getElementById('processing-info');
        this.trackingGroup = document.getElementById('tracking-group');
        this.smoothing = document.getElementById('smoothing');
        this.smoothingVal = document.getElementById('smoothing-val');
        this.peakDistance = document.getElementById('peak-distance');
        this.peakDistanceVal = document.getElementById('peak-distance-val');
        this.peakProminence = document.getElementById('peak-prominence');
        this.peakProminenceVal = document.getElementById('peak-prominence-val');
        this.highpass = document.getElementById('highpass');
        this.highpassVal = document.getElementById('highpass-val');
        this.amplify = document.getElementById('amplify');
        this.amplifyVal = document.getElementById('amplify-val');
        this.invertY = document.getElementById('invert-y');
        this.btnGenerate = document.getElementById('btn-generate');
        this.btnExport = document.getElementById('btn-export');
        this.btnNewVideo = document.getElementById('btn-new-video');
        this.btnPlayPause = document.getElementById('btn-play-pause');
        this.videoTime = document.getElementById('video-time');
        this.videoSeek = document.getElementById('video-seek');
        this.selectedLandmarkInfo = document.getElementById('selected-landmark-info');
        this.poseStatus = document.getElementById('pose-status');
        this.btnDrawRoi = document.getElementById('btn-draw-roi');
        this.btnDrawRoiVideo = document.getElementById('btn-draw-roi-video');
        this.videoRoiBar = document.getElementById('video-roi-bar');
        this.btnClearRoi = document.getElementById('btn-clear-roi');
        this.roiInfo = document.getElementById('roi-info');
        this.paramPeakLabels = document.querySelectorAll('.param-peak');

        this.statFrames = document.getElementById('stat-frames');
        this.statFps = document.getElementById('stat-fps');
        this.statDuration = document.getElementById('stat-duration');
        this.statActions = document.getElementById('stat-actions');
    }

    _bindEvents() {
        this.dropZone.addEventListener('click', () => this.fileInput.click());
        this.fileInput.addEventListener('change', (e) => {
            if (e.target.files[0]) this._handleFile(e.target.files[0]);
        });

        this.dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.dropZone.classList.add('dragover');
        });
        this.dropZone.addEventListener('dragleave', () => {
            this.dropZone.classList.remove('dragover');
        });
        this.dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            this.dropZone.classList.remove('dragover');
            if (e.dataTransfer.files[0]) this._handleFile(e.dataTransfer.files[0]);
        });

        this.btnPlayPause.addEventListener('click', () => {
            this.player.togglePlay();
            this.btnPlayPause.textContent = this.player.paused ? '\u25B6' : '\u275A\u275A';
        });

        this.videoSeek.addEventListener('input', () => {
            const time = (this.videoSeek.value / 100) * this.player.duration;
            this.player.seek(time);
        });

        this.player.onTimeUpdate = (current, duration) => {
            this.videoTime.textContent = `${this._formatTime(current)} / ${this._formatTime(duration)}`;
            if (!this.videoSeek.matches(':active')) {
                this.videoSeek.value = duration ? (current / duration) * 100 : 0;
            }
            this.timeline.setPlayhead(current * 1000);
        };

        this.player.onLandmarkClick = (idx) => {
            this.trackingGroup.value = `landmark_${idx}`;
            const name = this.landmarksInfo?.landmark_names?.[idx] || `Landmark ${idx}`;
            this.selectedLandmarkInfo.textContent = `Wybrany: ${name} (#${idx})`;
            this.player.setActiveLandmarks([idx]);
            this._addCustomLandmarkOption(idx, name);
        };

        this.player.enableLandmarkClick(true);

        this.player.onRoiSelected = (roi) => {
            this.objectRoi = roi;
            this._setRoiDrawingUi(false);
            this.btnClearRoi.disabled = false;
            this.roiInfo.textContent =
                `Obiekt @ ${(roi.timeMs / 1000).toFixed(1)}s — gotowe (po pose)`;
            this._updateGenerateEnabled();
            // Kick object track early while pose may still run
            this._startObjectTrackBackground().catch(() => {});
        };

        this.trackingGroup.addEventListener('change', () => {
            this._syncActiveLandmarksFromGroup();
        });

        const toggleRoiDraw = () => {
            const enabling = !this.player.drawingRoi;
            this.player.setDrawingRoi(enabling);
            this._setRoiDrawingUi(enabling);
            if (enabling) {
                this.roiInfo.textContent = 'Przeciągnij prostokąt wokół penisa / dildo';
            }
        };

        this.btnDrawRoi.addEventListener('click', toggleRoiDraw);
        this.btnDrawRoiVideo.addEventListener('click', toggleRoiDraw);

        this.btnClearRoi.addEventListener('click', () => {
            this.objectRoi = null;
            this.player.clearObjectRoi();
            this.player.setDrawingRoi(false);
            this._setRoiDrawingUi(false);
            this.btnClearRoi.disabled = true;
            this.roiInfo.textContent = 'Zaznacz penis / dildo na wideo';
            this._updateGenerateEnabled();
        });

        this.smoothing.addEventListener('input', () => {
            this.smoothingVal.textContent = this.smoothing.value;
        });
        this.peakDistance.addEventListener('input', () => {
            this.peakDistanceVal.textContent = this.peakDistance.value;
        });
        this.peakProminence.addEventListener('input', () => {
            this.peakProminenceVal.textContent = parseFloat(this.peakProminence.value).toFixed(3);
        });
        this.highpass.addEventListener('input', () => {
            this.highpassVal.textContent = parseFloat(this.highpass.value).toFixed(2);
        });
        this.amplify.addEventListener('input', () => {
            this.amplifyVal.textContent = parseFloat(this.amplify.value).toFixed(1);
        });

        this.btnGenerate.addEventListener('click', () => this._generate());
        this.btnExport.addEventListener('click', () => this._export());
        this.btnNewVideo.addEventListener('click', () => this._reset());

        document.getElementById('btn-zoom-in').addEventListener('click', () => this.timeline.zoomIn());
        document.getElementById('btn-zoom-out').addEventListener('click', () => this.timeline.zoomOut());
        document.getElementById('btn-zoom-fit').addEventListener('click', () => this.timeline.zoomFit());

        this.timeline.onSeek = (ms) => {
            this.player.seek(ms / 1000);
        };

        this.timeline.onChange = (actions) => {
            this.currentFunscript = { ...this.currentFunscript, actions };
            this.statActions.textContent = actions.length;
        };
    }

    async _loadLandmarksInfo() {
        try {
            this.landmarksInfo = await api.getLandmarksInfo();
        } catch (e) {
            console.error('Failed to load landmarks info:', e);
        }
    }

    _addCustomLandmarkOption(idx, name) {
        const value = `landmark_${idx}`;
        let opt = this.trackingGroup.querySelector(`option[value="${value}"]`);
        if (!opt) {
            opt = document.createElement('option');
            opt.value = value;
            this.trackingGroup.appendChild(opt);
        }
        opt.textContent = `${name} (#${idx})`;
        this.trackingGroup.value = value;
    }

    _syncActiveLandmarksFromGroup() {
        const groups = this.landmarksInfo?.simplified_groups;
        const v = this.trackingGroup.value;
        if (v.startsWith('landmark_')) {
            this.player.setActiveLandmarks([parseInt(v.replace('landmark_', ''), 10)]);
            return;
        }
        if (groups && groups[v]) {
            this.player.setActiveLandmarks(groups[v].landmarks);
            this.selectedLandmarkInfo.textContent = `Effector: ${groups[v].label}`;
        }
    }

    async _handleFile(file) {
        this.videoFilename = file.name;

        try {
            const { video_id } = await api.uploadVideo(file);
            this.videoId = video_id;
            this.poseReady = false;
            this._openWorkspaceForRoi();
            this.posePromise = this._startPoseInBackground();
        } catch (e) {
            alert('Błąd uploadu: ' + e.message);
            this._showScreen('upload');
        }
    }

    _startPoseInBackground() {
        return new Promise((resolve, reject) => {
            if (this.poseStatus) this.poseStatus.textContent = 'Pose: przetwarzanie…';
            api.connectProcessingWS(this.videoId, {
                onProgress: (data) => {
                    if (this.poseStatus) {
                        this.poseStatus.textContent = `Pose: ${Math.round(data.percent || 0)}%`;
                    }
                },
                onComplete: async (data) => {
                    this.poseReady = true;
                    this.suggestedGroup = data.suggested_group;
                    this.statFrames.textContent = data.frame_count;
                    this.statFps.textContent = data.fps?.toFixed?.(1) || data.fps;
                    if (this.poseStatus) this.poseStatus.textContent = 'Pose: gotowe';
                    try {
                        const lm = await api.getAllLandmarks(this.videoId);
                        this.player.setLandmarkData(lm);
                        this._syncActiveLandmarksFromGroup();
                    } catch (e) {
                        console.warn('Landmark overlay failed', e);
                    }
                    this._updateGenerateEnabled();
                    resolve(data);
                },
                onError: (msg) => {
                    if (this.poseStatus) this.poseStatus.textContent = `Pose: błąd — ${msg}`;
                    reject(new Error(msg));
                },
            });
        });
    }

    _openWorkspaceForRoi() {
        this.currentFunscript = null;
        this.objectRoi = null;
        this.player.clearObjectRoi();
        this.player.setLandmarkData(null);
        this.timeline.setActions([]);
        this.btnExport.disabled = true;
        this.btnClearRoi.disabled = true;
        this.statFrames.textContent = '-';
        this.statFps.textContent = '-';
        this.statActions.textContent = '-';
        this.statDuration.textContent = '-';
        this.trackingGroup.value = 'right_hand';
        this.selectedLandmarkInfo.textContent = 'Effector: Prawa dłoń';
        this.roiInfo.textContent = 'Zaznacz penis / dildo, potem Generuj';
        if (this.poseStatus) this.poseStatus.textContent = 'Pose: start…';

        this.player.loadVideo(api.getVideoUrl(this.videoId));
        this.player.video.addEventListener('loadedmetadata', () => {
            const dur = this.player.duration || 0;
            this.statDuration.textContent = this._formatTime(dur);
            this.timeline.setDuration(dur * 1000);
        }, { once: true });

        this._showScreen('workspace');
        this._updateGenerateEnabled();
        this.player.setDrawingRoi(true);
        this._setRoiDrawingUi(true);
    }

    _updateGenerateEnabled() {
        const ready = !!this.objectRoi && !!this.videoId;
        this.btnGenerate.disabled = !ready;
        this.btnGenerate.title = ready
            ? (this.poseReady
                ? 'Śledź obiekt + kończynę → funscript'
                : 'Pose jeszcze w tle — Generuj poczeka na pose')
            : 'Najpierw zaznacz penis / dildo';
    }

    _setRoiDrawingUi(enabling) {
        this.btnDrawRoi.classList.toggle('active', enabling);
        this.btnDrawRoiVideo.classList.toggle('active', enabling);
        this.btnDrawRoi.textContent = enabling ? 'Rysuj na wideo…' : 'Zaznacz obiekt';
        this.btnDrawRoiVideo.textContent = enabling
            ? 'Rysuj prostokąt…'
            : 'Zaznacz penis / dildo';
    }

    _landmarkPayload() {
        const groupValue = this.trackingGroup.value;
        if (groupValue.startsWith('landmark_')) {
            return { landmark_ids: [parseInt(groupValue.replace('landmark_', ''), 10)] };
        }
        return { landmark_group: groupValue || 'right_hand' };
    }

    _objectRoiPayload() {
        return {
            object_roi: {
                x: this.objectRoi.x,
                y: this.objectRoi.y,
                w: this.objectRoi.w,
                h: this.objectRoi.h,
            },
            roi_time_ms: this.objectRoi.timeMs || 0,
            ...this._landmarkPayload(),
        };
    }

    async _startObjectTrackBackground() {
        if (!this.objectRoi || !this.videoId) return;
        await api.startObjectTrack(this.videoId, this._objectRoiPayload());
    }

    async _waitForObjectTrack() {
        const started = await api.startObjectTrack(this.videoId, this._objectRoiPayload());
        if (started.status === 'done') {
            this.roiInfo.textContent = 'Obiekt · track z cache';
            return;
        }

        this.roiInfo.textContent = 'Śledzenie obiektu: 0%';
        this.btnGenerate.textContent = 'Śledzenie 0%';

        for (;;) {
            await new Promise((r) => setTimeout(r, 400));
            const p = await api.getObjectTrackProgress(this.videoId);
            if (p.status === 'error') {
                throw new Error(p.message || 'Object tracking failed');
            }
            const pct = Math.round(p.percent || 0);
            this.roiInfo.textContent =
                `Śledzenie obiektu: ${pct}%` +
                (p.total ? ` (${p.frame}/${p.total})` : '');
            this.btnGenerate.textContent = `Śledzenie ${pct}%`;
            if (p.status === 'done') return;
        }
    }

    async _waitForPose() {
        if (this.poseReady) return;
        this.btnGenerate.textContent = 'Czekam na pose…';
        if (this.posePromise) {
            await this.posePromise;
            return;
        }
        // Fallback poll
        for (;;) {
            const s = await api.getPoseStatus(this.videoId);
            if (s.ready) {
                this.poseReady = true;
                return;
            }
            await new Promise((r) => setTimeout(r, 500));
        }
    }

    async _generate() {
        if (!this.objectRoi) {
            alert('Najpierw zaznacz penis / dildo na wideo.');
            this.player.setDrawingRoi(true);
            this._setRoiDrawingUi(true);
            return;
        }

        this.btnGenerate.disabled = true;
        this.btnGenerate.textContent = 'Przygotowanie…';

        try {
            await this._waitForPose();
            await this._waitForObjectTrack();
            this.btnGenerate.textContent = 'Generowanie…';

            const config = {
                axis: 'y',
                mode: 'object-relative',
                smoothing_window: parseInt(this.smoothing.value),
                smoothing_poly: 3,
                invert: this.invertY.checked,
                range_min: 0,
                range_max: 99,
                peak_min_distance_ms: parseInt(this.peakDistance.value),
                peak_prominence: parseFloat(this.peakProminence.value),
                highpass_cutoff: parseFloat(this.highpass.value),
                stroke_amplify: parseFloat(this.amplify.value),
                object_roi: {
                    x: this.objectRoi.x,
                    y: this.objectRoi.y,
                    w: this.objectRoi.w,
                    h: this.objectRoi.h,
                },
                roi_time_ms: this.objectRoi.timeMs || 0,
                ...this._landmarkPayload(),
            };

            const result = await api.generateFunscript(this.videoId, config);
            this.currentFunscript = result.funscript;

            if (result.object_path) {
                this.player.setObjectPath(result.object_path);
                let info = 'Obiekt + kończyna · kontakt → 0–99';
                if (result.object_degraded) info += ' · częściowa utrata trackera';
                this.roiInfo.textContent = info;
            }

            this.timeline.setActions(result.funscript.actions);
            this.statActions.textContent = result.funscript.actions.length;
            this.btnExport.disabled = false;
        } catch (e) {
            alert('Błąd generowania: ' + e.message);
        } finally {
            this.btnGenerate.textContent = 'Generuj Funscript';
            this._updateGenerateEnabled();
        }
    }

    async _export() {
        if (!this.currentFunscript) return;

        try {
            const data = this.currentFunscript;
            data.actions = this.timeline.getActions();

            const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            const baseName = this.videoFilename
                ? this.videoFilename.replace(/\.[^/.]+$/, '')
                : 'output';
            a.href = url;
            a.download = `${baseName}.funscript`;
            a.click();
            URL.revokeObjectURL(url);
        } catch (e) {
            alert('Błąd eksportu: ' + e.message);
        }
    }

    _reset() {
        this.videoId = null;
        this.currentFunscript = null;
        this.objectRoi = null;
        this.poseReady = false;
        this.posePromise = null;
        this.player.setLandmarkData(null);
        this.player.clearObjectRoi();
        this.player.setDrawingRoi(false);
        this.timeline.setActions([]);
        this.btnExport.disabled = true;
        this.selectedLandmarkInfo.textContent = '';
        this.roiInfo.textContent = '';
        if (this.poseStatus) this.poseStatus.textContent = '';
        this.btnClearRoi.disabled = true;
        this._setRoiDrawingUi(false);
        this._updateGenerateEnabled();

        const customs = this.trackingGroup.querySelectorAll('option[value^="landmark_"]');
        customs.forEach(o => o.remove());
        this.trackingGroup.value = 'right_hand';

        this._showScreen('upload');
    }

    _showScreen(screen) {
        this.uploadOverlay.classList.toggle('hidden', screen !== 'upload');
        this.processingOverlay.classList.toggle('hidden', screen !== 'processing');
        this.workspace.classList.toggle('hidden', screen !== 'workspace');
        this.videoRoiBar.classList.toggle('hidden', screen !== 'workspace');
    }

    _formatTime(seconds) {
        if (!seconds || !isFinite(seconds)) return '0:00';
        const min = Math.floor(seconds / 60);
        const sec = Math.floor(seconds % 60);
        return `${min}:${sec.toString().padStart(2, '0')}`;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.app = new App();
});
