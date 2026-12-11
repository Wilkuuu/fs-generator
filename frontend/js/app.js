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
                `ROI @ ${(roi.timeMs / 1000).toFixed(1)}s · relative`;
            this._updateParamVisibility();
        };

        const toggleRoiDraw = () => {
            const enabling = !this.player.drawingRoi;
            this.player.setDrawingRoi(enabling);
            this._setRoiDrawingUi(enabling);
            if (enabling) {
                this.roiInfo.textContent = 'Przeciągnij prostokąt na obiekcie';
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
            this.roiInfo.textContent = '';
            this._updateParamVisibility();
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
            this._populateGroups();
        } catch (e) {
            console.error('Failed to load landmarks info:', e);
        }
    }

    _populateGroups() {
        const groups = this.landmarksInfo.simplified_groups;
        for (const [key, info] of Object.entries(groups)) {
            const opt = document.createElement('option');
            opt.value = key;
            opt.textContent = info.label;
            this.trackingGroup.appendChild(opt);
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

    async _handleFile(file) {
        this.videoFilename = file.name;
        this._showScreen('processing');

        try {
            const { video_id } = await api.uploadVideo(file);
            this.videoId = video_id;
            this._startProcessing();
        } catch (e) {
            alert('Błąd uploadu: ' + e.message);
            this._showScreen('upload');
        }
    }

    _startProcessing() {
        this.progressFill.style.width = '0%';
        this.progressText.textContent = '0%';
        this.processingInfo.textContent = 'Inicjalizacja MediaPipe...';

        api.connectProcessingWS(this.videoId, {
            onProgress: (data) => {
                this.progressFill.style.width = data.percent + '%';
                this.progressText.textContent = Math.round(data.percent) + '%';
                this.processingInfo.textContent =
                    `Klatka ${data.frame} / ${data.total} | ${this._formatTime(data.timestamp_ms / 1000)}`;
            },
            onComplete: (data) => {
                this.suggestedGroup = data.suggested_group;
                this._onProcessingComplete(data);
            },
            onError: (msg) => {
                alert('Błąd przetwarzania: ' + msg);
                this._showScreen('upload');
            },
        });
    }

    async _onProcessingComplete(info) {
        this.statFrames.textContent = info.total_tracked_frames;
        this.statFps.textContent = Math.round(info.fps);
        this.statDuration.textContent = this._formatTime(info.duration_ms / 1000);

        this.player.loadVideo(api.getVideoUrl(this.videoId));
        this.timeline.setDuration(info.duration_ms);

        if (this.suggestedGroup) {
            this.trackingGroup.value = this.suggestedGroup;
        }

        try {
            const landmarkData = await api.getAllLandmarks(this.videoId);
            this.player.setLandmarkData(landmarkData);

            const groups = this.landmarksInfo?.simplified_groups || {};
            const group = groups[this.suggestedGroup];
            if (group) {
                this.player.setActiveLandmarks(group.landmarks);
                this.selectedLandmarkInfo.textContent =
                    `Auto: ${group.label}`;
            }
        } catch (e) {
            console.error('Failed to load landmark data:', e);
        }

        this._showScreen('workspace');
        await this._generate();
    }

    _setRoiDrawingUi(enabling) {
        this.btnDrawRoi.classList.toggle('active', enabling);
        this.btnDrawRoiVideo.classList.toggle('active', enabling);
        this.btnDrawRoi.textContent = enabling ? 'Rysuj na wideo…' : 'Zaznacz ROI';
        this.btnDrawRoiVideo.textContent = enabling
            ? 'Rysuj prostokąt…'
            : 'Zaznacz obszar obiektu';
    }

    _updateParamVisibility() {
        const relative = !!this.objectRoi;
        this.paramPeakLabels.forEach((el) => {
            el.classList.toggle('hidden-param', relative);
        });
    }

    async _generate() {
        this.btnGenerate.disabled = true;
        this.btnGenerate.textContent = this.objectRoi ? 'Śledzenie obiektu…' : 'Generowanie...';

        let progressTimer = null;
        try {
            const groupValue = this.trackingGroup.value;
            const relative = !!this.objectRoi;
            const config = {
                axis: 'y',
                mode: relative ? 'relative' : 'landmark',
                smoothing_window: parseInt(this.smoothing.value),
                smoothing_poly: 3,
                invert: this.invertY.checked,
                range_min: 0,
                range_max: 99,
                peak_min_distance_ms: parseInt(this.peakDistance.value),
                peak_prominence: parseFloat(this.peakProminence.value),
                highpass_cutoff: parseFloat(this.highpass.value),
                stroke_amplify: parseFloat(this.amplify.value),
            };

            if (relative) {
                config.object_roi = {
                    x: this.objectRoi.x,
                    y: this.objectRoi.y,
                    w: this.objectRoi.w,
                    h: this.objectRoi.h,
                };
                config.roi_time_ms = this.objectRoi.timeMs || 0;
                this.roiInfo.textContent = 'Śledzenie obiektu: 0%';
                progressTimer = setInterval(async () => {
                    try {
                        const p = await api.getObjectTrackProgress(this.videoId);
                        if (p.status === 'running') {
                            this.roiInfo.textContent =
                                `Śledzenie obiektu: ${Math.round(p.percent || 0)}%`;
                            this.btnGenerate.textContent =
                                `Śledzenie ${Math.round(p.percent || 0)}%`;
                        }
                    } catch (_) { /* ignore poll errors */ }
                }, 500);
            }

            if (groupValue === 'auto') {
                // backend auto-detects
            } else if (groupValue.startsWith('landmark_')) {
                config.landmark_ids = [parseInt(groupValue.replace('landmark_', ''))];
            } else {
                config.landmark_group = groupValue;
            }

            const result = await api.generateFunscript(this.videoId, config);
            this.currentFunscript = result.funscript;

            if (result.object_path) {
                this.player.setObjectPath(result.object_path);
                const modeLabel = result.object_mode === 'static' ? 'statyczny' : 'ruchomy';
                let info = `ROI · obiekt ${modeLabel}`;
                if (result.object_degraded) info += ' · częściowa utrata trackera';
                this.roiInfo.textContent = info;
            }

            this.timeline.setActions(result.funscript.actions);
            this.statActions.textContent = result.funscript.actions.length;
            this.btnExport.disabled = false;
        } catch (e) {
            alert('Błąd generowania: ' + e.message);
        } finally {
            if (progressTimer) clearInterval(progressTimer);
            this.btnGenerate.disabled = false;
            this.btnGenerate.textContent = 'Generuj Funscript';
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
        this.player.setLandmarkData(null);
        this.player.clearObjectRoi();
        this.player.setDrawingRoi(false);
        this.timeline.setActions([]);
        this.btnExport.disabled = true;
        this.selectedLandmarkInfo.textContent = '';
        this.roiInfo.textContent = '';
        this.btnClearRoi.disabled = true;
        this._setRoiDrawingUi(false);
        this._updateParamVisibility();

        const customs = this.trackingGroup.querySelectorAll('option[value^="landmark_"]');
        customs.forEach(o => o.remove());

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
