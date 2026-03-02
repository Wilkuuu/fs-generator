export class Timeline {
    constructor(canvasEl) {
        this.canvas = canvasEl;
        this.ctx = canvasEl.getContext('2d');

        this.actions = [];
        this.durationMs = 0;
        this.playheadMs = 0;

        this.zoom = 1.0;
        this.scrollX = 0;
        this.selectedIdx = -1;
        this.hoveredIdx = -1;
        this.dragging = false;
        this.dragStartX = 0;
        this.dragStartY = 0;
        this.panning = false;
        this.panStartX = 0;
        this.panStartScrollX = 0;

        this.onChange = null;
        this.onSeek = null;

        this._setupEvents();
        this._resizeObserver = new ResizeObserver(() => this._resize());
        this._resizeObserver.observe(canvasEl.parentElement);
    }

    setActions(actions) {
        this.actions = actions.map(a => ({ ...a }));
        this.selectedIdx = -1;
        this.draw();
    }

    setDuration(ms) {
        this.durationMs = ms;
        this.draw();
    }

    setPlayhead(ms) {
        this.playheadMs = ms;
        this.draw();
    }

    getActions() {
        return this.actions.map(a => ({ ...a }));
    }

    zoomIn() {
        this.zoom = Math.min(this.zoom * 1.3, 50);
        this.draw();
    }

    zoomOut() {
        this.zoom = Math.max(this.zoom / 1.3, 0.5);
        this._clampScroll();
        this.draw();
    }

    zoomFit() {
        this.zoom = 1.0;
        this.scrollX = 0;
        this.draw();
    }

    _resize() {
        const rect = this.canvas.parentElement.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        this.canvas.width = rect.width * dpr;
        this.canvas.height = (rect.height - 30) * dpr;
        this.canvas.style.width = rect.width + 'px';
        this.canvas.style.height = (rect.height - 30) + 'px';
        this.ctx.scale(dpr, dpr);
        this.displayWidth = rect.width;
        this.displayHeight = rect.height - 30;
        this.draw();
    }

    _setupEvents() {
        this.canvas.addEventListener('mousedown', (e) => this._onMouseDown(e));
        this.canvas.addEventListener('mousemove', (e) => this._onMouseMove(e));
        this.canvas.addEventListener('mouseup', (e) => this._onMouseUp(e));
        this.canvas.addEventListener('mouseleave', () => this._onMouseLeave());
        this.canvas.addEventListener('wheel', (e) => this._onWheel(e));
        this.canvas.addEventListener('dblclick', (e) => this._onDblClick(e));

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Delete' && this.selectedIdx >= 0) {
                this.actions.splice(this.selectedIdx, 1);
                this.selectedIdx = -1;
                this.draw();
                if (this.onChange) this.onChange(this.getActions());
            }
        });
    }

    _msToX(ms) {
        const totalWidth = this.displayWidth * this.zoom;
        return (ms / this.durationMs) * totalWidth - this.scrollX;
    }

    _xToMs(x) {
        const totalWidth = this.displayWidth * this.zoom;
        return ((x + this.scrollX) / totalWidth) * this.durationMs;
    }

    _posToY(pos) {
        const padding = 20;
        const h = this.displayHeight - padding * 2;
        return padding + (1 - pos / 99) * h;
    }

    _yToPos(y) {
        const padding = 20;
        const h = this.displayHeight - padding * 2;
        const pos = (1 - (y - padding) / h) * 99;
        return Math.round(Math.max(0, Math.min(99, pos)));
    }

    _clampScroll() {
        const totalWidth = this.displayWidth * this.zoom;
        const maxScroll = Math.max(0, totalWidth - this.displayWidth);
        this.scrollX = Math.max(0, Math.min(this.scrollX, maxScroll));
    }

    _findPointAt(mx, my) {
        const threshold = 8;
        for (let i = 0; i < this.actions.length; i++) {
            const a = this.actions[i];
            const px = this._msToX(a.at);
            const py = this._posToY(a.pos);
            if (Math.hypot(mx - px, my - py) < threshold) return i;
        }
        return -1;
    }

    _onMouseDown(e) {
        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        const idx = this._findPointAt(mx, my);

        if (e.button === 1 || (e.button === 0 && e.shiftKey)) {
            this.panning = true;
            this.panStartX = mx;
            this.panStartScrollX = this.scrollX;
            return;
        }

        if (idx >= 0) {
            this.selectedIdx = idx;
            this.dragging = true;
            this.dragStartX = mx;
            this.dragStartY = my;
        } else {
            this.selectedIdx = -1;
            if (this.onSeek) {
                const ms = this._xToMs(mx);
                this.onSeek(Math.max(0, Math.min(ms, this.durationMs)));
            }
        }
        this.draw();
    }

    _onMouseMove(e) {
        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        if (this.panning) {
            this.scrollX = this.panStartScrollX - (mx - this.panStartX);
            this._clampScroll();
            this.draw();
            return;
        }

        if (this.dragging && this.selectedIdx >= 0) {
            const ms = this._xToMs(mx);
            const pos = this._yToPos(my);
            this.actions[this.selectedIdx].at = Math.round(Math.max(0, Math.min(ms, this.durationMs)));
            this.actions[this.selectedIdx].pos = pos;
            this.draw();
            return;
        }

        const oldHovered = this.hoveredIdx;
        this.hoveredIdx = this._findPointAt(mx, my);
        if (this.hoveredIdx !== oldHovered) {
            this.canvas.style.cursor = this.hoveredIdx >= 0 ? 'grab' : 'crosshair';
            this.draw();
        }
    }

    _onMouseUp(e) {
        if (this.panning) {
            this.panning = false;
            return;
        }
        if (this.dragging) {
            this.dragging = false;
            this.actions.sort((a, b) => a.at - b.at);
            this.selectedIdx = -1;
            this.draw();
            if (this.onChange) this.onChange(this.getActions());
        }
    }

    _onMouseLeave() {
        this.hoveredIdx = -1;
        this.dragging = false;
        this.panning = false;
        this.draw();
    }

    _onWheel(e) {
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;

        if (e.ctrlKey || e.metaKey) {
            const oldZoom = this.zoom;
            const factor = e.deltaY > 0 ? 0.9 : 1.1;
            this.zoom = Math.max(0.5, Math.min(50, this.zoom * factor));

            const msAtCursor = this._xToMs(mx);
            const newTotalWidth = this.displayWidth * this.zoom;
            this.scrollX = (msAtCursor / this.durationMs) * newTotalWidth - mx;
        } else {
            this.scrollX += e.deltaY * 0.5;
        }
        this._clampScroll();
        this.draw();
    }

    _onDblClick(e) {
        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        const existing = this._findPointAt(mx, my);
        if (existing >= 0) {
            this.actions.splice(existing, 1);
            this.selectedIdx = -1;
        } else {
            const ms = this._xToMs(mx);
            const pos = this._yToPos(my);
            if (ms >= 0 && ms <= this.durationMs) {
                this.actions.push({ at: Math.round(ms), pos });
                this.actions.sort((a, b) => a.at - b.at);
            }
        }
        this.draw();
        if (this.onChange) this.onChange(this.getActions());
    }

    draw() {
        const ctx = this.ctx;
        const w = this.displayWidth;
        const h = this.displayHeight;
        if (!w || !h) return;

        ctx.save();
        ctx.clearRect(0, 0, w, h);

        ctx.fillStyle = '#0a0a15';
        ctx.fillRect(0, 0, w, h);

        this._drawGrid(ctx, w, h);
        this._drawCurve(ctx, w, h);
        this._drawPoints(ctx, w, h);
        this._drawPlayhead(ctx, w, h);

        ctx.restore();
    }

    _drawGrid(ctx, w, h) {
        const padding = 20;

        ctx.strokeStyle = '#1a1a30';
        ctx.lineWidth = 0.5;
        for (let pos = 0; pos <= 99; pos += 10) {
            const y = this._posToY(pos);
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();

            ctx.fillStyle = '#555';
            ctx.font = '10px sans-serif';
            ctx.textAlign = 'left';
            ctx.fillText(pos.toString(), 4, y - 3);
        }

        if (this.durationMs <= 0) return;

        let intervalMs = 1000;
        const pixelsPerMs = (w * this.zoom) / this.durationMs;
        while (intervalMs * pixelsPerMs < 60) intervalMs *= 2;
        while (intervalMs * pixelsPerMs > 200) intervalMs /= 2;
        intervalMs = Math.max(100, intervalMs);

        ctx.strokeStyle = '#1a1a30';
        ctx.fillStyle = '#555';
        ctx.font = '10px sans-serif';
        ctx.textAlign = 'center';

        for (let ms = 0; ms <= this.durationMs; ms += intervalMs) {
            const x = this._msToX(ms);
            if (x < -10 || x > w + 10) continue;

            ctx.beginPath();
            ctx.moveTo(x, padding);
            ctx.lineTo(x, h - padding);
            ctx.stroke();

            const secs = ms / 1000;
            const min = Math.floor(secs / 60);
            const sec = Math.floor(secs % 60);
            ctx.fillText(`${min}:${sec.toString().padStart(2, '0')}`, x, h - 4);
        }
    }

    _drawCurve(ctx, w, h) {
        if (this.actions.length < 2) return;

        ctx.strokeStyle = '#e94560';
        ctx.lineWidth = 1.5;
        ctx.beginPath();

        let started = false;
        for (const a of this.actions) {
            const x = this._msToX(a.at);
            const y = this._posToY(a.pos);
            if (!started) {
                ctx.moveTo(x, y);
                started = true;
            } else {
                ctx.lineTo(x, y);
            }
        }
        ctx.stroke();

        ctx.strokeStyle = 'rgba(233, 69, 96, 0.1)';
        ctx.lineWidth = 1;
        for (const a of this.actions) {
            const x = this._msToX(a.at);
            const yTop = this._posToY(a.pos);
            const yBottom = this._posToY(0);
            ctx.beginPath();
            ctx.moveTo(x, yTop);
            ctx.lineTo(x, yBottom);
            ctx.stroke();
        }
    }

    _drawPoints(ctx, w, h) {
        for (let i = 0; i < this.actions.length; i++) {
            const a = this.actions[i];
            const x = this._msToX(a.at);
            const y = this._posToY(a.pos);

            if (x < -10 || x > w + 10) continue;

            const isSelected = i === this.selectedIdx;
            const isHovered = i === this.hoveredIdx;
            const radius = isSelected ? 6 : isHovered ? 5 : 3.5;

            ctx.beginPath();
            ctx.arc(x, y, radius, 0, Math.PI * 2);

            if (isSelected) {
                ctx.fillStyle = '#fff';
                ctx.strokeStyle = '#e94560';
                ctx.lineWidth = 2;
                ctx.fill();
                ctx.stroke();
            } else if (isHovered) {
                ctx.fillStyle = '#ff6b81';
                ctx.fill();
            } else {
                ctx.fillStyle = '#e94560';
                ctx.fill();
            }
        }
    }

    _drawPlayhead(ctx, w, h) {
        const x = this._msToX(this.playheadMs);
        if (x < 0 || x > w) return;

        ctx.strokeStyle = '#64ffda';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = '#64ffda';
        ctx.beginPath();
        ctx.moveTo(x - 5, 0);
        ctx.lineTo(x + 5, 0);
        ctx.lineTo(x, 8);
        ctx.closePath();
        ctx.fill();
    }
}
