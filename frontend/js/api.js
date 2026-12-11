const BASE = '';

export async function uploadVideo(file) {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${BASE}/api/upload`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(`Upload failed: ${res.statusText}`);
    return res.json();
}

export async function getLandmarksInfo() {
    const res = await fetch(`${BASE}/api/landmarks-info`);
    return res.json();
}

export function connectProcessingWS(videoId, { onProgress, onComplete, onError }) {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${location.host}/api/ws/process/${videoId}`);

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'progress' && onProgress) onProgress(data);
        else if (data.type === 'complete' && onComplete) onComplete(data);
        else if (data.type === 'error' && onError) onError(data.message);
    };

    ws.onerror = () => {
        if (onError) onError('WebSocket connection error');
    };

    ws.onclose = () => {};

    return ws;
}

export async function generateFunscript(videoId, config) {
    const res = await fetch(`${BASE}/api/generate/${videoId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
    });
    if (!res.ok) {
        let detail = res.statusText;
        try {
            const body = await res.json();
            detail = body.detail || JSON.stringify(body);
        } catch (_) { /* ignore */ }
        throw new Error(`Generate failed: ${detail}`);
    }
    return res.json();
}

export async function startObjectTrack(videoId, payload) {
    const res = await fetch(`${BASE}/api/track-object/${videoId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`Track object failed: ${res.statusText}`);
    return res.json();
}

export async function getObjectTrackProgress(videoId) {
    const res = await fetch(`${BASE}/api/object-track-progress/${videoId}`);
    if (!res.ok) throw new Error(`Progress failed: ${res.statusText}`);
    return res.json();
}

export async function getPoseStatus(videoId) {
    const res = await fetch(`${BASE}/api/pose-status/${videoId}`);
    if (!res.ok) throw new Error(`Pose status failed: ${res.statusText}`);
    return res.json();
}

export async function getAllLandmarks(videoId) {
    const res = await fetch(`${BASE}/api/all-landmarks/${videoId}`);
    if (!res.ok) throw new Error(`Failed to get landmarks: ${res.statusText}`);
    return res.json();
}

export async function exportFunscript(videoId) {
    const res = await fetch(`${BASE}/api/export/${videoId}`);
    if (!res.ok) throw new Error('Export failed');
    const data = await res.json();
    return data;
}

export function getVideoUrl(videoId) {
    return `${BASE}/api/video/${videoId}`;
}
