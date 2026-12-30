const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: options.body instanceof FormData ? undefined : { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  let data = null;
  const text = await res.text();
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

export function formatTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = Math.floor(s % 60);
  const tenths = Math.floor((s % 1) * 10);
  return `${String(mins).padStart(2, '0')}:${String(rem).padStart(2, '0')}.${tenths}`;
}

export function formatBytes(bytes) {
  const b = Number(bytes) || 0;
  if (b < 1024) return `${b} B`;
  if (b < 1024 ** 2) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 ** 3) return `${(b / 1024 ** 2).toFixed(1)} MB`;
  return `${(b / 1024 ** 3).toFixed(2)} GB`;
}

export const api = {
  getCapabilities: () => request('/capabilities'),
  getProfiles: () => request('/profiles'),
  listVideos: () => request('/videos'),
  getVideo: (id) => request(`/videos/${id}`),
  deleteVideo: (id) => request(`/videos/${id}`, { method: 'DELETE' }),
  analyzeVideo: (id) => request(`/videos/${id}/analyze`, { method: 'POST' }),
  updateSettings: (id, settings) => request(`/videos/${id}/settings`, { method: 'PUT', body: JSON.stringify(settings) }),
  patchHighlight: (videoId, hlId, patch) => request(`/videos/${videoId}/highlights/${hlId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  regenerateTimeline: (videoId, settings) => request(`/videos/${videoId}/timeline/regenerate`, { method: 'POST', body: JSON.stringify(settings) }),
  saveTimeline: (videoId, clips, settings) => request(`/videos/${videoId}/timeline`, { method: 'PUT', body: JSON.stringify({ clips, settings }) }),
  runQc: (videoId) => request(`/videos/${videoId}/qc`, { method: 'POST' }),
  startExport: (payload) => request('/exports', { method: 'POST', body: JSON.stringify(payload) }),
  listExports: (videoId) => request(videoId ? `/exports?video_id=${videoId}` : '/exports'),
  getJob: (jobId) => request(`/jobs/${jobId}`),
  listBgm: () => request('/bgm'),
  uploadBgm: (file) => {
    const fd = new FormData();
    fd.append('file', file);
    return request('/bgm/upload', { method: 'POST', body: fd });
  },
  uploadVideoWithProgress: (file, { mode, profile, autoAnalyze = true }, onProgress) =>
    new Promise((resolve, reject) => {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('mode', mode);
      fd.append('profile', profile);
      fd.append('auto_analyze', String(autoAnalyze));
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/videos/upload`);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      };
      xhr.onload = () => {
        let data = null;
        try {
          data = JSON.parse(xhr.responseText);
        } catch {
          data = { detail: xhr.responseText };
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
        } else {
          reject(new Error(data?.detail || `Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error('Network error during upload.'));
      xhr.send(fd);
    }),
};
