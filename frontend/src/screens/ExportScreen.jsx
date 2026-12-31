import React, { useEffect, useState } from 'react';
import { CheckCircle2, Download, Film } from 'lucide-react';
import { api, formatBytes } from '../api';

export default function ExportScreen({ video, timeline, exportsList, onExportFinished, onGoToPreviews }) {
  const [preset, setPreset] = useState('youtube_16_9');
  const [targetResolution, setTargetResolution] = useState('source');
  const [targetFps, setTargetFps] = useState('source');
  const [job, setJob] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!job || job.status === 'completed' || job.status === 'failed') return;
    const id = setInterval(async () => {
      try {
        const next = await api.getJob(job.id);
        setJob(next);
        if (next.status === 'completed') {
          onExportFinished();
        }
      } catch (err) {
        setError(err.message);
      }
    }, 1000);
    return () => clearInterval(id);
  }, [job, onExportFinished]);

  if (!video) {
    return <div className="card">Upload and analyze a video first.</div>;
  }

  const approved = Boolean(video.settings?.previews_approved);
  const activeCount = (timeline || []).filter((c) => c.enabled !== false).length;

  const startExport = async () => {
    setError('');
    try {
      const res = await api.startExport({
        video_id: video.id,
        preset,
        target_resolution: targetResolution,
        target_fps: targetFps,
      });
      setJob({ id: res.job_id, status: 'queued', progress: 0, stage: 'Queued', message: 'Starting export...' });
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {error && (
        <div className="card" style={{ borderColor: 'var(--accent-red)', color: '#fecaca' }}>
          {error}
        </div>
      )}

      {!approved && (
        <div className="card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <span>Review and approve the numbered previews before exporting.</span>
          <button type="button" className="btn btn-primary" onClick={onGoToPreviews}>
            Go to Previews
          </button>
        </div>
      )}

      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <h2 style={{ margin: 0, fontSize: 18 }}>Final Chronological MP4 Export</h2>
        <div style={{ opacity: 0.85, fontSize: 14 }}>
          Merging <strong>{activeCount}</strong> approved clip{activeCount === 1 ? '' : 's'} with smooth boundary fades and synchronized original gameplay audio.
        </div>

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, flex: 1, minWidth: 140 }}>
            <span>Format</span>
            <select value={preset} onChange={(e) => setPreset(e.target.value)}>
              <option value="youtube_16_9">Landscape 16:9</option>
              <option value="shorts_9_16">Vertical 9:16</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, flex: 1, minWidth: 140 }}>
            <span>Resolution</span>
            <select value={targetResolution} onChange={(e) => setTargetResolution(e.target.value)}>
              <option value="source">Source</option>
              <option value="1080p">1080p</option>
              <option value="720p">720p</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, flex: 1, minWidth: 140 }}>
            <span>FPS</span>
            <select value={targetFps} onChange={(e) => setTargetFps(e.target.value)}>
              <option value="source">Source</option>
              <option value="60">60</option>
              <option value="30">30</option>
            </select>
          </label>
        </div>

        <button
          type="button"
          className="btn btn-primary"
          disabled={!approved || activeCount === 0 || (job && job.status !== 'completed' && job.status !== 'failed')}
          onClick={startExport}
        >
          <Film size={16} />
          Export Final MP4
        </button>

        {job && (
          <div style={{ marginTop: 4 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 4 }}>
              <span>{job.stage}: {job.message}</span>
              <span className="mono">{job.progress || 0}%</span>
            </div>
            <div style={{ height: 8, borderRadius: 99, background: 'rgba(255,255,255,0.1)', overflow: 'hidden' }}>
              <div style={{ width: `${job.progress || 0}%`, height: '100%', background: 'var(--accent-cyan)' }} />
            </div>
          </div>
        )}
      </div>

      {(exportsList || []).length > 0 && (
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h3 style={{ margin: 0, fontSize: 16 }}>Completed Exports</h3>
          {exportsList.map((ex) => (
            <div
              key={ex.id}
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 10,
                flexWrap: 'wrap',
                paddingTop: 8,
                borderTop: '1px solid rgba(255,255,255,0.08)',
              }}
            >
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} />
                  <strong>{ex.label}</strong>
                </div>
                <div className="mono" style={{ fontSize: 12, opacity: 0.8 }}>
                  {ex.width}×{ex.height} · {ex.fps} FPS · {Number(ex.duration || 0).toFixed(1)}s · {formatBytes(ex.file_size_bytes)}
                </div>
              </div>
              <a className="btn btn-primary" href={ex.download_url} download>
                <Download size={15} /> Download MP4
              </a>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
