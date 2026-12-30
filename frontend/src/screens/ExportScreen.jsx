import React, { useState } from 'react';
import { Download, Loader2, CheckCircle2, AlertTriangle, AlertCircle, Film, ShieldCheck } from 'lucide-react';
import { formatBytes, formatTime } from '../api';

const PRESETS = [
  { id: 'youtube_16_9', title: 'Full YouTube Video (16:9)', desc: 'Complete chronological story edit with teaser, FX & outro.' },
  { id: 'shorts_9_16', title: 'YouTube Shorts (9:16)', desc: 'Vertical center-crop packed with top moments up to ~55s.' },
  { id: 'individual_clips', title: 'Individual Clips (ZIP)', desc: 'Every enabled timeline highlight exported as its own MP4.' },
  { id: 'hook_compilation', title: 'Best Hook Compilation', desc: 'All detected hook plays & pull-to-kill chains.' },
  { id: 'savage_compilation', title: 'Savage Compilation', desc: 'Focused cut of Savage moments.' },
  { id: 'maniac_compilation', title: 'Maniac Compilation', desc: 'Focused cut of Maniac moments.' },
  { id: 'wipeout_compilation', title: 'Wipeout Compilation', desc: 'Focused cut of team Wipeouts.' },
];

export default function ExportScreen({
  video,
  exportsList,
  qcReport,
  exportJob,
  onStartExport,
  onNavigate,
}) {
  const [preset, setPreset] = useState('youtube_16_9');
  const [resolution, setResolution] = useState('source');
  const [targetFps, setTargetFps] = useState('source');
  const [allowUpscale, setAllowUpscale] = useState(false);
  const [allowFpsConvert, setAllowFpsConvert] = useState(false);
  const [err, setErr] = useState('');

  if (!video) {
    return (
      <div className="surface empty-state">
        <Film size={36} color="var(--text-muted)" />
        <h2>No video ready to export</h2>
        <p>Upload and analyze a gameplay video first.</p>
        <button className="btn btn-primary" onClick={() => onNavigate('upload')}>Upload Video</button>
      </div>
    );
  }

  const meta = video.metadata || {};
  const srcShort = Math.min(meta.width || 720, meta.height || 720);
  const srcFps = Number(meta.fps || 30);
  const wouldUpscale = (resolution === '1080p' && srcShort < 1080) || (resolution === '720p' && srcShort < 720);
  const wouldConvertFps = targetFps === '60' && srcFps < 55;
  const rendering = exportJob && (exportJob.status === 'queued' || exportJob.status === 'running');

  const handleExport = async () => {
    setErr('');
    try {
      await onStartExport({
        video_id: video.id,
        preset,
        target_resolution: resolution,
        target_fps: targetFps,
        allow_upscale: allowUpscale,
        allow_fps_conversion: allowFpsConvert,
      });
    } catch (e) {
      setErr(e.message || 'Export failed to start.');
    }
  };

  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>Export & Quality Report</h1>
          <p>
            Source video: <span className="mono">{meta.width}×{meta.height} @ {srcFps} FPS</span>.
            Outputs are never silently upscaled or mislabeled as native 60 FPS.
          </p>
        </div>
      </div>

      {(err || exportJob?.status === 'failed') && (
        <div className="alert alert-err">
          <AlertCircle size={18} style={{ flexShrink: 0 }} />
          <span>{err || exportJob?.error || exportJob?.message}</span>
        </div>
      )}

      {rendering && (
        <div className="surface stack-sm">
          <div className="row-between">
            <div className="row">
              <Loader2 size={20} color="var(--accent-gold)" className="spin" />
              <div>
                <h3>{exportJob.stage}</h3>
                <p style={{ fontSize: '0.82rem' }}>{exportJob.message}</p>
              </div>
            </div>
            <span className="mono" style={{ color: 'var(--accent-gold)', fontWeight: 700 }}>{exportJob.progress}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${exportJob.progress}%` }} />
          </div>
        </div>
      )}

      <div className="surface stack-md">
        <h2>1. Output Preset</h2>
        <div className="option-grid cols-2">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              id={`preset-${p.id}`}
              type="button"
              className={`option-card ${preset === p.id ? 'selected' : ''}`}
              onClick={() => setPreset(p.id)}
            >
              <span className="option-card-title">{p.title}</span>
              <span className="option-card-desc">{p.desc}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="surface stack-md">
        <h2>2. Resolution & Frame Rate</h2>
        <div className="grid-2">
          <div>
            <label className="field-label" htmlFor="exp-res">Target Resolution</label>
            <select id="exp-res" value={resolution} onChange={(e) => setResolution(e.target.value)}>
              <option value="source">Keep Source ({meta.width}×{meta.height})</option>
              <option value="720p">720p HD</option>
              <option value="1080p">1080p Full HD</option>
            </select>
          </div>
          <div>
            <label className="field-label" htmlFor="exp-fps">Target Frame Rate</label>
            <select id="exp-fps" value={targetFps} onChange={(e) => setTargetFps(e.target.value)}>
              <option value="source">Keep Source ({srcFps} FPS)</option>
              <option value="30">30 FPS</option>
              <option value="60">60 FPS</option>
            </select>
          </div>
        </div>

        {wouldUpscale && (
          <label className="alert alert-warn" style={{ cursor: 'pointer' }}>
            <input type="checkbox" checked={allowUpscale} onChange={(e) => setAllowUpscale(e.target.checked)} style={{ marginTop: 3 }} />
            <span>Source is smaller than {resolution}. Check to allow labeled upscaling (otherwise output caps at native resolution).</span>
          </label>
        )}

        {wouldConvertFps && (
          <label className="alert alert-warn" style={{ cursor: 'pointer' }}>
            <input type="checkbox" checked={allowFpsConvert} onChange={(e) => setAllowFpsConvert(e.target.checked)} style={{ marginTop: 3 }} />
            <span>Source is {srcFps} FPS. Check to allow labeled conversion to 60 FPS (frame duplication, not native 60 FPS capture).</span>
          </label>
        )}

        <button id="start-export-btn" className="btn btn-primary btn-block" onClick={handleExport} disabled={rendering}>
          <Download size={18} />
          {rendering ? `Rendering (${exportJob.progress}%)...` : 'Render & Export Video'}
        </button>
      </div>

      {qcReport && (
        <div className="surface stack-md">
          <div className="row-between">
            <div className="row">
              <ShieldCheck size={20} color="var(--ok)" />
              <h2>AI Quality Control Report</h2>
            </div>
            <span className={`badge ${qcReport.overall_score >= 85 ? 'badge-ok' : 'badge-warn'}`}>
              Score {qcReport.overall_score}/100
            </span>
          </div>
          <div className="stack-sm">
            {(qcReport.checks || []).map((ck) => (
              <div key={ck.id} className="surface-elevated row-between">
                <div>
                  <div style={{ fontSize: '0.86rem', fontWeight: 600, color: 'var(--text-primary)' }}>{ck.name}</div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>{ck.detail}</div>
                </div>
                {ck.status === 'pass' ? (
                  <span className="badge badge-ok"><CheckCircle2 size={13} /> Pass</span>
                ) : ck.status === 'warn' ? (
                  <span className="badge badge-warn"><AlertTriangle size={13} /> Warn</span>
                ) : (
                  <span className="badge badge-err"><AlertCircle size={13} /> Fail</span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="surface stack-md">
        <h2>Rendered Exports ({exportsList.length})</h2>
        {exportsList.length === 0 ? (
          <p style={{ fontSize: '0.86rem' }}>No exports rendered for this video yet.</p>
        ) : (
          <div className="stack-sm">
            {exportsList.map((ex) => (
              <div key={ex.id} className="surface-elevated row-between">
                <div className="stack-sm" style={{ gap: 4 }}>
                  <div className="row-wrap">
                    <h3>{ex.label}</h3>
                    {ex.upscaled && <span className="badge badge-warn">Upscaled</span>}
                    {ex.fps_converted && <span className="badge badge-warn">FPS Converted</span>}
                  </div>
                  <div className="mono" style={{ fontSize: '0.77rem', color: 'var(--text-muted)' }}>
                    {ex.width}×{ex.height} @ {ex.fps} FPS · {formatTime(ex.duration)} · {formatBytes(ex.file_size_bytes)}
                  </div>
                </div>
                <a className="btn btn-primary btn-sm" href={ex.download_url} download>
                  <Download size={15} /> Download
                </a>
              </div>
            ))}
          </div>
        )}
      </div>

      <style>{`
        .spin { animation: spin 1s linear infinite; }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
    </div>
  );
}
