import React from 'react';
import { Loader2, CheckCircle2, AlertCircle, RefreshCw, ArrowRight, Activity } from 'lucide-react';
import { formatTime } from '../api';

export default function ProgressScreen({ video, job, onRetry, onNavigate }) {
  if (!video) {
    return (
      <div className="surface empty-state">
        <Activity size={36} color="var(--text-muted)" />
        <h2>No active video selected</h2>
        <p>Upload a Mobile Legends gameplay clip or pick one from History to inspect analysis progress.</p>
        <button id="go-upload-empty" className="btn btn-primary" onClick={() => onNavigate('upload')}>
          Upload Gameplay
        </button>
      </div>
    );
  }

  const summary = video.analysis_summary || {};
  const meta = video.metadata || {};
  const isRunning = job && (job.status === 'queued' || job.status === 'running');
  const isFailed = job?.status === 'failed' || video.status === 'error';
  const isDone = job?.status === 'completed' || (video.status === 'ready' && !isRunning);
  const curve = summary.intensity_curve || [];

  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>AI Analysis Progress</h1>
          <p>{video.original_filename} · {formatTime(meta.duration)} · {meta.width}×{meta.height} @ {meta.fps} FPS</p>
        </div>
        {isFailed && (
          <button id="retry-analysis-btn" className="btn btn-secondary btn-sm" onClick={onRetry}>
            <RefreshCw size={15} /> Re-Run Analysis
          </button>
        )}
      </div>

      <div className="surface stack-md">
        <div className="row-between">
          <div className="row">
            {isRunning && <Loader2 size={22} color="var(--accent-cyan)" className="spin" />}
            {isDone && <CheckCircle2 size={22} color="var(--ok)" />}
            {isFailed && <AlertCircle size={22} color="var(--err)" />}
            <div>
              <h2>{job?.stage || (isDone ? 'Analysis Complete' : 'Ready to Analyze')}</h2>
              <p style={{ fontSize: '0.85rem' }}>
                {job?.message || (isDone ? `Found ${summary.highlight_count || 0} highlights across ${summary.chunks_processed || 1} chunk(s).` : 'Waiting to start.')}
              </p>
            </div>
          </div>
          <span className="mono" style={{ fontSize: '1.25rem', fontWeight: 700, color: isDone ? 'var(--ok)' : 'var(--accent-cyan)' }}>
            {isDone ? 100 : job?.progress || 0}%
          </span>
        </div>

        <div className="progress-track">
          <div
            className={`progress-fill ${isRunning ? 'cyan' : ''}`}
            style={{ width: `${isDone ? 100 : job?.progress || 0}%` }}
          />
        </div>

        {isFailed && job?.error && (
          <div className="alert alert-err">
            <AlertCircle size={18} style={{ flexShrink: 0 }} />
            <span>{job.error}</span>
          </div>
        )}
      </div>

      {isDone && (
        <>
          <div className="grid-stats">
            <div className="stat-tile">
              <div className="stat-label">Highlights</div>
              <div className="stat-value">{summary.highlight_count ?? 0}</div>
            </div>
            <div className="stat-tile">
              <div className="stat-label">Hero / Profile</div>
              <div className="stat-value" style={{ fontSize: '1.05rem', textTransform: 'capitalize' }}>
                {meta.detected_hero || summary.suggested_profile || 'Auto'}
              </div>
            </div>
            <div className="stat-tile">
              <div className="stat-label">Idle Cut</div>
              <div className="stat-value">{Math.round(summary.idle_seconds_total || 0)}s</div>
            </div>
            <div className="stat-tile">
              <div className="stat-label">Edited Check</div>
              <div className="stat-value" style={{ color: (meta.is_already_edited_likelihood || 0) >= 0.55 ? 'var(--warn)' : 'var(--ok)', fontSize: '1.05rem' }}>
                {(meta.is_already_edited_likelihood || 0) >= 0.55 ? 'Already Edited' : 'Raw Footage'}
              </div>
            </div>
          </div>

          {curve.length > 0 && (
            <div className="surface stack-sm">
              <div className="row-between">
                <h3>Combat & Audio Intensity Curve</h3>
                <span className="badge badge-cyan">{summary.frames_sampled || 0} frames sampled · {summary.chunks_processed || 1} chunk(s)</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'flex-end', gap: 2, height: 84, paddingTop: 10 }}>
                {curve.map((pt, i) => (
                  <div
                    key={i}
                    title={`${formatTime(pt.t)} · energy ${Math.round(pt.energy * 100)}%`}
                    style={{
                      flex: 1,
                      height: `${Math.max(8, Math.round(pt.energy * 100))}%`,
                      borderRadius: 3,
                      background: pt.energy >= 0.65 ? 'var(--accent-gold)' : pt.energy >= 0.38 ? 'var(--accent-cyan)' : 'var(--bg-hover)',
                    }}
                  />
                ))}
              </div>
              <div className="row-between" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                <span className="mono">00:00.0</span>
                <span>Audio Engine: {summary.audio_engine || 'spectral-energy-fallback'}</span>
                <span className="mono">{formatTime(meta.duration)}</span>
              </div>
            </div>
          )}

          <div className="row-wrap">
            <button id="view-highlights-btn" className="btn btn-primary" onClick={() => onNavigate('highlights')}>
              View Detected Highlights <ArrowRight size={17} />
            </button>
            <button id="view-timeline-btn" className="btn btn-secondary" onClick={() => onNavigate('timeline')}>
              Edit Story Timeline
            </button>
            <button id="reanalyze-btn" className="btn btn-secondary" onClick={onRetry}>
              <RefreshCw size={16} /> Re-Analyze
            </button>
          </div>
        </>
      )}

      <style>{`
        .spin { animation: spin 1s linear infinite; }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
    </div>
  );
}
