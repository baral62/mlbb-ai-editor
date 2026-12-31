import React from 'react';
import { History, Trash2, FolderOpen, Film } from 'lucide-react';
import { formatBytes, formatTime } from '../api';

export default function HistoryScreen({ videos, activeVideoId, onOpenVideo, onDeleteVideo, onNavigate }) {
  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>Video History</h1>
          <p>Reopen previously analyzed matches, adjust timelines, or re-export without starting over.</p>
        </div>
        <button className="btn btn-primary btn-sm" onClick={() => onNavigate('upload')}>
          New Upload
        </button>
      </div>

      {videos.length === 0 ? (
        <div className="surface empty-state">
          <History size={36} color="var(--text-muted)" />
          <h2>No videos yet</h2>
          <p>Your uploaded Mobile Legends matches and rendered edits will appear here.</p>
          <button className="btn btn-primary" onClick={() => onNavigate('upload')}>Upload First Match</button>
        </div>
      ) : (
        <div className="stack-md">
          {videos.map((v) => {
            const m = v.metadata || {};
            const isActive = v.id === activeVideoId;
            return (
              <div key={v.id} className="surface row-between" style={{ borderColor: isActive ? 'var(--accent-gold)' : undefined }}>
                <div className="row" style={{ gap: 12, minWidth: 0, flex: 1 }}>
                  <div style={{ width: 46, height: 46, borderRadius: 10, background: 'var(--bg-elevated)', display: 'grid', placeItems: 'center', flexShrink: 0, color: 'var(--accent-gold)' }}>
                    <Film size={22} />
                  </div>
                  <div style={{ minWidth: 0 }}>
                    <div className="row-wrap">
                      <h3 style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 260 }}>
                        {v.original_filename}
                      </h3>
                      <span className={`badge ${v.status === 'ready' ? 'badge-ok' : v.status === 'error' ? 'badge-err' : 'badge-cyan'}`}>
                        {v.status}
                      </span>
                    </div>
                    <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 2 }}>
                      {formatTime(m.duration)} · {m.width}×{m.height} · {formatBytes(v.metadata?.file_size_bytes || 0)} · {v.clip_count ? `${v.clip_count} clips` : `${v.highlight_count || 0} highlights`} · {v.export_count || 0} exports
                    </div>
                    {v.latest_job && (
                      <div style={{ fontSize: '0.76rem', marginTop: 4, color: v.latest_job.status === 'failed' ? '#fca5a5' : 'var(--accent-cyan)' }}>
                        Job {v.latest_job.status}: {v.latest_job.progress ?? 0}% · {v.latest_job.stage || 'Pending'}
                        {v.latest_job.error ? ` — ${v.latest_job.error}` : (v.latest_job.message ? ` — ${v.latest_job.message}` : '')}
                      </div>
                    )}
                  </div>
                </div>
                <div className="row-wrap">
                  <button className="btn btn-secondary btn-sm" onClick={() => onOpenVideo(v.id)}>
                    <FolderOpen size={15} /> Open
                  </button>
                  <button className="btn btn-danger btn-sm" onClick={() => onDeleteVideo(v.id)} aria-label="Delete video">
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
