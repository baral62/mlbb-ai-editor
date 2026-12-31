import React, { useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Pause, Play, RefreshCw, RotateCcw, Trash2 } from 'lucide-react';
import { api, formatTime } from '../api';

export default function PreviewScreen({
  video,
  timeline,
  latestJob,
  onTimelineUpdated,
  onApproved,
}) {
  const videoRef = useRef(null);
  const [selectedId, setSelectedId] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [comments, setComments] = useState({});
  const [busyId, setBusyId] = useState(null);
  const [approving, setApproving] = useState(false);
  const [error, setError] = useState('');

  const clips = timeline || [];
  const selectedClip = useMemo(
    () => clips.find((c) => c.id === selectedId) || clips[0] || null,
    [clips, selectedId]
  );

  useEffect(() => {
    if (clips.length > 0 && (!selectedId || !clips.some((c) => c.id === selectedId))) {
      setSelectedId(clips[0].id);
    }
    const nextComments = {};
    for (const c of clips) {
      nextComments[c.id] = c.comment || '';
    }
    setComments(nextComments);
  }, [clips, selectedId]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !selectedClip) return;
    el.pause();
    setPlaying(false);
    const seekToStart = () => {
      try {
        el.currentTime = selectedClip.source_start;
        setCurrentTime(selectedClip.source_start);
      } catch {
        // ignore seek before metadata
      }
    };
    if (el.readyState >= 1) {
      seekToStart();
    } else {
      el.addEventListener('loadedmetadata', seekToStart, { once: true });
      return () => el.removeEventListener('loadedmetadata', seekToStart);
    }
  }, [selectedClip?.id, selectedClip?.source_start]);

  const handleTimeUpdate = () => {
    const el = videoRef.current;
    if (!el || !selectedClip) return;
    setCurrentTime(el.currentTime);
    if (el.currentTime >= selectedClip.source_end) {
      el.pause();
      setPlaying(false);
    }
  };

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el || !selectedClip) return;
    if (el.paused) {
      if (el.currentTime < selectedClip.source_start || el.currentTime >= selectedClip.source_end) {
        el.currentTime = selectedClip.source_start;
      }
      el.play().then(() => setPlaying(true)).catch(() => setPlaying(false));
    } else {
      el.pause();
      setPlaying(false);
    }
  };

  const handleSeek = (e) => {
    const el = videoRef.current;
    if (!el || !selectedClip) return;
    const t = Number(e.target.value);
    el.currentTime = t;
    setCurrentTime(t);
  };

  const runCorrection = async (clip, action) => {
    setBusyId(clip.id);
    setError('');
    try {
      const res = await api.correctClip(video.id, clip.id, action, comments[clip.id] || '');
      onTimelineUpdated(res.timeline, res.qc_report, res.previews_approved);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyId(null);
    }
  };

  const handleApprove = async () => {
    setApproving(true);
    setError('');
    try {
      await api.approvePreviews(video.id, true);
      onApproved();
    } catch (err) {
      setError(err.message);
    } finally {
      setApproving(false);
    }
  };

  if (!video) {
    return <div className="card">Upload a Wanwan gameplay video first.</div>;
  }

  const activeCount = clips.filter((c) => c.enabled !== false).length;
  const approved = Boolean(video.settings?.previews_approved);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {error && (
        <div className="card" style={{ borderColor: 'var(--accent-red)', color: '#fecaca' }}>
          {error}
        </div>
      )}

      {latestJob && (
        <div
          className="card"
          style={{
            borderColor: latestJob.status === 'failed' ? 'var(--accent-red)' : 'var(--accent-cyan)',
            fontSize: 13,
          }}
        >
          <strong>
            Job {latestJob.status}: {latestJob.progress ?? 0}% · {latestJob.stage || 'Pending'}
          </strong>
          {latestJob.error ? (
            <div style={{ color: '#fca5a5', marginTop: 4 }}>{latestJob.error}</div>
          ) : (
            latestJob.message && <div style={{ opacity: 0.85, marginTop: 4 }}>{latestJob.message}</div>
          )}
        </div>
      )}

      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <h2 style={{ margin: 0, fontSize: 18 }}>
            {selectedClip ? `Preview ${selectedClip.index}` : 'Previews'}
          </h2>
          {selectedClip && (
            <span className="mono" style={{ opacity: 0.85 }}>
              {formatTime(selectedClip.source_start)} – {formatTime(selectedClip.source_end)} (
              {(selectedClip.source_end - selectedClip.source_start).toFixed(1)}s)
            </span>
          )}
        </div>

        <video
          ref={videoRef}
          src={video.stream_url}
          playsInline
          preload="metadata"
          onTimeUpdate={handleTimeUpdate}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          style={{ width: '100%', maxHeight: 360, borderRadius: 10, background: '#000' }}
        />

        {selectedClip && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <button type="button" className="btn btn-primary" onClick={togglePlay}>
              {playing ? <Pause size={16} /> : <Play size={16} />}
              {playing ? 'Pause' : 'Play'}
            </button>
            <input
              type="range"
              min={selectedClip.source_start}
              max={selectedClip.source_end}
              step={0.1}
              value={Math.min(Math.max(currentTime, selectedClip.source_start), selectedClip.source_end)}
              onChange={handleSeek}
              style={{ flex: 1 }}
            />
            <span className="mono" style={{ minWidth: 58, textAlign: 'right' }}>
              {formatTime(currentTime)}
            </span>
          </div>
        )}
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {clips.length === 0 ? (
          <div className="card">No combat clips detected yet.</div>
        ) : (
          clips.map((clip) => {
            const isSelected = selectedClip?.id === clip.id;
            const isRemoved = clip.enabled === false;
            const isBusy = busyId === clip.id;
            return (
              <div
                key={clip.id}
                className="card"
                onClick={() => setSelectedId(clip.id)}
                style={{
                  cursor: 'pointer',
                  opacity: isRemoved ? 0.55 : 1,
                  borderColor: isSelected ? 'var(--accent-cyan)' : undefined,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 10,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <strong style={{ fontSize: 16 }}>
                    {clip.index}
                    {isRemoved ? ' (Removed)' : ''}
                  </strong>
                  <span className="mono" style={{ fontSize: 13, opacity: 0.85 }}>
                    {formatTime(clip.source_start)} – {formatTime(clip.source_end)} ·{' '}
                    {(clip.source_end - clip.source_start).toFixed(1)}s
                  </span>
                </div>

                <div
                  style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}
                  onClick={(e) => e.stopPropagation()}
                >
                  <input
                    type="text"
                    placeholder="Comment (e.g. start 3s earlier, extend 4s)"
                    value={comments[clip.id] ?? ''}
                    onChange={(e) => setComments((prev) => ({ ...prev, [clip.id]: e.target.value }))}
                    onBlur={() => {
                      if ((comments[clip.id] || '').trim() !== (clip.comment || '').trim()) {
                        runCorrection(clip, 'comment');
                      }
                    }}
                    style={{
                      flex: 1,
                      minWidth: 180,
                      padding: '8px 10px',
                      borderRadius: 8,
                      border: '1px solid rgba(255,255,255,0.14)',
                      background: 'rgba(0,0,0,0.25)',
                      color: 'inherit',
                    }}
                  />
                  <button
                    type="button"
                    className="btn"
                    disabled={isBusy}
                    onClick={() => runCorrection(clip, 'regenerate')}
                  >
                    <RefreshCw size={14} /> Regenerate
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={isBusy}
                    onClick={() => runCorrection(clip, isRemoved ? 'restore' : 'remove')}
                  >
                    {isRemoved ? <RotateCcw size={14} /> : <Trash2 size={14} />}
                    {isRemoved ? 'Restore' : 'Remove'}
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>

      <div className="card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
        <div>
          <strong>{activeCount}</strong> active clip{activeCount === 1 ? '' : 's'} ready
          {approved ? ' · Approved' : ' · Review before export'}
        </div>
        <button
          type="button"
          className="btn btn-primary"
          disabled={approving || activeCount === 0}
          onClick={handleApprove}
        >
          <CheckCircle2 size={16} />
          {approving ? 'Approving...' : 'Approve Previews & Continue to Export'}
        </button>
      </div>
    </div>
  );
}
