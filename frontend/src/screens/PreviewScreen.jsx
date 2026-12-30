import React, { useEffect, useRef, useState } from 'react';
import { Play, Pause, SkipBack, SkipForward, Save, Film } from 'lucide-react';
import { formatTime } from '../api';

export default function PreviewScreen({
  video,
  highlights,
  activeHighlight,
  onSelectHighlight,
  onPatchHighlight,
  onNavigate,
}) {
  const videoRef = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [currTime, setCurrTime] = useState(0);
  const [trimStart, setTrimStart] = useState(0);
  const [trimEnd, setTrimEnd] = useState(5);
  const [saving, setSaving] = useState(false);

  const selected = activeHighlight || highlights[0] || null;
  const duration = Number(video?.metadata?.duration || 1);

  useEffect(() => {
    if (selected) {
      setTrimStart(selected.start_time);
      setTrimEnd(selected.end_time);
      if (videoRef.current) {
        videoRef.current.currentTime = selected.start_time;
      }
    }
  }, [selected?.id]);

  if (!video) {
    return (
      <div className="surface empty-state">
        <Film size={36} color="var(--text-muted)" />
        <h2>Nothing to preview</h2>
        <p>Upload a gameplay video to scrub and preview highlights.</p>
        <button className="btn btn-primary" onClick={() => onNavigate('upload')}>Upload Video</button>
      </div>
    );
  }

  const jumpTo = (t, autoplay = true) => {
    if (!videoRef.current) return;
    videoRef.current.currentTime = Math.max(0, t);
    if (autoplay) {
      videoRef.current.play().catch(() => {});
    }
  };

  const playSegment = () => {
    if (!videoRef.current || !selected) return;
    if (playing) {
      videoRef.current.pause();
    } else {
      videoRef.current.currentTime = trimStart;
      videoRef.current.play().catch(() => {});
    }
  };

  const handleTimeUpdate = () => {
    if (!videoRef.current) return;
    const t = videoRef.current.currentTime;
    setCurrTime(t);
    if (selected && t >= trimEnd && playing) {
      videoRef.current.pause();
    }
  };

  const step = (delta) => {
    if (!highlights.length || !selected) return;
    const idx = highlights.findIndex((h) => h.id === selected.id);
    const next = (idx + delta + highlights.length) % highlights.length;
    onSelectHighlight(highlights[next]);
  };

  const saveTrim = async () => {
    if (!selected) return;
    setSaving(true);
    try {
      await onPatchHighlight(selected.id, {
        start_time: Math.max(0, Number(trimStart)),
        end_time: Math.min(duration, Math.max(Number(trimStart) + 1, Number(trimEnd))),
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>Highlight Preview</h1>
          <p>Scrub moments directly via Range streaming and fine-tune start/end timestamps.</p>
        </div>
        <span className="mono badge badge-cyan">{formatTime(currTime)} / {formatTime(duration)}</span>
      </div>

      <div className="surface stack-md">
        <div className="player-wrap">
          <video
            ref={videoRef}
            src={`/api/videos/${video.id}/stream`}
            controls
            playsInline
            preload="metadata"
            onError={(e) => {
  const v = e.currentTarget;
  alert(
    "VIDEO ERROR: " + v.error?.code +
    "\nURL: " + v.currentSrc +
    "\nMessage: " + (v.error?.message || "Unknown")
  );
}}
onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onTimeUpdate={handleTimeUpdate}
          />
        </div>

        {/* Interactive highlight marker strip */}
        <div>
          <div className="row-between" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            <span>Highlight markers (tap to jump)</span>
            <span>{highlights.length} events</span>
          </div>
          <div className="marker-strip">
            {highlights.map((h) => {
              const left = (h.start_time / Math.max(1, duration)) * 100;
              const width = Math.max(1.2, ((h.end_time - h.start_time) / Math.max(1, duration)) * 100);
              const isSel = selected?.id === h.id;
              return (
                <button
                  key={h.id}
                  type="button"
                  className="marker-dot"
                  title={`${h.label} (${formatTime(h.start_time)})`}
                  style={{
                    left: `${left}%`,
                    width: `${width}%`,
                    background: isSel ? '#29b6d1' : h.excitement_score >= 82 ? '#f0a500' : '#8b99ad',
                    zIndex: isSel ? 3 : 1,
                  }}
                  onClick={() => {
                    onSelectHighlight(h);
                    jumpTo(h.start_time, true);
                  }}
                />
              );
            })}
          </div>
        </div>

        {selected && (
          <div className="surface-elevated stack-md">
            <div className="row-between">
              <div>
                <h3>{selected.label}</h3>
                <p style={{ fontSize: '0.82rem' }}>{selected.reason}</p>
              </div>
              <span className="badge badge-gold">Score {selected.excitement_score}</span>
            </div>

            <div className="row-wrap">
              <button className="btn btn-secondary btn-sm" onClick={() => step(-1)}>
                <SkipBack size={15} /> Prev
              </button>
              <button id="play-segment-btn" className="btn btn-primary btn-sm" onClick={playSegment}>
                {playing ? <><Pause size={15} /> Pause</> : <><Play size={15} /> Play Clip</>}
              </button>
              <button className="btn btn-secondary btn-sm" onClick={() => step(1)}>
                Next <SkipForward size={15} />
              </button>
            </div>

            <div className="grid-2">
              <div>
                <label className="field-label" htmlFor="trim-start">Start (sec)</label>
                <input
                  id="trim-start"
                  type="number"
                  step="0.2"
                  min="0"
                  max={duration}
                  value={trimStart}
                  onChange={(e) => setTrimStart(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label" htmlFor="trim-end">End (sec)</label>
                <input
                  id="trim-end"
                  type="number"
                  step="0.2"
                  min="0"
                  max={duration}
                  value={trimEnd}
                  onChange={(e) => setTrimEnd(Number(e.target.value))}
                />
              </div>
            </div>

            <button className="btn btn-secondary btn-sm" onClick={saveTrim} disabled={saving}>
              <Save size={15} /> {saving ? 'Saving...' : 'Save Timestamp Trim'}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
