import React, { useState } from 'react';
import {
  ArrowUp, ArrowDown, Save, RotateCcw, ShieldCheck, AlertTriangle, CheckCircle2, Eye, EyeOff, ListVideo,
} from 'lucide-react';
import { formatTime } from '../api';

const SLOT_LABELS = {
  hook: 'Opening Hook',
  teaser: 'Teaser',
  intro: 'Intro',
  early: 'Early',
  first_blood: 'First Blood',
  objective: 'Objective',
  mid: 'Mid Fight',
  hook_outplay: 'Hook / Outplay',
  multi_kill: 'Multi-Kill',
  late: 'Late Climax',
  outcome: 'Result',
  scoreboard: 'Scoreboard',
  outro: 'Outro',
};

export default function TimelineScreen({
  video,
  timeline,
  qcReport,
  onChangeTimeline,
  onSaveTimeline,
  onRegenerate,
  onNavigate,
}) {
  const [saving, setSaving] = useState(false);
  const [regenLoading, setRegenLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');

  if (!video) {
    return (
      <div className="surface empty-state">
        <ListVideo size={36} color="var(--text-muted)" />
        <h2>No timeline yet</h2>
        <p>Analyze a gameplay video to auto-generate a chronological story timeline.</p>
        <button className="btn btn-primary" onClick={() => onNavigate('upload')}>Upload Video</button>
      </div>
    );
  }

  const updateClip = (idx, patch) => {
    const next = timeline.map((c, i) => (i === idx ? { ...c, ...patch } : c));
    onChangeTimeline(next);
  };

  const moveClip = (idx, dir) => {
    const target = idx + dir;
    if (target < 0 || target >= timeline.length) return;
    const next = [...timeline];
    const [item] = next.splice(idx, 1);
    next.splice(target, 0, item);
    onChangeTimeline(next);
  };

  const handleSave = async () => {
    setSaving(true);
    setStatusMsg('');
    try {
      await onSaveTimeline(timeline);
      setStatusMsg('Timeline saved & QC updated.');
    } finally {
      setSaving(false);
    }
  };

  const handleRegen = async () => {
    setRegenLoading(true);
    setStatusMsg('');
    try {
      await onRegenerate();
      setStatusMsg('Regenerated chronological story timeline from current settings.');
    } finally {
      setRegenLoading(false);
    }
  };

  const enabledCount = timeline.filter((c) => c.enabled !== false).length;
  const estSeconds = qcReport?.estimated_edit_duration ?? timeline
    .filter((c) => c.enabled !== false)
    .reduce((acc, c) => acc + Math.max(0, c.source_end - c.source_start), 0);

  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>Editable Story Timeline</h1>
          <p>
            Teaser opens first, then the match unfolds chronologically through Victory/Defeat, Scoreboard, and Outro.
            Toggle effects or adjust any clip without re-running analysis.
          </p>
        </div>
        <div className="row-wrap">
          <button id="regen-timeline-btn" className="btn btn-secondary btn-sm" onClick={handleRegen} disabled={regenLoading}>
            <RotateCcw size={15} /> {regenLoading ? 'Rebuilding...' : 'Rebuild Story'}
          </button>
          <button id="save-timeline-btn" className="btn btn-primary btn-sm" onClick={handleSave} disabled={saving}>
            <Save size={15} /> {saving ? 'Saving...' : 'Save Timeline'}
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className="alert alert-ok">
          <CheckCircle2 size={17} />
          <span>{statusMsg}</span>
        </div>
      )}

      {qcReport && (
        <div className={`alert ${qcReport.overall_score >= 85 ? 'alert-ok' : 'alert-warn'}`}>
          {qcReport.overall_score >= 85 ? <ShieldCheck size={18} style={{ flexShrink: 0 }} /> : <AlertTriangle size={18} style={{ flexShrink: 0 }} />}
          <div style={{ flex: 1 }}>
            <strong>AI Quality Control: {qcReport.overall_score}/100</strong> · {enabledCount} clips · Est. output{' '}
            <span className="mono">{formatTime(estSeconds)}</span>
            {qcReport.already_edited_guard_active && ' · Already-edited FX safeguard active'}
            {qcReport.warnings?.length > 0 && (
              <div style={{ fontSize: '0.8rem', marginTop: 4 }}>{qcReport.warnings[0]}</div>
            )}
          </div>
        </div>
      )}

      <div className="stack-md">
        {timeline.map((clip, idx) => (
          <div key={clip.id} className={`clip-card ${clip.enabled === false ? 'disabled' : ''}`}>
            <div className="row-between">
              <div className="row-wrap">
                <span className="mono badge" style={{ fontSize: '0.7rem' }}>#{idx + 1}</span>
                <span className={`badge ${clip.slot === 'teaser' ? 'badge-gold' : clip.slot === 'multi_kill' ? 'badge-err' : 'badge-cyan'}`}>
                  {SLOT_LABELS[clip.slot] || clip.slot}
                </span>
                <h3>{clip.label}</h3>
              </div>
              <div className="row" style={{ gap: 4 }}>
                <button className="btn-icon" aria-label="Move clip up" onClick={() => moveClip(idx, -1)} disabled={idx === 0}>
                  <ArrowUp size={16} />
                </button>
                <button className="btn-icon" aria-label="Move clip down" onClick={() => moveClip(idx, 1)} disabled={idx === timeline.length - 1}>
                  <ArrowDown size={16} />
                </button>
                <button
                  className="btn-icon"
                  aria-label={clip.enabled === false ? 'Enable clip' : 'Disable clip'}
                  onClick={() => updateClip(idx, { enabled: clip.enabled === false })}
                >
                  {clip.enabled === false ? <EyeOff size={16} /> : <Eye size={16} color="var(--ok)" />}
                </button>
              </div>
            </div>

            <div className="grid-3">
              <div>
                <label className="field-label">Start (s)</label>
                <input
                  type="number"
                  step="0.2"
                  min="0"
                  value={clip.source_start}
                  onChange={(e) => updateClip(idx, { source_start: Number(e.target.value) })}
                />
              </div>
              <div>
                <label className="field-label">End (s)</label>
                <input
                  type="number"
                  step="0.2"
                  min="0"
                  value={clip.source_end}
                  onChange={(e) => updateClip(idx, { source_end: Number(e.target.value) })}
                />
              </div>
              <div>
                <label className="field-label">Overlay Title</label>
                <input
                  type="text"
                  value={clip.overlay_text || ''}
                  placeholder="Optional title"
                  onChange={(e) => updateClip(idx, { overlay_text: e.target.value })}
                />
              </div>
            </div>

            <div className="row-wrap">
              {[
                ['zoom', 'Zoom'],
                ['slow_mo', 'Slow-Mo'],
                ['instant_replay', 'Replay'],
                ['freeze_frame', 'Freeze'],
                ['flash', 'Flash'],
                ['shake', 'Shake'],
              ].map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={`fx-pill-toggle ${clip[key] ? 'on' : ''}`}
                  onClick={() => updateClip(idx, { [key]: !clip[key] })}
                >
                  {label}
                </button>
              ))}

              <select
                aria-label="Sound effect"
                value={clip.sfx || 'none'}
                onChange={(e) => updateClip(idx, { sfx: e.target.value })}
                style={{ width: 'auto', minHeight: 32, fontSize: '0.76rem', padding: '0 8px' }}
              >
                <option value="none">SFX: None</option>
                <option value="impact">SFX: Impact</option>
                <option value="whoosh">SFX: Whoosh</option>
                <option value="hook">SFX: Hook Clang</option>
                <option value="bass">SFX: Bass Drop</option>
                <option value="chime">SFX: Chime</option>
                <option value="victory">SFX: Victory</option>
              </select>

              <select
                aria-label="Transition"
                value={clip.transition || 'fade'}
                onChange={(e) => updateClip(idx, { transition: e.target.value })}
                style={{ width: 'auto', minHeight: 32, fontSize: '0.76rem', padding: '0 8px' }}
              >
                <option value="fade">Fade</option>
                <option value="flash">Flash</option>
                <option value="cut">Hard Cut</option>
              </select>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
