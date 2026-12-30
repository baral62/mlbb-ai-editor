import React, { useRef, useState } from 'react';
import { Save, Music, CheckCircle2, Info, Sliders } from 'lucide-react';
import { api } from '../api';

function SwitchRow({ id, label, desc, checked, onChange }) {
  return (
    <div className="toggle-row">
      <div>
        <div style={{ fontSize: '0.88rem', fontWeight: 500, color: 'var(--text-primary)' }}>{label}</div>
        {desc && <div style={{ fontSize: '0.77rem', color: 'var(--text-muted)' }}>{desc}</div>}
      </div>
      <label className="switch" htmlFor={id}>
        <input id={id} type="checkbox" checked={Boolean(checked)} onChange={(e) => onChange(e.target.checked)} />
        <span className="switch-track" />
      </label>
    </div>
  );
}

export default function SettingsScreen({ video, settings, profiles, bgmFiles, capabilities, onSaveSettings, onBgmUploaded, onNavigate }) {
  const [draft, setDraft] = useState(settings || {});
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState('');
  const [bgmUploading, setBgmUploading] = useState(false);
  const bgmRef = useRef(null);

  const set = (k, v) => setDraft((d) => ({ ...d, [k]: v }));

  const handleSave = async () => {
    setSaving(true);
    setSavedMsg('');
    try {
      await onSaveSettings(draft);
      setSavedMsg('Editing settings saved and applied.');
    } finally {
      setSaving(false);
    }
  };

  const handleBgm = async (file) => {
    if (!file) return;
    setBgmUploading(true);
    try {
      const res = await api.uploadBgm(file);
      set('bgm_filename', res.filename);
      onBgmUploaded(res.filename);
      setSavedMsg(`Uploaded music track: ${res.filename}`);
    } catch (err) {
      setSavedMsg(`BGM error: ${err.message}`);
    } finally {
      setBgmUploading(false);
    }
  };

  const statusBadge = (st) => {
    if (st === 'implemented') return <span className="badge badge-ok">Implemented</span>;
    if (st === 'experimental') return <span className="badge badge-warn">Experimental</span>;
    return <span className="badge badge-err">Needs Infra</span>;
  };

  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>Editing Settings</h1>
          <p>Tune editing mode, hero profile, visual effect density, audio mix, and inspect real system capabilities.</p>
        </div>
        {video && (
          <button id="save-settings-btn" className="btn btn-primary btn-sm" onClick={handleSave} disabled={saving}>
            <Save size={15} /> {saving ? 'Saving...' : 'Save Settings'}
          </button>
        )}
      </div>

      {!video && (
        <div className="alert alert-info">
          <Sliders size={17} />
          <span>Upload a video first to bind custom editing settings to a match. System capabilities are shown below.</span>
        </div>
      )}

      {savedMsg && (
        <div className="alert alert-ok">
          <CheckCircle2 size={17} />
          <span>{savedMsg}</span>
        </div>
      )}

      {video && (
        <>
          <div className="surface stack-md">
            <h2>Mode & Hero Profile</h2>
            <div className="grid-2">
              <div>
                <label className="field-label" htmlFor="set-mode">Editing Mode</label>
                <select id="set-mode" value={draft.mode || 'automatic'} onChange={(e) => set('mode', e.target.value)}>
                  <option value="automatic">Automatic (AI edits everything)</option>
                  <option value="review">Review (Approve timeline first)</option>
                  <option value="manual">Manual (Full clip control)</option>
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="set-profile">
                  Hero Profile {video.metadata?.suggested_profile ? `(Suggested: ${video.metadata.suggested_profile})` : ''}
                </label>
                <select id="set-profile" value={draft.profile || 'auto'} onChange={(e) => set('profile', e.target.value)}>
                  <option value="auto">Auto-Detect</option>
                  {profiles.map((p) => (
                    <option key={p.id} value={p.id}>{p.name}</option>
                  ))}
                </select>
              </div>
            </div>
            <div>
              <label className="field-label" htmlFor="set-title">Custom Intro Title (Optional)</label>
              <input
                id="set-title"
                type="text"
                placeholder="e.g. FRANCO GOD HOOKS — MYTHIC GLORY"
                value={draft.custom_title || ''}
                onChange={(e) => set('custom_title', e.target.value)}
              />
            </div>
          </div>

          <div className="surface">
            <h2 style={{ marginBottom: 8 }}>AngryWanwan Hook & Storytelling</h2>
            <SwitchRow
              id="sw-hook"
              label="Opening Gameplay Hook (10–20s)"
              desc="3–6 best non-spoiler moments at the start, original audio preserved, no random FX"
              checked={draft.hook_enabled ?? draft.enable_teaser ?? true}
              onChange={(v) => { set('hook_enabled', v); set('enable_teaser', v); }}
            />
            {(draft.hook_enabled ?? draft.enable_teaser ?? true) && (
              <div style={{ padding: '8px 0 12px', borderBottom: '1px solid var(--line-subtle)' }}>
                <label className="field-label" htmlFor="hook-dur-slider">
                  Hook Duration: <span className="mono">{Number(draft.hook_duration_seconds ?? 15).toFixed(0)}s</span>
                </label>
                <input
                  id="hook-dur-slider"
                  type="range"
                  min="10"
                  max="20"
                  step="1"
                  value={draft.hook_duration_seconds ?? 15}
                  onChange={(e) => set('hook_duration_seconds', Number(e.target.value))}
                />
              </div>
            )}
            <SwitchRow id="sw-intro" label="Match Intro & Outro" desc="Short opener and closing cards" checked={draft.enable_intro ?? true} onChange={(v) => { set('enable_intro', v); set('enable_outro', v); }} />
            <SwitchRow id="sw-zoom" label="Smooth Zoom In/Out (Optional)" checked={draft.enable_zoom ?? false} onChange={(v) => set('enable_zoom', v)} />
            <SwitchRow id="sw-slow" label="Slow Motion Peaks (Optional)" desc="Applied on Savage, Maniac, Hook Kills & Outplays" checked={draft.enable_slow_mo ?? false} onChange={(v) => set('enable_slow_mo', v)} />
            <SwitchRow id="sw-replay" label="Instant Replay (Optional)" desc="Slow-mo replay after best hook / Savage / outplay" checked={draft.enable_replay ?? false} onChange={(v) => set('enable_replay', v)} />
            <SwitchRow id="sw-freeze" label="Freeze Frame (Optional)" desc="Brief dramatic hold on key finishes" checked={draft.enable_freeze_frame ?? false} onChange={(v) => set('enable_freeze_frame', v)} />
            <SwitchRow id="sw-flash" label="Shake & Flash Transitions (Optional)" checked={draft.enable_shake_flash ?? false} onChange={(v) => set('enable_shake_flash', v)} />
            <SwitchRow id="sw-overlays" label="Event Title Overlays (Optional)" checked={draft.enable_overlays ?? false} onChange={(v) => set('enable_overlays', v)} />
            <SwitchRow id="sw-guard" label="Already-Edited Safeguard" desc="Prevents repeating heavy FX on videos that are already edited" checked={draft.respect_already_edited ?? true} onChange={(v) => set('respect_already_edited', v)} />

            <div className="grid-2" style={{ marginTop: 14 }}>
              <div>
                <label className="field-label">Min Excitement Score: <span className="mono">{draft.min_excitement ?? 35}</span></label>
                <input type="range" min="0" max="90" value={draft.min_excitement ?? 35} onChange={(e) => set('min_excitement', Number(e.target.value))} />
              </div>
              <div>
                <label className="field-label">Max FX Density: <span className="mono">{Math.round((draft.max_effect_ratio ?? 0.55) * 100)}%</span></label>
                <input type="range" min="0.1" max="1" step="0.05" value={draft.max_effect_ratio ?? 0.55} onChange={(e) => set('max_effect_ratio', Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div className="surface stack-md">
            <h2>Audio & Optional Background Music</h2>
            <SwitchRow id="sw-orig-audio" label="Keep Original Gameplay Audio" checked={draft.keep_original_audio ?? true} onChange={(v) => set('keep_original_audio', v)} />
            <SwitchRow id="sw-sfx" label="Procedural Sound Effects (Optional)" desc="Whoosh, hook clang, bass drop, replay chime" checked={draft.enable_sfx ?? false} onChange={(v) => set('enable_sfx', v)} />

            <div className="grid-3">
              <div>
                <label className="field-label">Gameplay Volume: <span className="mono">{Math.round((draft.original_audio_volume ?? 1) * 100)}%</span></label>
                <input type="range" min="0" max="1.5" step="0.05" value={draft.original_audio_volume ?? 1} onChange={(e) => set('original_audio_volume', Number(e.target.value))} />
              </div>
              <div>
                <label className="field-label">SFX Volume: <span className="mono">{Math.round((draft.sfx_volume ?? 0.75) * 100)}%</span></label>
                <input type="range" min="0" max="1.5" step="0.05" value={draft.sfx_volume ?? 0.75} onChange={(e) => set('sfx_volume', Number(e.target.value))} />
              </div>
              <div>
                <label className="field-label">BGM Volume: <span className="mono">{Math.round((draft.bgm_volume ?? 0.22) * 100)}%</span></label>
                <input type="range" min="0" max="0.8" step="0.02" value={draft.bgm_volume ?? 0.22} onChange={(e) => set('bgm_volume', Number(e.target.value))} />
              </div>
            </div>

            <div className="row-wrap">
              <select
                value={draft.bgm_filename || ''}
                onChange={(e) => set('bgm_filename', e.target.value || null)}
                style={{ flex: 1, minWidth: 200 }}
              >
                <option value="">No background music</option>
                {(bgmFiles || []).map((f) => <option key={f} value={f}>{f}</option>)}
              </select>
              <input ref={bgmRef} type="file" accept="audio/*" style={{ display: 'none' }} onChange={(e) => handleBgm(e.target.files?.[0])} />
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => bgmRef.current?.click()} disabled={bgmUploading}>
                <Music size={15} /> {bgmUploading ? 'Uploading...' : 'Upload BGM'}
              </button>
            </div>
          </div>
        </>
      )}

      {capabilities?.feature_matrix && (
        <div className="surface stack-md">
          <div className="row">
            <Info size={18} color="var(--accent-cyan)" />
            <h2>Honest Capability Status</h2>
          </div>
          <p style={{ fontSize: '0.83rem' }}>
            Transparent breakdown of what runs live in this environment vs. experimental heuristics vs. features needing GPU/extra models.
          </p>
          <div className="stack-sm">
            {capabilities.feature_matrix.map((row, idx) => (
              <div key={idx} className="surface-elevated row-between">
                <div style={{ flex: 1, minWidth: 220 }}>
                  <div style={{ fontSize: '0.86rem', fontWeight: 600, color: 'var(--text-primary)' }}>{row.feature}</div>
                  <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>{row.notes}</div>
                </div>
                {statusBadge(row.status)}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
