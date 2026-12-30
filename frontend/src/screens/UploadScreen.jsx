import React, { useRef, useState } from 'react';
import { Upload, Film, ShieldCheck, AlertCircle, Cpu, Sparkles } from 'lucide-react';
import { api, formatBytes } from '../api';

const MODES = [
  { id: 'automatic', title: 'Automatic', desc: 'AI analyzes, ranks, edits and builds the full story timeline.' },
  { id: 'review', title: 'Review', desc: 'AI builds a draft timeline for your approval before export.' },
  { id: 'manual', title: 'Manual', desc: 'Inspect highlights and hand-tune clips, trims and effects.' },
];

export default function UploadScreen({ profiles, capabilities, onUploaded }) {
  const fileRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [mode, setMode] = useState('automatic');
  const [profile, setProfile] = useState('auto');
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [error, setError] = useState('');

  const handleFile = (file) => {
    setError('');
    if (!file) return;
    const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
    if (!['.mp4', '.mov', '.mkv'].includes(ext)) {
      setError(`Unsupported format "${ext || 'unknown'}". Please pick an MP4, MOV, or MKV video from your gallery.`);
      return;
    }
    setSelectedFile(file);
  };

  const startUpload = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setUploadPct(0);
    setError('');
    try {
      const res = await api.uploadVideoWithProgress(
        selectedFile,
        { mode, profile, autoAnalyze: true },
        (pct) => setUploadPct(pct),
      );
      setSelectedFile(null);
      onUploaded(res);
    } catch (err) {
      setError(err.message || 'Upload failed.');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>Upload Gameplay</h1>
          <p>
            Select a raw or previously edited Mobile Legends recording (MP4, MOV, MKV).
            Works directly from your phone gallery—no laptop required.
          </p>
        </div>
      </div>

      {error && (
        <div className="alert alert-err" role="alert">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{error}</span>
        </div>
      )}

      <div className="surface stack-md">
        <input
          id="video-file-input"
          ref={fileRef}
          type="file"
          accept="video/mp4,video/quicktime,video/x-matroska,.mp4,.mov,.mkv"
          style={{ display: 'none' }}
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
        <div
          id="upload-dropzone"
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          role="button"
          tabIndex={0}
          onClick={() => !uploading && fileRef.current?.click()}
          onKeyDown={(e) => e.key === 'Enter' && !uploading && fileRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFile(e.dataTransfer.files?.[0]);
          }}
        >
          <div className="dropzone-icon">
            {selectedFile ? <Film size={28} /> : <Upload size={28} />}
          </div>
          {selectedFile ? (
            <>
              <h3>{selectedFile.name}</h3>
              <p className="mono">{formatBytes(selectedFile.size)} · Ready to analyze</p>
              <span className="badge badge-gold">Tap to change file</span>
            </>
          ) : (
            <>
              <h3>Tap to choose from mobile gallery</h3>
              <p>Supports MP4, MOV & MKV · Chunked analysis handles 10–30 min matches</p>
              <span className="badge">Max {capabilities?.max_upload_mb || 1500} MB</span>
            </>
          )}
        </div>

        {uploading && (
          <div className="stack-sm">
            <div className="row-between">
              <span style={{ fontSize: '0.85rem', fontWeight: 500 }}>Uploading video...</span>
              <span className="mono" style={{ color: 'var(--accent-gold)' }}>{uploadPct}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${uploadPct}%` }} />
            </div>
          </div>
        )}
      </div>

      <div className="surface stack-md">
        <div>
          <h2>1. AI Editing Mode</h2>
          <p style={{ fontSize: '0.84rem', marginTop: 2 }}>You can switch modes or fine-tune any clip later without re-analyzing.</p>
        </div>
        <div className="option-grid cols-3">
          {MODES.map((m) => (
            <button
              key={m.id}
              id={`mode-${m.id}`}
              type="button"
              className={`option-card ${mode === m.id ? 'selected' : ''}`}
              onClick={() => setMode(m.id)}
            >
              <span className="option-card-title">{m.title}</span>
              <span className="option-card-desc">{m.desc}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="surface stack-md">
        <div>
          <h2>2. Hero Editing Profile</h2>
          <p style={{ fontSize: '0.84rem', marginTop: 2 }}>Weights highlight excitement, replay triggers, and pacing to fit your hero.</p>
        </div>
        <div className="option-grid cols-2">
          <button
            id="profile-auto"
            type="button"
            className={`option-card ${profile === 'auto' ? 'selected' : ''}`}
            onClick={() => setProfile('auto')}
          >
            <span className="option-card-title">Auto-Detect (Recommended)</span>
            <span className="option-card-desc">Scans hero banners & play style to recommend the best profile.</span>
          </button>
          {profiles.map((p) => (
            <button
              key={p.id}
              id={`profile-${p.id}`}
              type="button"
              className={`option-card ${profile === p.id ? 'selected' : ''}`}
              onClick={() => setProfile(p.id)}
            >
              <span className="option-card-title">{p.name}</span>
              <span className="option-card-desc">{p.tagline}</span>
            </button>
          ))}
        </div>
      </div>

      <button
        id="start-upload-btn"
        type="button"
        className="btn btn-primary btn-block"
        disabled={!selectedFile || uploading}
        onClick={startUpload}
      >
        <Sparkles size={18} />
        {uploading ? `Uploading (${uploadPct}%)...` : 'Upload & Start Full AI Analysis'}
      </button>

      {capabilities && (
        <div className="surface-elevated row-between">
          <div className="row" style={{ gap: 10 }}>
            <Cpu size={18} color="var(--accent-cyan)" />
            <div style={{ fontSize: '0.82rem' }}>
              <strong style={{ color: 'var(--text-primary)' }}>Active Engine:</strong>{' '}
              FFmpeg · OpenCV · {capabilities.ocr_engine} · {capabilities.audio_stt_engine}
            </div>
          </div>
          <span className={`badge ${capabilities.gpu_available ? 'badge-ok' : 'badge-warn'}`}>
            <ShieldCheck size={13} />
            {capabilities.gpu_available ? 'GPU Ready' : `CPU Mode (${capabilities.cpu_cores} cores)`}
          </span>
        </div>
      )}
    </div>
  );
}
