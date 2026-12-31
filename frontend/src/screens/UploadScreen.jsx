import React, { useRef, useState } from 'react';
import { AlertCircle, Film, Sparkles, Upload } from 'lucide-react';
import { api, formatBytes } from '../api';

export default function UploadScreen({ capabilities, onUploaded }) {
  const inputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [error, setError] = useState('');

  const handleFile = (file) => {
    setError('');
    if (!file) return;
    setSelectedFile(file);
  };

  const handleStart = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setUploadPct(0);
    setError('');
    try {
      const res = await api.uploadVideoWithProgress(
        selectedFile,
        { autoAnalyze: true },
        (pct) => setUploadPct(pct)
      );
      onUploaded(res);
    } catch (err) {
      setError(err.message);
      setUploading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {error && (
        <div className="card" style={{ borderColor: 'var(--accent-red)', display: 'flex', gap: 10, alignItems: 'flex-start' }}>
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{error}</span>
        </div>
      )}

      <div
        className="card"
        onClick={() => !uploading && inputRef.current?.click()}
        style={{
          textAlign: 'center',
          padding: 28,
          cursor: uploading ? 'default' : 'pointer',
          borderStyle: 'dashed',
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".mp4,.mov,.mkv,video/*"
          style={{ display: 'none' }}
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
        <div style={{ marginBottom: 10 }}>
          {selectedFile ? <Film size={28} /> : <Upload size={28} />}
        </div>
        {selectedFile ? (
          <>
            <h3 style={{ margin: '0 0 6px' }}>{selectedFile.name}</h3>
            <p className="mono" style={{ margin: 0, opacity: 0.8 }}>
              {formatBytes(selectedFile.size)} · Ready for Wanwan POV analysis
            </p>
          </>
        ) : (
          <>
            <h3 style={{ margin: '0 0 6px' }}>Select Raw Wanwan Full-Match Gameplay</h3>
            <p style={{ margin: '0 0 10px', opacity: 0.8 }}>MP4, MOV, or MKV</p>
            <span className="badge">Max {capabilities?.max_upload_mb || 2048} MB</span>
          </>
        )}
      </div>

      {uploading && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
            <span>Uploading video...</span>
            <span className="mono">{uploadPct}%</span>
          </div>
          <div style={{ height: 8, borderRadius: 99, background: 'rgba(255,255,255,0.1)', overflow: 'hidden' }}>
            <div style={{ width: `${uploadPct}%`, height: '100%', background: 'var(--accent-cyan)' }} />
          </div>
        </div>
      )}

      <button
        type="button"
        className="btn btn-primary"
        disabled={!selectedFile || uploading}
        onClick={handleStart}
        style={{ justifyContent: 'center', padding: '12px 18px', fontSize: 15 }}
      >
        <Sparkles size={18} />
        {uploading ? 'Uploading...' : 'Upload & Analyze Wanwan Match'}
      </button>
    </div>
  );
}
