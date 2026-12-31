import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, Film, ImagePlus, Play, Sparkles, Trash2, Upload } from 'lucide-react';
import { api, formatBytes, formatTime } from '../api';

export default function UploadScreen({ capabilities, uploadedVideo, onUploaded, onStartAnalysis }) {
  const inputRef = useRef(null);
  const tplInputRef = useRef(null);
  const uploadInFlightRef = useRef(false);
  const analyzeInFlightRef = useRef(false);

  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [startingAnalysis, setStartingAnalysis] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [error, setError] = useState('');
  const [templates, setTemplates] = useState([]);
  const [tplLabel, setTplLabel] = useState('wanwan_default');
  const [tplBusy, setTplBusy] = useState(false);

  useEffect(() => {
    api.listTemplates().then((res) => setTemplates(res.templates || [])).catch(() => {});
  }, []);

  const handleFile = (file) => {
    setError('');
    if (!file) return;
    setSelectedFile(file);
  };

  const handleUploadOnly = async () => {
    if (!selectedFile || uploadInFlightRef.current) return;
    uploadInFlightRef.current = true;
    setUploading(true);
    setUploadPct(0);
    setError('');
    try {
      const res = await api.uploadVideoWithProgress(
        selectedFile,
        { autoAnalyze: false },
        (pct) => setUploadPct(pct)
      );
      setSelectedFile(null);
      onUploaded(res);
    } catch (err) {
      setError(err.message);
    } finally {
      uploadInFlightRef.current = false;
      setUploading(false);
    }
  };

  const handleStartAnalysis = async () => {
    if (!uploadedVideo?.id || analyzeInFlightRef.current) return;
    analyzeInFlightRef.current = true;
    setStartingAnalysis(true);
    setError('');
    try {
      await onStartAnalysis(uploadedVideo.id);
    } catch (err) {
      setError(err.message);
    } finally {
      analyzeInFlightRef.current = false;
      setStartingAnalysis(false);
    }
  };

  const handleUploadTemplate = async (file) => {
    if (!file) return;
    setTplBusy(true);
    setError('');
    try {
      const res = await api.uploadTemplate(file, tplLabel || 'wanwan');
      setTemplates(res.templates || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setTplBusy(false);
    }
  };

  const handleDeleteTemplate = async (filename) => {
    setTplBusy(true);
    try {
      const res = await api.deleteTemplate(filename);
      setTemplates(res.templates || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setTplBusy(false);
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
              {formatBytes(selectedFile.size)} · Ready to upload
            </p>
          </>
        ) : (
          <>
            <h3 style={{ margin: '0 0 6px' }}>Step 1: Select Raw Wanwan Full-Match Gameplay</h3>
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
        onClick={handleUploadOnly}
        style={{ justifyContent: 'center', padding: '12px 18px', fontSize: 15 }}
      >
        <Upload size={18} />
        {uploading ? 'Uploading...' : 'Upload Video (Do Not Analyze Yet)'}
      </button>

      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <strong>Step 2: Wanwan Portrait Calibration ({templates.length} loaded)</strong>
          <span style={{ fontSize: 12, opacity: 0.75 }}>Local templates in data/wanwan_refs/</span>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <input
            type="text"
            value={tplLabel}
            onChange={(e) => setTplLabel(e.target.value)}
            placeholder="Skin / HUD label"
            style={{
              flex: 1,
              minWidth: 140,
              padding: '8px 10px',
              borderRadius: 8,
              border: '1px solid rgba(255,255,255,0.14)',
              background: 'rgba(0,0,0,0.25)',
              color: 'inherit',
            }}
          />
          <input
            ref={tplInputRef}
            type="file"
            accept=".png,.jpg,.jpeg,.webp,image/*"
            style={{ display: 'none' }}
            onChange={(e) => handleUploadTemplate(e.target.files?.[0])}
          />
          <button
            type="button"
            className="btn"
            disabled={tplBusy}
            onClick={() => tplInputRef.current?.click()}
          >
            <ImagePlus size={15} /> Add Portrait Crop
          </button>
        </div>
        {templates.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {templates.map((t) => (
              <div
                key={t.filename}
                style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 13 }}
              >
                <span className="mono">
                  {t.filename} ({t.width}×{t.height})
                </span>
                <button
                  type="button"
                  className="btn"
                  disabled={tplBusy}
                  onClick={() => handleDeleteTemplate(t.filename)}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {uploadedVideo && (
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10, borderColor: 'var(--accent-cyan)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <CheckCircle2 size={18} />
            <strong>Step 3: Ready to Analyze — {uploadedVideo.filename || uploadedVideo.original_filename}</strong>
          </div>
          {uploadedVideo.metadata && (
            <div className="mono" style={{ fontSize: 12, opacity: 0.85 }}>
              {formatTime(uploadedVideo.metadata.duration)} · {uploadedVideo.metadata.width}×{uploadedVideo.metadata.height} ·{' '}
              {formatBytes(uploadedVideo.metadata.file_size_bytes || 0)}
            </div>
          )}
          <button
            type="button"
            className="btn btn-primary"
            disabled={startingAnalysis || uploading}
            onClick={handleStartAnalysis}
            style={{ justifyContent: 'center', padding: '12px 18px', fontSize: 15 }}
          >
            <Sparkles size={18} />
            {startingAnalysis ? 'Starting Analysis...' : 'Start Wanwan Analysis'}
          </button>
        </div>
      )}
    </div>
  );
}
