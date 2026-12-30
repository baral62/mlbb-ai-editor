import React, { useCallback, useEffect, useState } from 'react';
import {
  Upload, Activity, Sparkles, Play, ListVideo, Sliders, Download, History, Zap,
} from 'lucide-react';
import { api } from './api';
import UploadScreen from './screens/UploadScreen';
import ProgressScreen from './screens/ProgressScreen';
import HighlightsScreen from './screens/HighlightsScreen';
import PreviewScreen from './screens/PreviewScreen';
import TimelineScreen from './screens/TimelineScreen';
import SettingsScreen from './screens/SettingsScreen';
import ExportScreen from './screens/ExportScreen';
import HistoryScreen from './screens/HistoryScreen';

const NAV_ITEMS = [
  { id: 'upload', label: 'Upload', icon: Upload },
  { id: 'progress', label: 'Analysis', icon: Activity },
  { id: 'highlights', label: 'Highlights', icon: Sparkles },
  { id: 'preview', label: 'Preview', icon: Play },
  { id: 'timeline', label: 'Timeline', icon: ListVideo },
  { id: 'settings', label: 'Settings', icon: Sliders },
  { id: 'export', label: 'Export', icon: Download },
  { id: 'history', label: 'History', icon: History },
];

export default function App() {
  const [screen, setScreen] = useState('upload');
  const [capabilities, setCapabilities] = useState(null);
  const [profiles, setProfiles] = useState([]);
  const [bgmFiles, setBgmFiles] = useState([]);
  const [videos, setVideos] = useState([]);
  const [activeVideo, setActiveVideo] = useState(null);
  const [highlights, setHighlights] = useState([]);
  const [timeline, setTimeline] = useState([]);
  const [exportsList, setExportsList] = useState([]);
  const [qcReport, setQcReport] = useState(null);
  const [activeHighlight, setActiveHighlight] = useState(null);
  const [analysisJob, setAnalysisJob] = useState(null);
  const [exportJob, setExportJob] = useState(null);

  const loadBootstrap = useCallback(async () => {
    try {
      const [caps, prof, vids, bgm] = await Promise.all([
        api.getCapabilities(),
        api.getProfiles(),
        api.listVideos(),
        api.listBgm(),
      ]);
      setCapabilities(caps);
      setProfiles(prof.profiles || []);
      setVideos(vids.videos || []);
      setBgmFiles(bgm.files || []);
      return vids.videos || [];
    } catch (err) {
      console.error('Bootstrap error:', err);
      return [];
    }
  }, []);

  const loadVideoDetail = useCallback(async (videoId) => {
    try {
      const detail = await api.getVideo(videoId);
      setActiveVideo(detail.video);
      setHighlights(detail.highlights || []);
      setTimeline(detail.timeline || []);
      setExportsList(detail.exports || []);
      setQcReport(detail.qc_report || null);
      const latestAnalysis = (detail.jobs || []).find((j) => j.job_type === 'analysis') || null;
      const latestExport = (detail.jobs || []).find((j) => j.job_type === 'export') || null;
      setAnalysisJob(latestAnalysis);
      setExportJob(latestExport);
      if (detail.highlights?.length) {
        setActiveHighlight((prev) =>
          detail.highlights.find((h) => h.id === prev?.id) || detail.highlights[0],
        );
      }
      return detail;
    } catch (err) {
      console.error('Load video detail error:', err);
      return null;
    }
  }, []);

  useEffect(() => {
    loadBootstrap().then((vids) => {
      if (vids.length > 0 && !activeVideo) {
        loadVideoDetail(vids[0].id);
      }
    });
  }, []);

  // Poll active analysis job
  useEffect(() => {
    if (!analysisJob || (analysisJob.status !== 'queued' && analysisJob.status !== 'running')) return;
    const timer = setInterval(async () => {
      try {
        const j = await api.getJob(analysisJob.id);
        setAnalysisJob(j);
        if (j.status === 'completed' || j.status === 'failed') {
          clearInterval(timer);
          await loadVideoDetail(j.video_id);
          await loadBootstrap();
        }
      } catch {
        clearInterval(timer);
      }
    }, 900);
    return () => clearInterval(timer);
  }, [analysisJob?.id, analysisJob?.status]);

  // Poll active export job
  useEffect(() => {
    if (!exportJob || (exportJob.status !== 'queued' && exportJob.status !== 'running')) return;
    const timer = setInterval(async () => {
      try {
        const j = await api.getJob(exportJob.id);
        setExportJob(j);
        if (j.status === 'completed' || j.status === 'failed') {
          clearInterval(timer);
          await loadVideoDetail(j.video_id);
          await loadBootstrap();
        }
      } catch {
        clearInterval(timer);
      }
    }, 900);
    return () => clearInterval(timer);
  }, [exportJob?.id, exportJob?.status]);

  const handleUploaded = async (res) => {
    await loadBootstrap();
    await loadVideoDetail(res.video_id);
    if (res.job_id) {
      setAnalysisJob({ id: res.job_id, video_id: res.video_id, job_type: 'analysis', status: 'queued', progress: 0, stage: 'Queued', message: 'Starting analysis...' });
    }
    setScreen('progress');
  };

  const handleRetryAnalysis = async () => {
    if (!activeVideo) return;
    const res = await api.analyzeVideo(activeVideo.id);
    setAnalysisJob({ id: res.job_id, video_id: activeVideo.id, job_type: 'analysis', status: 'queued', progress: 0, stage: 'Queued', message: 'Re-running analysis...' });
  };

  const handleToggleInclude = async (hl) => {
    if (!activeVideo) return;
    const res = await api.patchHighlight(activeVideo.id, hl.id, { included: !hl.included });
    setHighlights((prev) => prev.map((x) => (x.id === hl.id ? res.highlight : x)));
  };

  const handlePatchHighlight = async (hlId, patch) => {
    if (!activeVideo) return;
    const res = await api.patchHighlight(activeVideo.id, hlId, patch);
    setHighlights((prev) => prev.map((x) => (x.id === hlId ? res.highlight : x)));
    if (activeHighlight?.id === hlId) setActiveHighlight(res.highlight);
  };

  const handleSaveTimeline = async (nextClips) => {
    if (!activeVideo) return;
    const res = await api.saveTimeline(activeVideo.id, nextClips, activeVideo.settings);
    setTimeline(res.timeline);
    setQcReport(res.qc_report);
  };

  const handleRegenerateTimeline = async () => {
    if (!activeVideo) return;
    const res = await api.regenerateTimeline(activeVideo.id, activeVideo.settings);
    setTimeline(res.timeline);
    setQcReport(res.qc_report);
  };

  const handleSaveSettings = async (nextSettings) => {
    if (!activeVideo) return;
    const res = await api.updateSettings(activeVideo.id, nextSettings);
    setActiveVideo((v) => ({ ...v, settings: res.settings }));
    const regen = await api.regenerateTimeline(activeVideo.id, res.settings);
    setTimeline(regen.timeline);
    setQcReport(regen.qc_report);
  };

  const handleStartExport = async (payload) => {
    const res = await api.startExport({ ...payload, settings: activeVideo?.settings });
    setExportJob({ id: res.job_id, video_id: payload.video_id, job_type: 'export', status: 'queued', progress: 0, stage: 'Queued', message: 'Preparing FFmpeg render...' });
  };

  const handleExportSingle = async (hl) => {
    if (!activeVideo) return;
    await handleStartExport({
      video_id: activeVideo.id,
      preset: 'youtube_16_9',
      highlight_id: hl.id,
      target_resolution: 'source',
      target_fps: 'source',
    });
    setScreen('export');
  };

  const handleOpenVideo = async (videoId) => {
    await loadVideoDetail(videoId);
    setScreen('highlights');
  };

  const handleDeleteVideo = async (videoId) => {
    await api.deleteVideo(videoId);
    const list = await loadBootstrap();
    if (activeVideo?.id === videoId) {
      setActiveVideo(null);
      setHighlights([]);
      setTimeline([]);
      setExportsList([]);
      setQcReport(null);
      if (list.length > 0) loadVideoDetail(list[0].id);
    }
  };

  return (
    <div className="app-shell">
      {/* Mobile Top Bar */}
      <header className="mobile-topbar">
        <div className="brand">
          <div className="brand-mark"><Zap size={18} strokeWidth={2.5} /></div>
          <div>
            <div className="brand-title">MLBB AI Editor</div>
            <div className="brand-sub">Auto Gameplay Studio</div>
          </div>
        </div>
        {activeVideo && (
          <div className="active-video-chip" title={activeVideo.original_filename}>
            {activeVideo.original_filename}
          </div>
        )}
      </header>

      {/* Desktop Left Sidebar */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Zap size={19} strokeWidth={2.5} /></div>
          <div>
            <div className="brand-title">MLBB AI Editor</div>
            <div className="brand-sub">Auto Studio</div>
          </div>
        </div>

        <nav className="sidebar-nav" aria-label="Main Navigation">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              id={`nav-${id}`}
              type="button"
              className={`sidebar-btn ${screen === id ? 'active' : ''}`}
              onClick={() => setScreen(id)}
            >
              <Icon size={18} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div style={{ color: 'var(--text-secondary)', fontWeight: 600 }}>
            {activeVideo ? activeVideo.original_filename : 'No active match'}
          </div>
          {capabilities && (
            <div className="mono">
              {capabilities.ocr_engine} · {capabilities.gpu_available ? 'GPU' : 'CPU'} · {capabilities.disk_free_gb} GB free
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        {screen === 'upload' && (
          <UploadScreen profiles={profiles} capabilities={capabilities} onUploaded={handleUploaded} />
        )}
        {screen === 'progress' && (
          <ProgressScreen video={activeVideo} job={analysisJob} onRetry={handleRetryAnalysis} onNavigate={setScreen} />
        )}
        {screen === 'highlights' && (
          <HighlightsScreen
            video={activeVideo}
            highlights={highlights}
            onToggleInclude={handleToggleInclude}
            onPreviewHighlight={(h) => { setActiveHighlight(h); setScreen('preview'); }}
            onExportSingle={handleExportSingle}
            onNavigate={setScreen}
          />
        )}
        {screen === 'preview' && (
          <PreviewScreen
            video={activeVideo}
            highlights={highlights}
            activeHighlight={activeHighlight}
            onSelectHighlight={setActiveHighlight}
            onPatchHighlight={handlePatchHighlight}
            onNavigate={setScreen}
          />
        )}
        {screen === 'timeline' && (
          <TimelineScreen
            video={activeVideo}
            timeline={timeline}
            qcReport={qcReport}
            onChangeTimeline={setTimeline}
            onSaveTimeline={handleSaveTimeline}
            onRegenerate={handleRegenerateTimeline}
            onNavigate={setScreen}
          />
        )}
        {screen === 'settings' && (
          <SettingsScreen
            key={activeVideo?.id || 'none'}
            video={activeVideo}
            settings={activeVideo?.settings}
            profiles={profiles}
            bgmFiles={bgmFiles}
            capabilities={capabilities}
            onSaveSettings={handleSaveSettings}
            onBgmUploaded={(name) => setBgmFiles((p) => (p.includes(name) ? p : [...p, name]))}
            onNavigate={setScreen}
          />
        )}
        {screen === 'export' && (
          <ExportScreen
            video={activeVideo}
            exportsList={exportsList}
            qcReport={qcReport}
            exportJob={exportJob}
            onStartExport={handleStartExport}
            onNavigate={setScreen}
          />
        )}
        {screen === 'history' && (
          <HistoryScreen
            videos={videos}
            activeVideoId={activeVideo?.id}
            onOpenVideo={handleOpenVideo}
            onDeleteVideo={handleDeleteVideo}
            onNavigate={setScreen}
          />
        )}
      </main>

      {/* Mobile Bottom Navigation */}
      <nav className="bottom-nav" aria-label="Mobile Navigation">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            id={`mnav-${id}`}
            type="button"
            className={`bottom-nav-btn ${screen === id ? 'active' : ''}`}
            onClick={() => setScreen(id)}
          >
            <Icon size={19} />
            <span>{label}</span>
          </button>
        ))}
      </nav>
    </div>
  );
}
