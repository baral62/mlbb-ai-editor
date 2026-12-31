import React, { useCallback, useEffect, useState } from 'react';
import { Clock, Film, PlayCircle, Upload } from 'lucide-react';
import { api } from './api';
import UploadScreen from './screens/UploadScreen';
import ProgressScreen from './screens/ProgressScreen';
import PreviewScreen from './screens/PreviewScreen';
import ExportScreen from './screens/ExportScreen';
import HistoryScreen from './screens/HistoryScreen';

export default function App() {
  const [tab, setTab] = useState('upload');
  const [capabilities, setCapabilities] = useState(null);
  const [videos, setVideos] = useState([]);
  const [activeVideo, setActiveVideo] = useState(null);
  const [timeline, setTimeline] = useState([]);
  const [exportsList, setExportsList] = useState([]);
  const [activeJobId, setActiveJobId] = useState(null);

  const loadVideos = useCallback(async () => {
    try {
      const res = await api.listVideos();
      setVideos(res.videos || []);
    } catch {
      // ignore
    }
  }, []);

  const loadVideoDetail = useCallback(async (videoId) => {
    if (!videoId) return;
    const res = await api.getVideo(videoId);
    setActiveVideo(res.video);
    setTimeline(res.timeline || []);
    setExportsList(res.exports || []);
  }, []);

  useEffect(() => {
    api.getCapabilities().then(setCapabilities).catch(() => {});
    loadVideos();
  }, [loadVideos]);

  const handleUploaded = (res) => {
    setActiveVideo({
      id: res.video_id,
      filename: res.filename,
      metadata: res.metadata,
      settings: res.settings,
      stream_url: res.stream_url,
    });
    setTimeline([]);
    setExportsList([]);
    setActiveJobId(null);
    loadVideos();
  };

  const handleStartAnalysis = async (videoId) => {
    const res = await api.analyzeVideo(videoId);
    setActiveJobId(res.job_id);
    setTab('progress');
    loadVideos();
  };

  const handleAnalysisComplete = async () => {
    if (activeVideo?.id) {
      await loadVideoDetail(activeVideo.id);
      setTab('previews');
      loadVideos();
    }
  };

  const handleSelectHistory = async (videoId) => {
    const res = await api.getVideo(videoId);
    setActiveVideo(res.video);
    setTimeline(res.timeline || []);
    setExportsList(res.exports || []);
    const runningJob = (res.jobs || []).find(
      (j) => j.job_type === 'analysis' && (j.status === 'queued' || j.status === 'running')
    );
    if (runningJob) {
      setActiveJobId(runningJob.id);
      setTab('progress');
    } else {
      setTab('previews');
    }
  };

  const handleDeleteHistory = async (videoId) => {
    await api.deleteVideo(videoId);
    if (activeVideo?.id === videoId) {
      setActiveVideo(null);
      setTimeline([]);
      setExportsList([]);
    }
    loadVideos();
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1 style={{ margin: 0, fontSize: 18 }}>MLBB Wanwan POV Auto Editor</h1>
        </div>
        <nav style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button type="button" className={`btn ${tab === 'upload' ? 'btn-primary' : ''}`} onClick={() => setTab('upload')}>
            <Upload size={15} /> Upload
          </button>
          <button
            type="button"
            className={`btn ${tab === 'previews' ? 'btn-primary' : ''}`}
            disabled={!activeVideo}
            onClick={() => setTab('previews')}
          >
            <PlayCircle size={15} /> Previews
          </button>
          <button
            type="button"
            className={`btn ${tab === 'export' ? 'btn-primary' : ''}`}
            disabled={!activeVideo}
            onClick={() => setTab('export')}
          >
            <Film size={15} /> Export
          </button>
          <button type="button" className={`btn ${tab === 'history' ? 'btn-primary' : ''}`} onClick={() => setTab('history')}>
            <Clock size={15} /> History
          </button>
        </nav>
      </header>

      <main className="app-main">
        {tab === 'upload' && (
          <UploadScreen
            capabilities={capabilities}
            uploadedVideo={activeVideo}
            onUploaded={handleUploaded}
            onStartAnalysis={handleStartAnalysis}
          />
        )}
        {tab === 'progress' && activeJobId && (
          <ProgressScreen
            jobId={activeJobId}
            onComplete={handleAnalysisComplete}
            onBack={() => setTab('upload')}
          />
        )}
        {tab === 'previews' && (
          <PreviewScreen
            video={activeVideo}
            timeline={timeline}
            latestJob={activeVideo?.latest_job || null}
            onTimelineUpdated={(nextTimeline, _qc, approved) => {
              setTimeline(nextTimeline);
              setActiveVideo((prev) =>
                prev ? { ...prev, settings: { ...(prev.settings || {}), previews_approved: approved } } : prev
              );
            }}
            onApproved={() => {
              setActiveVideo((prev) =>
                prev ? { ...prev, settings: { ...(prev.settings || {}), previews_approved: true } } : prev
              );
              setTab('export');
            }}
          />
        )}
        {tab === 'export' && (
          <ExportScreen
            video={activeVideo}
            timeline={timeline}
            exportsList={exportsList}
            onExportFinished={() => activeVideo?.id && loadVideoDetail(activeVideo.id)}
            onGoToPreviews={() => setTab('previews')}
          />
        )}
        {tab === 'history' && (
          <HistoryScreen
            videos={videos}
            activeVideoId={activeVideo?.id}
            onOpenVideo={handleSelectHistory}
            onDeleteVideo={handleDeleteHistory}
            onNavigate={setTab}
          />
        )}
      </main>
    </div>
  );
}
