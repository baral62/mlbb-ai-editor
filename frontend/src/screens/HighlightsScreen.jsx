import React, { useMemo, useState } from 'react';
import { Play, Check, X, Sparkles, Download } from 'lucide-react';
import { formatTime } from '../api';

const FILTERS = [
  { id: 'all', label: 'All' },
  { id: 'multi_kill', label: 'Multi-Kills' },
  { id: 'kill', label: 'Kills' },
  { id: 'hook', label: 'Hooks' },
  { id: 'outplay', label: 'Outplays' },
  { id: 'objective', label: 'Objectives' },
  { id: 'outcome', label: 'Victory / End' },
];

export default function HighlightsScreen({
  video,
  highlights,
  onToggleInclude,
  onPreviewHighlight,
  onExportSingle,
  onNavigate,
}) {
  const [filter, setFilter] = useState('all');
  const [sortBy, setSortBy] = useState('time'); // time | score

  const filtered = useMemo(() => {
    let list = [...highlights];
    if (filter !== 'all') {
      list = list.filter((h) => h.category === filter || (filter === 'outcome' && h.category === 'scoreboard'));
    }
    if (sortBy === 'score') {
      list.sort((a, b) => b.excitement_score - a.excitement_score);
    } else {
      list.sort((a, b) => a.start_time - b.start_time);
    }
    return list;
  }, [highlights, filter, sortBy]);

  if (!video) {
    return (
      <div className="surface empty-state">
        <Sparkles size={36} color="var(--text-muted)" />
        <h2>No highlights yet</h2>
        <p>Upload and analyze a gameplay video first.</p>
        <button className="btn btn-primary" onClick={() => onNavigate('upload')}>Upload Video</button>
      </div>
    );
  }

  return (
    <div className="stack-lg">
      <div className="page-header">
        <div>
          <h1>Detected Highlights</h1>
          <p>
            {highlights.length} events ranked by action, rarity, combat intensity & strategic value.
            Duplicates and adjacent hook-kills are automatically merged.
          </p>
        </div>
        <div className="row">
          <select
            id="highlight-sort"
            aria-label="Sort highlights"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value)}
            style={{ width: 'auto', minHeight: 40 }}
          >
            <option value="time">Chronological</option>
            <option value="score">Highest Excitement</option>
          </select>
        </div>
      </div>

      <div className="chip-bar">
        {FILTERS.map((f) => (
          <button
            key={f.id}
            id={`filter-${f.id}`}
            className={`chip ${filter === f.id ? 'active' : ''}`}
            onClick={() => setFilter(f.id)}
          >
            {f.label}
          </button>
        ))}
      </div>

      {filtered.length === 0 ? (
        <div className="surface empty-state">
          <p>No highlights match this category.</p>
          <button className="btn btn-secondary btn-sm" onClick={() => setFilter('all')}>Show All</button>
        </div>
      ) : (
        <div className="stack-md">
          {filtered.map((h) => {
            const isExp = h.metadata?.experimental || h.sources?.includes('hook_heuristic');
            return (
              <div key={h.id} className={`hl-card ${h.included ? '' : 'excluded'}`}>
                {h.thumbnail_url ? (
                  <img className="hl-thumb" src={h.thumbnail_url} alt={h.label} loading="lazy" />
                ) : (
                  <div className="hl-thumb" style={{ display: 'grid', placeItems: 'center', color: 'var(--text-muted)', fontSize: '0.78rem' }}>
                    {formatTime(h.peak_time)}
                  </div>
                )}

                <div className="stack-sm" style={{ flex: 1, minWidth: 0 }}>
                  <div className="row-between">
                    <div className="row-wrap">
                      <h3>{h.label}</h3>
                      <span className={`badge ${h.excitement_score >= 82 ? 'badge-gold' : 'badge-cyan'}`}>
                        Score {h.excitement_score}
                      </span>
                      <span className="badge badge-ok">{Math.round(h.confidence * 100)}% conf</span>
                      {isExp && <span className="badge badge-warn">Heuristic</span>}
                    </div>
                    <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                      {formatTime(h.start_time)} – {formatTime(h.end_time)}
                    </span>
                  </div>

                  <div className="score-bar">
                    <div className="score-fill" style={{ width: `${h.excitement_score}%` }} />
                  </div>

                  <p style={{ fontSize: '0.82rem' }}>{h.reason}</p>

                  <div className="row-between" style={{ paddingTop: 2 }}>
                    <div className="row-wrap">
                      {(h.sources || []).map((src) => (
                        <span key={src} className="badge" style={{ textTransform: 'uppercase', fontSize: '0.66rem' }}>
                          {src.replace('_', ' ')}
                        </span>
                      ))}
                      {h.hero_hint && <span className="badge badge-gold">{h.hero_hint}</span>}
                    </div>

                    <div className="row-wrap">
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => onPreviewHighlight(h)}
                      >
                        <Play size={14} /> Preview
                      </button>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => onExportSingle(h)}
                        title="Export this single clip"
                      >
                        <Download size={14} />
                      </button>
                      <button
                        className={`btn btn-sm ${h.included ? 'btn-primary' : 'btn-secondary'}`}
                        onClick={() => onToggleInclude(h)}
                      >
                        {h.included ? <><Check size={14} /> Included</> : <><X size={14} /> Skipped</>}
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
