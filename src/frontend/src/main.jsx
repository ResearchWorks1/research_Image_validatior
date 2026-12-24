import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  analyzeImages,
  deleteScan,
  getHealth,
  getResearch,
  getScan,
  listScans,
  updateConfig,
  validateImageFile,
} from './api';
import { Icon, icons } from './components/Icons';
import { formatClassBadge, formatScore, ScanResultView } from './components/ScanResultView';
import './styles.css';

function formatTodayLabel() {
  return new Date()
    .toLocaleDateString('en-US', {
      weekday: 'long',
      month: 'long',
      day: 'numeric',
      year: 'numeric',
    })
    .toUpperCase();
}

function formatGreeting() {
  const hr = new Date().getHours();
  if (hr < 12) return 'GOOD MORNING';
  if (hr < 18) return 'GOOD AFTERNOON';
  return 'GOOD EVENING';
}

function Dropzone({
  title,
  emptyHint,
  file,
  onPickFile,
  onClear,
  onValidationError,
  compact = false,
}) {
  const [dragActive, setDragActive] = useState(false);
  const [previewUrl, setPreviewUrl] = useState(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const acceptPicked = (picked) => {
    if (!picked) return;
    const err = validateImageFile(picked);
    if (err) {
      onValidationError(err);
      return;
    }
    onValidationError('');
    onPickFile(picked);
  };

  return (
    <label
      className={`dropzone ${file ? 'has-file' : ''} ${dragActive ? 'drag-over' : ''} ${compact ? 'compact' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(true);
      }}
      onDragLeave={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);
        const dropped = e.dataTransfer?.files?.[0];
        acceptPicked(dropped);
      }}
    >
      <input
        type="file"
        accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
        onChange={(e) => {
          acceptPicked(e.target.files?.[0]);
          e.target.value = '';
        }}
      />
      {previewUrl ? (
        <div className="drop-preview">
          <img src={previewUrl} alt={file.name} />
          <div className="drop-meta">
            <h3>{file.name}</h3>
            <p>{(file.size / 1024 / 1024).toFixed(2)} MB · Ready to analyze</p>
            {onClear && (
              <button
                type="button"
                className="clear-file"
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onClear();
                }}
              >
                Remove image
              </button>
            )}
          </div>
        </div>
      ) : (
        <>
          <div className="upload-symbol">
            <Icon size={compact ? 19 : 25}>{icons.upload}</Icon>
          </div>
          <h3>{title}</h3>
          <p>
            {emptyHint} or <span>browse from your computer</span>
          </p>
          <small>PNG, JPG, WEBP, BMP or TIFF · up to 25 MB</small>
        </>
      )}
    </label>
  );
}

function ModelHealthPanel({ health, onOpenSettings }) {
  const ms = health?.model_status || {};
  const globalTrained = ms.global === 'trained';
  const patchTrained = ms.patch === 'trained';
  const deepAvail = ms.deep_features === 'available';
  const demoMode = Boolean(health?.demo_mode);

  let readyCount = 1; // forensic pipeline is always active
  if (globalTrained) readyCount += 1;
  if (patchTrained) readyCount += 1;
  if (deepAvail) readyCount += 1;
  const pct = Math.round((readyCount / 4) * 100);

  const badgeText = demoMode
    ? 'Synthetic demo'
    : globalTrained
    ? 'Trained bundle'
    : 'Forensic only';
  const badgeClass = demoMode ? 'amber' : globalTrained ? 'healthy' : 'neutral';

  return (
    <div className="panel signal">
      <div className="panel-top">
        <div>
          <span className="eyebrow">MODEL HEALTH</span>
          <h2>Signal quality</h2>
        </div>
        <span className={`status-badge ${badgeClass}`}>{badgeText}</span>
      </div>
      <div className="ring-wrap">
        <div className="ring" style={{ '--ring-pct': `${pct}%` }}>
          <strong>{pct}%</strong>
          <small>ACTIVE</small>
        </div>
        <div>
          <b>
            {demoMode
              ? 'Synthetic demo active'
              : globalTrained
              ? 'Trained detector loaded'
              : 'Honest untrained mode'}
          </b>
          <p>
            {demoMode
              ? 'Synthetic weights verify pipeline code paths only; not for real detection.'
              : globalTrained
              ? `Active bundle: ${health?.model_bundle || 'custom bundle'}.`
              : 'Forensic heatmaps & reference alignment run locally; ai_likeness emits null until trained.'}
          </p>
        </div>
      </div>
      <div className="signal-lines">
        <span>
          Forensic pipeline <b className="ok">Online</b>
        </span>
        <span>
          Global classifier{' '}
          <b className={globalTrained ? (demoMode ? 'warn' : 'ok') : 'muted'}>
            {ms.global || 'untrained'}
          </b>
        </span>
        <span>
          Patch classifier{' '}
          <b className={patchTrained ? (demoMode ? 'warn' : 'ok') : 'muted'}>
            {ms.patch || 'absent'}
          </b>
        </span>
        <span>
          Deep features{' '}
          <b className={deepAvail ? 'ok' : 'muted'}>{ms.deep_features || 'unavailable'}</b>
        </span>
      </div>
      <button className="outline-button" onClick={onOpenSettings}>
        Configure models & thresholds <Icon size={15}>{icons.arrow}</Icon>
      </button>
    </div>
  );
}

function App() {
  const [active, setActive] = useState('Overview');
  const [file, setFile] = useState(null);
  const [originalFile, setOriginalFile] = useState(null);
  const [health, setHealth] = useState(null);
  const [scans, setScans] = useState([]);
  const [selectedScan, setSelectedScan] = useState(null);
  const [research, setResearch] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [classFilter, setClassFilter] = useState('');
  const [analyzing, setAnalyzing] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [cfgDraft, setCfgDraft] = useState(null);
  const [bundleInput, setBundleInput] = useState('');
  const searchRef = useRef(null);

  const nav = [
    ['Overview', 'grid'],
    ['New analysis', 'scan'],
    ['Scan history', 'history'],
    ['Research notes', 'book'],
  ];

  const loadState = useCallback(async (q = searchQuery, cls = classFilter) => {
    setRefreshing(true);
    try {
      const [h, s] = await Promise.all([
        getHealth(),
        listScans({ q, classification: cls }),
      ]);
      setHealth(h);
      setCfgDraft(h.config);
      setScans(s.scans || []);
      setError('');
    } catch (e) {
      setError(`Backend unavailable: ${e.message}. Start server with: .venv\\Scripts\\python.exe -m ai_detection_module.server`);
    } finally {
      setRefreshing(false);
    }
  }, [searchQuery, classFilter]);

  useEffect(() => {
    loadState('', '');
  }, []);

  useEffect(() => {
    if (active === 'Research notes' && !research) {
      getResearch()
        .then(setResearch)
        .catch((e) => setError(e.message));
    }
  }, [active, research]);

  useEffect(() => {
    if (active === 'Scan history') {
      listScans({ q: searchQuery, classification: classFilter })
        .then((d) => setScans(d.scans || []))
        .catch((e) => setError(e.message));
    }
  }, [active, searchQuery, classFilter]);

  const handleAnalyze = async (includeReference = false) => {
    if (!file || analyzing) return;
    setAnalyzing(true);
    setError('');
    setNotice('');
    try {
      const record = await analyzeImages({
        file,
        originalFile: includeReference ? originalFile : null,
      });
      setSelectedScan(record);
      setNotice(`Completed analysis for ${record.filename} (${record.classification}).`);
      await loadState(searchQuery, classFilter);
    } catch (e) {
      setError(e.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleOpenScan = async (id) => {
    try {
      setError('');
      const full = await getScan(id);
      setSelectedScan(full);
    } catch (e) {
      setError(e.message);
    }
  };

  const handleDeleteScan = async (id) => {
    try {
      await deleteScan(id);
      if (selectedScan?.id === id) setSelectedScan(null);
      await loadState(searchQuery, classFilter);
      setNotice('Scan removed from history.');
    } catch (e) {
      setError(e.message);
    }
  };

  const handleSaveConfig = async (e) => {
    e.preventDefault();
    if (!cfgDraft) return;
    try {
      setError('');
      const updated = await updateConfig({ config: cfgDraft });
      setHealth(updated);
      setCfgDraft(updated.config);
      setNotice('Pipeline configuration updated.');
    } catch (err) {
      setError(err.message);
    }
  };

  const handleModelAction = async (payload, okMsg) => {
    try {
      setError('');
      const updated = await updateConfig(payload);
      setHealth(updated);
      setCfgDraft(updated.config);
      setNotice(okMsg);
    } catch (err) {
      setError(err.message);
    }
  };

  const stats = health?.stats || { total_scans: 0, this_month_scans: 0 };
  const backendOnline = Boolean(health?.ok);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">◒</span>
          <span>Aperture</span>
          <span className="beta">BETA</span>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <div className="workspace">
          <span className="avatar">S0</span>
          <span>
            <b>AAWF Stage 0</b>
            <small>Local research workspace</small>
          </span>
        </div>
        <nav>
          {nav.map(([label, icon]) => (
            <button
              key={label}
              className={active === label ? 'nav-item active' : 'nav-item'}
              onClick={() => setActive(label)}
            >
              <Icon>{icons[icon]}</Icon>
              {label}
              {label === 'New analysis' && <span className="plus">+</span>}
            </button>
          ))}
        </nav>
        <div className="side-bottom">
          <button
            className={active === 'Settings' ? 'nav-item active' : 'nav-item'}
            onClick={() => setActive('Settings')}
          >
            <Icon>{icons.settings}</Icon>Settings
          </button>
          <button className="help" onClick={() => setActive('Research notes')}>
            <div className="help-icon">?</div>
            <div>
              <b>Need a hand?</b>
              <small>Read the research guide</small>
            </div>
            <Icon size={15}>{icons.arrow}</Icon>
          </button>
          <div className="profile">
            <div className="profile-pic">AM</div>
            <div>
              <b>Researcher</b>
              <small>{backendOnline ? 'API connected' : 'API offline'}</small>
            </div>
          </div>
        </div>
      </aside>

      <main>
        <header>
          <div className="crumb">
            <span>Workspace</span>
            <b>/</b>
            <strong>{active}</strong>
          </div>
          <div className="header-actions">
            <button
              className="icon-btn"
              title="Search scan history"
              onClick={() => {
                setActive('Scan history');
                setTimeout(() => searchRef.current?.focus(), 50);
              }}
            >
              ⌕
            </button>
            <button
              className={`icon-btn ${refreshing ? 'spin' : ''}`}
              title="Refresh backend status and scans"
              onClick={() => loadState(searchQuery, classFilter)}
            >
              ◌
            </button>
            <span className={`live-dot ${backendOnline ? 'online' : 'offline'}`} />
            <span className="mono">
              {health?.demo_mode
                ? 'SYNTHETIC DEMO'
                : health?.model_bundle
                ? `BUNDLE: ${health.model_bundle}`
                : `SCHEMA v${health?.schema_version || '0.2'}`}
            </span>
          </div>
        </header>

        <div className="content">
          {error && (
            <div className="banner-error" role="alert">
              <span>{error}</span>
              <button onClick={() => setError('')}>✕</button>
            </div>
          )}
          {notice && (
            <div className="banner-info">
              <span>{notice}</span>
              <button onClick={() => setNotice('')}>✕</button>
            </div>
          )}

          {active === 'Overview' && (
            <>
              <section className="intro">
                <div>
                  <p className="eyebrow">
                    {formatTodayLabel()} <span className="line" /> {formatGreeting()}
                  </p>
                  <h1>
                    See what’s <em>really</em> there.
                  </h1>
                  <p className="subhead">
                    Analyze images for signals of generative AI with transparent, research-grade
                    forensics.
                  </p>
                </div>
                <div className="intro-stat">
                  <span className="stat-label">ANALYSES THIS MONTH</span>
                  <strong>{stats.this_month_scans}</strong>
                  <span className="up">
                    <Icon size={14}>{icons.trend}</Icon> {stats.total_scans} total saved
                  </span>
                </div>
              </section>

              <section className="analysis-card">
                <div className="card-heading">
                  <div>
                    <span className="number">01</span>
                    <div>
                      <h2>Start a new analysis</h2>
                      <p>Upload an image to inspect forensic cues, heatmaps, and AAWF JSON output.</p>
                    </div>
                  </div>
                  <span className="status-pill">
                    <i className={backendOnline ? 'ok' : 'off'} />
                    {backendOnline
                      ? health?.demo_mode
                        ? 'Synthetic demo active'
                        : health?.model_status?.global === 'trained'
                        ? 'Model ready'
                        : 'System ready (forensic mode)'
                      : 'Backend offline'}
                  </span>
                </div>

                <Dropzone
                  title="Drop an image here"
                  emptyHint="Drag & drop an image"
                  file={file}
                  onPickFile={setFile}
                  onClear={() => setFile(null)}
                  onValidationError={setError}
                />

                <div className="card-footer">
                  <span>
                    <Icon size={15}>{icons.check}</Icon> Local CPU processing
                  </span>
                  <span>
                    <Icon size={15}>{icons.check}</Icon> Honest untrained null handling
                  </span>
                  <div className="footer-btns">
                    <button
                      type="button"
                      className="secondary-light"
                      onClick={() => setActive('New analysis')}
                    >
                      Reference comparison mode
                    </button>
                    <button
                      className="primary"
                      disabled={!file || analyzing || !backendOnline}
                      onClick={() => handleAnalyze(false)}
                    >
                      {analyzing ? 'Analyzing…' : 'Analyze image'} <Icon size={17}>{icons.arrow}</Icon>
                    </button>
                  </div>
                </div>
              </section>

              {selectedScan && (
                <div className="result-wrapper">
                  <ScanResultView
                    scan={selectedScan}
                    onClose={() => setSelectedScan(null)}
                    onDelete={handleDeleteScan}
                  />
                </div>
              )}

              <section className="lower-grid">
                <div className="panel recent">
                  <div className="panel-top">
                    <div>
                      <span className="eyebrow">YOUR WORK</span>
                      <h2>Recent analyses</h2>
                    </div>
                    <button className="text-button" onClick={() => setActive('Scan history')}>
                      View all <Icon size={15}>{icons.arrow}</Icon>
                    </button>
                  </div>

                  {scans.length === 0 ? (
                    <div className="empty-state">
                      No analyses recorded yet. Upload an image above to run your first scan.
                    </div>
                  ) : (
                    scans.slice(0, 5).map((row) => {
                      const badge = formatClassBadge(row.classification);
                      return (
                        <button
                          key={row.id}
                          className="scan-row scan-row-btn"
                          onClick={() => handleOpenScan(row.id)}
                        >
                          <div className={`thumb ${badge.tone}`}>
                            {badge.tone === 'rose'
                              ? '◉'
                              : badge.tone === 'green'
                              ? '⌁'
                              : badge.tone === 'amber'
                              ? '✦'
                              : '◌'}
                          </div>
                          <div className="scan-name">
                            <b>{row.filename}</b>
                            <small>
                              {row.mode} · {new Date(row.created_at).toLocaleString()}
                            </small>
                          </div>
                          <span className={`result ${badge.tone}`}>
                            <i />
                            {badge.label}
                          </span>
                          <strong className="score">{formatScore(row.ai_likeness)}</strong>
                        </button>
                      );
                    })
                  )}
                </div>

                <ModelHealthPanel health={health} onOpenSettings={() => setActive('Settings')} />
              </section>
            </>
          )}

          {active === 'New analysis' && (
            <>
              <section className="analysis-card">
                <div className="card-heading">
                  <div>
                    <span className="number">01</span>
                    <div>
                      <h2>Blind or Reference-Aware Analysis</h2>
                      <p>
                        Supply a suspect image alone (blind mode) or add an original reference image
                        to align and localize changes.
                      </p>
                    </div>
                  </div>
                  <span className="status-pill">
                    <i className={originalFile ? 'ok' : 'neutral'} />
                    {originalFile ? 'Reference-aware mode' : 'Blind mode'}
                  </span>
                </div>

                <div className="dual-drop">
                  <div>
                    <span className="drop-caption">SUSPECT IMAGE (REQUIRED)</span>
                    <Dropzone
                      title="Drop suspect image"
                      emptyHint="Drag & drop"
                      file={file}
                      onPickFile={setFile}
                      onClear={() => setFile(null)}
                      onValidationError={setError}
                      compact
                    />
                  </div>
                  <div>
                    <span className="drop-caption">REGISTERED ORIGINAL (OPTIONAL)</span>
                    <Dropzone
                      title="Drop original reference"
                      emptyHint="Optional comparison image"
                      file={originalFile}
                      onPickFile={setOriginalFile}
                      onClear={() => setOriginalFile(null)}
                      onValidationError={setError}
                      compact
                    />
                  </div>
                </div>

                <div className="card-footer">
                  <span>
                    <Icon size={15}>{icons.check}</Icon> Change ≠ AI attribution unless patch classifier is trained
                  </span>
                  <button
                    className="primary"
                    disabled={!file || analyzing || !backendOnline}
                    onClick={() => handleAnalyze(true)}
                  >
                    {analyzing ? 'Analyzing…' : 'Run forensic analysis'}{' '}
                    <Icon size={17}>{icons.arrow}</Icon>
                  </button>
                </div>
              </section>

              {selectedScan && (
                <div className="result-wrapper">
                  <ScanResultView
                    scan={selectedScan}
                    onClose={() => setSelectedScan(null)}
                    onDelete={handleDeleteScan}
                  />
                </div>
              )}
            </>
          )}

          {active === 'Scan history' && (
            <>
              <section className="panel">
                <div className="panel-top history-head">
                  <div>
                    <span className="eyebrow">HISTORY ARCHIVE</span>
                    <h2>Saved analyses ({scans.length})</h2>
                  </div>
                  <div className="history-filters">
                    <input
                      ref={searchRef}
                      type="search"
                      className="text-input"
                      placeholder="Filter by filename or class…"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                    />
                    <select
                      className="text-input"
                      value={classFilter}
                      onChange={(e) => setClassFilter(e.target.value)}
                    >
                      <option value="">All classifications</option>
                      <option value="authentic">Authentic</option>
                      <option value="partially_ai_modified">Partially AI modified</option>
                      <option value="fully_ai_generated">Fully AI generated</option>
                      <option value="uncertain">Uncertain</option>
                    </select>
                  </div>
                </div>

                {scans.length === 0 ? (
                  <div className="empty-state">No matching scans found.</div>
                ) : (
                  scans.map((row) => {
                    const badge = formatClassBadge(row.classification);
                    return (
                      <div key={row.id} className="scan-row">
                        <div className={`thumb ${badge.tone}`}>
                          {badge.tone === 'rose'
                            ? '◉'
                            : badge.tone === 'green'
                            ? '⌁'
                            : badge.tone === 'amber'
                            ? '✦'
                            : '◌'}
                        </div>
                        <div className="scan-name">
                          <b>{row.filename}</b>
                          <small>
                            {row.mode} · {Array.isArray(row.image_size) ? `${row.image_size[0]}×${row.image_size[1]}` : ''} ·{' '}
                            {new Date(row.created_at).toLocaleString()}
                            {row.demo_mode ? ' · synthetic demo' : ''}
                          </small>
                        </div>
                        <span className={`result ${badge.tone}`}>
                          <i />
                          {badge.label}
                        </span>
                        <strong className="score">{formatScore(row.ai_likeness)}</strong>
                        <button
                          className="outline-inline"
                          onClick={() => handleOpenScan(row.id)}
                        >
                          Inspect
                        </button>
                        <button
                          className="outline-inline danger"
                          onClick={() => handleDeleteScan(row.id)}
                          title="Delete scan"
                        >
                          <Icon size={14}>{icons.trash}</Icon>
                        </button>
                      </div>
                    );
                  })
                )}
              </section>

              {selectedScan && (
                <div className="result-wrapper">
                  <ScanResultView
                    scan={selectedScan}
                    onClose={() => setSelectedScan(null)}
                    onDelete={handleDeleteScan}
                  />
                </div>
              )}
            </>
          )}

          {active === 'Research notes' && (
            <section className="panel research-panel">
              <div className="panel-top">
                <div>
                  <span className="eyebrow">DOCUMENTATION & CONSTRAINTS</span>
                  <h2>AAWF Stage 0 Research Notes</h2>
                </div>
              </div>
              <div className="banner-info">
                <span>
                  Outputs are probabilistic indicators, never proof of AI origin. Untrained models
                  return <code>ai_likeness = null</code> and <code>classification = "uncertain"</code>.
                </span>
              </div>
              {!research ? (
                <p>Loading repository documentation…</p>
              ) : (
                <div className="research-grid">
                  <div className="detail-card">
                    <h3>Repository Overview (README.md)</h3>
                    <pre className="doc-pre">{research.readme}</pre>
                  </div>
                  <div className="detail-card">
                    <h3>Reproducibility Guide (docs/RUNNING_RESEARCH.md)</h3>
                    <pre className="doc-pre">{research.running_guide}</pre>
                  </div>
                  <div className="detail-card full-span">
                    <h3>Validation & Experiment Reports ({research.reports?.length || 0})</h3>
                    <div className="report-list">
                      {(research.reports || []).map((rep) => (
                        <div key={rep.file} className="report-item">
                          <b>{rep.title}</b>
                          <code>{rep.file}</code>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </section>
          )}

          {active === 'Settings' && (
            <section className="panel settings-panel">
              <div className="panel-top">
                <div>
                  <span className="eyebrow">CONFIGURATION & MODELS</span>
                  <h2>Detector Settings</h2>
                </div>
              </div>

              <div className="settings-grid">
                <div className="detail-card">
                  <h3>Model Bundle & Mode</h3>
                  <p className="muted-meta">
                    Current global status: <b>{health?.model_status?.global || 'unknown'}</b> · patch:{' '}
                    <b>{health?.model_status?.patch || 'unknown'}</b>
                  </p>

                  {health?.available_bundles?.length > 0 && (
                    <div className="bundle-list">
                      <span className="drop-caption">DISCOVERED BUNDLES IN models/</span>
                      {health.available_bundles.map((b) => (
                        <div key={b.id} className="bundle-row">
                          <div>
                            <b>{b.name}</b>
                            <small>{b.path}</small>
                          </div>
                          <button
                            className="outline-inline"
                            onClick={() =>
                              handleModelAction(
                                { action: 'load_bundle', bundle_path: b.path },
                                `Loaded bundle ${b.name}`
                              )
                            }
                          >
                            Load
                          </button>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="inline-form">
                    <input
                      type="text"
                      className="text-input"
                      placeholder="Path to portable bundle dir (e.g. models/cifake_deep)"
                      value={bundleInput}
                      onChange={(e) => setBundleInput(e.target.value)}
                    />
                    <button
                      className="outline-inline"
                      disabled={!bundleInput.trim()}
                      onClick={() =>
                        handleModelAction(
                          { action: 'load_bundle', bundle_path: bundleInput.trim() },
                          `Loaded bundle ${bundleInput.trim()}`
                        )
                      }
                    >
                      Load bundle
                    </button>
                  </div>

                  <div className="mode-actions">
                    <button
                      className="outline-inline"
                      onClick={() =>
                        handleModelAction(
                          { action: 'unload' },
                          'Reverted to honest untrained forensic mode.'
                        )
                      }
                    >
                      Use honest untrained mode
                    </button>
                    <button
                      className="outline-inline warn-btn"
                      onClick={() =>
                        handleModelAction(
                          { action: 'enable_synthetic_demo' },
                          'Synthetic demo classifiers trained (machinery check only, NOT real detection).'
                        )
                      }
                    >
                      Enable synthetic demo weights (testing only)
                    </button>
                  </div>
                </div>

                {cfgDraft && (
                  <form className="detail-card" onSubmit={handleSaveConfig}>
                    <h3>Analysis & Threshold Parameters</h3>
                    <div className="form-grid">
                      {[
                        ['work_size', 'Work size (px)', 1],
                        ['ela_quality', 'ELA JPEG quality', 1],
                        ['patch', 'Patch size (px)', 1],
                        ['stride', 'Patch stride (px)', 1],
                        ['t_fully_ai', 'Threshold: Fully AI', 0.01],
                        ['t_authentic', 'Threshold: Authentic', 0.01],
                        ['t_partial_area', 'Min partial area fraction', 0.005],
                        ['t_region_ai', 'Threshold: Region AI', 0.01],
                      ].map(([key, label, step]) => (
                        <label key={key} className="field">
                          <span>{label}</span>
                          <input
                            type="number"
                            step={step}
                            value={cfgDraft[key] ?? ''}
                            onChange={(e) =>
                              setCfgDraft((d) => ({ ...d, [key]: e.target.value }))
                            }
                          />
                        </label>
                      ))}
                    </div>
                    <button type="submit" className="primary">
                      Save parameters <Icon size={16}>{icons.check}</Icon>
                    </button>
                  </form>
                )}
              </div>
            </section>
          )}

          <footer>
            <span>
              APERTURE FORENSICS <b>·</b> AAWF STAGE 0
            </span>
            <span>Indicators are not proof of AI origin.</span>
            <span>
              v0.8.2 <b>·</b>{' '}
              <a
                href="#research"
                onClick={(e) => {
                  e.preventDefault();
                  setActive('Research notes');
                }}
              >
                Documentation
              </a>
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
