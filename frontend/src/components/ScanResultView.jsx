import React, { useState } from 'react';
import { Icon, icons } from './Icons';

export function formatClassBadge(classification) {
  switch (classification) {
    case 'fully_ai_generated':
      return { label: 'Fully AI-generated', tone: 'rose' };
    case 'partially_ai_modified':
      return { label: 'Partially modified', tone: 'amber' };
    case 'authentic':
      return { label: 'Likely authentic', tone: 'green' };
    default:
      return { label: 'Uncertain', tone: 'slate' };
  }
}

export function formatScore(score) {
  if (score === null || score === undefined) return 'null';
  return `${Math.round(Number(score) * 100)}%`;
}

export function ScanResultView({ scan, onClose, onDelete }) {
  const [viewMode, setViewMode] = useState('split'); // 'split' | 'heatmap' | 'input'
  const [showJson, setShowJson] = useState(false);

  if (!scan) return null;
  const r = scan.result || {};
  const badge = formatClassBadge(r.classification || scan.classification);
  const signals = r.signals || {};
  const globalSig = signals.global || {};
  const patchSig = signals.patch || {};
  const refSig = signals.reference || null;
  const heatSig = signals.forensic_heatmap || {};
  const aawf = r.aawf || {};
  const modelStatus = r.model_status || {};
  const isSyntheticDemo = Boolean(modelStatus.is_synthetic_demo || scan.demo_mode);

  const downloadJson = () => {
    const blob = new Blob([JSON.stringify(r, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(scan.filename || 'analysis').replace(/\.[^.]+$/, '')}_aawf.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="panel result-card">
      <div className="panel-top result-top">
        <div>
          <span className="eyebrow">ANALYSIS RESULT · SCHEMA {r.schema_version || '0.2'}</span>
          <h2>{scan.filename}</h2>
          <small className="muted-meta">
            Mode: <b>{r.mode || scan.mode}</b> · Size:{' '}
            {Array.isArray(r.image_size) ? `${r.image_size[0]}×${r.image_size[1]}` : '—'} ·{' '}
            {scan.created_at ? new Date(scan.created_at).toLocaleString() : ''}
          </small>
        </div>
        <div className="result-actions">
          <span className={`result-pill ${badge.tone}`}>
            <i />
            {badge.label}
          </span>
          <button className="outline-inline" onClick={downloadJson}>
            <Icon size={14}>{icons.download}</Icon> Export AAWF JSON
          </button>
          {onDelete && (
            <button className="outline-inline danger" onClick={() => onDelete(scan.id)}>
              <Icon size={14}>{icons.trash}</Icon> Delete
            </button>
          )}
          {onClose && (
            <button className="outline-inline" onClick={onClose}>
              Close
            </button>
          )}
        </div>
      </div>

      {isSyntheticDemo && (
        <div className="banner-warn">
          <Icon size={16}>{icons.alert}</Icon>
          <span>
            <strong>Synthetic Demo Weights Active:</strong> Scores were produced by synthetic
            machinery-check weights, not a real-world AI detector. Do not interpret as real detection accuracy.
          </span>
        </div>
      )}

      <div className="metric-strip">
        <div className="metric-box">
          <span className="stat-label">GLOBAL AI LIKENESS</span>
          <strong>{formatScore(r.ai_likeness)}</strong>
          <small>{modelStatus.global === 'trained' ? 'P(fully AI-generated)' : 'Untrained (honest null)'}</small>
        </div>
        <div className="metric-box">
          <span className="stat-label">REGION AI EDIT SCORE</span>
          <strong>{formatScore(aawf.region_ai_edit_score)}</strong>
          <small>{patchSig.status === 'trained' ? 'Trained patch classifier' : 'No trained patch model'}</small>
        </div>
        <div className="metric-box">
          <span className="stat-label">SUSPECT HEATMAP AREA</span>
          <strong>
            {heatSig.suspect_area_fraction != null
              ? `${(heatSig.suspect_area_fraction * 100).toFixed(1)}%`
              : '—'}
          </strong>
          <small>{heatSig.calibrated ? 'Calibrated patch map' : 'Self-normalised forensic cue'}</small>
        </div>
        <div className="metric-box">
          <span className="stat-label">ATTACK TYPE HINT</span>
          <strong className="mono-strong">{aawf.attack_type_hint || 'none'}</strong>
          <small>Localized change: {String(Boolean(aawf.localized_change))}</small>
        </div>
      </div>

      <div className="visual-toolbar">
        <span>Visual Inspection</span>
        <div className="seg-group">
          {['split', 'heatmap', 'input'].map((m) => (
            <button
              key={m}
              className={viewMode === m ? 'seg active' : 'seg'}
              onClick={() => setViewMode(m)}
            >
              {m === 'split' ? 'Side by side' : m === 'heatmap' ? 'Heatmap overlay' : 'Submitted image'}
            </button>
          ))}
        </div>
      </div>

      <div className={`visual-grid ${viewMode}`}>
        {(viewMode === 'split' || viewMode === 'input') && (
          <figure className="img-frame">
            <img src={scan.input_url} alt={`Input ${scan.filename}`} />
            <figcaption>Submitted image (RGB normalized to analysis work size)</figcaption>
          </figure>
        )}
        {(viewMode === 'split' || viewMode === 'heatmap') && (
          <figure className="img-frame">
            <img src={scan.heatmap_url} alt={`Heatmap ${scan.filename}`} />
            <figcaption>
              {heatSig.calibrated
                ? 'Calibrated patch AI-edit heatmap overlay'
                : 'Self-normalised forensic suspicion overlay (visualisation only)'}
            </figcaption>
          </figure>
        )}
      </div>

      <div className="details-grid">
        <div className="detail-card">
          <h3>Signal & Model Status</h3>
          <div className="kv-list">
            <div>
              <span>Global classifier</span>
              <b>{modelStatus.global || 'untrained'} ({globalSig.feature_dim || '—'}-d)</b>
            </div>
            <div>
              <span>Patch classifier</span>
              <b>{modelStatus.patch || 'absent'}</b>
            </div>
            <div>
              <span>Deep features (CLIP + DINOv2)</span>
              <b>{modelStatus.deep_features || 'unavailable'}</b>
            </div>
            {refSig && (
              <>
                <div>
                  <span>Reference alignment</span>
                  <b>{refSig.aligned ? 'Aligned (ORB + homography)' : 'Fallback resize'}</b>
                </div>
                <div>
                  <span>Changed area fraction</span>
                  <b>{(refSig.changed_area_fraction * 100).toFixed(2)}%</b>
                </div>
                <div>
                  <span>Edit attribution</span>
                  <b>{refSig.edit_ai_attribution}</b>
                </div>
              </>
            )}
          </div>
        </div>

        <div className="detail-card">
          <h3>Caveats & Research Constraints</h3>
          <ul className="caveat-list">
            {(r.caveats || []).map((c, idx) => (
              <li key={idx}>{c}</li>
            ))}
          </ul>
        </div>
      </div>

      <div className="json-toggle-row">
        <button className="text-button" onClick={() => setShowJson((v) => !v)}>
          {showJson ? 'Hide raw AAWF JSON' : 'Inspect raw AAWF JSON (schema 0.2)'}
          <Icon size={14}>{icons.arrow}</Icon>
        </button>
      </div>
      {showJson && <pre className="json-block">{JSON.stringify(r, null, 2)}</pre>}
    </section>
  );
}
