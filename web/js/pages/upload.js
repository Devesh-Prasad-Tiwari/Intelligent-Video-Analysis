/**
 * web/js/pages/upload.js
 * ======================
 * Surveillance Video Upload & Automated Pipeline Analysis Workspace.
 *
 * Requirements:
 * - Drag-and-drop upload (.mp4 / .avi, 500 MB limit) or held-out test picker.
 * - Previous runs selector.
 * - Analysis runs as a background job (one job at a time) with progress via polling.
 * - Central video player with interactive group timeline (click-to-seek).
 * - "Most active windows" list labeled as an activity ranking (within-video motion percentile).
 * - Merged clips per group cut via FFmpeg (H.264/yuv420p/faststart) with downloads.
 * - Key image per group (nearest to mean visual embedding) with downloads.
 * - Mandatory operational notice: "Motion alerts mean unusually high motion compared with this camera's recent baseline. They are not validated detections of incidents."
 * - Report processing time per minute of video on the page.
 */

import { showToast } from '../app.js';

let uploadState = {
  inputMode: 'test_picker', // 'test_picker' | 'local_upload' | 'prev_run'
  samples: [],
  previousRuns: [],
  selectedTestVid: null,
  selectedFile: null,
  activeJobId: null,
  pollingTimer: null,
  analysisData: null,
  activeResultTab: 'active_windows', // 'active_windows' | 'merged_clips' | 'timeline_chart'
};

const CLUSTER_COLORS = [
  '#06b6d4', '#f59e0b', '#10b981', '#ec4899', '#8b5cf6',
  '#f97316', '#3b82f6', '#14b8a6', '#eab308', '#a855f7'
];

export async function renderUploadPage(container) {
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">🚀 Surveillance Video Upload & Automated Pipeline Analysis</h1>
        <p class="page-caption">
          Segment surveillance footage into 8s windows (50% overlap), extract visual features with <strong>models/v1e</strong>,
          compute within-video motion energy rankings, cut merged continuous group clips, and extract representative key frames.
        </p>
      </div>
      <div id="upload-status-badge" class="status-indicator">
        Pipeline Ready (models/v1e)
      </div>
    </div>

    <!-- Mandatory Operational Policy Notice -->
    <div class="notice-banner warning" style="margin-bottom: 1.5rem;">
      <span style="font-size: 1.25rem;">🛡️</span>
      <div>
        <strong>Operational Notice:</strong> Motion alerts mean unusually high motion compared with this camera's recent baseline.
        They are not validated detections of incidents.
      </div>
    </div>

    <div class="upload-workspace">
      <!-- Section 1: Video Input Configuration Card -->
      <section class="detail-card" id="upload-config-card">
        <div class="section-title">
          <span>📁</span>
          <span>Select Video Input Source</span>
        </div>

        <!-- Source Mode Switcher -->
        <div class="filter-bar" id="upload-mode-bar" style="margin-bottom: 1rem;">
          <button class="filter-btn active" data-mode="test_picker">Held-out Test Camera</button>
          <button class="filter-btn" data-mode="local_upload">Upload Local Video (.mp4 / .avi)</button>
          <button class="filter-btn" data-mode="prev_run">Load Previous Analysis Run</button>
        </div>

        <!-- Mode A: Held-out Test Videos Picker -->
        <div id="container-mode-test" class="mode-container">
          <label style="font-size: 0.85rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.4rem;">
            Choose a held-out test surveillance video:
          </label>
          <select id="select-test-video" class="input-field" style="width: 100%; max-width: 600px;">
            <option value="">Loading test camera samples...</option>
          </select>
          <div id="test-video-meta" style="font-size: 0.8rem; color: var(--text-muted); margin-top: 0.4rem;"></div>
        </div>

        <!-- Mode B: Local Video Upload Dropzone -->
        <div id="container-mode-upload" class="mode-container" style="display: none;">
          <div class="dropzone-box" id="upload-dropzone">
            <div class="dropzone-icon">📹</div>
            <div style="font-weight: 600; font-size: 1rem;">Drag and drop surveillance video file here</div>
            <div style="font-size: 0.8rem; color: var(--text-secondary);">
              Supports <strong>.mp4</strong> and <strong>.avi</strong> up to <strong>500 MB</strong>
            </div>
            <input type="file" id="file-input" accept=".mp4,.avi" style="display: none;">
            <button class="btn-primary" type="button" id="btn-browse-file" style="margin-top: 0.5rem;">
              <span>📂 Browse Computer</span>
            </button>
            <div id="selected-file-info" style="font-size: 0.85rem; font-weight: 600; color: var(--color-cyan); margin-top: 0.5rem;"></div>
          </div>
        </div>

        <!-- Mode C: Previous Runs Selector -->
        <div id="container-mode-prev" class="mode-container" style="display: none;">
          <label style="font-size: 0.85rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.4rem;">
            Load previously analyzed run from outputs/:
          </label>
          <select id="select-prev-run" class="input-field" style="width: 100%; max-width: 600px;">
            <option value="">Scanning previous runs...</option>
          </select>
        </div>

        <!-- Action Button -->
        <div style="margin-top: 1.25rem;">
          <button id="btn-start-analysis" class="btn-primary" style="padding: 0.75rem 2rem; font-size: 1rem;">
            <span>🚀 Run Full Pipeline Analysis</span>
          </button>
        </div>
      </section>

      <!-- Section 2: Background Job Progress Card -->
      <section class="job-progress-container" id="job-progress-card" style="display: none;">
        <div style="display: flex; align-items: center; justify-content: space-between;">
          <div style="font-weight: 700; font-size: 1rem; display: flex; align-items: center; gap: 0.5rem;">
            <span class="status-dot"></span>
            <span id="job-stage-label">Analyzing video...</span>
          </div>
          <div class="mono" id="job-pct-label" style="font-weight: 700; color: var(--color-cyan);">0%</div>
        </div>
        <div class="progress-track">
          <div class="progress-fill" id="job-progress-fill"></div>
        </div>
        <div style="font-size: 0.78rem; color: var(--text-secondary);">
          Executing background analysis job (<code id="job-upload-id">...</code>). Do not close this window.
        </div>
      </section>

      <!-- Section 3: Analysis Results Container -->
      <div id="analysis-results-workspace" style="display: none;"></div>
    </div>
  `;

  setupInputModeSwitching(container);
  setupDropzone(container);
  await loadInitialDropdowns();

  // Check if an analysis job is already running
  checkCurrentJobStatus();
}

function setupInputModeSwitching(container) {
  const modeBtns = container.querySelectorAll('#upload-mode-bar .filter-btn');
  const modeTest = container.querySelector('#container-mode-test');
  const modeUpload = container.querySelector('#container-mode-upload');
  const modePrev = container.querySelector('#container-mode-prev');

  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      modeBtns.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      uploadState.inputMode = btn.getAttribute('data-mode');

      if (modeTest) modeTest.style.display = uploadState.inputMode === 'test_picker' ? 'block' : 'none';
      if (modeUpload) modeUpload.style.display = uploadState.inputMode === 'local_upload' ? 'block' : 'none';
      if (modePrev) modePrev.style.display = uploadState.inputMode === 'prev_run' ? 'block' : 'none';
    });
  });

  const startBtn = container.querySelector('#btn-start-analysis');
  if (startBtn) {
    startBtn.addEventListener('click', handleStartAnalysis);
  }
}

function setupDropzone(container) {
  const dropzone = container.querySelector('#upload-dropzone');
  const fileInput = container.querySelector('#file-input');
  const browseBtn = container.querySelector('#btn-browse-file');
  const infoText = container.querySelector('#selected-file-info');

  if (!dropzone || !fileInput) return;

  if (browseBtn) {
    browseBtn.addEventListener('click', () => fileInput.click());
  }

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0], infoText);
    }
  });

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });

  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
  });

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0], infoText);
    }
  });
}

function handleFileSelected(file, infoText) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (ext !== 'mp4' && ext !== 'avi') {
    showToast('Unsupported file type. Please select a .mp4 or .avi file.', 'error');
    return;
  }
  const MAX_SIZE = 500 * 1024 * 1024; // 500 MB
  if (file.size > MAX_SIZE) {
    showToast('File size exceeds the 500 MB limit.', 'error');
    return;
  }

  uploadState.selectedFile = file;
  if (infoText) {
    infoText.textContent = `Selected: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
  }
  showToast(`Ready to analyze: ${file.name}`, 'info', 2000);
}

async function loadInitialDropdowns() {
  // 1. Load held-out test videos
  try {
    const res = await fetch('/api/videos/samples');
    if (res.ok) {
      const data = await res.json();
      uploadState.samples = data.samples || [];
      const select = document.getElementById('select-test-video');
      if (select) {
        select.innerHTML = uploadState.samples
          .map((s) => `
            <option value="${s.video_id}">
              ${s.video_id} — ${s.filename} (${s.duration_sec}s, ${s.total_frames} frames)
            </option>
          `)
          .join('');
        if (uploadState.samples.length > 0) {
          uploadState.selectedTestVid = uploadState.samples[0].video_id;
        }
        select.addEventListener('change', (e) => {
          uploadState.selectedTestVid = e.target.value;
        });
      }
    }
  } catch (e) {
    // Non-blocking
  }

  // 2. Load previous runs
  try {
    const res = await fetch('/api/analyses');
    if (res.ok) {
      const data = await res.json();
      uploadState.previousRuns = data.runs || [];
      const select = document.getElementById('select-prev-run');
      if (select) {
        if (uploadState.previousRuns.length === 0) {
          select.innerHTML = `<option value="">No previous runs found</option>`;
        } else {
          select.innerHTML = uploadState.previousRuns
            .map((r) => `
              <option value="${r.upload_id}">
                ${r.upload_id} — ${r.video_name} (${r.duration_sec}s duration)
              </option>
            `)
            .join('');
          select.addEventListener('change', async (e) => {
            const uid = e.target.value;
            if (uid) {
              await loadAnalysisRun(uid);
            }
          });
        }
      }
    }
  } catch (e) {
    // Non-blocking
  }
}

async function handleStartAnalysis() {
  const startBtn = document.getElementById('btn-start-analysis');
  if (startBtn) startBtn.disabled = true;

  try {
    let res;
    if (uploadState.inputMode === 'local_upload') {
      if (!uploadState.selectedFile) {
        throw new Error('Please select or drop a valid video file (.mp4 or .avi).');
      }
      const formData = new FormData();
      formData.append('file', uploadState.selectedFile);

      showToast('Uploading video and starting background analysis...', 'info', 3000);
      res = await fetch('/api/analyze/start', {
        method: 'POST',
        body: formData,
      });
    } else if (uploadState.inputMode === 'test_picker') {
      if (!uploadState.selectedTestVid) {
        throw new Error('Please select a test video from the list.');
      }
      res = await fetch(`/api/analyze/start?video_id=${uploadState.selectedTestVid}`, {
        method: 'POST',
      });
    } else if (uploadState.inputMode === 'prev_run') {
      const select = document.getElementById('select-prev-run');
      const uid = select ? select.value : null;
      if (!uid) throw new Error('No previous run selected.');
      await loadAnalysisRun(uid);
      if (startBtn) startBtn.disabled = false;
      return;
    }

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    const jobData = await res.json();
    uploadState.activeJobId = jobData.upload_id;
    showToast(`Analysis started for ${jobData.video_name}`, 'info', 3000);

    // Show progress and begin polling
    showProgressSection(jobData.upload_id);
    startPollingStatus();
  } catch (err) {
    showToast(`Cannot start analysis: ${err.message}`, 'error');
    if (startBtn) startBtn.disabled = false;
  }
}

function showProgressSection(uploadId) {
  const card = document.getElementById('job-progress-card');
  const uidElem = document.getElementById('job-upload-id');
  if (card) card.style.display = 'flex';
  if (uidElem) uidElem.textContent = uploadId || 'Running';
}

function hideProgressSection() {
  const card = document.getElementById('job-progress-card');
  if (card) card.style.display = 'none';
  const startBtn = document.getElementById('btn-start-analysis');
  if (startBtn) startBtn.disabled = false;
}

function startPollingStatus() {
  if (uploadState.pollingTimer) clearInterval(uploadState.pollingTimer);

  uploadState.pollingTimer = setInterval(async () => {
    try {
      const res = await fetch('/api/analyze/status');
      if (!res.ok) return;
      const data = await res.json();

      const stageElem = document.getElementById('job-stage-label');
      const pctElem = document.getElementById('job-pct-label');
      const fillElem = document.getElementById('job-progress-fill');

      if (stageElem) stageElem.textContent = data.stage || 'Processing...';
      if (pctElem) pctElem.textContent = `${data.progress || 0}%`;
      if (fillElem) fillElem.style.width = `${data.progress || 0}%`;

      if (data.status === 'completed') {
        clearInterval(uploadState.pollingTimer);
        uploadState.pollingTimer = null;
        hideProgressSection();
        showToast('Pipeline analysis completed successfully!', 'success');
        if (data.result) {
          uploadState.analysisData = data.result;
          renderAnalysisResults(data.result);
        } else if (data.upload_id) {
          await loadAnalysisRun(data.upload_id);
        }
      } else if (data.status === 'failed') {
        clearInterval(uploadState.pollingTimer);
        uploadState.pollingTimer = null;
        hideProgressSection();
        showToast(`Analysis failed: ${data.error}`, 'error');
      }
    } catch (e) {
      // transient polling error
    }
  }, 1000);
}

async function checkCurrentJobStatus() {
  try {
    const res = await fetch('/api/analyze/status');
    if (res.ok) {
      const data = await res.json();
      if (data.is_running) {
        showProgressSection(data.upload_id);
        startPollingStatus();
      } else if (data.status === 'completed' && data.result && !uploadState.analysisData) {
        uploadState.analysisData = data.result;
        renderAnalysisResults(data.result);
      }
    }
  } catch (e) {
    // Non-blocking
  }
}

async function loadAnalysisRun(uploadId) {
  try {
    const res = await fetch(`/api/analyze/${uploadId}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    uploadState.analysisData = data;
    renderAnalysisResults(data);
    showToast(`Loaded analysis run ${uploadId}`, 'info', 2000);
  } catch (err) {
    showToast(`Failed to load analysis: ${err.message}`, 'error');
  }
}
window.loadAnalysisRun = loadAnalysisRun;
window.renderAnalysisResults = renderAnalysisResults;

function renderAnalysisResults(data) {
  const container = document.getElementById('analysis-results-workspace');
  if (!container) return;

  container.style.display = 'block';

  const duration = data.duration_sec || 0;
  const nWindows = data.total_windows || 0;
  const peakMotion = data.peak_motion_energy !== undefined ? data.peak_motion_energy : 0;
  const meanMotion = data.mean_motion_energy !== undefined ? data.mean_motion_energy : 0;
  const analysisTime = data.analysis_time_sec || 0;
  const timePerMin = data.time_per_minute_video_sec || 0;
  const uploadId = data.upload_id || 'upload_001';
  const timeline = data.timeline || [];
  const ranked = data.ranked_active_windows || [];
  const clips = data.group_clips || {};
  const keys = data.group_key_images || {};

  container.innerHTML = `
    <!-- Results Header & Metrics Strip -->
    <section class="detail-card">
      <div class="detail-header">
        <div class="detail-title-group">
          <h2>
            <span>Analysis Results: <strong>${data.video_name || 'Surveillance Video'}</strong></span>
            <span class="card-id-badge">${uploadId}</span>
          </h2>
          <div style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 0.3rem;">
            Processed with <strong>models/v1e</strong> (CLIP ViT-B/32, KMeans k=10) & FFmpeg continuous merging.
          </div>
        </div>
        <div class="status-pill relevant">ANALYZED</div>
      </div>

      <!-- KPI Metrics Strip -->
      <div class="metrics-strip" style="margin-top: 1rem;">
        <div class="metric-box">
          <div class="metric-value">${duration}s</div>
          <div class="metric-label">Duration</div>
        </div>
        <div class="metric-box">
          <div class="metric-value">${nWindows}</div>
          <div class="metric-label">8s Windows (50% Overlap)</div>
        </div>
        <div class="metric-box">
          <div class="metric-value">${peakMotion.toFixed(2)}</div>
          <div class="metric-label">Peak Motion Energy</div>
        </div>
        <div class="metric-box">
          <div class="metric-value" style="color: var(--color-cyan);">${timePerMin.toFixed(2)}s</div>
          <div class="metric-label">Speed: Per Min Video (${analysisTime.toFixed(1)}s total)</div>
        </div>
      </div>

      <!-- Video Player & Interactive Timeline -->
      <div class="video-workspace" style="margin-top: 1.5rem;">
        <div class="video-container">
          <div class="video-wrapper">
            <div id="analysis-player-spinner" class="video-loading-overlay" style="position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; background: rgba(15, 23, 42, 0.75); z-index: 10; gap: 0.5rem; pointer-events: none;">
              <div class="spinner" style="width: 32px; height: 32px; border: 3px solid rgba(6,182,212,0.2); border-top-color: var(--color-cyan); border-radius: 50%; animation: spin 0.8s linear infinite;"></div>
              <span style="font-size: 0.8rem; color: var(--color-cyan); font-weight: 500;">Loading surveillance video...</span>
            </div>
            <div id="analysis-player-error" style="position: absolute; inset: 0; display: none; flex-direction: column; align-items: center; justify-content: center; background: rgba(15, 23, 42, 0.92); z-index: 12; padding: 1.5rem; text-align: center; gap: 0.75rem;">
              <span style="font-size: 1.85rem;">⚠️</span>
              <div style="font-weight: 600; font-size: 0.95rem; color: var(--color-amber);" id="analysis-player-error-msg">Surveillance Video Unavailable</div>
              <div style="font-size: 0.8rem; color: var(--text-muted); max-width: 420px;" id="analysis-player-error-detail">The requested video stream could not be loaded.</div>
            </div>
            <video id="analysis-main-player" controls preload="metadata" playsinline></video>
          </div>
          <div class="video-bounds-banner" id="analysis-player-bounds">
            <span>Video Player: <strong>${data.video_name}</strong> (${duration}s)</span>
            <span id="player-current-time-txt">Current: 0.0s</span>
          </div>
        </div>

        <!-- Interactive Chronological Group Timeline -->
        <div class="review-form-card">
          <div class="form-group-title">
            <span>⏱️ Chronological Activity Timeline</span>
            <span style="font-size: 0.75rem; color: var(--text-muted);">Click block to seek player</span>
          </div>

          <p style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 0.75rem;">
            Each colored block represents an 8-second window classified into one of 10 activity groups.
          </p>

          <div class="timeline-track" id="chronological-timeline-track">
            ${timeline
              .map(
                (w) => `
              <div class="timeline-segment-block"
                   style="background: ${CLUSTER_COLORS[w.group_id % CLUSTER_COLORS.length]};"
                   data-start="${w.start_sec}"
                   data-end="${w.end_sec}"
                   data-group="${w.group_id}"
                   data-score="${w.activity_score}"
                   title="Window #${w.window_idx}: ${w.start_sec}s–${w.end_sec}s | Group ${String(w.group_id).padStart(2, '0')} | Activity: ${w.activity_score}%">
              </div>
            `
              )
              .join('')}
          </div>

          <div style="font-size: 0.75rem; color: var(--text-muted); display: flex; justify-content: space-between; margin-top: 0.25rem;">
            <span>0.0s</span>
            <span>${duration / 2}s</span>
            <span>${duration}s</span>
          </div>

          <!-- Color Legend for Groups Present in this Video -->
          <div style="margin-top: 1rem;">
            <div style="font-size: 0.75rem; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; margin-bottom: 0.4rem;">
              Activity Groups in Footage:
            </div>
            <div style="display: flex; flex-wrap: wrap; gap: 0.4rem;">
              ${Array.from(new Set(timeline.map((w) => w.group_id)))
                .sort((a, b) => a - b)
                .map(
                  (gid) => `
                <span class="status-pill" style="background: rgba(255,255,255,0.05); border: 1px solid ${CLUSTER_COLORS[gid % CLUSTER_COLORS.length]}; color: ${CLUSTER_COLORS[gid % CLUSTER_COLORS.length]}; font-size: 0.72rem;">
                  ● Group ${String(gid).padStart(2, '0')}
                </span>
              `
                )
                .join('')}
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Section 4: Detailed Result Tabs -->
    <section class="detail-card" style="margin-top: 1.5rem;">
      <div class="filter-bar" id="result-tabs-bar" style="margin-bottom: 1.25rem;">
        <button class="filter-btn active" data-tab="active_windows" id="btn-tab-active-windows">
          <span>🔥</span> <span>Most Active Windows (Activity Ranking)</span>
        </button>
        <button class="filter-btn" data-tab="merged_clips" id="btn-tab-merged-clips">
          <span>🎬</span> <span>Merged Clips & Key Frames (${Object.keys(clips).length} Groups)</span>
        </button>
        <button class="filter-btn" data-tab="timeline_chart" id="btn-tab-timeline-chart">
          <span>📈</span> <span>Activity Score Trajectory Chart</span>
        </button>
      </div>

      <!-- Tab 1: Most Active Windows Table -->
      <div id="tab-content-active_windows" data-tab-panel="active_windows" class="result-tab-content">
        <div style="margin-bottom: 0.75rem;">
          <h3 style="font-size: 1.05rem; font-weight: 700;">🔥 Most Active Windows (Activity Ranking)</h3>
          <p style="font-size: 0.8rem; color: var(--text-secondary);">
            Windows ranked by within-video motion energy percentile (Activity score). Click any row to seek the main player.
          </p>
        </div>

        <div class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Window #</th>
                <th>Time Window</th>
                <th>Activity Group</th>
                <th>Motion Energy</th>
                <th>Activity Score (% rank)</th>
                <th>Alert Reason</th>
              </tr>
            </thead>
            <tbody>
              ${ranked && ranked.length > 0
                ? ranked
                    .map(
                      (rw) => `
                <tr class="clickable" data-seek="${rw.start_sec}">
                  <td class="mono" style="font-weight: 700; color: var(--color-cyan);">#${rw.window_idx}</td>
                  <td class="mono">${rw.start_sec}s – ${rw.end_sec}s</td>
                  <td>
                    <span class="status-pill" style="border: 1px solid ${CLUSTER_COLORS[rw.group_id % CLUSTER_COLORS.length]}; color: ${CLUSTER_COLORS[rw.group_id % CLUSTER_COLORS.length]};">
                      Group ${String(rw.group_id).padStart(2, '0')}
                    </span>
                  </td>
                  <td class="mono">${rw.motion_energy.toFixed(2)}</td>
                  <td class="mono" style="font-weight: 700; color: ${rw.activity_score >= 80 ? 'var(--color-warning)' : 'inherit'};">
                    ${rw.activity_score.toFixed(1)}%
                  </td>
                  <td style="font-size: 0.8rem; color: var(--text-secondary);">${rw.reason}</td>
                </tr>
              `
                    )
                    .join('')
                : `
                <tr>
                  <td colspan="6" style="text-align: center; color: var(--text-muted); padding: 2rem;">
                    No active windows recorded for this video.
                  </td>
                </tr>
              `}
            </tbody>
          </table>
        </div>
      </div>

      <!-- Tab 2: Merged Clips & Key Frames -->
      <div id="tab-content-merged_clips" data-tab-panel="merged_clips" class="result-tab-content" style="display: none;">
        <div style="margin-bottom: 1rem;">
          <h3 style="font-size: 1.05rem; font-weight: 700;">🎬 Merged Clips & Key Frames per Discovered Group</h3>
          <p style="font-size: 0.8rem; color: var(--text-secondary);">
            Contiguous and overlapping windows belonging to each group were merged and cut via FFmpeg (H.264, yuv420p, faststart).
            Key frames represent the video frame nearest the group window's mean visual embedding.
          </p>
        </div>

        ${Object.keys(clips).length > 0
          ? `
          <div class="merged-groups-grid">
            ${Object.entries(clips)
              .map(([gidStr, cInfo]) => {
                const gid = parseInt(gidStr, 10);
                const kInfo = keys[gidStr] || {};
                const groupWindows = timeline.filter((w) => w.group_id === gid).length;
                return `
                <div class="merged-group-card">
                  <div style="display: flex; align-items: center; justify-content: space-between;">
                    <strong style="color: ${CLUSTER_COLORS[gid % CLUSTER_COLORS.length]}; font-size: 0.95rem;">
                      📁 Activity Group ${String(gid).padStart(2, '0')}
                    </strong>
                    <span class="mono" style="font-size: 0.75rem; color: var(--text-muted);">${groupWindows} windows (${cInfo.duration_sec || 0}s duration)</span>
                  </div>

                  <div style="font-size: 0.75rem; color: var(--text-secondary);">
                    Coverage: <span class="mono">${cInfo.start_sec || 0}s – ${cInfo.end_sec || 0}s</span> | ${cInfo.total_merged_intervals || 1} merged interval(s)
                  </div>

                  <!-- Merged Continuous Video -->
                  ${
                    cInfo.clip_path
                      ? `
                    <video src="/api/${cInfo.clip_path}" controls preload="metadata" playsinline></video>
                    <a href="/api/${cInfo.clip_path}" download="${uploadId}_group_${String(gid).padStart(2, '0')}.mp4" class="btn-primary" style="font-size: 0.8rem; padding: 0.4rem 0.75rem; text-decoration: none; justify-content: center;">
                      <span>⬇️ Download Group Clip (.mp4)</span>
                    </a>
                  `
                      : `<div style="color: var(--color-warning); font-size: 0.8rem; padding: 0.5rem; background: var(--bg-surface); border-radius: var(--radius-xs);">Clip rendering unavailable for this group</div>`
                  }

                  <!-- Representative Key Image -->
                  ${
                    kInfo.file_path
                      ? `
                    <div style="border-top: 1px solid var(--border-subtle); padding-top: 0.6rem; margin-top: 0.3rem;">
                      <div style="font-size: 0.75rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 0.35rem;">
                        Key Frame (Frame #${kInfo.frame_idx} at ${kInfo.timestamp_sec}s):
                      </div>
                      <img src="/api/${kInfo.file_path}" alt="Key frame Group ${gid}" style="width: 100%; aspect-ratio: 16/9; object-fit: cover; border-radius: var(--radius-xs);">
                      <a href="/api/${kInfo.file_path}" download="${uploadId}_group_${String(gid).padStart(2, '0')}_key.jpg" class="filter-btn" style="width: 100%; margin-top: 0.4rem; text-decoration: none; display: flex; justify-content: center; font-size: 0.75rem;">
                        <span>⬇️ Download Key Frame (.jpg)</span>
                      </a>
                    </div>
                  `
                      : ''
                  }
                </div>
              `;
              })
              .join('')}
          </div>
        `
          : `
          <div style="text-align: center; padding: 2.5rem 1rem; color: var(--text-muted); background: var(--bg-surface); border: 1px dashed var(--border-subtle); border-radius: var(--radius-md);">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🎬</div>
            <div style="font-weight: 600; color: var(--text-secondary); font-size: 0.95rem;">No Merged Group Clips Available</div>
            <div style="font-size: 0.8rem; margin-top: 0.25rem;">Continuous group clips are generated when consecutive windows belong to the same activity cluster.</div>
          </div>
        `}
      </div>

      <!-- Tab 3: Chronological Trajectory Chart -->
      <div id="tab-content-timeline_chart" data-tab-panel="timeline_chart" class="result-tab-content" style="display: none;">
        <div style="margin-bottom: 0.75rem;">
          <h3 style="font-size: 1.05rem; font-weight: 700;">📈 Activity Score Trajectory Over Time</h3>
          <p style="font-size: 0.8rem; color: var(--text-secondary);">
            Motion percentile dynamics across continuous surveillance windows. Click any point to seek video player.
          </p>
        </div>
        ${timeline && timeline.length > 0
          ? `
          <div id="upload-plotly-trajectory" style="width: 100%; height: 350px;"></div>
        `
          : `
          <div style="text-align: center; padding: 2.5rem 1rem; color: var(--text-muted); background: var(--bg-surface); border: 1px dashed var(--border-subtle); border-radius: var(--radius-md);">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📈</div>
            <div style="font-weight: 600; color: var(--text-secondary);">No Activity Trajectory Data Available</div>
          </div>
        `}
      </div>
    </section>
  `;

  // Setup video player
  setupAnalysisPlayer(data);

  // Setup timeline track click-to-seek
  container.querySelectorAll('.timeline-segment-block').forEach((block) => {
    block.addEventListener('click', () => {
      const startSec = parseFloat(block.getAttribute('data-start'));
      seekAnalysisPlayer(startSec);
    });
  });

  // Setup table rows click-to-seek
  container.querySelectorAll('tr[data-seek]').forEach((tr) => {
    tr.addEventListener('click', () => {
      const startSec = parseFloat(tr.getAttribute('data-seek'));
      seekAnalysisPlayer(startSec);
    });
  });

  // Setup tab switcher function
  function switchResultTab(tabId) {
    if (!tabId) return;
    const tabBtns = container.querySelectorAll('#result-tabs-bar .filter-btn');
    tabBtns.forEach((b) => {
      const bTab = b.getAttribute('data-tab');
      if (bTab === tabId || bTab === tabId.replace(/-/g, '_') || bTab === tabId.replace(/_/g, '-')) {
        b.classList.add('active');
      } else {
        b.classList.remove('active');
      }
    });

    uploadState.activeResultTab = tabId;

    // Hide all tab panels
    container.querySelectorAll('.result-tab-content').forEach((tc) => {
      tc.style.display = 'none';
    });

    // Find target content panel by ID (both underscore and hyphen) or data-tab-panel
    const normUnderscore = tabId.replace(/-/g, '_');
    const normHyphen = tabId.replace(/_/g, '-');
    const activeContent =
      container.querySelector(`#tab-content-${normUnderscore}`) ||
      container.querySelector(`#tab-content-${normHyphen}`) ||
      container.querySelector(`[data-tab-panel="${normUnderscore}"]`) ||
      container.querySelector(`[data-tab-panel="${normHyphen}"]`);

    if (activeContent) {
      activeContent.style.display = 'block';
    }

    if (normUnderscore === 'timeline_chart' || normHyphen === 'timeline-chart') {
      setTimeout(() => {
        renderTrajectoryPlot(timeline);
      }, 50);
    }
  }

  // Bind click handlers to tab buttons
  const tabBtns = container.querySelectorAll('#result-tabs-bar .filter-btn');
  tabBtns.forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const tabId = btn.getAttribute('data-tab');
      switchResultTab(tabId);
    });
  });

  // Expose switcher for external callers/tests
  window.switchResultTab = switchResultTab;

  // Initialize active tab state
  switchResultTab(uploadState.activeResultTab || 'active_windows');
}

function setupAnalysisPlayer(data) {
  const player = document.getElementById('analysis-main-player');
  const boundsText = document.getElementById('player-current-time-txt');
  const spinner = document.getElementById('analysis-player-spinner');
  const errOverlay = document.getElementById('analysis-player-error');
  const errMsg = document.getElementById('analysis-player-error-msg');
  const errDetail = document.getElementById('analysis-player-error-detail');

  if (!player) return;

  // Determine video playback URL:
  // 1. Explicit video_stream_url in summary if available
  // 2. Canonical analyzed stream endpoint /api/analyze/${upload_id}/video
  // 3. /api/videos/${video_id}/stream
  // 4. /api/uploads/${filename}/stream
  let streamUrl = '';
  if (data.video_stream_url) {
    streamUrl = data.video_stream_url;
  } else if (data.upload_id) {
    streamUrl = `/api/analyze/${encodeURIComponent(data.upload_id)}/video`;
  } else if (data.video_id) {
    streamUrl = `/api/videos/${encodeURIComponent(data.video_id)}/stream`;
  } else if (data.video_path) {
    const filename = data.video_path.split(/[\\/]/).pop();
    streamUrl = `/api/uploads/${encodeURIComponent(filename)}/stream`;
  } else if (data.video_name) {
    streamUrl = `/api/uploads/${encodeURIComponent(data.video_name)}/stream`;
  }

  const hideSpinner = () => {
    if (spinner) spinner.style.display = 'none';
  };
  const showSpinner = () => {
    if (spinner) spinner.style.display = 'flex';
  };

  showSpinner();
  if (errOverlay) errOverlay.style.display = 'none';

  player.onloadedmetadata = () => {
    console.log(`[VideoPlayer] Metadata loaded: duration=${player.duration}s, size=${player.videoWidth}x${player.videoHeight}`);
    if (boundsText && player.duration) {
      boundsText.textContent = `Current: ${player.currentTime.toFixed(1)}s / ${player.duration.toFixed(1)}s`;
    }
    hideSpinner();
  };

  player.onloadeddata = () => {
    console.log('[VideoPlayer] First video frame rendered successfully');
    hideSpinner();
  };

  player.oncanplay = () => {
    hideSpinner();
  };

  player.onwaiting = () => {
    showSpinner();
  };

  player.onplaying = () => {
    hideSpinner();
  };

  player.onerror = () => {
    hideSpinner();
    const err = player.error;
    let detailMsg = 'Video source could not be loaded.';
    if (err) {
      if (err.code === 1) detailMsg = 'Playback aborted by client.';
      else if (err.code === 2) detailMsg = 'Network transfer error while downloading stream.';
      else if (err.code === 3) detailMsg = 'Video decoding failed or codec unsupported.';
      else if (err.code === 4) detailMsg = 'Video file not found or inaccessible (HTTP 404).';
    }
    console.error('[VideoPlayer] Playback error:', err, streamUrl);
    if (errOverlay) {
      errOverlay.style.display = 'flex';
      if (errMsg) errMsg.textContent = 'Surveillance Video Unavailable';
      if (errDetail) errDetail.textContent = `${detailMsg} [${streamUrl}]`;
    }
  };

  player.ontimeupdate = () => {
    const current = player.currentTime || 0;
    const total = player.duration || data.duration_sec || 0;
    if (boundsText) {
      boundsText.textContent = `Current: ${current.toFixed(1)}s / ${total.toFixed(1)}s`;
    }

    // Synchronize timeline block highlights
    const track = document.getElementById('chronological-timeline-track');
    if (track) {
      const blocks = track.querySelectorAll('.timeline-segment-block');
      blocks.forEach((b) => {
        const s = parseFloat(b.getAttribute('data-start'));
        const e = parseFloat(b.getAttribute('data-end'));
        if (current >= s && current < e) {
          b.classList.add('playing');
        } else {
          b.classList.remove('playing');
        }
      });
    }
  };

  player.src = streamUrl;
  player.load();
}

function seekAnalysisPlayer(sec) {
  const player = document.getElementById('analysis-main-player');
  if (player) {
    player.currentTime = sec;
    player.play().catch((err) => {
      console.log('[VideoPlayer] Autoplay prevented or playback interrupted:', err);
    });
    showToast(`Seeking video player to ${sec.toFixed(1)}s`, 'info', 1500);
  }
}

function renderTrajectoryPlot(timeline) {
  const chartElem = document.getElementById('upload-plotly-trajectory');
  if (!chartElem || !window.Plotly || !timeline || timeline.length === 0) return;

  const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
  const textColor = isDark ? '#e2e8f0' : '#1e293b';
  const gridColor = isDark ? 'rgba(255, 255, 255, 0.08)' : 'rgba(0, 0, 0, 0.08)';

  const trace = {
    x: timeline.map((w) => w.start_sec),
    y: timeline.map((w) => w.activity_score),
    customdata: timeline.map((w) => ({
      windowIdx: w.window_idx,
      groupId: w.group_id,
      startSec: w.start_sec,
      endSec: w.end_sec,
      motionEnergy: w.motion_energy,
    })),
    mode: 'lines+markers',
    name: 'Activity Score',
    line: { color: '#06b6d4', width: 2 },
    marker: {
      color: timeline.map((w) => CLUSTER_COLORS[w.group_id % CLUSTER_COLORS.length]),
      size: 8,
      line: { color: '#ffffff', width: 1 },
    },
    hovertemplate:
      '<b>Window #%{customdata.windowIdx}</b> (%{customdata.startSec}s–%{customdata.endSec}s)<br>' +
      'Group: <b>Group %{customdata.groupId:02d}</b><br>' +
      'Activity Score: <b>%{y:.1f}%</b><br>' +
      'Motion Energy: %{customdata.motionEnergy:.2f}<br>' +
      '<i>Click point to seek video</i><extra></extra>',
  };

  const layout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    margin: { t: 25, r: 25, b: 45, l: 55 },
    font: { color: textColor, family: 'system-ui, sans-serif' },
    xaxis: {
      title: { text: 'Time in Footage (seconds)', font: { size: 11, color: textColor } },
      gridcolor: gridColor,
      zerolinecolor: gridColor,
    },
    yaxis: {
      title: { text: 'Activity Score (% rank)', font: { size: 11, color: textColor } },
      gridcolor: gridColor,
      zerolinecolor: gridColor,
      range: [0, 105],
    },
    autosize: true,
  };

  try {
    window.Plotly.newPlot(chartElem, [trace], layout, { responsive: true, displayModeBar: false });

    // Attach click-to-seek on plot points
    if (!chartElem._hasSeekListener) {
      chartElem._hasSeekListener = true;
      chartElem.on('plotly_click', (eventData) => {
        if (eventData && eventData.points && eventData.points.length > 0) {
          const pt = eventData.points[0];
          const seekSec = pt.customdata ? pt.customdata.startSec : pt.x;
          seekAnalysisPlayer(seekSec);
        }
      });
    }

    // Attach responsive resize listener
    if (!window._uploadPlotlyResizeAttached) {
      window._uploadPlotlyResizeAttached = true;
      window.addEventListener('resize', () => {
        const el = document.getElementById('upload-plotly-trajectory');
        if (el && window.Plotly && el.offsetParent !== null) {
          window.Plotly.Plots.resize(el);
        }
      });
    }
  } catch (err) {
    console.error('[UploadChart] Plotly render error:', err);
  }
}

