/**
 * web/js/pages/live.js
 * ====================
 * Stage 12.1, 12.2 & 12.2.1 – Live Surveillance Camera Management & Advanced Multi-Camera Simulation System
 *
 * Requirements:
 * - Fix Resume Button bug with dynamic state lookup and accurate UI toggling.
 * - Multi-source demo video system with distinct surveillance footage per camera.
 * - Global Demo Control Panel: Start All, Stop All, Pause All, Resume All, Reset Demo, Add Demo Camera.
 * - Independent playback speed controls (0.5x, 1x, 1.5x, 2x) per camera.
 * - Video source manager and source change modal restricted strictly to approved dataset videos.
 * - Grid layouts: 1-cam focus, 2-cam, 4-cam (2x2), 9-cam (3x3).
 * - Live HUD overlays: Pulsing SIMULATED LIVE badge, camera name, ID, sector, actual FPS, resolution, video source.
 * - Fullscreen video view modal.
 * - Non-flickering DOM updates during background telemetry polling.
 */

import { showToast } from '../app.js';

let liveState = {
  cameras: [],
  totalCameras: 0,
  onlineCameras: 0,
  offlineCameras: 0,
  gridLayout: 'grid-4', // 'grid-1' | 'grid-2' | 'grid-4' | 'grid-9'
  pollTimer: null,
  activeModalMode: null, // 'register' | 'edit' | 'demo' | 'change-source' | null
  editingCameraId: null,
  sourceTargetCameraId: null,
  isAssigningSource: false,
  forceStageRefresh: {},
  sampleVideos: [],
  availableSources: [],
  fullscreenCameraId: null,
  analyticsRunning: false,
  analyticsPollTimer: null,
  analyticsPreviewCameraId: null,
  analyticsPreviewType: 'annotated',
  selectedChartCameraId: 'all', // 'all' or specific camera ID
  chartWindowSeconds: 60,
  detailedModalCameraId: null,
  systemSummary: null,
  showAnomalyThresholds: true,
  correlationFilter: 'ALL',
  topologyData: null,
  correlationEvents: [],
  validationData: null,
  validationConfig: null,
  roiModalCameraId: null,
  roiDrawingPoints: [],
  roiSelectedType: 'MONITORED',
  roiSensitivity: 1.0,
  roiConfiguredList: [],
  roiPollerTimer: null,
  activeAnomalyEvents: [],
  allRecentAnomalyEvents: [],
  notifiedEventIds: new Set(),
  hasInitializedAlerts: false,
  soundEnabled: typeof localStorage !== 'undefined' ? localStorage.getItem('surveillance_alert_sound') !== 'false' : true,
  eventsDrawerOpen: false,
  eventsFilter: 'ALL',
};

export async function renderLivePage(container) {
  // Clear any existing poll timers
  if (liveState.pollTimer) {
    clearInterval(liveState.pollTimer);
    liveState.pollTimer = null;
  }
  if (liveState.analyticsPollTimer) {
    clearInterval(liveState.analyticsPollTimer);
    liveState.analyticsPollTimer = null;
  }
  if (liveState.roiPollerTimer) {
    clearInterval(liveState.roiPollerTimer);
    liveState.roiPollerTimer = null;
  }

  container.innerHTML = `
    <div class="page-header live-compact-header">
      <div>
        <h1 class="page-title">📹 Live CCTV Surveillance Grid</h1>
        <p class="page-caption">
          Real-time multi-camera monitoring and feed management.
        </p>
      </div>
      <div class="live-toolbar-container">
        <!-- Grid Layout Switcher -->
        <div class="layout-btn-group" id="layout-switchers" role="group" aria-label="Camera Grid Layout">
          <button class="layout-btn ${liveState.gridLayout === 'grid-1' ? 'active' : ''}" data-layout="grid-1" title="1 Camera Focus">
            <span>🔲</span> 1-Cam
          </button>
          <button class="layout-btn ${liveState.gridLayout === 'grid-2' ? 'active' : ''}" data-layout="grid-2" title="2 Cameras (1x2)">
            <span>◫</span> 2-Cam
          </button>
          <button class="layout-btn ${liveState.gridLayout === 'grid-4' ? 'active' : ''}" data-layout="grid-4" title="4 Cameras (2x2 Grid)">
            <span>⊞</span> 4-Cam
          </button>
          <button class="layout-btn ${liveState.gridLayout === 'grid-9' ? 'active' : ''}" data-layout="grid-9" title="9 Cameras (3x3 Grid)">
            <span>▦</span> 9-Cam
          </button>
        </div>

        <!-- Action Buttons -->
        <button id="btn-open-register-modal" class="btn-primary" title="Register Surveillance Camera">
          <span>➕</span>
          <span>Add Camera</span>
        </button>
        <button id="btn-active-alerts-counter" class="filter-btn btn-alert-counter" title="View Active Anomaly Events" style="display: inline-flex; align-items: center; gap: 0.35rem;">
          <span>⚠</span>
          <span id="lbl-active-alerts-count">0 ACTIVE</span>
        </button>
        <button id="btn-toggle-events-panel" class="filter-btn" title="Open Activity Events Panel" style="display: inline-flex; align-items: center; gap: 0.35rem;">
          <span>🛡️</span>
          <span>Events</span>
        </button>
        <button id="btn-sound-toggle" class="filter-btn" title="Toggle Alert Sound" style="padding: 0.35rem 0.6rem;">
          <span id="lbl-sound-icon">${liveState.soundEnabled ? '🔊' : '🔇'}</span>
        </button>
        <button id="btn-grid-fullscreen" class="filter-btn" title="Toggle Grid Fullscreen">
          <span>⛶</span>
          <span>Fullscreen</span>
        </button>
        <button id="btn-refresh-cameras" class="filter-btn" title="Refresh camera telemetry">
          <span>🔄</span>
          <span>Refresh</span>
        </button>
      </div>
    </div>

    <!-- Main Video Grid Section (Dominant Surveillance View) -->
    <section class="surveillance-grid-main">
      <span class="mono" id="grid-layout-label" style="display: none;">Layout: 4-Cam Grid (2x2)</span>
      <div id="cameras-grid-container" class="camera-grid ${liveState.gridLayout}">
        <div class="skeleton" style="height: 280px; border-radius: var(--radius-md);"></div>
        <div class="skeleton" style="height: 280px; border-radius: var(--radius-md);"></div>
      </div>
    </section>

    <!-- Collapsible Advanced Operations & Diagnostic Tools Drawer -->
    <details id="advanced-operator-drawer" class="advanced-tools-drawer">
      <summary class="advanced-tools-summary">
        <div class="advanced-summary-left">
          <span class="advanced-summary-icon">🛠️</span>
          <span class="advanced-summary-title">Advanced Diagnostics & System Operations</span>
          <span class="advanced-summary-tag">Telemetry, Calibration, Robustness & Anomaly Modules</span>
        </div>
        <span class="advanced-summary-chevron">▼</span>
      </summary>
      <div class="advanced-drawer-content">

        <!-- Top KPI Comparison Cards -->
        <section>
          <div class="kpi-summary-grid" id="live-kpi-grid">
        <div class="kpi-card">
          <div class="kpi-title">Registered Cameras</div>
          <div class="kpi-num" id="kpi-total-cameras">-</div>
          <div class="kpi-ci">Total CCTV & stream endpoints</div>
          <div class="kpi-subtext">Configured in SQLite camera registry</div>
        </div>
        <div class="kpi-card featured">
          <div class="kpi-title">Online / Streaming</div>
          <div class="kpi-num cyan" id="kpi-online-cameras">-</div>
          <div class="kpi-ci">Active live frame ingestion</div>
          <div class="kpi-subtext">Independent stream worker threads</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-title">Offline / Standby</div>
          <div class="kpi-num" style="color: var(--text-muted);" id="kpi-offline-cameras">-</div>
          <div class="kpi-ci">Standby or disconnected streams</div>
          <div class="kpi-subtext">Automatic reconnection with backoff</div>
        </div>
      </div>
    </section>

    <!-- Global Demo Operations Control Panel -->
    <section class="demo-control-panel">
      <div class="demo-panel-header">
        <div style="display: flex; align-items: center; gap: 0.6rem;">
          <span style="font-size: 1.2rem;">🎮</span>
          <div>
            <h3 style="font-size: 0.95rem; font-weight: 700; color: var(--text-primary); margin: 0;">
              Simulated CCTV Demo Operations
            </h3>
            <span style="font-size: 0.72rem; color: var(--text-muted);">
              Global controls operate exclusively on simulated camera workers (physical RTSP streams remain untouched).
            </span>
          </div>
        </div>

        <!-- Telemetry Summary -->
        <div class="demo-telemetry-strip">
          <div class="demo-telemetry-item">
            <span>Simulated:</span>
            <span class="demo-telemetry-num" id="demo-stat-total">0</span>
          </div>
          <div class="demo-telemetry-item">
            <span style="color: #10b981;">● Playing:</span>
            <span class="demo-telemetry-num" id="demo-stat-playing" style="color: #10b981;">0</span>
          </div>
          <div class="demo-telemetry-item">
            <span style="color: #f59e0b;">⏸️ Paused:</span>
            <span class="demo-telemetry-num" id="demo-stat-paused" style="color: #f59e0b;">0</span>
          </div>
          <div class="demo-telemetry-item">
            <span style="color: var(--text-muted);">⏹️ Standby:</span>
            <span class="demo-telemetry-num" id="demo-stat-stopped">0</span>
          </div>
        </div>
      </div>

      <!-- Action Buttons Strip -->
      <div class="demo-actions-strip">
        <button id="btn-quick-demo-cameras" class="filter-btn" style="color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.4);" title="1-Click Launch 4 Suggested Border Sector Cameras">
          <span>⚡</span> 4-Sector CCTV Setup
        </button>
        <button id="btn-global-start-all" class="filter-btn" style="color: #10b981; border-color: rgba(16, 185, 129, 0.4);" title="Start / connect all registered simulated cameras">
          <span>▶️</span> Start All
        </button>
        <button id="btn-global-pause-all" class="filter-btn" style="color: #f59e0b; border-color: rgba(245, 158, 11, 0.4);" title="Freeze all simulated cameras at current position">
          <span>⏸️</span> Pause All
        </button>
        <button id="btn-global-resume-all" class="filter-btn" style="color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.4);" title="Resume all paused simulated cameras">
          <span>⏯️</span> Resume All
        </button>
        <button id="btn-global-stop-all" class="filter-btn" style="color: #f97316; border-color: rgba(249, 115, 22, 0.4);" title="Safely stop all simulated cameras">
          <span>⏹️</span> Stop All
        </button>
        <button id="btn-global-reset-demo" class="filter-btn" title="Reset all simulated cameras to frame 0 and restart">
          <span>🔄</span> Reset Demo
        </button>
        <button id="btn-open-demo-modal" class="btn-primary" style="padding: 0.35rem 0.85rem; font-size: 0.78rem;" title="Add another simulated CCTV camera">
          <span>➕</span> Add Demo Camera
        </button>
      </div>
    </section>

    <!-- Real-Time Motion Analytics Control Strip -->
    <section class="demo-control-panel" id="motion-analytics-panel" style="margin-top: 1rem; border-color: rgba(6, 182, 212, 0.25);">
      <div class="demo-panel-header">
        <div style="display: flex; align-items: center; gap: 0.75rem;">
          <span style="font-size: 1.3rem;">⚡</span>
          <div>
            <div style="font-weight: 700; font-size: 0.92rem; color: var(--text-primary); display: flex; align-items: center; gap: 0.5rem;">
              <span>Real-Time Motion Detection Analytics</span>
              <span class="mono" id="analytics-global-badge" style="font-size: 0.68rem; padding: 0.12rem 0.45rem; border-radius: var(--radius-sm); background: rgba(100, 116, 139, 0.2); color: #94a3b8; border: 1px solid rgba(148, 163, 184, 0.3);">
                INACTIVE
              </span>
            </div>
            <span style="font-size: 0.72rem; color: var(--text-muted);">
              Unsupervised OpenCV frame-differencing at ~5 FPS (reusing worker frame cache, zero duplicate decodes).
            </span>
          </div>
        </div>

        <!-- Telemetry Summary -->
        <div class="demo-telemetry-strip">
          <div class="demo-telemetry-item">
            <span>Analyzed Feeds:</span>
            <span class="demo-telemetry-num" id="analytics-stat-active">0</span>
          </div>
          <div class="demo-telemetry-item">
            <span style="color: #f59e0b;">⚡ Motion Active:</span>
            <span class="demo-telemetry-num" id="analytics-stat-motion" style="color: #f59e0b;">0</span>
          </div>
          <div class="demo-telemetry-item">
            <span style="color: var(--color-cyan);">Rate:</span>
            <span class="demo-telemetry-num" id="analytics-stat-fps" style="color: var(--color-cyan);">0.0 fps</span>
          </div>
        </div>

        <!-- Action Buttons Strip -->
        <div class="demo-actions-strip">
          <button id="btn-start-analytics" class="btn-primary" style="padding: 0.35rem 0.85rem; font-size: 0.78rem;" title="Start real-time motion detection on all connected cameras">
            <span>▶️</span> Start Analytics
          </button>
          <button id="btn-stop-analytics" class="filter-btn" style="color: var(--color-danger); border-color: rgba(239, 68, 68, 0.4); padding: 0.35rem 0.85rem; font-size: 0.78rem;" title="Safely stop all analytics workers">
            <span>⏹️</span> Stop Analytics
          </button>
        </div>
      </div>

      <!-- System-wide Analytics Summary (Stage 12.3.2) -->
      <div class="system-analytics-grid" id="system-analytics-kpi-grid">
        <div class="system-kpi-card">
          <span class="system-kpi-label">Avg System Motion Energy</span>
          <div class="system-kpi-val">
            <span id="sys-kpi-avg-energy" style="color: var(--color-cyan);">0.0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">/ 100</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Active Movement Feeds</span>
          <div class="system-kpi-val">
            <span id="sys-kpi-active-cams" style="color: #f59e0b;">0</span>
            <span id="sys-kpi-total-cams" style="font-size: 0.72rem; color: var(--text-muted);">/ 0 active</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Highest Activity Camera</span>
          <div class="system-kpi-val" style="font-size: 0.92rem;">
            <span id="sys-kpi-highest-cam" style="color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">None</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Increasing Activity Trend</span>
          <div class="system-kpi-val">
            <span id="sys-kpi-increasing-cams" style="color: #10b981;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">feeds</span>
          </div>
        </div>
      </div>

      <!-- System-wide Adaptive Anomaly KPI Panel (Stage 12.3.3) -->
      <div class="system-analytics-grid" id="system-anomaly-kpi-grid" style="margin-top: 0.75rem; border-top: 1px solid var(--border-subtle); padding-top: 0.75rem;">
        <div class="system-kpi-card">
          <span class="system-kpi-label">Normal Feeds (|Z| &lt; 2)</span>
          <div class="system-kpi-val">
            <span id="sys-anom-kpi-normal" style="color: #10b981;">0 feeds</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Statistical Deviations (|Z| &ge; 2)</span>
          <div class="system-kpi-val">
            <span id="sys-anom-kpi-deviations" style="color: #06b6d4;">0 feeds</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Active Sustained Deviations</span>
          <div class="system-kpi-val">
            <span id="sys-anom-kpi-sustained" style="color: #f59e0b;">0 active</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Highest Deviation Camera</span>
          <div class="system-kpi-val" style="font-size: 0.92rem;">
            <span id="sys-anom-kpi-highest" style="color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">None</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Active Anomaly Events</span>
          <div class="system-kpi-val">
            <span id="sys-anom-kpi-events" style="color: #f97316;">0 unack</span>
          </div>
        </div>
      </div>
    </section>

    <!-- Temporal Activity Analysis Chart (Stage 12.3.2 & Stage 12.3.3) -->
    <section class="demo-control-panel" id="temporal-chart-panel" style="margin-top: 1rem; border-color: rgba(168, 85, 247, 0.25);">
      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.75rem;">
        <div style="display: flex; align-items: center; gap: 0.6rem;">
          <span style="font-size: 1.25rem;">📈</span>
          <div>
            <div style="font-weight: 700; font-size: 0.92rem; color: var(--text-primary);">
              Temporal Motion Energy Timeline
            </div>
            <span style="font-size: 0.72rem; color: var(--text-muted);">
              Rolling activity window with adaptive baseline median & normal range band (0–100 energy score).
            </span>
          </div>
        </div>

        <!-- Controls: Camera Selector & Window Selector & Reset -->
        <div style="display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap;">
          <div style="display: flex; align-items: center; gap: 0.35rem;">
            <label for="select-chart-camera" style="font-size: 0.72rem; color: var(--text-muted);">Feed:</label>
            <select id="select-chart-camera" class="form-input" style="padding: 0.2rem 0.5rem; font-size: 0.75rem; min-width: 150px; background: var(--bg-surface); color: var(--text-primary); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
              <option value="all">All Active Cameras</option>
            </select>
          </div>

          <div class="speed-pill-group" id="chart-window-pills">
            <button class="speed-pill chart-win-btn" data-window="15" title="15-second window">15s</button>
            <button class="speed-pill chart-win-btn" data-window="30" title="30-second window">30s</button>
            <button class="speed-pill chart-win-btn active" data-window="60" title="60-second window">60s</button>
          </div>

          <label style="font-size: 0.72rem; color: var(--text-muted); display: inline-flex; align-items: center; gap: 0.3rem; cursor: pointer; user-select: none;">
            <input type="checkbox" id="check-show-anomaly-thresholds" ${liveState.showAnomalyThresholds ? 'checked' : ''} style="cursor: pointer; accent-color: var(--color-cyan);">
            <span>Thresholds</span>
          </label>

          <button id="btn-chart-reset-history" class="filter-btn" style="padding: 0.25rem 0.6rem; font-size: 0.72rem; color: var(--text-muted);" title="Reset temporal activity history across all cameras">
            🔄 Reset History
          </button>
        </div>
      </div>

      <!-- Plotly Chart Container -->
      <div id="temporal-plotly-chart" style="width: 100%; height: 220px; border-radius: var(--radius-sm); overflow: hidden; background: #07090e; border: 1px solid var(--border-subtle);"></div>
    </section>

    <!-- Statistical Anomaly Event Management Panel (Stage 12.3.3) -->
    <section class="demo-control-panel" id="anomaly-events-panel" style="margin-top: 1rem; border-color: rgba(245, 158, 11, 0.25);">
      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.75rem;">
        <div style="display: flex; align-items: center; gap: 0.6rem;">
          <span style="font-size: 1.25rem;">⚠️</span>
          <div>
            <div style="font-weight: 700; font-size: 0.92rem; color: var(--text-primary); display: flex; align-items: center; gap: 0.5rem;">
              <span>Statistical Anomaly Event Management</span>
              <span class="mono" id="anomaly-events-count-badge" style="font-size: 0.68rem; padding: 0.12rem 0.45rem; border-radius: var(--radius-sm); background: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3);">
                0 Active
              </span>
            </div>
            <span style="font-size: 0.72rem; color: var(--text-muted);">
              Sustained statistical deviations (K &ge; 3 frames, |Z| &ge; 2.0). Disclaimer: Statistical anomaly &ne; confirmed security incident.
            </span>
          </div>
        </div>

        <div style="display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap;">
          <button id="btn-refresh-anomaly-events" class="filter-btn" style="padding: 0.25rem 0.6rem; font-size: 0.72rem;" title="Refresh event list">
            🔄 Refresh Events
          </button>
          <button id="btn-reset-simulated-baselines" class="filter-btn" style="padding: 0.25rem 0.6rem; font-size: 0.72rem; color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.4);" title="Reset adaptive baseline learning for all simulated cameras">
            🔄 Reset Simulated Baselines
          </button>
        </div>
      </div>

      <!-- Events List Container -->
      <div id="anomaly-events-list-container" class="anomaly-events-list">
        <div class="empty-events" style="padding: 1.25rem; text-align: center; color: var(--text-muted); font-size: 0.78rem; border: 1px dashed var(--border-subtle); border-radius: var(--radius-sm);">
          🛡️ No statistical anomalies detected. All feeds within baseline parameters.
        </div>
      </div>
    </section>

    <!-- Stage 12.3.4: Multi-Camera Spatial Correlation & Cross-Camera Activity Tracking Section -->
    <section class="correlation-section">
      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.85rem;">
        <div style="display: flex; align-items: center; gap: 0.5rem; font-weight: 700; font-size: 1.05rem;">
          <span>🌐</span>
          <span>Multi-Camera Spatial Correlation & Activity Tracking</span>
          <span class="seq-status-pill seq-completed" id="kpi-corr-active-pill">0 Sequences</span>
        </div>
        <div style="display: flex; gap: 0.5rem; align-items: center;">
          <button id="btn-configure-topology" class="filter-btn" style="padding: 0.35rem 0.75rem; font-size: 0.78rem;" title="Configure camera adjacency topology and travel time windows">
            ⚙️ Topology Config
          </button>
          <button id="btn-refresh-correlations" class="filter-btn" style="padding: 0.35rem 0.75rem; font-size: 0.78rem;" title="Refresh multi-camera correlation sequences">
            🔄 Refresh
          </button>
        </div>
      </div>

      <!-- Correlation Telemetry KPI Grid -->
      <div class="system-analytics-grid">
        <div class="system-kpi-card">
          <span class="system-kpi-label">Active Correlated Sequences</span>
          <div class="system-kpi-val">
            <span id="corr-kpi-active" style="color: #06b6d4;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">in progress</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Completed Multi-Hop Sequences</span>
          <div class="system-kpi-val">
            <span id="corr-kpi-completed" style="color: #10b981;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">validated</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">High Correlation Sequences</span>
          <div class="system-kpi-val">
            <span id="corr-kpi-high" style="color: #f97316;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">score ≥ 75</span>
          </div>
        </div>
        <div class="system-kpi-card">
          <span class="system-kpi-label">Top Correlated Path</span>
          <div class="system-kpi-val" style="font-size: 0.88rem;">
            <span id="corr-kpi-top-path" style="color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">None</span>
          </div>
        </div>
      </div>

      <!-- Interactive Camera Topology Map & Sequence Feeds Grid -->
      <div class="correlation-grid">
        <!-- Left: Camera Adjacency Topology Network -->
        <div class="topology-card">
          <div class="topology-header">
            <div class="topology-title">
              <span>🗺️</span>
              <span>Monitored Camera Adjacency Topology</span>
            </div>
            <span class="mono" style="font-size: 0.72rem; color: var(--color-cyan);" id="topology-edges-count">10 Sector Links</span>
          </div>
          <div class="topology-svg-container" id="topology-map-container">
            <!-- Dynamic SVG Network Rendered by JS -->
            <svg id="topology-network-svg" class="topology-svg" viewBox="0 0 540 280"></svg>
          </div>
          <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.72rem; color: var(--text-secondary); flex-wrap: wrap; gap: 0.5rem;">
            <div style="display: flex; gap: 0.75rem; align-items: center;">
              <span><span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#10b981;"></span> Monitored Node</span>
              <span><span style="display:inline-block; width:12px; height:2px; background:#06b6d4;"></span> Directed Link</span>
            </div>
            <span>Min/Max travel windows calibrated (2s – 45s)</span>
          </div>
        </div>

        <!-- Right: Correlated Activity Sequences -->
        <div class="sequences-card">
          <div class="sequences-header">
            <div class="sequences-title">
              <span>🛰️</span>
              <span>Cross-Camera Activity Sequences</span>
            </div>
            <div style="display: flex; gap: 0.35rem; align-items: center;">
              <select id="select-corr-filter" class="input-field" style="padding: 0.2rem 0.4rem; font-size: 0.72rem;">
                <option value="ALL">All States</option>
                <option value="POSSIBLE_SEQUENCE">Possible Sequences</option>
                <option value="COMPLETED_SEQUENCE">Completed Sequences</option>
                <option value="EXPIRED_SEQUENCE">Expired Sequences</option>
              </select>
            </div>
          </div>
          <div id="correlation-sequences-container" class="sequences-list">
            <div style="padding: 1.5rem; text-align: center; color: var(--text-muted); font-size: 0.78rem;">
              ⏳ Awaiting correlated motion sequences across camera topology...
            </div>
          </div>
        </div>
      </div>

      <!-- Scientific & Operational Disclaimer -->
      <div class="correlation-disclaimer">
        <span>🛡️</span>
        <div>
          <strong>Operational Notice:</strong> Multi-camera spatial correlation measures temporal sequencing, motion energy similarity, duration consistency, and statistical anomaly synergy across operator-defined topology sectors. <strong>Temporal correlation does NOT establish physical object identity or tracking without sensor fusion.</strong>
        </div>
      </div>
    </section>

    <!-- Stage 12.3.5: Correlation Validation, Calibration & Operational Reliability Section -->
    <section class="validation-section" id="section-correlation-validation">
      <div class="validation-header">
        <div class="validation-title">
          <span>🎯</span>
          <span>Correlation Validation & Operational Reliability</span>
          <span class="synthetic-pill">Controlled Synthetic Benchmark</span>
        </div>
        <div style="display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap;">
          <span id="validation-last-run-label" class="mono" style="font-size: 0.72rem; color: var(--text-muted);">
            Last Evaluation: Ready
          </span>
          <button id="btn-run-validation-suite" class="filter-btn" style="padding: 0.35rem 0.85rem; font-size: 0.78rem; background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.4);" title="Run 8-scenario controlled synthetic validation suite">
            ▶ Run Validation Suite
          </button>
          <button id="btn-refresh-validation" class="filter-btn" style="padding: 0.35rem 0.75rem; font-size: 0.78rem;" title="Refresh validation benchmark and diagnostics">
            🔄 Refresh
          </button>
        </div>
      </div>

      <!-- Prominent Synthetic Benchmark Disclaimer -->
      <div class="synthetic-disclaimer-banner">
        <span style="font-size: 1.1rem; line-height: 1;">🔬</span>
        <div>
          <strong>Scientific Validation Protocol:</strong> Validation evaluates algorithmic precision and temporal sequencing logic against 8 controlled synthetic scenarios. <strong>Synthetic benchmark results verify software correctness and do NOT represent real-world operational surveillance accuracy.</strong>
        </div>
      </div>

      <!-- Validation Metric KPIs (Precision, Recall, F1, FPR, Avg Delay, Completion Rate) -->
      <div class="validation-kpi-grid">
        <div class="validation-kpi-card">
          <span class="validation-kpi-label">Precision</span>
          <div class="validation-kpi-value" id="val-kpi-precision" style="color: #10b981;">100.0%</div>
          <span class="validation-kpi-subtext" id="val-sub-precision">TP / (TP + FP)</span>
        </div>
        <div class="validation-kpi-card">
          <span class="validation-kpi-label">Recall (Sensitivity)</span>
          <div class="validation-kpi-value" id="val-kpi-recall" style="color: #10b981;">100.0%</div>
          <span class="validation-kpi-subtext" id="val-sub-recall">TP / (TP + FN)</span>
        </div>
        <div class="validation-kpi-card">
          <span class="validation-kpi-label">F1-Score</span>
          <div class="validation-kpi-value" id="val-kpi-f1" style="color: #06b6d4;">1.000</div>
          <span class="validation-kpi-subtext">Harmonic Mean</span>
        </div>
        <div class="validation-kpi-card">
          <span class="validation-kpi-label">False Positive Rate</span>
          <div class="validation-kpi-value" id="val-kpi-fpr" style="color: #06b6d4;">0.0%</div>
          <span class="validation-kpi-subtext" id="val-sub-fpr">FP / (FP + TN)</span>
        </div>
        <div class="validation-kpi-card">
          <span class="validation-kpi-label">Avg Detection Delay</span>
          <div class="validation-kpi-value" id="val-kpi-delay" style="color: #f59e0b;">20.0s</div>
          <span class="validation-kpi-subtext">Sequential transit</span>
        </div>
        <div class="validation-kpi-card">
          <span class="validation-kpi-label">Completion Rate</span>
          <div class="validation-kpi-value" id="val-kpi-completion" style="color: #10b981;">100.0%</div>
          <span class="validation-kpi-subtext">Full topology traversal</span>
        </div>
      </div>

      <!-- 2-Column Section: Confusion Matrix & Diagnostic Inspector -->
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem;">
        <!-- Left: 2x2 Confusion Matrix -->
        <div class="confusion-matrix-wrapper">
          <div style="font-size: 0.82rem; font-weight: 700; color: var(--text-secondary); display: flex; align-items: center; justify-content: space-between;">
            <span>📊 2×2 Validation Confusion Matrix</span>
            <span class="mono" style="font-size: 0.7rem; color: var(--text-muted);" id="cm-total-evaluations">8 Synthetic Scenarios</span>
          </div>
          <table class="confusion-matrix-table" aria-label="Confusion matrix for correlation validation">
            <thead>
              <tr>
                <th style="width: 25%;"></th>
                <th style="width: 37.5%; color: #10b981;">Predicted Correlation</th>
                <th style="width: 37.5%; color: #06b6d4;">Predicted No Correlation</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th style="color: #10b981;">Actual Positive</th>
                <td class="cm-cell cm-cell-tp" id="cm-cell-tp">
                  <div class="cm-cell-title" style="color: #10b981;">True Positive (TP)</div>
                  <div class="cm-cell-count" id="cm-count-tp" style="color: #10b981;">1</div>
                  <div class="cm-cell-desc" id="cm-desc-tp">Sequential transit verified (100%)</div>
                </td>
                <td class="cm-cell cm-cell-fn" id="cm-cell-fn">
                  <div class="cm-cell-title" style="color: #f97316;">False Negative (FN)</div>
                  <div class="cm-cell-count" id="cm-count-fn" style="color: #f97316;">0</div>
                  <div class="cm-cell-desc" id="cm-desc-fn">Missed valid transit (0.0%)</div>
                </td>
              </tr>
              <tr>
                <th style="color: #06b6d4;">Actual Negative</th>
                <td class="cm-cell cm-cell-fp" id="cm-cell-fp">
                  <div class="cm-cell-title" style="color: #f59e0b;">False Positive (FP)</div>
                  <div class="cm-cell-count" id="cm-count-fp" style="color: #f59e0b;">0</div>
                  <div class="cm-cell-desc" id="cm-desc-fp">Spurious association (0.0%)</div>
                </td>
                <td class="cm-cell cm-cell-tn" id="cm-cell-tn">
                  <div class="cm-cell-title" style="color: #06b6d4;">True Negative (TN)</div>
                  <div class="cm-cell-count" id="cm-count-tn" style="color: #06b6d4;">7</div>
                  <div class="cm-cell-desc" id="cm-desc-tn">Spurious transit rejected (100%)</div>
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- Right: False Correlation Diagnostics & Root Causes -->
        <div class="diagnostics-panel">
          <div style="font-size: 0.82rem; font-weight: 700; color: var(--text-secondary); display: flex; align-items: center; justify-content: space-between;">
            <span>🔍 Rejection Diagnostics & Cause Analysis</span>
            <span class="mono" style="font-size: 0.7rem; color: var(--text-muted);" id="diagnostics-count-badge">8 Diagnostic Rules</span>
          </div>
          <div class="diagnostics-codes-grid">
            <div class="diagnostic-card">
              <span class="diag-code-badge diag-code-simultaneous">SIMULTANEOUS_ACTIVITY</span>
              <span style="font-size: 0.72rem; color: var(--text-secondary);">Simultaneous co-occurring events reject sequential transit hypothesis (Δt &lt; min travel time).</span>
            </div>
            <div class="diagnostic-card">
              <span class="diag-code-badge diag-code-mismatch">TEMPORAL_MISMATCH</span>
              <span style="font-size: 0.72rem; color: var(--text-secondary);">Activity delta exceeds expected sector travel window (Δt &gt; max window).</span>
            </div>
            <div class="diagnostic-card">
              <span class="diag-code-badge diag-code-mismatch">WEAK_TOPOLOGY</span>
              <span style="font-size: 0.72rem; color: var(--text-secondary);">No directed adjacency or topology relationship confidence below threshold.</span>
            </div>
            <div class="diagnostic-card">
              <span class="diag-code-badge diag-code-energy">ENERGY_MISMATCH</span>
              <span style="font-size: 0.72rem; color: var(--text-secondary);">Disparate motion signatures or contradictory activity profiles between sectors.</span>
            </div>
          </div>
          <div style="display: flex; gap: 0.5rem; align-items: center; margin-top: 0.25rem;">
            <select id="diag-select-src" class="input-field" style="padding: 0.3rem 0.5rem; font-size: 0.75rem; width: 140px;">
              <option value="">Source Camera...</option>
            </select>
            <span style="color: var(--text-muted); font-size: 0.8rem;">➔</span>
            <select id="diag-select-tgt" class="input-field" style="padding: 0.3rem 0.5rem; font-size: 0.75rem; width: 140px;">
              <option value="">Target Camera...</option>
            </select>
            <button id="btn-inspect-pair-diag" class="filter-btn" style="padding: 0.3rem 0.65rem; font-size: 0.75rem;">
              Inspect
            </button>
          </div>
          <div id="diag-inspection-result" style="font-size: 0.72rem; color: var(--text-muted); padding: 0.4rem 0.6rem; background: rgba(15, 23, 42, 0.7); border-radius: 4px; border: 1px dashed var(--border-subtle); display: none;">
          </div>
        </div>
      </div>

      <!-- Controlled Synthetic Scenarios Results Table -->
      <div style="display: flex; flex-direction: column; gap: 0.5rem;">
        <div style="font-size: 0.82rem; font-weight: 700; color: var(--text-secondary); display: flex; justify-content: space-between; align-items: center;">
          <span>📋 8 Synthetic Benchmark Scenarios</span>
          <span class="mono" style="font-size: 0.7rem; color: #10b981;" id="scenarios-pass-ratio">8 / 8 Passed</span>
        </div>
        <div class="scenario-table-container">
          <table class="scenario-table" id="validation-scenarios-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Scenario Name</th>
                <th>Pattern / Injection</th>
                <th>Expected</th>
                <th>Actual</th>
                <th>Delay</th>
                <th>Diagnostic Explanation</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody id="validation-scenarios-body">
              <!-- Dynamically populated -->
            </tbody>
          </table>
        </div>
      </div>

      <!-- Calibration Configuration Management Form -->
      <div class="calibration-container">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
          <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 0.9rem;">⚙️</span>
            <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-primary);">Correlation Calibration Configuration</span>
            <span class="mono" style="font-size: 0.7rem; color: var(--text-muted);" id="calib-version-badge">Version 1.0</span>
          </div>
          <span style="font-size: 0.72rem; color: var(--text-muted);">
            Parameters adjust spatial-temporal matching sensitivity and sequence tracking boundaries.
          </span>
        </div>

        <form id="calibration-form" class="calibration-grid">
          <!-- Param 1: Temporal Matching Window -->
          <div class="calibration-param-card">
            <div class="calibration-param-header">
              <span class="calibration-param-name">Temporal Matching Window</span>
              <span class="calibration-param-val" id="val-cfg-tmw-display">30.0s</span>
            </div>
            <div class="calibration-input-row">
              <input type="range" class="calibration-range" id="cfg-tmw-range" min="5" max="120" step="1" value="30">
              <input type="number" class="calibration-number" id="cfg-tmw-num" min="5" max="120" step="1" value="30">
            </div>
            <span class="calibration-param-desc">Maximum elapsed window (seconds) to consider sequential activities across adjacent sectors.</span>
          </div>

          <!-- Param 2: Expected Min Travel Time -->
          <div class="calibration-param-card">
            <div class="calibration-param-header">
              <span class="calibration-param-name">Expected Min Travel Time</span>
              <span class="calibration-param-val" id="val-cfg-mintt-display">2.0s</span>
            </div>
            <div class="calibration-input-row">
              <input type="range" class="calibration-range" id="cfg-mintt-range" min="0" max="120" step="1" value="2">
              <input type="number" class="calibration-number" id="cfg-mintt-num" min="0" max="120" step="1" value="2">
            </div>
            <span class="calibration-param-desc">Minimum travel threshold. Activity arriving faster is rejected as simultaneous co-occurrence.</span>
          </div>

          <!-- Param 3: Expected Max Travel Time -->
          <div class="calibration-param-card">
            <div class="calibration-param-header">
              <span class="calibration-param-name">Expected Max Travel Time</span>
              <span class="calibration-param-val" id="val-cfg-maxtt-display">30.0s</span>
            </div>
            <div class="calibration-input-row">
              <input type="range" class="calibration-range" id="cfg-maxtt-range" min="5" max="300" step="5" value="30">
              <input type="number" class="calibration-number" id="cfg-maxtt-num" min="5" max="300" step="5" value="30">
            </div>
            <span class="calibration-param-desc">Maximum allowable travel window between sectors before association expires.</span>
          </div>

          <!-- Param 4: Correlation Confidence Threshold -->
          <div class="calibration-param-card">
            <div class="calibration-param-header">
              <span class="calibration-param-name">Confidence Threshold</span>
              <span class="calibration-param-val" id="val-cfg-cct-display">50.0%</span>
            </div>
            <div class="calibration-input-row">
              <input type="range" class="calibration-range" id="cfg-cct-range" min="10" max="95" step="5" value="50">
              <input type="number" class="calibration-number" id="cfg-cct-num" min="10" max="95" step="5" value="50">
            </div>
            <span class="calibration-param-desc">Minimum required score (0-100) combining topology weight, energy similarity, and time delta.</span>
          </div>

          <!-- Param 5: Min Sequence Length -->
          <div class="calibration-param-card">
            <div class="calibration-param-header">
              <span class="calibration-param-name">Min Sequence Length</span>
              <span class="calibration-param-val" id="val-cfg-msl-display">2 hops</span>
            </div>
            <div class="calibration-input-row">
              <input type="range" class="calibration-range" id="cfg-msl-range" min="1" max="5" step="1" value="2">
              <input type="number" class="calibration-number" id="cfg-msl-num" min="1" max="5" step="1" value="2">
            </div>
            <span class="calibration-param-desc">Minimum camera hops required to promote an activity chain to a validated sequence.</span>
          </div>

          <!-- Param 6: Sequence Expiration Timeout -->
          <div class="calibration-param-card">
            <div class="calibration-param-header">
              <span class="calibration-param-name">Sequence Expiration Timeout</span>
              <span class="calibration-param-val" id="val-cfg-set-display">60.0s</span>
            </div>
            <div class="calibration-input-row">
              <input type="range" class="calibration-range" id="cfg-set-range" min="15" max="300" step="5" value="60">
              <input type="number" class="calibration-number" id="cfg-set-num" min="15" max="300" step="5" value="60">
            </div>
            <span class="calibration-param-desc">Inactivity timeout after which pending cross-camera tracking chains expire.</span>
          </div>

          <!-- Param 7: Duplicate Suppression Window -->
          <div class="calibration-param-card">
            <div class="calibration-param-header">
              <span class="calibration-param-name">Duplicate Suppression Window</span>
              <span class="calibration-param-val" id="val-cfg-dsw-display">10.0s</span>
            </div>
            <div class="calibration-input-row">
              <input type="range" class="calibration-range" id="cfg-dsw-range" min="5" max="60" step="1" value="10">
              <input type="number" class="calibration-number" id="cfg-dsw-num" min="5" max="60" step="1" value="10">
            </div>
            <span class="calibration-param-desc">Deduplication window suppressing identical multi-camera sequence re-triggers.</span>
          </div>
        </form>

        <div class="calibration-actions-row">
          <span style="font-size: 0.72rem; color: var(--text-muted); margin-right: auto;" id="calib-updated-at-label">
            Last Saved: Default Configuration
          </span>
          <button id="btn-reset-calibration" type="button" class="filter-btn" style="padding: 0.4rem 0.85rem; font-size: 0.78rem;" title="Reset calibration to factory defaults">
            ↺ Reset Defaults
          </button>
          <button id="btn-save-calibration" type="button" class="filter-btn" style="padding: 0.4rem 1rem; font-size: 0.78rem; background: rgba(6, 182, 212, 0.2); color: #06b6d4; border: 1px solid rgba(6, 182, 212, 0.4);" title="Save and apply calibration settings">
            💾 Save Calibration
          </button>
        </div>
      </div>
    </section>

    <!-- Stage 12.3.6: Environmental Robustness & Operational Reliability Section -->
    <section class="robustness-section" id="section-environmental-robustness">
      <div class="robustness-header">
        <div class="robustness-title">
          <span>🛡️</span>
          <span>Environmental Robustness & Operational Reliability</span>
          <span class="synthetic-pill" style="background: rgba(16, 185, 129, 0.15); color: #10b981; border-color: rgba(16, 185, 129, 0.35);">Stage 12.3.6 Multi-Scenario Evaluation</span>
        </div>
        <div style="display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap;">
          <span id="robustness-last-run-label" class="mono" style="font-size: 0.72rem; color: var(--text-muted);">
            Last Evaluation: Ready
          </span>
          <select id="robustness-intensity-select" class="filter-btn" style="padding: 0.35rem 0.65rem; font-size: 0.76rem; background: var(--bg-card); color: var(--text-primary);">
            <option value="0.3">Subtle (30%)</option>
            <option value="0.5" selected>Balanced (50%)</option>
            <option value="0.8">Severe (80%)</option>
          </select>
          <button id="btn-run-robustness-suite" class="filter-btn" style="padding: 0.35rem 0.85rem; font-size: 0.78rem; background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.4);" title="Run 10-scenario environmental robustness evaluation suite">
            ▶ Run Robustness Evaluation
          </button>
          <button id="btn-refresh-robustness" class="filter-btn" style="padding: 0.35rem 0.75rem; font-size: 0.78rem;" title="Refresh environmental robustness telemetry and camera health">
            🔄 Refresh
          </button>
        </div>
      </div>

      <!-- Prominent Synthetic Disclaimer Notice -->
      <div class="synthetic-disclaimer-banner" style="background: rgba(6, 182, 212, 0.08); border-color: rgba(6, 182, 212, 0.3);">
        <span style="font-size: 1.1rem; line-height: 1;">🌐</span>
        <div>
          <strong style="color: #06b6d4;">Controlled Environmental Perturbation Protocol:</strong> Evaluates pipeline stability across 10 controlled synthetic scenarios (lighting shifts, vibration, rain simulation, frame drop, compression). <strong>Synthetic perturbation metrics measure algorithmic resilience and do NOT represent real-world meteorological or operational surveillance accuracy.</strong>
        </div>
      </div>

      <!-- 10 KPI Summary Cards -->
      <div class="robustness-kpi-grid">
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">Suite Score</span>
          <div class="robustness-kpi-value" id="rob-kpi-score" style="color: #10b981;">99.2</div>
          <span class="robustness-kpi-subtext">100 - Penalties</span>
        </div>
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">Passed Scenarios</span>
          <div class="robustness-kpi-value" id="rob-kpi-passed" style="color: #10b981;">10 / 10</div>
          <span class="robustness-kpi-subtext">All Operational</span>
        </div>
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">False Motion Rate</span>
          <div class="robustness-kpi-value" id="rob-kpi-fmr" style="color: #06b6d4;">2.5%</div>
          <span class="robustness-kpi-subtext">Avg Spurious Triggers</span>
        </div>
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">False Anomaly Rate</span>
          <div class="robustness-kpi-value" id="rob-kpi-far" style="color: #06b6d4;">0.0%</div>
          <span class="robustness-kpi-subtext">Spurious Statistical Flags</span>
        </div>
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">Avg Recovery Time</span>
          <div class="robustness-kpi-value" id="rob-kpi-recovery" style="color: #f59e0b;">0.12s</div>
          <span class="robustness-kpi-subtext">Baseline Re-Stabilization</span>
        </div>
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">Processing Latency</span>
          <div class="robustness-kpi-value" id="rob-kpi-latency" style="color: #10b981;">2.8ms</div>
          <span class="robustness-kpi-subtext">Per Frame (&lt;60ms target)</span>
        </div>
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">Healthy Feeds</span>
          <div class="robustness-kpi-value" id="rob-kpi-health-pct" style="color: #10b981;">100.0%</div>
          <span class="robustness-kpi-subtext" id="rob-kpi-health-counts">9 / 9 Healthy</span>
        </div>
        <div class="robustness-kpi-card">
          <span class="robustness-kpi-label">Simulated Grid</span>
          <div class="robustness-kpi-value" id="rob-kpi-cams" style="color: #06b6d4;">9 Feeds</div>
          <span class="robustness-kpi-subtext">Zero Hardware Lock</span>
        </div>
      </div>

      <!-- 10-Scenario Performance Table -->
      <div style="display: flex; flex-direction: column; gap: 0.6rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
          <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-primary);">📋 Environmental Scenario Evaluation (10 Synthetic Conditions)</span>
          <span class="mono" style="font-size: 0.7rem; color: var(--text-muted);" id="rob-scenario-count-label">10 Scenarios Evaluated</span>
        </div>
        <div class="scenario-table-container">
          <table class="scenario-table" id="robustness-scenario-table" aria-label="Environmental scenario robustness comparison">
            <thead>
              <tr>
                <th>Scenario Name</th>
                <th>Category</th>
                <th>Status</th>
                <th>False Motion Rate</th>
                <th>False Anomaly Rate</th>
                <th>Baseline Deviation</th>
                <th>Recovery Time</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody id="robustness-scenario-tbody">
              <!-- Dynamically populated -->
            </tbody>
          </table>
        </div>
      </div>

      <!-- Standardized Camera Health & Diagnostic Inspector -->
      <div style="display: flex; flex-direction: column; gap: 0.6rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
          <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-primary);">🩺 Standardized Camera Health & Diagnostic Telemetry</span>
          <div style="display: flex; gap: 0.4rem; align-items: center; font-size: 0.72rem; color: var(--text-muted);">
            <span class="health-pill health-pill-healthy" style="font-size: 0.62rem; padding: 0.1rem 0.4rem;">Healthy</span>
            <span class="health-pill health-pill-degraded" style="font-size: 0.62rem; padding: 0.1rem 0.4rem;">Degraded</span>
            <span class="health-pill health-pill-stalled" style="font-size: 0.62rem; padding: 0.1rem 0.4rem;">Stalled</span>
            <span class="health-pill health-pill-reconnecting" style="font-size: 0.62rem; padding: 0.1rem 0.4rem;">Reconnecting</span>
            <span class="health-pill health-pill-disconnected" style="font-size: 0.62rem; padding: 0.1rem 0.4rem;">Disconnected</span>
          </div>
        </div>
        <div class="camera-health-grid" id="camera-health-grid">
          <!-- Dynamically populated 9 cards -->
        </div>
      </div>

      <!-- Baseline Recovery Analysis Breakdown -->
      <div style="display: flex; flex-direction: column; gap: 0.6rem;">
        <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-primary);">⏱️ Adaptive Baseline Recovery Kinetics</span>
        <div class="recovery-container" id="recovery-breakdown-container">
          <!-- Dynamically populated cards -->
        </div>
      </div>
    </section>

    <!-- Stage 12.3.8: ROI-Aware Anomaly Intelligence & Spatial Event Localization Section -->
    <section class="roi-anomaly-section" id="section-roi-anomalies">
      <div class="roi-anomaly-header">
        <div class="roi-anomaly-title">
          <span>🎯</span>
          <span>ROI-Aware Anomaly Intelligence & Spatial Event Localization</span>
          <span class="synthetic-pill" style="background: rgba(6, 182, 212, 0.15); color: #06b6d4; border-color: rgba(6, 182, 212, 0.35);">
            Stage 12.3.8 Adaptive Spatial Engine
          </span>
        </div>
        <div style="display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap;">
          <button id="btn-run-roi-val-suite" class="btn-primary" style="padding: 0.35rem 0.85rem; font-size: 0.78rem;" title="Execute the 10 controlled synthetic validation scenarios">
            <span>🧪</span> Run 10-Scenario Synthetic Validation
          </button>
          <button id="btn-refresh-roi-anomalies" class="filter-btn" style="padding: 0.35rem 0.75rem; font-size: 0.78rem;" title="Refresh ROI anomaly telemetry">
            <span>🔄</span> Refresh
          </button>
        </div>
      </div>

      <!-- 8 KPI Cards -->
      <div class="roi-anom-kpi-grid" id="roi-anom-kpis">
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Monitored ROIs</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-monitored" style="color: #10b981;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">active</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="roi-sub-excluded">0 excluded zones</span>
        </div>
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Active Motion Feeds</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-active" style="color: #06b6d4;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">/ 9</span>
          </div>
          <span class="roi-anom-kpi-subtext">Real-time telemetry</span>
        </div>
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Active Anomalies</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-anomalies" style="color: #f59e0b;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">zones</span>
          </div>
          <span class="roi-anom-kpi-subtext">Sustained deviations</span>
        </div>
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Recovered Events</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-recovered" style="color: #10b981;">0</span>
          </div>
          <span class="roi-anom-kpi-subtext">Normal kinetic return</span>
        </div>
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">High Priority Dev.</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-highpri" style="color: #f97316;">0</span>
          </div>
          <span class="roi-anom-kpi-subtext">Critical sector activity</span>
        </div>
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Avg ROI Energy</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-energy" style="color: var(--color-cyan);">0.0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">/ 100</span>
          </div>
          <span class="roi-anom-kpi-subtext">Spatial motion index</span>
        </div>
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Baselines Ready</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-baselines" style="color: #10b981;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">ready</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="roi-sub-learning">0 learning</span>
        </div>
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">ROI Sequences</span>
          <div class="roi-anom-kpi-val">
            <span id="roi-kpi-sequences" style="color: #06b6d4;">0</span>
          </div>
          <span class="roi-anom-kpi-subtext">Multi-camera handovers</span>
        </div>
      </div>

      <!-- Synthetic Validation Benchmark Results Banner -->
      <div id="roi-val-suite-banner" class="synthetic-disclaimer-banner" style="display: none;">
        <span style="font-size: 1.1rem;">🧪</span>
        <div style="flex: 1;">
          <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
            <strong id="roi-val-banner-title">Synthetic ROI Validation Suite: 10/10 Passed</strong>
            <span id="roi-val-banner-metrics" class="mono" style="font-size: 0.74rem; color: #10b981;">
              Precision: 100% • Recall: 100% • Suppression: 100%
            </span>
          </div>
          <div id="roi-val-banner-desc" style="font-size: 0.72rem; color: var(--text-secondary); margin-top: 0.25rem;">
            Synthetic benchmarks verify mathematical and temporal algorithms against controlled reference stimuli. Does NOT represent field surveillance operational performance.
          </div>
        </div>
      </div>

      <!-- 2-Column Responsive Layout -->
      <div class="roi-anom-content-grid">
        <!-- Left Column: Per-Camera ROI Baseline & Deviation Inspector -->
        <div style="display: flex; flex-direction: column; gap: 0.75rem;">
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-primary); display: flex; align-items: center; gap: 0.4rem;">
              <span>📊</span> Per-Camera ROI Anomaly & Deviation Meters
            </span>
            <span style="font-size: 0.72rem; color: var(--text-muted);" class="mono">
              Robust Z = (x - Median) / (1.4826 · MAD)
            </span>
          </div>
          <div id="roi-camera-anom-grid" style="display: flex; flex-direction: column; gap: 0.75rem; max-height: 480px; overflow-y: auto;">
            <div style="text-align: center; color: var(--text-muted); font-size: 0.75rem; padding: 2rem;">Loading ROI baselines...</div>
          </div>
        </div>

        <!-- Right Column: Persistent ROI Anomaly Event Log -->
        <div style="display: flex; flex-direction: column; gap: 0.75rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
            <span style="font-size: 0.85rem; font-weight: 700; color: var(--text-primary); display: flex; align-items: center; gap: 0.4rem;">
              <span>🚨</span> Spatial Anomaly Event History
            </span>
            <div class="roi-event-filter-strip" id="roi-event-filter-strip">
              <button class="roi-event-filter-pill active" data-filter="ALL">All</button>
              <button class="roi-event-filter-pill" data-filter="ACTIVE">Active</button>
              <button class="roi-event-filter-pill" data-filter="RECOVERED">Recovered</button>
              <button class="roi-event-filter-pill" data-filter="ACKNOWLEDGED">Acked</button>
              <button class="roi-event-filter-pill" data-filter="HIGH_PRIORITY">High Priority</button>
            </div>
          </div>

          <div class="roi-event-table-container">
            <table class="roi-event-table" aria-label="ROI Anomaly Event Stream">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Camera</th>
                  <th>Region / Type</th>
                  <th>Peak</th>
                  <th>Robust Z</th>
                  <th>Status</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody id="roi-events-tbody">
                <tr>
                  <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 2rem;">No ROI anomaly events recorded yet.</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- Stage 12.3.9: System Performance & Operational Health Diagnostics Section -->
    <section class="system-health-section" id="section-system-health">
      <div class="roi-anomaly-header">
        <div class="roi-anomaly-title">
          <span>⚡</span>
          <span>System Performance & Operational Health</span>
          <span class="synthetic-pill" style="background: rgba(16, 185, 129, 0.15); color: #10b981; border-color: rgba(16, 185, 129, 0.35);">
            Stage 12.3.9 Reliability Engine
          </span>
        </div>
        <div style="display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap;">
          <button id="btn-refresh-diagnostics" class="filter-btn" style="padding: 0.35rem 0.75rem; font-size: 0.78rem;" title="Refresh operational performance telemetry">
            <span>🔄</span> Refresh Diagnostics
          </button>
        </div>
      </div>

      <!-- 6 System Health KPI Cards -->
      <div class="system-health-grid" id="system-health-kpis">
        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Active Surveillance Feeds</span>
          <div class="roi-anom-kpi-val">
            <span id="diag-active-cameras" style="color: #10b981;">0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">/ <span id="diag-total-cameras">9</span> online</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="diag-healthy-subtext">9 healthy ingestion workers</span>
        </div>

        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Total Processing Rate</span>
          <div class="roi-anom-kpi-val">
            <span id="diag-total-fps" style="color: #06b6d4;">0.0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">FPS aggregate</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="diag-fps-subtext">Target 5.0 FPS / camera</span>
        </div>

        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Pipeline Latency</span>
          <div class="roi-anom-kpi-val">
            <span id="diag-avg-latency" style="color: #10b981;">0.0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">ms avg</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="diag-p95-subtext">P95: 0.0 ms</span>
        </div>

        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Host CPU Load</span>
          <div class="roi-anom-kpi-val">
            <span id="diag-cpu-pct" style="color: #06b6d4;">0.0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">% utilization</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="diag-cpu-subtext">Multi-core optimized</span>
        </div>

        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Process Memory</span>
          <div class="roi-anom-kpi-val">
            <span id="diag-mem-mb" style="color: #f59e0b;">0.0</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">MB RSS</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="diag-mem-subtext">Zero-copy frame cache</span>
        </div>

        <div class="roi-anom-kpi-card">
          <span class="roi-anom-kpi-label">Database Status</span>
          <div class="roi-anom-kpi-val">
            <span id="diag-db-mode" style="color: #10b981; font-size: 1.05rem;">WAL Active</span>
          </div>
          <span class="roi-anom-kpi-subtext" id="diag-db-subtext">5000ms busy timeout</span>
        </div>
      </div>

      <!-- Granular End-to-End Pipeline Latency Distribution Bar -->
      <div style="background: var(--bg-card); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); padding: 0.85rem; display: flex; flex-direction: column; gap: 0.6rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.78rem; font-weight: 700; color: var(--text-primary);">
          <span>⏱️ End-to-End Pipeline Latency Breakdown</span>
          <span style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono);" id="diag-dropped-frames">Dropped Frames: 0</span>
        </div>
        <div class="latency-breakdown-bar" id="latency-meter-bar">
          <div id="bar-ingest" style="width: 30%; background: #06b6d4;" title="Ingestion & Decode"></div>
          <div id="bar-diff" style="width: 25%; background: #10b981;" title="OpenCV Differencing"></div>
          <div id="bar-roi" style="width: 15%; background: #0ea5e9;" title="Spatial ROI Masking"></div>
          <div id="bar-base" style="width: 15%; background: #f59e0b;" title="Adaptive Baseline"></div>
          <div id="bar-anom" style="width: 10%; background: #f97316;" title="Robust Anomaly Scoring"></div>
          <div id="bar-event" style="width: 5%; background: #84cc16;" title="Event Persistence"></div>
        </div>
        <div style="display: flex; flex-wrap: wrap; gap: 0.8rem; font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono);">
          <span><span style="color: #06b6d4;">■</span> Ingest: <strong id="lbl-ingest">0.0ms</strong></span>
          <span><span style="color: #10b981;">■</span> Differencing: <strong id="lbl-diff">0.0ms</strong></span>
          <span><span style="color: #0ea5e9;">■</span> Spatial Masking: <strong id="lbl-roi">0.0ms</strong></span>
          <span><span style="color: #f59e0b;">■</span> Baseline: <strong id="lbl-base">0.0ms</strong></span>
          <span><span style="color: #f97316;">■</span> Anomaly: <strong id="lbl-anom">0.0ms</strong></span>
          <span><span style="color: #84cc16;">■</span> Events: <strong id="lbl-event">0.0ms</strong></span>
        </div>
      </div>
    </section>

      </div> <!-- .advanced-drawer-content -->
    </details> <!-- #advanced-operator-drawer -->

    <!-- Real-time Anomaly Notification Popup Container (Floating top-right) -->
    <div id="anomaly-alert-popup-container" class="anomaly-popup-container" aria-live="assertive"></div>

    <!-- Collapsible Activity Events Drawer Panel -->
    <div id="activity-events-drawer" class="activity-events-drawer" style="display: none;">
      <div class="events-drawer-backdrop" id="btn-close-events-drawer-backdrop"></div>
      <div class="events-drawer-card">
        <div class="events-drawer-header">
          <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 1.15rem;">🛡️</span>
            <div>
              <h3 style="margin: 0; font-size: 0.95rem; font-weight: 700; color: var(--text-primary);">Activity Events</h3>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Real-time statistical anomaly log</span>
            </div>
            <span class="mono" id="events-drawer-count-badge" style="font-size: 0.68rem; padding: 0.1rem 0.45rem; border-radius: var(--radius-sm); background: rgba(249, 115, 22, 0.15); color: #f97316; border: 1px solid rgba(249, 115, 22, 0.3); margin-left: 0.5rem;">
              0 Active
            </span>
          </div>
          <button class="toast-close" id="btn-close-events-drawer" aria-label="Close event panel">&times;</button>
        </div>

        <!-- Filter Pills -->
        <div class="events-drawer-filters" id="events-drawer-filters">
          <button class="filter-pill active" data-filter="ALL">All</button>
          <button class="filter-pill" data-filter="ACTIVE">● Active</button>
          <button class="filter-pill" data-filter="RECOVERED">✓ Recovered</button>
          <button class="filter-pill" data-filter="ACKNOWLEDGED">✓ Acknowledged</button>
        </div>

        <!-- Events List Container -->
        <div class="events-drawer-list" id="events-drawer-list-container">
          <div style="padding: 2rem 1rem; text-align: center; color: var(--text-muted); font-size: 0.8rem;">
            🛡️ Loading activity events...
          </div>
        </div>
      </div>
    </div>

    <!-- Camera Registration / Edit Modal -->
    <div id="camera-modal" class="modal-backdrop" style="display: none;">
      <div class="modal-card">
        <div class="modal-header">
          <h3 id="modal-title">➕ Register Surveillance Camera</h3>
          <button class="toast-close" id="btn-close-modal" aria-label="Close modal">&times;</button>
        </div>
        <form id="camera-form" style="display: flex; flex-direction: column; gap: 1rem;">
          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Camera Identifier (Slug ID):
            </label>
            <input type="text" id="modal-input-camera-id" class="input-field" placeholder="e.g. CAM_NORTH_01" required>
            <span style="font-size: 0.72rem; color: var(--text-muted); display: block; margin-top: 0.2rem;">
              Alphanumeric characters, underscores, and hyphens only (2–64 characters).
            </span>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Camera Name:
            </label>
            <input type="text" id="modal-input-camera-name" class="input-field" placeholder="e.g. North Perimeter Watch Tower" required>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              RTSP / Video Stream URL:
            </label>
            <input type="text" id="modal-input-rtsp-url" class="input-field" placeholder="rtsp://admin:pass@192.168.1.100:554/h264" required>
            <span style="font-size: 0.72rem; color: var(--color-cyan); display: block; margin-top: 0.2rem;">
              🛡️ Credentials in this URL are automatically masked with **** across all APIs and display views.
            </span>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Location / Zone Description (Optional):
            </label>
            <input type="text" id="modal-input-location" class="input-field" placeholder="e.g. Sector 4 Border Fence, Gate 2 Outpost">
          </div>

          <div style="display: flex; justify-content: flex-end; gap: 0.75rem; margin-top: 0.5rem;">
            <button type="button" id="btn-cancel-modal" class="filter-btn" style="padding: 0.5rem 1rem;">Cancel</button>
            <button type="submit" id="btn-submit-camera" class="btn-primary" style="padding: 0.5rem 1.25rem;">
              <span>💾 Save Camera</span>
            </button>
          </div>
        </form>
      </div>
    </div>

    <!-- Demo Stream Registration Modal -->
    <div id="demo-stream-modal" class="modal-backdrop" style="display: none;">
      <div class="modal-card">
        <div class="modal-header">
          <h3>🎥 Add Simulated CCTV Camera</h3>
          <button class="toast-close" id="btn-close-demo-modal" aria-label="Close modal">&times;</button>
        </div>
        <form id="demo-camera-form" style="display: flex; flex-direction: column; gap: 1rem;">
          <p style="font-size: 0.82rem; color: var(--text-secondary); margin: 0;">
            Select a distinct surveillance video from approved dataset directories to stream as an independent simulated CCTV feed.
          </p>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Camera Identifier:
            </label>
            <input type="text" id="demo-input-camera-id" class="input-field" placeholder="e.g. CAM_BORDER_05" required>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Camera Name:
            </label>
            <input type="text" id="demo-input-camera-name" class="input-field" placeholder="e.g. Tactical Observation Bunker" required>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Surveillance Video Source:
            </label>
            <select id="demo-select-video" class="input-field" style="width: 100%;" required>
              <option value="">Loading surveillance videos...</option>
            </select>
            <span style="font-size: 0.72rem; color: var(--text-muted); display: block; margin-top: 0.2rem;">
              Sourced strictly from approved dataset directories (read-only mode).
            </span>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Location / Sector:
            </label>
            <input type="text" id="demo-input-location" class="input-field" placeholder="e.g. High-Altitude Ridge Observation Post">
          </div>

          <div style="display: flex; justify-content: flex-end; gap: 0.75rem; margin-top: 0.5rem;">
            <button type="button" id="btn-cancel-demo-modal" class="filter-btn" style="padding: 0.5rem 1rem;">Cancel</button>
            <button type="submit" id="btn-submit-demo-camera" class="btn-primary" style="padding: 0.5rem 1.25rem;">
              <span>⚡ Start Simulated Stream</span>
            </button>
          </div>
        </form>
      </div>
    </div>

    <!-- Change Video Source Modal -->
    <div id="change-source-modal" class="modal-backdrop" style="display: none;">
      <div class="modal-card" style="max-width: 650px;">
        <div class="modal-header">
          <h3 id="change-source-modal-title">🔄 Change Video Source</h3>
          <button class="toast-close" id="btn-close-source-modal" aria-label="Close modal">&times;</button>
        </div>
        <div style="display: flex; flex-direction: column; gap: 1rem;">
          <p style="font-size: 0.82rem; color: var(--text-secondary); margin: 0;">
            Select any approved surveillance recording from the dataset to dynamically reassign to this camera feed.
          </p>
          <div id="change-source-error" style="display: none; padding: 0.6rem 0.75rem; border-radius: var(--radius-sm); background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.4); color: #ef4444; font-size: 0.78rem;"></div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Filter Source by Category:
            </label>
            <select id="source-filter-category" class="input-field" style="width: 100%; margin-bottom: 0.5rem;">
              <option value="ALL">All Categories</option>
              <option value="Normal">Normal Surveillance</option>
              <option value="Assault">Assault Tactical</option>
              <option value="Arrest">Arrest / Checkpoint Incident</option>
              <option value="Arson">Arson / Fire Perimeter</option>
              <option value="Abuse">Abuse / Boundary Breach</option>
            </select>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Select Surveillance Video:
            </label>
            <div id="source-list-container" style="max-height: 280px; overflow-y: auto; border: 1px solid var(--border-subtle); border-radius: var(--radius-sm); background: var(--bg-base); padding: 0.5rem; display: flex; flex-direction: column; gap: 0.4rem;">
              <div style="padding: 1rem; text-align: center; color: var(--text-muted);">Loading sources...</div>
            </div>
          </div>

          <div style="display: flex; justify-content: flex-end; gap: 0.75rem; margin-top: 0.5rem;">
            <button type="button" id="btn-cancel-source-modal" class="filter-btn" style="padding: 0.5rem 1rem;">Cancel</button>
          </div>
        </div>
      </div>
    </div>

    <!-- Fullscreen Video Modal -->
    <div id="camera-fullscreen-modal" class="camera-fullscreen-modal" style="display: none;">
      <div class="camera-fullscreen-header">
        <div style="display: flex; align-items: center; gap: 0.8rem;">
          <div id="fs-live-badge" class="live-indicator live">
            <span class="live-dot"></span>
            <span id="fs-live-text">SIMULATED LIVE</span>
          </div>
          <div>
            <div id="fs-camera-name" style="font-weight: 700; color: var(--text-primary); font-size: 1.05rem;">Camera Name</div>
            <div id="fs-camera-meta" class="mono" style="font-size: 0.75rem; color: var(--text-muted);">CAM_ID • Location</div>
          </div>
        </div>

        <div style="display: flex; align-items: center; gap: 1rem;">
          <div class="mono" style="font-size: 0.82rem; color: var(--color-cyan); background: var(--bg-surface); padding: 0.25rem 0.65rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
            <span id="fs-camera-res">1280x720</span> @ <span id="fs-camera-fps">25.0 fps</span>
          </div>
          <button id="btn-close-fullscreen" class="filter-btn" style="padding: 0.4rem 0.75rem; font-size: 0.9rem;" title="Close Fullscreen (Esc)">
            ✕ Close
          </button>
        </div>
      </div>

      <div class="camera-fullscreen-body">
        <img id="fs-camera-img" src="" alt="Fullscreen camera stream">
      </div>
    </div>

    <!-- Motion Visualization / Mask Preview Modal -->
    <div id="analytics-preview-modal" class="modal-backdrop" style="display: none;">
      <div class="modal-card" style="max-width: 640px;">
        <div class="modal-header">
          <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 1.2rem;">🎯</span>
            <h3 id="analytics-preview-title" style="font-size: 1.05rem;">Motion Detection Preview</h3>
            <span class="mono camera-id-pill" id="analytics-preview-cid">CAM_01</span>
          </div>
          <button class="toast-close" id="btn-close-analytics-modal" aria-label="Close modal">&times;</button>
        </div>
        <div style="display: flex; flex-direction: column; gap: 0.85rem; padding: 1rem 0;">
          <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
            <div class="layout-btn-group" id="preview-type-switchers">
              <button class="layout-btn active" id="btn-preview-annotated" data-type="annotated" title="Original video with motion bounding boxes">
                <span>🖼️</span> Annotated Feed
              </button>
              <button class="layout-btn" id="btn-preview-mask" data-type="mask" title="Binary motion difference mask">
                <span>🏁</span> Motion Mask
              </button>
            </div>
            <div class="mono" id="analytics-preview-telemetry" style="font-size: 0.74rem; color: var(--color-cyan); background: var(--bg-surface); padding: 0.2rem 0.5rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
              Motion: 0.0% | 0 regions @ 0.0 fps
            </div>
          </div>

          <div style="width: 100%; aspect-ratio: 16 / 9; background: #05070a; border-radius: var(--radius-sm); overflow: hidden; display: flex; align-items: center; justify-content: center; border: 1px solid var(--border-subtle);">
            <img id="analytics-preview-img" src="" alt="Motion Preview" style="width: 100%; height: 100%; object-fit: contain;" />
          </div>

          <div style="font-size: 0.72rem; color: var(--text-muted); line-height: 1.4;">
            Unsupervised frame differencing (5×5 blur, diff threshold 25, 150 px min contour area). Indicates spatial pixel change between frames, not security threat assessment.
          </div>
        </div>
      </div>
    </div>

    <!-- Detailed Camera Analytics Modal (Stage 12.3.2) -->
    <div id="camera-analytics-modal" class="modal-backdrop" style="display: none;">
      <div class="modal-card" style="max-width: 680px; width: 95%;">
        <div class="modal-header">
          <div style="display: flex; align-items: center; gap: 0.6rem;">
            <span style="font-size: 1.25rem;">📊</span>
            <h3 id="modal-analytics-title" style="margin: 0; font-size: 1.05rem; color: var(--text-primary);">Camera Temporal Activity</h3>
            <span id="modal-analytics-cid" class="mono" style="font-size: 0.72rem; background: var(--bg-surface); padding: 0.15rem 0.45rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle); color: var(--color-cyan);">CAM_01</span>
          </div>
          <button class="toast-close" id="btn-close-camera-analytics-modal" aria-label="Close modal">&times;</button>
        </div>
        <div class="modal-body" style="display: flex; flex-direction: column; gap: 0.85rem; padding: 0.75rem 0;">
          <!-- Top Metric Cards -->
          <div style="display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.5rem;">
            <div class="system-kpi-card">
              <span class="system-kpi-label">Current Energy</span>
              <div class="system-kpi-val" style="font-size: 1.2rem;">
                <span id="modal-kpi-energy" style="color: var(--color-cyan);">0.0</span>
                <span id="modal-kpi-intensity" class="intensity-pill intensity-minimal" style="font-size: 0.62rem; padding: 0.05rem 0.3rem;">Minimal</span>
              </div>
            </div>
            <div class="system-kpi-card">
              <span class="system-kpi-label">Activity Trend</span>
              <div class="system-kpi-val" style="font-size: 0.95rem;">
                <span id="modal-kpi-trend" class="trend-badge trend-stable">→ STABLE</span>
              </div>
            </div>
            <div class="system-kpi-card">
              <span class="system-kpi-label">Continuous Motion</span>
              <div class="system-kpi-val" style="font-size: 1.2rem;">
                <span id="modal-kpi-duration" style="color: var(--text-primary);">0.0s</span>
              </div>
            </div>
            <div class="system-kpi-card">
              <span class="system-kpi-label">Active Time (60s)</span>
              <div class="system-kpi-val" style="font-size: 1.2rem;">
                <span id="modal-kpi-active60" style="color: var(--text-primary);">0.0s</span>
              </div>
            </div>
          </div>

          <!-- Moving Averages Row -->
          <div style="background: var(--bg-base); padding: 0.65rem 0.85rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
            <div style="font-size: 0.75rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 0.35rem;">Moving Averages (Energy Score 0–100)</div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; text-align: center;">
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">5-sec MA</div><div id="modal-ma-5s" class="mono" style="font-weight: 700; color: var(--color-cyan);">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">15-sec MA</div><div id="modal-ma-15s" class="mono" style="font-weight: 700; color: var(--color-cyan);">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">30-sec MA</div><div id="modal-ma-30s" class="mono" style="font-weight: 700; color: var(--color-cyan);">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">60-sec MA</div><div id="modal-ma-60s" class="mono" style="font-weight: 700; color: var(--color-cyan);">0.0</div></div>
            </div>
          </div>

          <!-- Variability Metrics Row -->
          <div style="background: var(--bg-base); padding: 0.65rem 0.85rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
            <div style="font-size: 0.75rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 0.35rem;">Statistical Variability (60-sec Rolling Window)</div>
            <div style="display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.5rem; text-align: center;" class="mono">
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Mean</div><div id="modal-var-mean" style="font-weight: 600;">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Std Dev</div><div id="modal-var-std" style="font-weight: 600;">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Min</div><div id="modal-var-min" style="font-weight: 600;">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Max</div><div id="modal-var-max" style="font-weight: 600;">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Range</div><div id="modal-var-range" style="font-weight: 600;">0.0</div></div>
            </div>
          </div>

          <!-- Baseline & Anomaly Engine Telemetry (Stage 12.3.3) -->
          <div style="background: var(--bg-base); padding: 0.65rem 0.85rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; flex-wrap: wrap; gap: 0.35rem;">
              <div style="font-size: 0.75rem; font-weight: 600; color: var(--text-secondary);">Adaptive Baseline Learning & Robust Z-Score</div>
              <div style="display: flex; align-items: center; gap: 0.4rem;">
                <span id="modal-baseline-status" class="baseline-status-badge baseline-init">INIT</span>
                <span id="modal-anomaly-pill" class="anomaly-pill anomaly-normal">NORMAL</span>
              </div>
            </div>
            <div style="display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.5rem; text-align: center;" class="mono">
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Median Base</div><div id="modal-base-median" style="font-weight: 600; color: var(--color-cyan);">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">MAD</div><div id="modal-base-mad" style="font-weight: 600;">0.0</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Normal Range</div><div id="modal-base-range" style="font-weight: 600; font-size: 0.68rem;">[0.0, 0.0]</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Robust Z</div><div id="modal-base-zscore" style="font-weight: 700; color: #10b981;">0.00</div></div>
              <div><div style="font-size: 0.65rem; color: var(--text-muted);">Confidence</div><div id="modal-base-conf" style="font-weight: 600;">0%</div></div>
            </div>
          </div>

          <!-- Mini Plotly Chart in Modal -->
          <div id="modal-camera-chart" style="width: 100%; height: 180px; border-radius: var(--radius-sm); overflow: hidden; background: #07090e; border: 1px solid var(--border-subtle);"></div>

          <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.3rem; flex-wrap: wrap; gap: 0.5rem;">
            <div style="display: flex; gap: 0.5rem; align-items: center;">
              <button id="btn-modal-reset-history" class="filter-btn" style="color: var(--color-danger); border-color: rgba(239,68,68,0.4); font-size: 0.72rem;" title="Reset rolling activity history for this camera">
                🔄 Reset History
              </button>
              <button id="btn-modal-reset-baseline" class="filter-btn" style="color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.4); font-size: 0.72rem;" title="Reset adaptive baseline learning for this camera">
                🔄 Reset Baseline
              </button>
            </div>
            <button id="btn-close-camera-modal-bottom" class="btn-primary" style="padding: 0.35rem 1rem; font-size: 0.78rem;">
              Close
            </button>
          </div>
        </div>
      </div>
    </div>

    <!-- Topology Configuration Modal (Stage 12.3.4) -->
    <div id="topology-config-modal" class="topology-modal-overlay" style="display: none;">
      <div class="topology-modal-content">
        <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-subtle); padding-bottom: 0.5rem;">
          <h3 style="margin: 0; font-size: 1rem; color: var(--text-primary); display: flex; align-items: center; gap: 0.5rem;">
            <span>⚙️</span> Camera Topology & Travel Time Windows
          </h3>
          <button class="toast-close" id="btn-close-topology-modal">&times;</button>
        </div>

        <p style="font-size: 0.78rem; color: var(--text-secondary); margin: 0;">
          Configured camera adjacency edges dictate expected temporal travel windows for multi-camera correlation sequences.
        </p>

        <!-- Existing Edges List -->
        <div style="font-size: 0.75rem; font-weight: 700; color: var(--text-muted);">Configured Sector Links:</div>
        <div style="max-height: 180px; overflow-y: auto; display: flex; flex-direction: column; gap: 0.4rem;" id="modal-topology-edges-list">
          <div style="text-align: center; color: var(--text-muted); font-size: 0.75rem; padding: 0.5rem;">Loading topology...</div>
        </div>

        <!-- Add New Edge Form -->
        <form id="form-add-topology-edge" style="display: flex; flex-direction: column; gap: 0.65rem; border-top: 1px solid var(--border-subtle); padding-top: 0.75rem;">
          <h4 style="margin: 0; font-size: 0.85rem; color: var(--color-cyan);">Add / Update Sector Link</h4>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem;">
            <div>
              <label style="font-size: 0.72rem; color: var(--text-secondary);">Source Camera:</label>
              <input type="text" id="topo-source-cam" class="input-field" placeholder="e.g. CAM_01" required style="font-size: 0.75rem; padding: 0.25rem 0.5rem;">
            </div>
            <div>
              <label style="font-size: 0.72rem; color: var(--text-secondary);">Target Camera:</label>
              <input type="text" id="topo-target-cam" class="input-field" placeholder="e.g. CAM_02" required style="font-size: 0.75rem; padding: 0.25rem 0.5rem;">
            </div>
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.5rem;">
            <div>
              <label style="font-size: 0.72rem; color: var(--text-secondary);">Min Time (s):</label>
              <input type="number" id="topo-min-time" class="input-field" value="2.0" step="0.5" min="0" max="3600" required style="font-size: 0.75rem; padding: 0.25rem 0.5rem;">
            </div>
            <div>
              <label style="font-size: 0.72rem; color: var(--text-secondary);">Max Time (s):</label>
              <input type="number" id="topo-max-time" class="input-field" value="30.0" step="1" min="1" max="3600" required style="font-size: 0.75rem; padding: 0.25rem 0.5rem;">
            </div>
            <div>
              <label style="font-size: 0.72rem; color: var(--text-secondary);">Confidence (0-1):</label>
              <input type="number" id="topo-confidence" class="input-field" value="0.85" step="0.05" min="0.1" max="1.0" required style="font-size: 0.75rem; padding: 0.25rem 0.5rem;">
            </div>
          </div>
          <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.25rem;">
            <label style="font-size: 0.72rem; color: var(--text-secondary); display: flex; align-items: center; gap: 0.35rem;">
              <input type="checkbox" id="topo-bidirectional"> Bidirectional Link
            </label>
            <button type="submit" class="btn-primary" style="padding: 0.3rem 0.75rem; font-size: 0.75rem;">
              <span>💾 Save Sector Link</span>
            </button>
          </div>
        </form>
      </div>
    </div>

    <!-- Stage 12.3.7: ROI Intelligence & Spatial Motion Filtering Modal -->
    <div id="camera-roi-modal" class="modal-backdrop" style="display: none;">
      <div class="roi-modal-card">
        <div class="modal-header">
          <div style="display: flex; align-items: center; gap: 0.6rem;">
            <span style="font-size: 1.25rem;">📐</span>
            <div>
              <h3 id="roi-modal-title" style="margin: 0; font-size: 1.05rem; color: var(--text-primary);">ROI Intelligence & Spatial Motion Filtering</h3>
              <div style="display: flex; align-items: center; gap: 0.4rem; margin-top: 0.15rem;">
                <span id="roi-modal-cid" class="mono camera-id-pill">CAM_01</span>
                <span id="roi-modal-camname" style="font-size: 0.72rem; color: var(--text-secondary);">Sector Camera</span>
              </div>
            </div>
          </div>
          <button class="toast-close" id="btn-close-roi-modal" aria-label="Close modal">&times;</button>
        </div>

        <div class="roi-modal-body">
          <!-- Left: Snapshot & Interactive Drawing Canvas -->
          <div>
            <div class="roi-canvas-stage" id="roi-canvas-container">
              <img id="roi-stage-snapshot" class="roi-bg-snapshot" src="" alt="Camera Stream Snapshot" />
              <canvas id="roi-drawing-canvas" class="roi-drawing-canvas"></canvas>
            </div>

            <div class="roi-canvas-controls">
              <div class="roi-btn-group">
                <button type="button" class="filter-btn" id="btn-roi-undo" style="padding: 0.2rem 0.5rem; font-size: 0.72rem;" title="Undo last placed vertex point">
                  ↩ Undo Point
                </button>
                <button type="button" class="filter-btn" id="btn-roi-clear" style="padding: 0.2rem 0.5rem; font-size: 0.72rem; color: #f59e0b; border-color: rgba(245, 158, 11, 0.4);" title="Clear current polygon drawing">
                  🗑 Clear Points
                </button>
                <button type="button" class="filter-btn" id="btn-roi-close-poly" style="padding: 0.2rem 0.5rem; font-size: 0.72rem; color: #10b981; border-color: rgba(16, 185, 129, 0.4);" title="Connect last point to first point to complete polygon">
                  ✓ Close Polygon
                </button>
              </div>

              <div class="roi-coords-pill" id="roi-coords-status">
                Click canvas to place points (min 3)
              </div>
            </div>

            <div style="margin-top: 0.6rem; font-size: 0.7rem; color: var(--text-muted); line-height: 1.4; display: flex; align-items: center; justify-content: space-between;">
              <span>Normalized coordinates [0.0, 1.0]. Resolution independent.</span>
              <button type="button" class="filter-btn" id="btn-roi-refresh-snapshot" style="padding: 0.15rem 0.45rem; font-size: 0.68rem; color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.3);">
                📷 Refresh Frame
              </button>
            </div>
          </div>

          <!-- Right: New Region Form & Configured Regions List -->
          <div class="roi-editor-panel">
            <!-- New ROI Form -->
            <form id="roi-form-create" style="display: flex; flex-direction: column; gap: 0.6rem; background: var(--bg-surface); padding: 0.75rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
              <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 0.82rem; font-weight: 700; color: var(--color-cyan);">Add Region of Interest</span>
                <span class="mono" id="roi-form-point-count" style="font-size: 0.68rem; color: var(--text-muted);">0 points placed</span>
              </div>

              <div>
                <label style="font-size: 0.72rem; color: var(--text-secondary); display: block; margin-bottom: 0.2rem;">Region Name:</label>
                <input type="text" id="roi-input-name" class="input-field" placeholder="e.g. Northern Fence Line" required maxlength="64" style="font-size: 0.75rem; padding: 0.3rem 0.5rem; width: 100%; box-sizing: border-box;">
              </div>

              <div>
                <label style="font-size: 0.72rem; color: var(--text-secondary); display: block; margin-bottom: 0.3rem;">Region Type & Overlap Priority:</label>
                <div class="roi-type-grid" id="roi-type-selector">
                  <div class="roi-type-option selected type-monitored" data-type="MONITORED">
                    <span style="color: #10b981;">●</span> Monitored Zone
                  </div>
                  <div class="roi-type-option type-excluded" data-type="EXCLUDED">
                    <span style="color: #f97316;">●</span> Excluded (Mask)
                  </div>
                  <div class="roi-type-option type-low" data-type="LOW_PRIORITY">
                    <span style="color: #06b6d4;">●</span> Low Priority
                  </div>
                  <div class="roi-type-option type-high" data-type="HIGH_PRIORITY">
                    <span style="color: #f59e0b;">●</span> High Priority
                  </div>
                </div>
              </div>

              <div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.2rem;">
                  <label style="font-size: 0.72rem; color: var(--text-secondary);">Motion Sensitivity:</label>
                  <span class="mono" id="roi-sensitivity-label" style="font-size: 0.72rem; font-weight: 700; color: #10b981;">1.00x</span>
                </div>
                <input type="range" id="roi-input-sensitivity" min="0.1" max="2.0" step="0.05" value="1.0" style="width: 100%; accent-color: #10b981; cursor: pointer;">
              </div>

              <button type="submit" id="btn-roi-save" class="btn-primary" style="padding: 0.35rem 0.75rem; font-size: 0.78rem; display: flex; align-items: center; justify-content: center; gap: 0.35rem; margin-top: 0.2rem;">
                <span>💾 Save Region</span>
              </button>
            </form>

            <!-- Configured Regions List -->
            <div style="display: flex; flex-direction: column; gap: 0.4rem;">
              <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 0.78rem; font-weight: 700; color: var(--text-primary);">Configured Spatial Regions:</span>
                <span class="mono" id="roi-configured-count" style="font-size: 0.68rem; color: var(--text-muted);">0 active</span>
              </div>
              <div id="roi-configured-list" style="display: flex; flex-direction: column; gap: 0.5rem; max-height: 240px; overflow-y: auto;">
                <div style="text-align: center; color: var(--text-muted); font-size: 0.74rem; padding: 1rem;">No spatial ROIs configured yet. Draw points on the camera frame to create one.</div>
              </div>
            </div>
          </div>
        </div>

        <div style="background: rgba(15, 23, 42, 0.8); border-top: 1px solid var(--border-subtle); padding: 0.6rem 1.25rem; font-size: 0.68rem; color: var(--text-muted); display: flex; justify-content: space-between; align-items: center;">
          <span>Notice: Spatial motion filtering suppresses or isolates pixel changes before contour detection. Does NOT track individual identity or perform facial recognition.</span>
          <span style="color: var(--color-cyan); font-weight: 600;">SIH26187 Stage 12.3.7</span>
        </div>
      </div>
    </div>

    <!-- Stage 12.3.8: ROI Event Inspector & Acknowledgement Modal -->
    <div id="roi-event-inspect-modal" class="modal-backdrop" style="display: none;">
      <div class="roi-inspect-modal-card">
        <div class="modal-header">
          <div style="display: flex; align-items: center; gap: 0.6rem;">
            <span style="font-size: 1.25rem;">🔍</span>
            <div>
              <h3 style="margin: 0; font-size: 1.05rem; color: var(--text-primary);">ROI Anomaly Event Inspector</h3>
              <span id="inspect-modal-event-id" class="mono" style="font-size: 0.72rem; color: var(--color-cyan);">EVENT_ID</span>
            </div>
          </div>
          <button class="toast-close" id="btn-close-inspect-modal" aria-label="Close modal">&times;</button>
        </div>

        <div style="display: flex; flex-direction: column; gap: 0.85rem;">
          <!-- Event Attributes Grid -->
          <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.6rem; background: var(--bg-base); padding: 0.75rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Camera Feed:</span>
              <div id="inspect-modal-cam" class="mono" style="font-weight: 700; color: var(--text-primary);">--</div>
            </div>
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Region of Interest:</span>
              <div id="inspect-modal-roi" style="font-weight: 700; color: var(--text-primary);">--</div>
            </div>
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Region Classification:</span>
              <div id="inspect-modal-type" style="font-weight: 600;">--</div>
            </div>
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Current Status:</span>
              <div id="inspect-modal-status">--</div>
            </div>
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Start Time:</span>
              <div id="inspect-modal-start" class="mono" style="font-size: 0.72rem;">--</div>
            </div>
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Duration:</span>
              <div id="inspect-modal-duration" class="mono" style="font-size: 0.72rem;">0.0s</div>
            </div>
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Peak Motion Energy:</span>
              <div id="inspect-modal-peak" class="mono" style="font-weight: 700; color: #f59e0b;">0.0 / 100</div>
            </div>
            <div>
              <span style="font-size: 0.7rem; color: var(--text-muted);">Robust Z-Score:</span>
              <div id="inspect-modal-zscore" class="mono" style="font-weight: 700; color: #10b981;">0.00</div>
            </div>
          </div>

          <!-- Scientific & Operational Explanation -->
          <div style="background: var(--bg-base); padding: 0.75rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
            <span style="font-size: 0.7rem; font-weight: 700; color: var(--text-secondary); display: block; margin-bottom: 0.25rem;">
              Operator Context & Scientific Explanation:
            </span>
            <p id="inspect-modal-explanation" style="font-size: 0.75rem; color: var(--text-primary); margin: 0; line-height: 1.45;">
              --
            </p>
          </div>

          <!-- Operator Acknowledgement Section -->
          <div id="inspect-modal-ack-section" style="border-top: 1px solid var(--border-subtle); padding-top: 0.75rem; display: flex; flex-direction: column; gap: 0.5rem;">
            <span style="font-size: 0.78rem; font-weight: 700; color: var(--color-cyan);">Operator Review & Acknowledgement</span>
            <div id="inspect-ack-existing" style="display: none; background: rgba(6, 182, 212, 0.1); border: 1px solid rgba(6, 182, 212, 0.3); border-radius: var(--radius-sm); padding: 0.5rem 0.75rem; font-size: 0.75rem;">
              <span style="color: #06b6d4; font-weight: 600;">✓ Acknowledged</span> by <span id="inspect-ack-by" class="mono" style="font-weight: 700;"></span>:
              <div id="inspect-ack-note" style="color: var(--text-primary); margin-top: 0.2rem; font-style: italic;"></div>
            </div>
            <form id="inspect-ack-form" style="display: flex; flex-direction: column; gap: 0.5rem;">
              <div>
                <label style="font-size: 0.72rem; color: var(--text-secondary);">Operator Name / Call-Sign:</label>
                <input type="text" id="inspect-input-operator" class="input-field" placeholder="e.g. Officer Ramirez" required style="font-size: 0.75rem; padding: 0.3rem 0.5rem;">
              </div>
              <div>
                <label style="font-size: 0.72rem; color: var(--text-secondary);">Verification Notes:</label>
                <input type="text" id="inspect-input-note" class="input-field" placeholder="e.g. Verified harmless maintenance crew; sector cleared" required style="font-size: 0.75rem; padding: 0.3rem 0.5rem;">
              </div>
              <div style="display: flex; justify-content: flex-end; gap: 0.5rem; margin-top: 0.25rem;">
                <button type="submit" id="btn-submit-ack" class="btn-primary" style="padding: 0.35rem 0.85rem; font-size: 0.78rem;">
                  <span>✓</span> Acknowledge Event
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>

  `;

  // Attach event handlers
  setupLivePageEvents(container);

  // Initial data load
  await loadCamerasData();
  await loadAvailableSources();
  if (liveState.onlineCameras > 0) {
    try {
      await fetch('/api/live/analytics/ensure', { method: 'POST' });
    } catch (_) {}
  }
  await loadAnalyticsData();

  // Polling intervals while active (non-blocking)
  liveState.pollTimer = setInterval(loadCamerasData, 3000);
  liveState.analyticsPollTimer = setInterval(loadAnalyticsData, 2000);
}

function setupLivePageEvents(container) {
  // Modal buttons
  const openModalBtn = container.querySelector('#btn-open-register-modal');
  const closeModalBtn = container.querySelector('#btn-close-modal');
  const cancelModalBtn = container.querySelector('#btn-cancel-modal');
  const modalBackdrop = container.querySelector('#camera-modal');
  const form = container.querySelector('#camera-form');

  const openDemoModalBtn = container.querySelector('#btn-open-demo-modal');
  const closeDemoModalBtn = container.querySelector('#btn-close-demo-modal');
  const cancelDemoModalBtn = container.querySelector('#btn-cancel-demo-modal');
  const demoModalBackdrop = container.querySelector('#demo-stream-modal');
  const demoForm = container.querySelector('#demo-camera-form');

  const closeSourceModalBtn = container.querySelector('#btn-close-source-modal');
  const cancelSourceModalBtn = container.querySelector('#btn-cancel-source-modal');
  const sourceModalBackdrop = container.querySelector('#change-source-modal');
  const sourceCatFilter = container.querySelector('#source-filter-category');

  const quickDemoBtn = container.querySelector('#btn-quick-demo-cameras');
  const refreshBtn = container.querySelector('#btn-refresh-cameras');

  // Global Demo Controls
  const startAllBtn = container.querySelector('#btn-global-start-all');
  const pauseAllBtn = container.querySelector('#btn-global-pause-all');
  const resumeAllBtn = container.querySelector('#btn-global-resume-all');
  const stopAllBtn = container.querySelector('#btn-global-stop-all');
  const resetDemoBtn = container.querySelector('#btn-global-reset-demo');

  // Fullscreen elements
  const closeFsBtn = container.querySelector('#btn-close-fullscreen');
  const gridFsBtn = container.querySelector('#btn-grid-fullscreen');
  if (gridFsBtn) {
    gridFsBtn.addEventListener('click', toggleGridFullscreen);
  }

  // Real-time Anomaly Alert Controls
  const alertCounterBtn = container.querySelector('#btn-active-alerts-counter');
  const eventsPanelBtn = container.querySelector('#btn-toggle-events-panel');
  const soundToggleBtn = container.querySelector('#btn-sound-toggle');
  const closeDrawerBtn = container.querySelector('#btn-close-events-drawer');
  const closeDrawerBackdrop = container.querySelector('#btn-close-events-drawer-backdrop');

  if (alertCounterBtn) alertCounterBtn.addEventListener('click', toggleEventsDrawer);
  if (eventsPanelBtn) eventsPanelBtn.addEventListener('click', toggleEventsDrawer);
  if (soundToggleBtn) soundToggleBtn.addEventListener('click', toggleSoundAlert);
  if (closeDrawerBtn) closeDrawerBtn.addEventListener('click', closeEventsDrawer);
  if (closeDrawerBackdrop) closeDrawerBackdrop.addEventListener('click', closeEventsDrawer);

  const drawerFilterPills = container.querySelectorAll('#events-drawer-filters .filter-pill');
  drawerFilterPills.forEach((pill) => {
    pill.addEventListener('click', () => {
      drawerFilterPills.forEach((p) => p.classList.remove('active'));
      pill.classList.add('active');
      liveState.eventsFilter = pill.getAttribute('data-filter') || 'ALL';
      renderEventsDrawerList();
    });
  });

  // Layout switcher buttons
  const layoutButtons = container.querySelectorAll('#layout-switchers .layout-btn');
  layoutButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      layoutButtons.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const layout = btn.getAttribute('data-layout');
      setGridLayout(layout);
    });
  });

  if (openModalBtn) openModalBtn.addEventListener('click', () => openCameraModal('register'));
  if (closeModalBtn) closeModalBtn.addEventListener('click', closeCameraModal);
  if (cancelModalBtn) cancelModalBtn.addEventListener('click', closeCameraModal);
  if (modalBackdrop) {
    modalBackdrop.addEventListener('click', (e) => {
      if (e.target === modalBackdrop) closeCameraModal();
    });
  }
  if (form) form.addEventListener('submit', handleCameraFormSubmit);

  if (openDemoModalBtn) openDemoModalBtn.addEventListener('click', openDemoModal);
  if (closeDemoModalBtn) closeDemoModalBtn.addEventListener('click', closeDemoModal);
  if (cancelDemoModalBtn) cancelDemoModalBtn.addEventListener('click', closeDemoModal);
  if (demoModalBackdrop) {
    demoModalBackdrop.addEventListener('click', (e) => {
      if (e.target === demoModalBackdrop) closeDemoModal();
    });
  }
  if (demoForm) demoForm.addEventListener('submit', handleDemoCameraSubmit);

  if (closeSourceModalBtn) closeSourceModalBtn.addEventListener('click', closeChangeSourceModal);
  if (cancelSourceModalBtn) cancelSourceModalBtn.addEventListener('click', closeChangeSourceModal);
  if (sourceModalBackdrop) {
    sourceModalBackdrop.addEventListener('click', (e) => {
      if (e.target === sourceModalBackdrop) closeChangeSourceModal();
    });
  }
  if (sourceCatFilter) {
    sourceCatFilter.addEventListener('change', () => renderSourceSelectionList(sourceCatFilter.value));
  }

  // Global operations handlers
  if (startAllBtn) startAllBtn.addEventListener('click', handleGlobalStartAll);
  if (pauseAllBtn) pauseAllBtn.addEventListener('click', handleGlobalPauseAll);
  if (resumeAllBtn) resumeAllBtn.addEventListener('click', handleGlobalResumeAll);
  if (stopAllBtn) stopAllBtn.addEventListener('click', handleGlobalStopAll);
  if (resetDemoBtn) resetDemoBtn.addEventListener('click', handleGlobalResetDemo);

  if (quickDemoBtn) quickDemoBtn.addEventListener('click', handleQuickDemoSetup);
  if (closeFsBtn) closeFsBtn.addEventListener('click', closeFullscreenModal);

  // Motion Analytics controls
  const startAnalyticsBtn = container.querySelector('#btn-start-analytics');
  const stopAnalyticsBtn = container.querySelector('#btn-stop-analytics');
  const closeAnalyticsModalBtn = container.querySelector('#btn-close-analytics-modal');
  const analyticsModalBackdrop = container.querySelector('#analytics-preview-modal');
  const previewAnnotatedBtn = container.querySelector('#btn-preview-annotated');
  const previewMaskBtn = container.querySelector('#btn-preview-mask');

  if (startAnalyticsBtn) startAnalyticsBtn.addEventListener('click', handleStartAnalytics);
  if (stopAnalyticsBtn) stopAnalyticsBtn.addEventListener('click', handleStopAnalytics);
  if (closeAnalyticsModalBtn) closeAnalyticsModalBtn.addEventListener('click', closeAnalyticsPreviewModal);
  if (analyticsModalBackdrop) {
    analyticsModalBackdrop.addEventListener('click', (e) => {
      if (e.target === analyticsModalBackdrop) closeAnalyticsPreviewModal();
    });
  }
  if (previewAnnotatedBtn) {
    previewAnnotatedBtn.addEventListener('click', () => {
      previewAnnotatedBtn.classList.add('active');
      if (previewMaskBtn) previewMaskBtn.classList.remove('active');
      liveState.analyticsPreviewType = 'annotated';
      if (liveState.analyticsPreviewCameraId) {
        const pImg = document.getElementById('analytics-preview-img');
        if (pImg) pImg.src = `/api/live/cameras/${liveState.analyticsPreviewCameraId}/analytics/preview?type=annotated&t=${Date.now()}`;
      }
    });
  }
  if (previewMaskBtn) {
    previewMaskBtn.addEventListener('click', () => {
      previewMaskBtn.classList.add('active');
      if (previewAnnotatedBtn) previewAnnotatedBtn.classList.remove('active');
      liveState.analyticsPreviewType = 'mask';
      if (liveState.analyticsPreviewCameraId) {
        const pImg = document.getElementById('analytics-preview-img');
        if (pImg) pImg.src = `/api/live/cameras/${liveState.analyticsPreviewCameraId}/analytics/preview?type=mask&t=${Date.now()}`;
      }
    });
  }

  // Temporal Timeline & Detailed Modal Handlers (Stage 12.3.2)
  const selectChartCam = container.querySelector('#select-chart-camera');
  if (selectChartCam) {
    selectChartCam.addEventListener('change', (e) => {
      liveState.selectedChartCameraId = e.target.value;
      updateTemporalChart();
    });
  }

  const chartWinPills = container.querySelectorAll('#chart-window-pills .chart-win-btn');
  chartWinPills.forEach((btn) => {
    btn.addEventListener('click', () => {
      chartWinPills.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      liveState.chartWindowSeconds = parseInt(btn.getAttribute('data-window'), 10) || 60;
      updateTemporalChart();
    });
  });

  const resetChartBtn = container.querySelector('#btn-chart-reset-history');
  if (resetChartBtn) {
    resetChartBtn.addEventListener('click', handleResetAllHistory);
  }

  const checkThresholds = container.querySelector('#check-show-anomaly-thresholds');
  if (checkThresholds) {
    checkThresholds.addEventListener('change', (e) => {
      liveState.showAnomalyThresholds = e.target.checked;
      updateTemporalChart();
    });
  }

  const refreshEventsBtn = container.querySelector('#btn-refresh-anomaly-events');
  if (refreshEventsBtn) {
    refreshEventsBtn.addEventListener('click', async () => {
      await loadAnomalyEvents();
      showToast('Anomaly events refreshed', 'info', 1500);
    });
  }

  const resetBaselinesBtn = container.querySelector('#btn-reset-simulated-baselines');
  if (resetBaselinesBtn) {
    resetBaselinesBtn.addEventListener('click', handleResetAllBaselines);
  }

  const closeCamModalBtn = container.querySelector('#btn-close-camera-analytics-modal');
  const closeCamModalBottom = container.querySelector('#btn-close-camera-modal-bottom');
  const camModalBackdrop = container.querySelector('#camera-analytics-modal');
  const modalResetBtn = container.querySelector('#btn-modal-reset-history');
  const modalResetBaseBtn = container.querySelector('#btn-modal-reset-baseline');

  if (closeCamModalBtn) closeCamModalBtn.addEventListener('click', closeCameraAnalyticsModal);
  if (closeCamModalBottom) closeCamModalBottom.addEventListener('click', closeCameraAnalyticsModal);
  if (camModalBackdrop) {
    camModalBackdrop.addEventListener('click', (e) => {
      if (e.target === camModalBackdrop) closeCameraAnalyticsModal();
    });
  }
  if (modalResetBtn) {
    modalResetBtn.addEventListener('click', () => handleResetCameraHistory(liveState.detailedModalCameraId));
  }
  if (modalResetBaseBtn) {
    modalResetBaseBtn.addEventListener('click', () => handleResetCameraBaseline(liveState.detailedModalCameraId));
  }

  // Stage 12.3.4: Multi-Camera Correlation & Topology Handlers
  const btnConfigTopo = container.querySelector('#btn-configure-topology');
  const btnCloseTopoModal = container.querySelector('#btn-close-topology-modal');
  const modalTopoBackdrop = container.querySelector('#topology-config-modal');
  const btnRefreshCorr = container.querySelector('#btn-refresh-correlations');
  const selectCorrFilter = container.querySelector('#select-corr-filter');
  const formAddEdge = container.querySelector('#form-add-topology-edge');

  if (btnConfigTopo) btnConfigTopo.addEventListener('click', openTopologyModal);
  if (btnCloseTopoModal) btnCloseTopoModal.addEventListener('click', closeTopologyModal);
  if (modalTopoBackdrop) {
    modalTopoBackdrop.addEventListener('click', (e) => {
      if (e.target === modalTopoBackdrop) closeTopologyModal();
    });
  }
  if (btnRefreshCorr) {
    btnRefreshCorr.addEventListener('click', async () => {
      await loadCorrelationData();
    await loadValidationData();
      showToast('Correlations refreshed', 'info', 1200);
    });
  }
  if (selectCorrFilter) {
    selectCorrFilter.addEventListener('change', (e) => {
      liveState.correlationFilter = e.target.value;
      loadCorrelationData();
    });
  }
  if (formAddEdge) formAddEdge.addEventListener('submit', handleAddTopologyEdgeSubmit);

  window.addEventListener('keydown', handleGlobalKeyDown);

  if (refreshBtn) {
    refreshBtn.addEventListener('click', async () => {
      refreshBtn.disabled = true;
      refreshBtn.textContent = '⏳ Loading...';
      await loadCamerasData();
      refreshBtn.disabled = false;
      refreshBtn.textContent = '🔄 Refresh';
      showToast('Camera feeds refreshed', 'info', 1500);
    });
  }
  // Stage 12.3.5 Validation Handlers
  loadValidationData();

  const btnRunSuite = container.querySelector('#btn-run-validation-suite');
  if (btnRunSuite) {
    btnRunSuite.addEventListener('click', async () => {
      btnRunSuite.disabled = true;
      const oldText = btnRunSuite.innerHTML;
      btnRunSuite.innerHTML = '⏳ Evaluating...';
      try {
        const res = await fetch('/api/live/analytics/validation/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ executed_by: 'Operator' })
        });
        if (res.ok) {
          showToast('Controlled validation suite completed (8/8 scenarios)', 'success');
          await loadValidationData();
        } else {
          const err = await res.json();
          showToast(`Validation suite error: ${err.detail || 'Failed to run'}`, 'warning');
        }
      } catch (err) {
        showToast(`Validation error: ${err.message}`, 'warning');
      } finally {
        btnRunSuite.disabled = false;
        btnRunSuite.innerHTML = oldText;
      }
    });
  }

  const btnRefreshVal = container.querySelector('#btn-refresh-validation');
  if (btnRefreshVal) {
    btnRefreshVal.addEventListener('click', async () => {
      await loadValidationData();
      showToast('Validation benchmark refreshed', 'info', 1200);
    });
  }

  // Sync calibration range sliders and number inputs
  const bindSync = (rangeId, numId, dispId, unit = 's') => {
    const range = container.querySelector(`#${rangeId}`);
    const num = container.querySelector(`#${numId}`);
    const disp = container.querySelector(`#${dispId}`);
    if (!range || !num) return;
    const update = (v) => {
      const val = parseFloat(v);
      if (isNaN(val)) return;
      range.value = val;
      num.value = val;
      if (disp) {
        disp.textContent = unit === '%' ? `${val.toFixed(1)}%` : unit === ' hops' ? `${val} hops` : `${val.toFixed(1)}s`;
      }
    };
    range.addEventListener('input', (e) => update(e.target.value));
    num.addEventListener('input', (e) => update(e.target.value));
  };

  bindSync('cfg-tmw-range', 'cfg-tmw-num', 'val-cfg-tmw-display', 's');
  bindSync('cfg-mintt-range', 'cfg-mintt-num', 'val-cfg-mintt-display', 's');
  bindSync('cfg-maxtt-range', 'cfg-maxtt-num', 'val-cfg-maxtt-display', 's');
  bindSync('cfg-cct-range', 'cfg-cct-num', 'val-cfg-cct-display', '%');
  bindSync('cfg-msl-range', 'cfg-msl-num', 'val-cfg-msl-display', ' hops');
  bindSync('cfg-set-range', 'cfg-set-num', 'val-cfg-set-display', 's');
  bindSync('cfg-dsw-range', 'cfg-dsw-num', 'val-cfg-dsw-display', 's');

  const btnSaveCalib = container.querySelector('#btn-save-calibration');
  if (btnSaveCalib) {
    btnSaveCalib.addEventListener('click', async () => {
      btnSaveCalib.disabled = true;
      try {
        const payload = {
          temporal_matching_window: parseFloat(container.querySelector('#cfg-tmw-num').value),
          expected_min_travel_time: parseFloat(container.querySelector('#cfg-mintt-num').value),
          expected_max_travel_time: parseFloat(container.querySelector('#cfg-maxtt-num').value),
          correlation_confidence_threshold: parseFloat(container.querySelector('#cfg-cct-num').value),
          min_sequence_length: parseInt(container.querySelector('#cfg-msl-num').value, 10),
          sequence_expiration_timeout: parseFloat(container.querySelector('#cfg-set-num').value),
          duplicate_suppression_window: parseFloat(container.querySelector('#cfg-dsw-num').value),
          updated_by: 'Operator'
        };
        const res = await fetch('/api/live/analytics/validation/config', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        if (res.ok) {
          showToast('Correlation calibration parameters saved', 'success');
          await loadValidationData();
        } else {
          const err = await res.json();
          showToast(`Failed to save calibration: ${err.detail || 'Validation error'}`, 'warning');
        }
      } catch (err) {
        showToast(`Error saving calibration: ${err.message}`, 'warning');
      } finally {
        btnSaveCalib.disabled = false;
      }
    });
  }

  const btnResetCalib = container.querySelector('#btn-reset-calibration');
  if (btnResetCalib) {
    btnResetCalib.addEventListener('click', async () => {
      if (!confirm('Reset correlation calibration parameters to factory defaults?')) return;
      try {
        const res = await fetch('/api/live/analytics/validation/config/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ updated_by: 'Operator' })
        });
        if (res.ok) {
          showToast('Calibration parameters reset to defaults', 'info');
          await loadValidationData();
        } else {
          showToast('Failed to reset calibration', 'warning');
        }
      } catch (err) {
        showToast(`Error resetting calibration: ${err.message}`, 'warning');
      }
    });
  }

  const btnInspectDiag = container.querySelector('#btn-inspect-pair-diag');
  if (btnInspectDiag) {
    btnInspectDiag.addEventListener('click', async () => {
      const srcId = container.querySelector('#diag-select-src')?.value;
      const tgtId = container.querySelector('#diag-select-tgt')?.value;
      const resultBox = container.querySelector('#diag-inspection-result');
      if (!resultBox) return;
      if (!srcId || !tgtId) {
        showToast('Select both source and target cameras to inspect', 'warning');
        return;
      }
      try {
        const res = await fetch(`/api/live/analytics/correlation/diagnostics?source_id=${encodeURIComponent(srcId)}&target_id=${encodeURIComponent(tgtId)}`);
        if (res.ok) {
          const data = await res.json();
          const d = data.diagnostics || {};
          const isAccept = d.is_acceptable;
          const color = isAccept ? '#10b981' : '#f59e0b';
          resultBox.style.display = 'block';
          resultBox.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.25rem;">
              <strong>${escapeHtml(srcId)} ➔ ${escapeHtml(tgtId)}</strong>
              <span class="mono" style="font-weight: 700; color: ${color};">${escapeHtml(d.code || 'UNKNOWN')}</span>
            </div>
            <div>${escapeHtml(d.reason || 'No diagnostic message')}</div>
            <div style="font-size: 0.68rem; color: var(--text-muted); margin-top: 0.2rem;">
              Activity State: ${escapeHtml(d.hypothesis || '')}
            </div>
          `;
        } else {
          showToast('Diagnostic evaluation failed', 'warning');
        }
      } catch (err) {
        showToast(`Error inspecting diagnostic: ${err.message}`, 'warning');
      }
    });
  }

  // Stage 12.3.6 Environmental Robustness Handlers
  loadRobustnessData();

  const btnRunRobustness = container.querySelector('#btn-run-robustness-suite');
  if (btnRunRobustness) {
    btnRunRobustness.addEventListener('click', async () => {
      btnRunRobustness.disabled = true;
      const oldText = btnRunRobustness.innerHTML;
      btnRunRobustness.innerHTML = '⏳ Evaluating 10 Scenarios...';
      const intensity = parseFloat(container.querySelector('#robustness-intensity-select')?.value || '0.5');
      try {
        const res = await fetch('/api/live/analytics/robustness/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ intensity: intensity, seed: 42, executed_by: 'Operator' })
        });
        if (res.ok) {
          const report = await res.json();
          showToast(`Robustness suite completed: ${report.passed_scenarios}/${report.total_scenarios} scenarios operational (Score: ${report.suite_robustness_score})`, 'success');
          await loadRobustnessData();
        } else {
          const err = await res.json();
          showToast(`Robustness evaluation error: ${err.detail || 'Failed to run'}`, 'warning');
        }
      } catch (err) {
        showToast(`Robustness error: ${err.message}`, 'warning');
      } finally {
        btnRunRobustness.disabled = false;
        btnRunRobustness.innerHTML = oldText;
      }
    });
  }

  const btnRefreshRob = container.querySelector('#btn-refresh-robustness');
  if (btnRefreshRob) {
    btnRefreshRob.addEventListener('click', async () => {
      await loadRobustnessData();
      showToast('Environmental robustness refreshed', 'info', 1200);
    });
  }

  // Stage 12.3.7: ROI Intelligence Modal Events
  const closeRoiModalBtn = container.querySelector('#btn-close-roi-modal');
  const roiModalBackdrop = container.querySelector('#camera-roi-modal');
  const roiDrawingCanvas = container.querySelector('#roi-drawing-canvas');
  const btnRoiUndo = container.querySelector('#btn-roi-undo');
  const btnRoiClear = container.querySelector('#btn-roi-clear');
  const btnRoiClosePoly = container.querySelector('#btn-roi-close-poly');
  const btnRoiRefreshSnapshot = container.querySelector('#btn-roi-refresh-snapshot');
  const roiFormCreate = container.querySelector('#roi-form-create');
  const roiSensitivitySlider = container.querySelector('#roi-input-sensitivity');
  const roiTypeOptions = container.querySelectorAll('.roi-type-option');

  if (closeRoiModalBtn) closeRoiModalBtn.addEventListener('click', closeRoiModal);
  if (roiModalBackdrop) {
    roiModalBackdrop.addEventListener('click', (e) => {
      if (e.target === roiModalBackdrop) closeRoiModal();
    });
  }

  if (roiDrawingCanvas) {
    roiDrawingCanvas.addEventListener('click', handleRoiCanvasClick);
    roiDrawingCanvas.addEventListener('mousemove', handleRoiCanvasMouseMove);
    roiDrawingCanvas.addEventListener('dblclick', handleRoiCanvasDblClick);
  }

  if (btnRoiUndo) btnRoiUndo.addEventListener('click', handleRoiUndo);
  if (btnRoiClear) btnRoiClear.addEventListener('click', handleRoiClear);
  if (btnRoiClosePoly) btnRoiClosePoly.addEventListener('click', handleRoiClosePoly);
  if (btnRoiRefreshSnapshot) btnRoiRefreshSnapshot.addEventListener('click', refreshRoiSnapshot);

  if (roiSensitivitySlider) {
    roiSensitivitySlider.addEventListener('input', (e) => {
      const val = parseFloat(e.target.value) || 1.0;
      liveState.roiSensitivity = val;
      const lbl = document.getElementById('roi-sensitivity-label');
      if (lbl) lbl.textContent = `${val.toFixed(2)}x`;
    });
  }

  roiTypeOptions.forEach((opt) => {
    opt.addEventListener('click', () => {
      roiTypeOptions.forEach((o) => o.classList.remove('selected'));
      opt.classList.add('selected');
      liveState.roiSelectedType = opt.getAttribute('data-type') || 'MONITORED';
      drawRoiCanvas();
    });
  });

  if (roiFormCreate) {
    roiFormCreate.addEventListener('submit', handleSaveRoiSubmit);
  }

  // Stage 12.3.8 ROI Anomaly Intelligence Handlers
  const btnRunRoiVal = container.querySelector('#btn-run-roi-val-suite');
  const btnRefreshRoiAnom = container.querySelector('#btn-refresh-roi-anomalies');
  const btnCloseInspect = container.querySelector('#btn-close-inspect-modal');
  const formInspectAck = container.querySelector('#inspect-ack-form');
  const roiFilterStrip = container.querySelector('#roi-event-filter-strip');

  if (btnRunRoiVal) btnRunRoiVal.addEventListener('click', handleRunRoiValidationSuite);
  if (btnRefreshRoiAnom) btnRefreshRoiAnom.addEventListener('click', loadRoiAnomalyDashboard);
  const btnRefreshDiag = document.getElementById('btn-refresh-diagnostics');
  if (btnRefreshDiag) btnRefreshDiag.addEventListener('click', loadPerformanceDiagnostics);
  if (btnCloseInspect) btnCloseInspect.addEventListener('click', closeInspectModal);
  if (formInspectAck) formInspectAck.addEventListener('submit', handleAcknowledgeRoiEventSubmit);

  if (roiFilterStrip) {
    roiFilterStrip.querySelectorAll('.roi-event-filter-pill').forEach((pill) => {
      pill.addEventListener('click', () => {
        roiFilterStrip.querySelectorAll('.roi-event-filter-pill').forEach((p) => p.classList.remove('active'));
        pill.classList.add('active');
        currentRoiEventFilter = pill.getAttribute('data-filter') || 'ALL';
        loadRoiEventsTable(currentRoiEventFilter);
      });
    });
  }

  // Initial load of ROI Anomaly Dashboard
  loadRoiAnomalyDashboard();
}

function handleGlobalKeyDown(e) {
  if (e.key === 'Escape') {
    closeFullscreenModal();
    closeCameraModal();
    closeDemoModal();
    closeChangeSourceModal();
    closeAnalyticsPreviewModal();
    closeCameraAnalyticsModal();
    closeTopologyModal();
    closeRoiModal();
    closeInspectModal();
    closeEventsDrawer();
  }
}

function setGridLayout(layoutClass) {
  liveState.gridLayout = layoutClass;
  const grid = document.getElementById('cameras-grid-container');
  const label = document.getElementById('grid-layout-label');
  if (grid) {
    grid.className = `camera-grid ${layoutClass}`;
    grid.querySelectorAll('.camera-card').forEach((c) => {
      c.classList.remove('active-focus');
      c.style.display = '';
    });
  }
  if (label) {
    const names = {
      'grid-1': '1-Cam Focus',
      'grid-2': '2-Cam (1x2)',
      'grid-4': '4-Cam Grid (2x2)',
      'grid-9': '9-Cam Grid (3x3)',
    };
    label.textContent = `Layout: ${names[layoutClass] || layoutClass}`;
  }
}

async function loadAvailableSources() {
  try {
    const res = await fetch('/api/live/demo/sources');
    if (!res.ok) return;
    const data = await res.json();
    liveState.availableSources = data.sources || [];

    // Populate the dropdown in Add Demo Camera modal
    const select = document.getElementById('demo-select-video');
    if (select && liveState.availableSources.length > 0) {
      select.innerHTML = liveState.availableSources
        .slice(0, 100)
        .map((s) => `
          <option value="${s.absolute_path}">${escapeHtml(s.filename)} — [${s.category}] (${s.size_mb} MB)</option>
        `)
        .join('');
    }
  } catch (e) {
    console.warn('Failed to load available surveillance sources:', e);
  }
}

async function loadCamerasData() {
  const container = document.getElementById('cameras-grid-container');
  const kpiTotal = document.getElementById('kpi-total-cameras');
  const kpiOnline = document.getElementById('kpi-online-cameras');
  const kpiOffline = document.getElementById('kpi-offline-cameras');

  try {
    const res = await fetch('/api/live/cameras');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    const previousCameras = liveState.cameras;
    liveState.cameras = data.cameras || [];
    liveState.totalCameras = data.total_cameras || 0;
    liveState.onlineCameras = data.online_cameras || 0;
    liveState.offlineCameras = data.offline_cameras || 0;

    if (kpiTotal) kpiTotal.textContent = liveState.totalCameras;
    if (kpiOnline) kpiOnline.textContent = liveState.onlineCameras;
    if (kpiOffline) kpiOffline.textContent = liveState.offlineCameras;

    // Update demo control panel telemetry
    updateDemoTelemetryStrip();
    populateChartCameraDropdown();

    if (container) {
      updateCamerasGrid(container, liveState.cameras, previousCameras);
    }
  } catch (err) {
    if (container && liveState.cameras.length === 0) {
      container.innerHTML = `
        <div style="color: var(--color-danger); padding: 2rem; text-align: center; grid-column: 1 / -1;">
          Failed to load camera registry: ${err.message}. Check backend API connection.
        </div>
      `;
    }
  }
}

export function cleanupLivePage() {
  if (liveState.pollTimer) {
    clearInterval(liveState.pollTimer);
    liveState.pollTimer = null;
  }
  if (liveState.analyticsPollTimer) {
    clearInterval(liveState.analyticsPollTimer);
    liveState.analyticsPollTimer = null;
  }
  if (liveState.roiPollerTimer) {
    clearInterval(liveState.roiPollerTimer);
    liveState.roiPollerTimer = null;
  }
  liveState.hasInitializedAlerts = false;
  liveState.notifiedEventIds.clear();
}

function updateDemoTelemetryStrip() {
  const simCams = liveState.cameras.filter((c) => c.is_demo);
  const playingCams = simCams.filter((c) => (c.playback_state === 'PLAYING') || (c.status === 'connected' && !c.is_paused));
  const pausedCams = simCams.filter((c) => (c.playback_state === 'PAUSED') || (c.status === 'connected' && c.is_paused));
  const stoppedCams = simCams.filter((c) => (c.playback_state === 'STANDBY' || c.playback_state === 'DISCONNECTED' || (c.status === 'disconnected' && c.playback_state !== 'CONNECTING')));

  const elTotal = document.getElementById('demo-stat-total');
  const elPlaying = document.getElementById('demo-stat-playing');
  const elPaused = document.getElementById('demo-stat-paused');
  const elStopped = document.getElementById('demo-stat-stopped');

  if (elTotal) elTotal.textContent = simCams.length;
  if (elPlaying) elPlaying.textContent = playingCams.length;
  if (elPaused) elPaused.textContent = pausedCams.length;
  if (elStopped) elStopped.textContent = stoppedCams.length;
}

/**
 * Smart DOM reconciliation:
 * Updates dynamic telemetry and control states without reloading <img> tags.
 */
function updateCamerasGrid(container, cameras, previousCameras) {
  if (cameras.length === 0) {
    container.innerHTML = `
      <div style="text-align: center; padding: 4rem 1.5rem; background: var(--bg-surface); border-radius: var(--radius-md); border: 1px dashed var(--border-subtle); grid-column: 1 / -1;">
        <div style="font-size: 2.75rem; margin-bottom: 0.75rem;">📹</div>
        <h3 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem; color: var(--text-primary);">
          No CCTV Cameras Active in Registry
        </h3>
        <p style="color: var(--text-secondary); max-width: 540px; margin: 0 auto 1.5rem auto; font-size: 0.88rem; line-height: 1.5;">
          Launch 4 distinct border sector surveillance streams from the dataset or register physical IP RTSP cameras to establish real-time monitoring.
        </p>
        <div style="display: flex; gap: 0.75rem; justify-content: center; flex-wrap: wrap;">
          <button class="btn-primary" id="btn-empty-quick-demo" style="display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.5rem 1.25rem;">
            <span>⚡</span>
            <span>Launch 4 Border Sector Cameras</span>
          </button>
          <button class="filter-btn" id="btn-empty-register" style="display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.5rem 1.25rem;">
            <span>➕</span>
            <span>Register RTSP Camera</span>
          </button>
        </div>
      </div>
    `;

    const emptyQuick = container.querySelector('#btn-empty-quick-demo');
    const emptyReg = container.querySelector('#btn-empty-register');
    if (emptyQuick) emptyQuick.addEventListener('click', handleQuickDemoSetup);
    if (emptyReg) emptyReg.addEventListener('click', () => openCameraModal('register'));
    return;
  }

  const existingCardIds = new Set(
    Array.from(container.querySelectorAll('.camera-card')).map((el) => el.getAttribute('data-camera-id'))
  );
  const currentCameraIds = new Set(cameras.map((c) => c.camera_id));

  const needsFullRender =
    existingCardIds.size !== currentCameraIds.size ||
    ![...currentCameraIds].every((id) => existingCardIds.has(id));

  if (needsFullRender) {
    container.innerHTML = cameras.map((cam) => renderCameraCardHtml(cam)).join('');
    attachGridCardHandlers(container, cameras);
  } else {
    // Incremental update of dynamic telemetry without unneeded stream reloads
    cameras.forEach((cam) => {
      const card = container.querySelector(`.camera-card[data-camera-id="${cam.camera_id}"]`);
      if (!card) return;

      const isOnline = cam.status === 'connected';
      const isConnecting = !isOnline && (cam.status === 'connecting' || cam.playback_state === 'CONNECTING');
      const isError = !isOnline && !isConnecting && (cam.status === 'error' || cam.playback_state === 'ERROR');
      const isPaused = Boolean(cam.is_paused) || cam.playback_state === 'PAUSED';

      const currentSource = cam.video_filename || cam.rtsp_url || '';
      const useSnapshot = liveState.gridLayout === 'grid-9' || liveState.cameras.length > 4;
      const targetStageState = isOnline
        ? (useSnapshot ? 'snapshot' : 'stream')
        : isConnecting
        ? 'connecting'
        : isError
        ? 'error'
        : 'standby';

      const prevRenderedSource = card.getAttribute('data-rendered-source') || '';
      const hasDisconnectBtn = Boolean(card.querySelector('.btn-disconnect'));
      const prevRenderedStage = card.getAttribute('data-rendered-stage') || '';
      const prevRenderedError = card.getAttribute('data-rendered-error') || '';
      const currentError = cam.error_message || '';

      const forceRefresh = Boolean(liveState.forceStageRefresh[cam.camera_id]);
      const sourceChanged = prevRenderedSource !== currentSource || forceRefresh;
      const onlineChanged = hasDisconnectBtn !== isOnline;
      const stageChanged =
        prevRenderedStage !== targetStageState ||
        (!isOnline && prevRenderedError !== currentError);

      const activeEvt = (liveState.activeAnomalyEvents || []).find((e) => e.camera_id === cam.camera_id);
      const hasActiveAnomaly = Boolean(activeEvt);

      card.className = `camera-card ${isOnline ? 'online' : isError ? 'error' : ''} ${hasActiveAnomaly ? 'has-active-anomaly' : ''}`;

      // Update Camera Anomaly Indicator Badge
      const anomBadge = card.querySelector(`#camera-anomaly-badge-${cam.camera_id}`);
      if (anomBadge) {
        if (hasActiveAnomaly) {
          const zVal = Number(activeEvt.peak_z_score !== undefined ? activeEvt.peak_z_score : (activeEvt.z_score || 0));
          const zSign = zVal > 0 ? '+' : '';
          anomBadge.textContent = `⚠ ACTIVE DEV (Z: ${zSign}${zVal.toFixed(1)})`;
          anomBadge.style.display = 'inline-flex';
        } else {
          anomBadge.style.display = 'none';
        }
      }

      // Update Live Indicator
      const liveBadge = card.querySelector('.live-indicator');
      if (liveBadge) {
        if (isOnline) {
          if (isPaused) {
            liveBadge.className = 'live-indicator paused';
            liveBadge.innerHTML = `<span>⏸️ PAUSED</span>`;
          } else {
            liveBadge.className = `live-indicator ${cam.is_demo ? 'demo' : 'live'}`;
            liveBadge.innerHTML = `<span class="live-dot"></span><span>${cam.is_demo ? 'SIMULATED LIVE' : 'LIVE'}</span>`;
          }
        } else if (isConnecting) {
          liveBadge.className = 'live-indicator connecting';
          liveBadge.innerHTML = `<span>⏳ CONNECTING...</span>`;
        } else if (isError) {
          liveBadge.className = 'live-indicator warning';
          liveBadge.innerHTML = `<span>⚠️ STREAM ALERT</span>`;
        } else {
          liveBadge.className = 'live-indicator offline';
          liveBadge.innerHTML = `<span>⏹️ STANDBY</span>`;
        }
      }

      // Update Camera Name & Tooltip
      const nameEl = card.querySelector('.camera-name');
      if (nameEl && cam.camera_name) {
        nameEl.textContent = cam.camera_name;
        nameEl.title = cam.camera_name;
      }

      // Update Source Filename (SRC)
      const srcEl = card.querySelector('.camera-source-name');
      if (srcEl && srcEl.textContent !== currentSource) {
        srcEl.textContent = currentSource;
        srcEl.title = currentSource;
      }

      // Update FPS & Resolution
      const fpsEl = card.querySelector('.card-fps-val');
      const resEl = card.querySelector('.card-res-val');
      if (fpsEl) fpsEl.textContent = cam.fps !== undefined && cam.fps !== null ? `${cam.fps} fps` : '-- fps';
      if (resEl) resEl.textContent = cam.resolution || '--';

      // Update Frame position
      const frameEl = card.querySelector('.card-frame-val');
      if (frameEl) {
        if (cam.current_frame_pos > 0) {
          frameEl.textContent = cam.total_frames
            ? `Frame ${cam.current_frame_pos} / ${cam.total_frames}`
            : `Frame ${cam.current_frame_pos}`;
        } else if (isConnecting) {
          frameEl.textContent = 'Frame 0 / --';
        } else {
          frameEl.textContent = '';
        }
      }

      // Update Status Pill in Footer
      const statusPill = card.querySelector('.camera-footer-row-loc .status-pill');
      if (statusPill) {
        statusPill.className = `status-pill ${isOnline ? (isPaused ? 'warning' : 'connected') : (isError ? 'warning' : isConnecting ? 'info' : 'disconnected')}`;
        statusPill.textContent = isOnline ? (isPaused ? 'PAUSED' : 'STREAMING') : (isError ? 'STANDBY' : isConnecting ? 'CONNECTING' : 'DISCONNECTED');
      }

      // If online/offline status changed, re-render controls group cleanly (Connect <-> Stop/Pause/Speed)
      if (onlineChanged) {
        const controlsGroup = card.querySelector('.camera-controls-group');
        if (controlsGroup) {
          controlsGroup.outerHTML = renderControlsGroupHtml(cam);
          attachControlsGroupHandlers(card, cam);
        }
      } else {
        // Update Pause / Resume button icon, text, and data-is-paused attribute
        const pauseBtn = card.querySelector(`#btn-pause-${cam.camera_id}`);
        if (pauseBtn) {
          pauseBtn.setAttribute('data-is-paused', isPaused ? 'true' : 'false');
          pauseBtn.innerHTML = isPaused ? '▶️ Resume' : '⏸️ Pause';
          pauseBtn.title = isPaused ? 'Resume simulated playback' : 'Pause simulated playback';
        }

        // Update active playback speed pill
        const speedPills = card.querySelectorAll('.speed-pill');
        speedPills.forEach((p) => {
          const sp = parseFloat(p.getAttribute('data-speed'));
          if (Math.abs(sp - (cam.playback_speed || 1.0)) < 0.05) {
            p.classList.add('active');
          } else {
            p.classList.remove('active');
          }
        });
      }

      // Refresh video stage when transitioning online/offline, changing stage state, or switching source
      const stage = card.querySelector('.camera-video-stage');
      if (stage && (stageChanged || (isOnline && sourceChanged) || (forceRefresh && isOnline))) {
        const existingImg = stage.querySelector('img.camera-feed');
        if (existingImg) existingImg.src = '';
        stage.innerHTML = renderStageContent(cam);
        attachStageOnlyHandlers(card, cam);
        if (isOnline) {
          liveState.forceStageRefresh[cam.camera_id] = false;
        }
      }

      card.setAttribute('data-rendered-source', currentSource);
      card.setAttribute('data-rendered-online', isOnline ? 'true' : 'false');
      card.setAttribute('data-rendered-stage', targetStageState);
      card.setAttribute('data-rendered-error', currentError);

      // Refresh fullscreen stream if open for this camera and source changed
      if (liveState.fullscreenCameraId === cam.camera_id && sourceChanged && isOnline) {
        const fsImg = document.getElementById('fs-camera-img');
        if (fsImg) {
          fsImg.src = `/api/live/cameras/${cam.camera_id}/stream?t=${Date.now()}`;
        }
      }
    });
  }

  // Update fullscreen view telemetry if open
  if (liveState.fullscreenCameraId) {
    const fsCam = cameras.find((c) => c.camera_id === liveState.fullscreenCameraId);
    if (fsCam) {
      const fsFps = document.getElementById('fs-camera-fps');
      const fsRes = document.getElementById('fs-camera-res');
      if (fsFps) fsFps.textContent = fsCam.fps !== undefined && fsCam.fps !== null ? `${fsCam.fps} fps` : '-- fps';
      if (fsRes && fsCam.resolution) fsRes.textContent = fsCam.resolution;
    }
  }
}

function renderControlsGroupHtml(cam) {
  const isOnline = cam.status === 'connected';
  const isPaused = Boolean(cam.is_paused) || cam.playback_state === 'PAUSED';
  const speed = cam.playback_speed || 1.0;

  return `
          <div class="camera-controls-group">
            ${
              cam.is_demo && isOnline
                ? `<div class="speed-pill-group" data-camera-id="${cam.camera_id}">
                     <button class="speed-pill ${Math.abs(speed - 0.5) < 0.05 ? 'active' : ''}" data-speed="0.5" title="0.5x Slow Motion">0.5x</button>
                     <button class="speed-pill ${Math.abs(speed - 1.0) < 0.05 ? 'active' : ''}" data-speed="1.0" title="1.0x Normal Speed">1x</button>
                     <button class="speed-pill ${Math.abs(speed - 1.5) < 0.05 ? 'active' : ''}" data-speed="1.5" title="1.5x Fast Speed">1.5x</button>
                     <button class="speed-pill ${Math.abs(speed - 2.0) < 0.05 ? 'active' : ''}" data-speed="2.0" title="2.0x Double Speed">2x</button>
                   </div>
                   <button id="btn-pause-${cam.camera_id}" class="filter-btn btn-pause-toggle" data-camera-id="${cam.camera_id}" data-is-paused="${isPaused ? 'true' : 'false'}" style="padding: 0.3rem 0.6rem; font-size: 0.75rem;" title="${isPaused ? 'Resume playback' : 'Pause playback'}">
                     ${isPaused ? '▶️ Resume' : '⏸️ Pause'}
                   </button>`
                : ''
            }
            ${
              isOnline
                ? `<button id="btn-disconnect-${cam.camera_id}" class="filter-btn btn-disconnect" data-camera-id="${cam.camera_id}" style="color: #f97316; border-color: rgba(249, 115, 22, 0.4); padding: 0.3rem 0.6rem; font-size: 0.75rem;" title="Disconnect stream">
                     ⏹️ Stop
                   </button>`
                : `<button id="btn-connect-${cam.camera_id}" class="btn-primary btn-connect" data-camera-id="${cam.camera_id}" style="padding: 0.3rem 0.65rem; font-size: 0.75rem;" title="Start / Connect stream">
                     ▶️ Connect
                   </button>`
            }
            <button id="btn-edit-${cam.camera_id}" class="filter-btn btn-edit" data-camera-id="${cam.camera_id}" style="padding: 0.3rem 0.55rem; font-size: 0.75rem;" title="Edit camera metadata">
              ✏️
            </button>
            <button id="btn-delete-${cam.camera_id}" class="filter-btn btn-delete" data-camera-id="${cam.camera_id}" style="padding: 0.3rem 0.5rem; color: var(--text-muted); font-size: 0.75rem;" title="Delete camera">
              🗑️
            </button>
            <button class="filter-btn btn-camera-roi" data-camera-id="${cam.camera_id}" style="padding: 0.3rem 0.5rem; font-size: 0.72rem; color: #10b981; border-color: rgba(16, 185, 129, 0.4);" title="Configure Region of Interest (ROI) polygon zones">
              📐 ROI
            </button>
          </div>`;
}

function renderCameraCardHtml(cam) {
  const isOnline = cam.status === 'connected';
  const isConnecting = cam.status === 'connecting' || cam.playback_state === 'CONNECTING';
  const isError = cam.status === 'error' || cam.playback_state === 'ERROR';
  const isPaused = Boolean(cam.is_paused) || cam.playback_state === 'PAUSED';
  const speed = cam.playback_speed || 1.0;

  const liveBadgeClass = isOnline
    ? isPaused
      ? 'live-indicator paused'
      : cam.is_demo
      ? 'live-indicator demo'
      : 'live-indicator live'
    : isConnecting
    ? 'live-indicator connecting'
    : isError
    ? 'live-indicator warning'
    : 'live-indicator offline';

  const liveBadgeText = isOnline
    ? isPaused
      ? 'PAUSED'
      : cam.is_demo
      ? 'SIMULATED LIVE'
      : 'LIVE'
    : isConnecting
    ? 'CONNECTING...'
    : isError
    ? 'STREAM ALERT'
    : 'STANDBY';

  const fpsText = cam.fps !== undefined ? `${cam.fps} fps` : '-- fps';
  const resText = cam.resolution || '--';

  const activeEvt = (liveState.activeAnomalyEvents || []).find((e) => e.camera_id === cam.camera_id);
  const hasActiveAnomaly = Boolean(activeEvt);
  const anomalyBadgeStyle = hasActiveAnomaly ? 'display: inline-flex;' : 'display: none;';
  const zVal = activeEvt ? Number(activeEvt.peak_z_score !== undefined ? activeEvt.peak_z_score : (activeEvt.z_score || 0)) : 0;
  const zSign = zVal > 0 ? '+' : '';
  const anomalyBadgeText = activeEvt ? `⚠ ACTIVE DEV (Z: ${zSign}${zVal.toFixed(1)})` : '⚠ ACTIVE DEV';

  const sourceStr = cam.video_filename || cam.rtsp_url || '';
  const useSnapshot = liveState.gridLayout === 'grid-9' || liveState.cameras.length > 4;
  const stageState = isOnline
    ? (useSnapshot ? 'snapshot' : 'stream')
    : isConnecting
    ? 'connecting'
    : isError
    ? 'error'
    : 'standby';

  return `
    <div class="camera-card ${isOnline ? 'online' : isError ? 'error' : ''} ${hasActiveAnomaly ? 'has-active-anomaly' : ''}" data-camera-id="${cam.camera_id}" data-rendered-source="${escapeHtml(sourceStr)}" data-rendered-online="${isOnline ? 'true' : 'false'}" data-rendered-stage="${stageState}" data-rendered-error="${escapeHtml(cam.error_message || '')}">
      <!-- 1. TOP HEADER (SURVEILLANCE HUD) -->
      <div class="camera-card-header">
        <div class="camera-card-header-main">
          <div class="camera-card-identity">
            <div class="${liveBadgeClass}" title="Status: ${liveBadgeText}">
              ${!isPaused && isOnline ? '<span class="live-dot"></span>' : ''}
              <span>${liveBadgeText}</span>
            </div>
            <span class="camera-name" title="${escapeHtml(cam.camera_name)}">${escapeHtml(cam.camera_name)}</span>
            <span class="mono camera-id-pill">${escapeHtml(cam.camera_id)}</span>
            <span class="mono roi-badge" id="roi-badge-${cam.camera_id}" style="font-size: 0.62rem; padding: 0.1rem 0.35rem; border-radius: 3px; background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); display: none;">ROI: 0</span>
            <span class="mono camera-anomaly-badge" id="camera-anomaly-badge-${cam.camera_id}" style="${anomalyBadgeStyle}" title="Active Motion Deviation">${anomalyBadgeText}</span>
          </div>
          <div class="camera-card-actions">
            <span class="camera-telemetry-tag mono">
              <span class="card-res-val">${resText}</span> @ <span class="card-fps-val">${fpsText}</span>
            </span>
            <button id="btn-fs-${cam.camera_id}" class="filter-btn btn-fullscreen" data-camera-id="${cam.camera_id}" title="Fullscreen view" style="padding: 0.2rem 0.45rem; font-size: 0.75rem;">
              ⛶
            </button>
          </div>
        </div>
      </div>

      <!-- 2. VIDEO AREA -->
      <div class="camera-video-stage" id="stage-${cam.camera_id}">
        ${renderStageContent(cam)}
      </div>

      <!-- 3. BOTTOM SECTION -->
      <div class="camera-card-footer">
        <!-- Location & Status Row -->
        <div class="camera-footer-row-loc">
          <div class="camera-location-label" title="${escapeHtml(cam.location_description || 'Border Surveillance Zone')}">
            <span>📍</span>
            <span style="font-weight: 600; color: var(--text-primary);">${escapeHtml(cam.location_description || 'Border Surveillance Zone')}</span>
          </div>

          <div style="display: flex; align-items: center; gap: 0.4rem;">
            <span class="mono card-frame-val" style="font-size: 0.72rem; color: var(--text-muted);">
              ${cam.current_frame_pos ? (cam.total_frames ? `Frame ${cam.current_frame_pos} / ${cam.total_frames}` : `Frame ${cam.current_frame_pos}`) : ''}
            </span>
            <span class="status-pill ${isOnline ? (isPaused ? 'warning' : 'connected') : (isError ? 'warning' : isConnecting ? 'info' : 'disconnected')}" style="font-size: 0.68rem; padding: 0.12rem 0.45rem;">
              ${isOnline ? (isPaused ? 'PAUSED' : 'STREAMING') : (isError ? 'STANDBY' : isConnecting ? 'CONNECTING' : 'DISCONNECTED')}
            </span>
          </div>
        </div>

        <!-- Middle Source Row for Simulated Feeds -->
        ${
          cam.is_demo
            ? `<div class="camera-footer-row-source">
                 <div style="display: flex; align-items: center; gap: 0.35rem; min-width: 0; flex: 1;">
                   <span style="color: var(--text-muted); font-size: 0.68rem; flex-shrink: 0;">SRC:</span>
                   <span class="mono camera-source-name" title="${escapeHtml(cam.video_filename || cam.rtsp_url)}">${escapeHtml(cam.video_filename || cam.rtsp_url)}</span>
                 </div>
                 <button class="filter-btn btn-change-source" data-camera-id="${cam.camera_id}" style="padding: 0.15rem 0.45rem; font-size: 0.68rem; flex-shrink: 0;" title="Change video source">
                   🔄 Switch
                 </button>
               </div>`
            : `<div class="mono" style="font-size: 0.68rem; color: var(--text-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${escapeHtml(cam.rtsp_url)}">
                 RTSP: ${escapeHtml(cam.rtsp_url)}
               </div>`
        }

        <!-- Primary Controls Row -->
        <div class="camera-footer-row-controls">
          ${renderControlsGroupHtml(cam)}

          <button class="filter-btn btn-tile-metrics-toggle" data-camera-id="${cam.camera_id}" style="padding: 0.25rem 0.5rem; font-size: 0.7rem; color: var(--text-muted);" title="Toggle telemetry metrics">
            ⚡ Metrics
          </button>
        </div>

        <!-- Collapsible Motion Telemetry Block (Preserves all elements for updates) -->
        <div class="camera-footer-row-motion" id="motion-row-${cam.camera_id}" style="display: none; flex-direction: column; gap: 0.25rem; font-size: 0.7rem; background: var(--bg-base); padding: 0.35rem 0.5rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle); margin-top: 0.25rem;">
          <!-- Top row: Percentage & preview / details buttons -->
          <div style="display: flex; align-items: center; justify-content: space-between; gap: 0.35rem;">
            <div style="display: flex; align-items: center; gap: 0.35rem; color: var(--text-secondary);" class="mono">
              <span>⚡</span>
              <span id="motion-pct-${cam.camera_id}" style="font-weight: 600;">Motion: 0.0%</span>
              <span style="color: var(--text-muted);" id="motion-cnt-${cam.camera_id}">(0 reg)</span>
              <span style="color: var(--color-cyan);" id="motion-fps-${cam.camera_id}">@ 0.0 fps</span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.25rem;">
              <button class="filter-btn btn-analytics-preview" data-camera-id="${cam.camera_id}" style="padding: 0.12rem 0.35rem; font-size: 0.65rem; color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.4);" title="View real-time motion bounding boxes and mask">
                🎯 Preview
              </button>
              <button class="filter-btn btn-camera-analytics" data-camera-id="${cam.camera_id}" style="padding: 0.12rem 0.35rem; font-size: 0.65rem; color: #a855f7; border-color: rgba(168, 85, 247, 0.4);" title="Inspect temporal activity and moving averages">
                📊 Stats
              </button>
            </div>
          </div>

          <!-- Progress Bar: Normalized Motion Energy (0-100) -->
          <div class="motion-energy-bar-wrap">
            <div id="motion-energy-bar-${cam.camera_id}" class="motion-energy-bar" style="width: 0%; background: #10b981;"></div>
          </div>

          <!-- Quantitative Energy & Trend Row -->
          <div class="camera-footer-row-energy" id="energy-row-${cam.camera_id}" style="display: flex; align-items: center; justify-content: space-between; gap: 0.35rem; font-size: 0.67rem; font-family: var(--font-mono);">
            <div style="display: flex; align-items: center; gap: 0.35rem;">
              <span style="color: var(--text-muted);">Energy:</span>
              <span id="motion-energy-val-${cam.camera_id}" style="font-weight: 700; color: #10b981;">0.0</span>
              <span id="motion-intensity-badge-${cam.camera_id}" class="intensity-pill intensity-minimal" style="font-size: 0.62rem; padding: 0.05rem 0.35rem; border-radius: 3px;">Minimal</span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.35rem;">
              <span id="motion-trend-${cam.camera_id}" class="trend-badge trend-stable" title="Activity Trend">→ STABLE</span>
              <span style="color: var(--border-subtle);">|</span>
              <span id="motion-duration-${cam.camera_id}" style="color: var(--text-secondary);" title="Continuous Movement Duration">0.0s</span>
            </div>
          </div>

          <!-- Anomaly & Baseline Telemetry Row (Stage 12.3.3) -->
          <div class="camera-footer-row-anomaly" id="anomaly-row-${cam.camera_id}" style="display: flex; align-items: center; justify-content: space-between; gap: 0.35rem; font-size: 0.65rem; font-family: var(--font-mono); margin-top: 0.2rem; padding-top: 0.2rem; border-top: 1px dashed rgba(255, 255, 255, 0.08);">
            <div style="display: flex; align-items: center; gap: 0.3rem;">
              <span class="baseline-status-badge baseline-init" id="motion-baseline-status-${cam.camera_id}" title="Adaptive Baseline Status">INIT</span>
              <span style="color: var(--text-muted);" id="motion-baseline-val-${cam.camera_id}">Base: --</span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.3rem;">
              <span style="color: var(--text-secondary);" id="motion-zscore-${cam.camera_id}">Z: 0.00</span>
              <span class="anomaly-pill anomaly-normal" id="motion-anomaly-badge-${cam.camera_id}">NORMAL</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;
}

function renderStageContent(cam) {
  const isOnline = cam.status === 'connected';
  const isConnecting = cam.status === 'connecting' || cam.playback_state === 'CONNECTING';
  const isError = cam.status === 'error' || cam.playback_state === 'ERROR';

  if (isOnline) {
    const bust = Date.now();
    if (liveState.gridLayout === 'grid-9' || liveState.cameras.length > 4) {
      return `<img src="/api/live/cameras/${cam.camera_id}/frame?t=${bust}" class="camera-feed snapshot-feed" data-camera-id="${cam.camera_id}" alt="${escapeHtml(cam.camera_name)}" />`;
    }
    return `<img src="/api/live/cameras/${cam.camera_id}/stream?t=${bust}" class="camera-feed" data-camera-id="${cam.camera_id}" alt="${escapeHtml(cam.camera_name)}" />`;
  }

  return `
    <div class="camera-placeholder">
      <div class="camera-placeholder-icon">${isError ? '⚠️' : isConnecting ? '⏳' : '📹'}</div>
      <div class="camera-placeholder-title">${isError ? 'Stream Connection Error' : isConnecting ? 'Establishing Connection...' : 'Camera Standby'}</div>
      <div class="camera-placeholder-msg">
        ${escapeHtml(cam.error_message || (isConnecting ? 'Opening capture handle...' : 'Click Connect below to start live stream.'))}
      </div>
      ${
        !isConnecting
          ? `<button class="btn-primary btn-stage-connect" data-camera-id="${cam.camera_id}" style="margin-top: 0.5rem; padding: 0.35rem 0.85rem; font-size: 0.78rem;">
               ▶️ Connect Feed
             </button>`
          : ''
      }
    </div>
  `;
}

function attachGridCardHandlers(container, cameras) {
  cameras.forEach((cam) => {
    const card = container.querySelector(`.camera-card[data-camera-id="${cam.camera_id}"]`);
    if (card) attachStageHandlers(card, cam);
  });
}

function attachStageOnlyHandlers(card, cam) {
  const cid = cam.camera_id;
  const stageConnectBtn = card.querySelector(`.btn-stage-connect[data-camera-id="${cid}"]`);
  if (stageConnectBtn) {
    stageConnectBtn.addEventListener('click', () => handleConnectCamera(cid));
  }

  // Snapshot loop for dense multi-camera grid (avoids HTTP/1.1 socket exhaustion)
  const img = card.querySelector('.snapshot-feed');
  if (img) {
    const nextSnapshot = () => {
      if (!img.isConnected) return;
      setTimeout(() => {
        if (!img.isConnected) return;
        img.src = `/api/live/cameras/${cid}/frame?t=${Date.now()}`;
      }, 100);
    };
    img.onload = nextSnapshot;
    img.onerror = () => setTimeout(nextSnapshot, 500);
  }
}

function attachControlsGroupHandlers(card, cam) {
  const cid = cam.camera_id;
  const connectBtn = card.querySelector(`.btn-connect[data-camera-id="${cid}"]`);
  const disconnectBtn = card.querySelector(`.btn-disconnect[data-camera-id="${cid}"]`);
  const pauseBtn = card.querySelector(`.btn-pause-toggle[data-camera-id="${cid}"]`);
  const editBtn = card.querySelector(`.btn-edit[data-camera-id="${cid}"]`);
  const deleteBtn = card.querySelector(`.btn-delete[data-camera-id="${cid}"]`);
  const roiBtn = card.querySelector(`.btn-camera-roi[data-camera-id="${cid}"]`);

  if (connectBtn) {
    connectBtn.addEventListener('click', () => handleConnectCamera(cid));
  }
  if (disconnectBtn) {
    disconnectBtn.addEventListener('click', () => handleDisconnectCamera(cid));
  }
  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => handleTogglePauseCamera(cid));
  }
  if (editBtn) {
    editBtn.addEventListener('click', () => {
      const liveCam = liveState.cameras.find((c) => c.camera_id === cid) || cam;
      openCameraModal('edit', liveCam);
    });
  }
  if (deleteBtn) {
    deleteBtn.addEventListener('click', () => {
      const liveCam = liveState.cameras.find((c) => c.camera_id === cid) || cam;
      handleDeleteCamera(cid, liveCam.camera_name);
    });
  }
  if (roiBtn) {
    roiBtn.addEventListener('click', () => openRoiModal(cid));
  }

  // Speed selector handlers
  const speedPills = card.querySelectorAll(`.speed-pill-group[data-camera-id="${cid}"] .speed-pill`);
  speedPills.forEach((pill) => {
    pill.addEventListener('click', () => {
      const speed = parseFloat(pill.getAttribute('data-speed'));
      handleChangeCameraSpeed(cid, speed);
    });
  });
}

function attachStageHandlers(card, cam) {
  const cid = cam.camera_id;
  const fsBtn = card.querySelector(`.btn-fullscreen[data-camera-id="${cid}"]`);
  const changeSourceBtn = card.querySelector(`.btn-change-source[data-camera-id="${cid}"]`);

  if (fsBtn) {
    fsBtn.addEventListener('click', () => {
      const liveCam = liveState.cameras.find((c) => c.camera_id === cid) || cam;
      openFullscreenModal(liveCam);
    });
  }
  if (changeSourceBtn) {
    changeSourceBtn.addEventListener('click', () => openChangeSourceModal(cid));
  }

  attachControlsGroupHandlers(card, cam);
  attachStageOnlyHandlers(card, cam);

  const previewBtn = card.querySelector(`.btn-analytics-preview[data-camera-id="${cid}"]`);
  if (previewBtn) {
    previewBtn.addEventListener('click', () => openAnalyticsPreviewModal(cid));
  }
  const analyticsBtn = card.querySelector(`.btn-camera-analytics[data-camera-id="${cid}"]`);
  if (analyticsBtn) {
    analyticsBtn.addEventListener('click', () => openCameraAnalyticsModal(cid));
  }
  const toggleMetricsBtn = card.querySelector(`.btn-tile-metrics-toggle[data-camera-id="${cid}"]`);
  if (toggleMetricsBtn) {
    toggleMetricsBtn.addEventListener('click', () => {
      const motionRow = card.querySelector(`#motion-row-${cid}`);
      if (motionRow) {
        const isHidden = motionRow.style.display === 'none';
        motionRow.style.display = isHidden ? 'flex' : 'none';
        toggleMetricsBtn.style.color = isHidden ? 'var(--color-cyan)' : 'var(--text-muted)';
        toggleMetricsBtn.textContent = isHidden ? '⚡ Hide' : '⚡ Metrics';
      }
    });
  }
}

/* Fullscreen Modal View Handlers */
function openFullscreenModal(cam) {
  const modal = document.getElementById('camera-fullscreen-modal');
  const img = document.getElementById('fs-camera-img');
  const title = document.getElementById('fs-camera-name');
  const meta = document.getElementById('fs-camera-meta');
  const res = document.getElementById('fs-camera-res');
  const fps = document.getElementById('fs-camera-fps');
  const badge = document.getElementById('fs-live-badge');
  const badgeText = document.getElementById('fs-live-text');

  liveState.fullscreenCameraId = cam.camera_id;

  if (title) title.textContent = cam.camera_name;
  if (meta) meta.textContent = `${cam.camera_id} • ${cam.location_description || 'Border Surveillance Sector'}`;
  if (res) res.textContent = cam.resolution || '1280x720';
  if (fps) fps.textContent = cam.fps !== undefined ? `${cam.fps} fps` : '25.0 fps';

  if (badge && badgeText) {
    badge.className = `live-indicator ${cam.is_demo ? 'demo' : 'live'}`;
    badgeText.textContent = cam.is_demo ? 'SIMULATED LIVE' : 'LIVE';
  }

  if (img) {
    img.src = `/api/live/cameras/${cam.camera_id}/stream`;
  }

  if (modal) modal.style.display = 'flex';
}

function closeFullscreenModal() {
  const modal = document.getElementById('camera-fullscreen-modal');
  const img = document.getElementById('fs-camera-img');
  liveState.fullscreenCameraId = null;
  if (modal) modal.style.display = 'none';
  if (img) img.src = '';
}

/* Grid Fullscreen View Toggle */
function toggleGridFullscreen() {
  const gridSection = document.querySelector('.surveillance-grid-main') || document.getElementById('cameras-grid-container');
  if (!gridSection) return;

  const fsBtn = document.getElementById('btn-grid-fullscreen');

  if (!document.fullscreenElement && !gridSection.classList.contains('grid-fullscreen-active')) {
    if (gridSection.requestFullscreen) {
      gridSection.requestFullscreen().catch(() => {
        gridSection.classList.toggle('grid-fullscreen-active');
      });
    } else {
      gridSection.classList.toggle('grid-fullscreen-active');
    }
    if (fsBtn) fsBtn.innerHTML = '<span>🗗</span> <span>Exit Fullscreen</span>';
  } else {
    if (document.fullscreenElement && document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    }
    gridSection.classList.remove('grid-fullscreen-active');
    if (fsBtn) fsBtn.innerHTML = '<span>⛶</span> <span>Fullscreen</span>';
  }
}

if (!window.__gridFullscreenBound) {
  window.__gridFullscreenBound = true;
  document.addEventListener('fullscreenchange', () => {
    const fsBtn = document.getElementById('btn-grid-fullscreen');
    const gridSection = document.querySelector('.surveillance-grid-main') || document.getElementById('cameras-grid-container');
    if (!document.fullscreenElement) {
      if (gridSection) gridSection.classList.remove('grid-fullscreen-active');
      if (fsBtn) fsBtn.innerHTML = '<span>⛶</span> <span>Fullscreen</span>';
    } else {
      if (fsBtn) fsBtn.innerHTML = '<span>🗗</span> <span>Exit Fullscreen</span>';
    }
  });
}

/* FIXED Camera Pause / Resume Toggle */
async function handleTogglePauseCamera(cameraId) {
  try {
    // Dynamic lookup of latest camera state
    const cam = liveState.cameras.find((c) => c.camera_id === cameraId);
    const isCurrentlyPaused = cam ? Boolean(cam.is_paused) : false;
    const action = isCurrentlyPaused ? 'resume' : 'pause';

    const res = await fetch(`/api/live/cameras/${cameraId}/${action}`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    showToast(`Camera ${cameraId}: ${action}d successfully`, 'info', 1500);
    await loadCamerasData();
  } catch (err) {
    showToast(`Pause/Resume failed: ${err.message}`, 'error');
  }
}

async function handleChangeCameraSpeed(cameraId, speed) {
  try {
    const res = await fetch(`/api/live/cameras/${cameraId}/speed`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speed }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    showToast(`Camera ${cameraId} speed set to ${speed}x`, 'success', 1500);
    await loadCamerasData();
  } catch (err) {
    showToast(`Speed adjustment failed: ${err.message}`, 'error');
  }
}

/* Global Demo Operations */
async function handleGlobalStartAll() {
  try {
    showToast('Starting all simulated cameras...', 'info', 2000);
    const res = await fetch('/api/live/demo/start-all', { method: 'POST' });
    const data = await res.json();
    showToast(`Started ${data.started_cameras.length} simulated cameras`, 'success');
    await loadCamerasData();
  } catch (err) {
    showToast(`Start all failed: ${err.message}`, 'error');
  }
}

async function handleGlobalPauseAll() {
  try {
    const res = await fetch('/api/live/demo/pause-all', { method: 'POST' });
    const data = await res.json();
    showToast(`Paused ${data.paused_cameras.length} simulated cameras`, 'info');
    await loadCamerasData();
  } catch (err) {
    showToast(`Pause all failed: ${err.message}`, 'error');
  }
}

async function handleGlobalResumeAll() {
  try {
    const res = await fetch('/api/live/demo/resume-all', { method: 'POST' });
    const data = await res.json();
    showToast(`Resumed ${data.resumed_cameras.length} simulated cameras`, 'success');
    await loadCamerasData();
  } catch (err) {
    showToast(`Resume all failed: ${err.message}`, 'error');
  }
}

async function handleGlobalStopAll() {
  try {
    const res = await fetch('/api/live/demo/stop-all', { method: 'POST' });
    const data = await res.json();
    showToast(`Stopped ${data.stopped_cameras.length} simulated cameras`, 'info');
    await loadCamerasData();
  } catch (err) {
    showToast(`Stop all failed: ${err.message}`, 'error');
  }
}

async function handleGlobalResetDemo() {
  try {
    showToast('Resetting all simulated video feeds to frame 0...', 'info', 2000);
    const res = await fetch('/api/live/demo/reset', { method: 'POST' });
    const data = await res.json();
    showToast(`Reset ${data.reset_cameras.length} simulated cameras`, 'success');
    await loadCamerasData();
  } catch (err) {
    showToast(`Reset demo failed: ${err.message}`, 'error');
  }
}

/* Individual Camera Actions */
async function handleConnectCamera(cameraId) {
  try {
    showToast(`Connecting camera '${cameraId}'...`, 'info', 2000);
    const res = await fetch(`/api/live/cameras/${cameraId}/connect`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    if (data.status === 'already_connected') {
      showToast(`Camera '${cameraId}' is already active.`, 'info');
    } else {
      showToast(`Stream initiated for '${cameraId}'`, 'success');
    }
    await loadCamerasData();
  } catch (err) {
    showToast(`Connect failed: ${err.message}`, 'error');
  }
}

async function handleDisconnectCamera(cameraId) {
  try {
    const res = await fetch(`/api/live/cameras/${cameraId}/disconnect`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    showToast(`Camera '${cameraId}' disconnected safely`, 'info');
    await loadCamerasData();
  } catch (err) {
    showToast(`Disconnect failed: ${err.message}`, 'error');
  }
}

async function handleDeleteCamera(cameraId, cameraName) {
  if (!confirm(`Are you sure you want to permanently remove camera '${cameraName}' (${cameraId})?`)) {
    return;
  }

  try {
    const res = await fetch(`/api/live/cameras/${cameraId}`, { method: 'DELETE' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    showToast(`Camera '${cameraId}' removed from registry`, 'success');
    await loadCamerasData();
  } catch (err) {
    showToast(`Delete failed: ${err.message}`, 'error');
  }
}

/* 4-Sector Suggested Demo Configuration */
async function handleQuickDemoSetup() {
  const quickBtn = document.getElementById('btn-quick-demo-cameras');
  if (quickBtn) {
    quickBtn.disabled = true;
    quickBtn.textContent = '⏳ Launching 4 Feeds...';
  }

  try {
    showToast('Configuring 4 Distinct Border Surveillance Feeds...', 'info', 2500);

    if (liveState.availableSources.length === 0) {
      await loadAvailableSources();
    }

    // Identify 4 distinct surveillance videos across different categories
    const normalVid = liveState.availableSources.find((s) => s.category.includes('Normal')) || liveState.availableSources[0];
    const arrestVid = liveState.availableSources.find((s) => s.category.includes('Arrest')) || liveState.availableSources[1];
    const assaultVid = liveState.availableSources.find((s) => s.category.includes('Assault')) || liveState.availableSources[2];
    const arsonVid = liveState.availableSources.find((s) => s.category.includes('Arson')) || liveState.availableSources[3];

    const suggestedCameras = [
      {
        id: 'CAM_01',
        name: 'North Perimeter Tower',
        loc: 'North Border Sector',
        path: normalVid ? normalVid.absolute_path : null,
      },
      {
        id: 'CAM_02',
        name: 'East Outpost Gate',
        loc: 'Eastern Border Sector',
        path: arrestVid ? arrestVid.absolute_path : null,
      },
      {
        id: 'CAM_03',
        name: 'South Surveillance Tower',
        loc: 'Southern Border Sector',
        path: assaultVid ? assaultVid.absolute_path : null,
      },
      {
        id: 'CAM_04',
        name: 'West Perimeter Checkpoint',
        loc: 'Western Border Sector',
        path: arsonVid ? arsonVid.absolute_path : null,
      },
    ];

    for (const cam of suggestedCameras) {
      await fetch('/api/live/cameras/demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          camera_id: cam.id,
          camera_name: cam.name,
          video_path: cam.path,
          location_description: cam.loc,
          auto_connect: true,
        }),
      });
    }

    setGridLayout('grid-4');
    const b4 = document.querySelector('#layout-switchers button[data-layout="grid-4"]');
    if (b4) {
      document.querySelectorAll('#layout-switchers button').forEach((b) => b.classList.remove('active'));
      b4.classList.add('active');
    }

    showToast('4 Border CCTV feeds active with distinct video sources', 'success');
    await loadCamerasData();
  } catch (err) {
    showToast(`Setup failed: ${err.message}`, 'error');
  } finally {
    if (quickBtn) {
      quickBtn.disabled = false;
      quickBtn.innerHTML = '<span>⚡</span><span>4-Sector CCTV Setup</span>';
    }
  }
}

/* Change Source Modal Logic */
async function openChangeSourceModal(cameraId) {
  liveState.sourceTargetCameraId = cameraId;
  liveState.isAssigningSource = false;
  const modal = document.getElementById('change-source-modal');
  const title = document.getElementById('change-source-modal-title');
  const filterSelect = document.getElementById('source-filter-category');
  const errorBox = document.getElementById('change-source-error');

  if (title) title.textContent = `🔄 Change Video Source: ${cameraId}`;
  if (filterSelect) filterSelect.value = 'ALL';
  if (errorBox) {
    errorBox.style.display = 'none';
    errorBox.textContent = '';
  }
  if (modal) modal.style.display = 'flex';

  if (liveState.availableSources.length === 0) {
    await loadAvailableSources();
  }
  renderSourceSelectionList('ALL');
}

function closeChangeSourceModal() {
  const modal = document.getElementById('change-source-modal');
  const errorBox = document.getElementById('change-source-error');
  if (modal) modal.style.display = 'none';
  if (errorBox) {
    errorBox.style.display = 'none';
    errorBox.textContent = '';
  }
  liveState.sourceTargetCameraId = null;
  liveState.isAssigningSource = false;
}

function renderSourceSelectionList(categoryFilter = 'ALL') {
  const container = document.getElementById('source-list-container');
  if (!container) return;

  let sources = liveState.availableSources;
  if (categoryFilter !== 'ALL') {
    sources = sources.filter((s) => s.category.toLowerCase().includes(categoryFilter.toLowerCase()));
  }

  if (sources.length === 0) {
    container.innerHTML = `<div style="padding: 1rem; text-align: center; color: var(--text-muted);">No videos found for category '${escapeHtml(categoryFilter)}'.</div>`;
    return;
  }

  const targetCam = liveState.cameras.find((c) => c.camera_id === liveState.sourceTargetCameraId);
  const currentFilename = targetCam ? (targetCam.video_filename || '') : '';

  container.innerHTML = sources
    .map((s) => {
      const isCurrent = Boolean(currentFilename && s.filename === currentFilename);
      return `
      <div style="display: flex; align-items: center; justify-content: space-between; padding: 0.45rem 0.65rem; background: var(--bg-surface); border: 1px solid ${isCurrent ? 'rgba(6, 182, 212, 0.45)' : 'var(--border-subtle)'}; border-radius: var(--radius-sm); font-size: 0.78rem;">
        <div>
          <div style="font-weight: 600; color: var(--text-primary); display: flex; align-items: center; gap: 0.4rem;">
            <span>${escapeHtml(s.filename)}</span>
            ${isCurrent ? '<span class="mono" style="font-size: 0.62rem; padding: 0.05rem 0.35rem; border-radius: 3px; background: rgba(6, 182, 212, 0.15); color: var(--color-cyan);">CURRENT</span>' : ''}
          </div>
          <div style="font-size: 0.68rem; color: var(--text-muted); display: flex; gap: 0.5rem; margin-top: 0.15rem;">
            <span>${escapeHtml(s.category)}</span>
            <span>•</span>
            <span>${s.size_mb} MB</span>
            <span>•</span>
            <span>${escapeHtml(s.dataset)}</span>
          </div>
        </div>
        <button type="button" class="btn-primary btn-select-source" data-path="${escapeHtml(s.absolute_path)}" data-filename="${escapeHtml(s.filename)}" style="padding: 0.25rem 0.65rem; font-size: 0.72rem;" ${liveState.isAssigningSource ? 'disabled' : ''}>
          Assign
        </button>
      </div>
    `;
    })
    .join('');

  container.querySelectorAll('.btn-select-source').forEach((btn) => {
    btn.addEventListener('click', () => {
      const selectedPath = btn.getAttribute('data-path');
      handleApplyNewSource(selectedPath, btn);
    });
  });
}

function setCameraCardConnectingTransition(cameraId, newFilename) {
  const container = document.getElementById('cameras-grid-container');
  if (!container) return;
  const card = container.querySelector(`.camera-card[data-camera-id="${cameraId}"]`);
  if (!card) return;

  const srcEl = card.querySelector('.camera-source-name');
  if (srcEl && newFilename) {
    srcEl.textContent = newFilename;
    srcEl.title = newFilename;
  }

  const liveBadge = card.querySelector('.live-indicator');
  if (liveBadge) {
    liveBadge.className = 'live-indicator connecting';
    liveBadge.innerHTML = `<span>⏳ CONNECTING...</span>`;
  }

  const statusPill = card.querySelector('.camera-footer-row-loc .status-pill');
  if (statusPill) {
    statusPill.className = 'status-pill info';
    statusPill.textContent = 'CONNECTING';
  }

  const fpsEl = card.querySelector('.card-fps-val');
  const resEl = card.querySelector('.card-res-val');
  const frameEl = card.querySelector('.card-frame-val');
  if (fpsEl) fpsEl.textContent = '-- fps';
  if (resEl) resEl.textContent = '--';
  if (frameEl) frameEl.textContent = 'Frame 0 / --';

  const stage = card.querySelector('.camera-video-stage');
  if (stage) {
    const oldImg = stage.querySelector('img.camera-feed');
    if (oldImg) oldImg.src = '';
    stage.innerHTML = `
      <div class="camera-placeholder">
        <div class="camera-placeholder-icon">⏳</div>
        <div class="camera-placeholder-title">Establishing Connection...</div>
        <div class="camera-placeholder-msg">Initializing ${escapeHtml(newFilename || 'new video source')}...</div>
      </div>
    `;
  }

  card.setAttribute('data-rendered-source', newFilename || '');
  card.setAttribute('data-rendered-online', 'false');
  card.setAttribute('data-rendered-stage', 'connecting');
  card.setAttribute('data-rendered-error', '');
}

async function handleApplyNewSource(videoPath, triggerBtn = null) {
  if (liveState.isAssigningSource) return;
  const cid = liveState.sourceTargetCameraId;
  const errorBox = document.getElementById('change-source-error');

  if (!cid || !videoPath) {
    if (errorBox) {
      errorBox.textContent = 'Invalid camera ID or video source selected.';
      errorBox.style.display = 'block';
    }
    return;
  }

  liveState.isAssigningSource = true;
  if (errorBox) {
    errorBox.style.display = 'none';
    errorBox.textContent = '';
  }

  const allAssignBtns = document.querySelectorAll('#source-list-container .btn-select-source');
  allAssignBtns.forEach((b) => {
    b.disabled = true;
  });
  if (triggerBtn) {
    triggerBtn.textContent = 'Assigning...';
  }

  try {
    showToast(`Switching video source for camera ${cid}...`, 'info', 1500);
    const res = await fetch(`/api/live/cameras/${encodeURIComponent(cid)}/source`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ video_path: videoPath }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    const assignedName = data.video_filename || (triggerBtn ? triggerBtn.getAttribute('data-filename') : '') || '';

    // Close modal only after successful assignment
    closeChangeSourceModal();
    showToast(`Video source assigned to ${cid}: ${assignedName}`, 'success');

    // Immediately clear stale frames, display updated SRC, and show CONNECTING state
    liveState.forceStageRefresh[cid] = true;
    setCameraCardConnectingTransition(cid, assignedName);

    // Refresh camera status & stream immediately, and re-poll shortly if still connecting
    await loadCamerasData();
    const updatedCam = liveState.cameras.find((c) => c.camera_id === cid);
    if (!updatedCam || updatedCam.status === 'connecting') {
      setTimeout(() => {
        if (document.getElementById('cameras-grid-container')) {
          loadCamerasData();
        }
      }, 300);
    }
  } catch (err) {
    const msg = err && err.message ? err.message : 'Unknown error assigning video source';
    if (errorBox) {
      errorBox.textContent = `Assignment failed: ${msg}`;
      errorBox.style.display = 'block';
    }
    showToast(`Source switch failed: ${msg}`, 'error');
  } finally {
    liveState.isAssigningSource = false;
    allAssignBtns.forEach((b) => {
      b.disabled = false;
    });
    if (triggerBtn && triggerBtn.isConnected) {
      triggerBtn.textContent = 'Assign';
    }
  }
}

/* Modal Open & Close Logic */
function openCameraModal(mode, camera = null) {
  const modal = document.getElementById('camera-modal');
  const title = document.getElementById('modal-title');
  const inputId = document.getElementById('modal-input-camera-id');
  const inputName = document.getElementById('modal-input-camera-name');
  const inputUrl = document.getElementById('modal-input-rtsp-url');
  const inputLoc = document.getElementById('modal-input-location');

  liveState.activeModalMode = mode;
  liveState.editingCameraId = camera ? camera.camera_id : null;

  if (mode === 'register') {
    title.textContent = '➕ Register Surveillance Camera';
    inputId.disabled = false;
    inputId.value = '';
    inputName.value = '';
    inputUrl.value = '';
    inputLoc.value = '';
  } else {
    title.textContent = `✏️ Edit Camera: ${camera.camera_name}`;
    inputId.disabled = true;
    inputId.value = camera.camera_id;
    inputName.value = camera.camera_name;
    inputUrl.value = camera.rtsp_url;
    inputLoc.value = camera.location_description || '';
  }

  if (modal) modal.style.display = 'flex';
}

function closeCameraModal() {
  const modal = document.getElementById('camera-modal');
  if (modal) modal.style.display = 'none';
  liveState.activeModalMode = null;
  liveState.editingCameraId = null;
}

function openDemoModal() {
  const modal = document.getElementById('demo-stream-modal');
  const inputId = document.getElementById('demo-input-camera-id');
  const inputName = document.getElementById('demo-input-camera-name');
  const inputLoc = document.getElementById('demo-input-location');

  const randomIdx = Math.floor(Math.random() * 900) + 100;
  if (inputId) inputId.value = `CAM_SIM_${randomIdx}`;
  if (inputName) inputName.value = `Simulated Sector ${randomIdx} CCTV`;
  if (inputLoc) inputLoc.value = `Perimeter Sector ${randomIdx}`;

  if (modal) modal.style.display = 'flex';
}

function closeDemoModal() {
  const modal = document.getElementById('demo-stream-modal');
  if (modal) modal.style.display = 'none';
}

async function handleCameraFormSubmit(e) {
  e.preventDefault();
  const inputId = document.getElementById('modal-input-camera-id');
  const inputName = document.getElementById('modal-input-camera-name');
  const inputUrl = document.getElementById('modal-input-rtsp-url');
  const inputLoc = document.getElementById('modal-input-location');
  const submitBtn = document.getElementById('btn-submit-camera');

  const cid = inputId.value.trim();
  const name = inputName.value.trim();
  const url = inputUrl.value.trim();
  const loc = inputLoc.value.trim();

  if (!/^[a-zA-Z0-9_\-]{2,64}$/.test(cid)) {
    showToast('Camera ID must be 2–64 alphanumeric characters, underscores, or hyphens.', 'error');
    return;
  }
  if (!name) {
    showToast('Camera name is required.', 'error');
    return;
  }
  if (!url) {
    showToast('Stream URL is required.', 'error');
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = 'Saving...';

  try {
    if (liveState.activeModalMode === 'register') {
      const res = await fetch('/api/live/cameras', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          camera_id: cid,
          camera_name: name,
          rtsp_url: url,
          location_description: loc || null,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }

      showToast(`Camera '${name}' registered successfully`, 'success');
    } else {
      const res = await fetch(`/api/live/cameras/${liveState.editingCameraId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          camera_name: name,
          rtsp_url: url,
          location_description: loc || null,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }

      showToast(`Camera '${cid}' updated`, 'success');
    }

    closeCameraModal();
    await loadCamerasData();
  } catch (err) {
    showToast(`Error: ${err.message}`, 'error');
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = '💾 Save Camera';
  }
}

async function handleDemoCameraSubmit(e) {
  e.preventDefault();
  const inputId = document.getElementById('demo-input-camera-id');
  const inputName = document.getElementById('demo-input-camera-name');
  const selectVid = document.getElementById('demo-select-video');
  const inputLoc = document.getElementById('demo-input-location');
  const submitBtn = document.getElementById('btn-submit-demo-camera');

  const cid = inputId.value.trim();
  const name = inputName.value.trim();
  const videoPath = selectVid.value;
  const loc = inputLoc.value.trim();

  if (!/^[a-zA-Z0-9_\-]{2,64}$/.test(cid)) {
    showToast('Camera ID must be 2–64 characters alphanumeric, underscores, or hyphens.', 'error');
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = 'Launching Stream...';

  try {
    const res = await fetch('/api/live/cameras/demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        camera_id: cid,
        camera_name: name,
        video_path: videoPath || null,
        location_description: loc || null,
        auto_connect: true,
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    showToast(`Simulated CCTV camera '${name}' launched!`, 'success');
    closeDemoModal();
    await loadCamerasData();
  } catch (err) {
    showToast(`Failed to add demo camera: ${err.message}`, 'error');
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = '⚡ Start Simulated Stream';
  }
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

// ─────────────────────────────────────────────────────────────────────────────
// Real-Time Motion Analytics Handlers
// ─────────────────────────────────────────────────────────────────────────────

async function handleStartAnalytics() {
  const btn = document.getElementById('btn-start-analytics');
  if (btn) {
    btn.disabled = true;
    btn.textContent = '⏳ Starting...';
  }
  try {
    const res = await fetch('/api/live/analytics/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    liveState.analyticsRunning = true;
    showToast(`Motion analytics started on ${data.active_cameras} cameras!`, 'success');

    if (!liveState.analyticsPollTimer) {
      liveState.analyticsPollTimer = setInterval(loadAnalyticsData, 2000);
    }
    await loadAnalyticsData();
  } catch (err) {
    showToast(`Failed to start analytics: ${err.message}`, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<span>▶️</span> Start Analytics';
    }
  }
}

async function handleStopAnalytics() {
  const btn = document.getElementById('btn-stop-analytics');
  if (btn) {
    btn.disabled = true;
    btn.textContent = '⏳ Stopping...';
  }
  try {
    const res = await fetch('/api/live/analytics/stop', { method: 'POST' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    liveState.analyticsRunning = false;
    showToast('Motion analytics stopped.', 'info');
    await loadAnalyticsData();
  } catch (err) {
    showToast(`Failed to stop analytics: ${err.message}`, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<span>⏹️</span> Stop Analytics';
    }
  }
}

async function loadAnalyticsData() {
  try {
    const res = await fetch('/api/live/analytics/status');
    if (!res.ok) return;
    const status = await res.json();

    liveState.analyticsRunning = Boolean(status.is_running);

    const elBadge = document.getElementById('analytics-global-badge');
    const elActive = document.getElementById('analytics-stat-active');
    const elMotion = document.getElementById('analytics-stat-motion');
    const elFps = document.getElementById('analytics-stat-fps');

    if (elActive) elActive.textContent = status.active_cameras;
    if (elMotion) elMotion.textContent = status.motion_detected_count;
    if (elFps) elFps.textContent = `${status.average_analysis_fps} fps`;

    if (elBadge) {
      if (status.is_running) {
        elBadge.textContent = 'ACTIVE';
        elBadge.style.background = 'rgba(6, 182, 212, 0.2)';
        elBadge.style.color = 'var(--color-cyan)';
        elBadge.style.borderColor = 'rgba(6, 182, 212, 0.4)';
      } else {
        elBadge.textContent = 'INACTIVE';
        elBadge.style.background = 'rgba(100, 116, 139, 0.2)';
        elBadge.style.color = '#94a3b8';
        elBadge.style.borderColor = 'rgba(148, 163, 184, 0.3)';
      }
    }

    // System-wide Analytics Summary (Stage 12.3.2)
    try {
      const sysRes = await fetch('/api/live/analytics/system-summary');
      if (sysRes.ok) {
        const sysData = await sysRes.json();
        liveState.systemSummary = sysData;
        const elSysAvg = document.getElementById('sys-kpi-avg-energy');
        const elSysAct = document.getElementById('sys-kpi-active-cams');
        const elSysTot = document.getElementById('sys-kpi-total-cams');
        const elSysHigh = document.getElementById('sys-kpi-highest-cam');
        const elSysInc = document.getElementById('sys-kpi-increasing-cams');

        if (elSysAvg) elSysAvg.textContent = (sysData.average_system_motion_energy || 0).toFixed(1);
        if (elSysAct) elSysAct.textContent = (sysData.active_motion_camera_count ?? sysData.active_motion_cameras_count ?? 0);
        if (elSysTot) elSysTot.textContent = `/ ${sysData.total_analyzed_cameras ?? sysData.total_monitored_cameras ?? 0} active`;
        const highCam = sysData.highest_motion_camera || sysData.highest_activity_camera;
        if (elSysHigh) {
          if (highCam && highCam.camera_id) {
            elSysHigh.textContent = `${highCam.camera_id} (${(highCam.motion_energy || 0).toFixed(1)})`;
          } else {
            elSysHigh.textContent = 'None';
          }
        }
        if (elSysInc) elSysInc.textContent = (sysData.increasing_trend_camera_count ?? sysData.increasing_activity_count ?? 0);
      }
    } catch (_) {}

    // System-wide Adaptive Anomaly KPI Summary (Stage 12.3.3)
    try {
      const anomRes = await fetch('/api/live/analytics/anomalies/summary');
      if (anomRes.ok) {
        const anomData = await anomRes.json();
        const elNorm = document.getElementById('sys-anom-kpi-normal');
        const elDev = document.getElementById('sys-anom-kpi-deviations');
        const elSust = document.getElementById('sys-anom-kpi-sustained');
        const elHigh = document.getElementById('sys-anom-kpi-highest');
        const elEvts = document.getElementById('sys-anom-kpi-events');

        if (elNorm) elNorm.textContent = `${anomData.normal_cameras_count ?? anomData.normal_feeds_count ?? 0} feeds`;
        if (elDev) elDev.textContent = `${anomData.deviating_cameras_count ?? anomData.statistical_deviations_count ?? 0} feeds`;
        if (elSust) elSust.textContent = `${anomData.sustained_deviations_count ?? anomData.active_sustained_deviations_count ?? 0} active`;
        if (elHigh) {
          const hCam = anomData.highest_deviation_camera;
          if (hCam && hCam.camera_id) {
            const zVal = Number(hCam.robust_z_score || 0);
            const sign = zVal > 0 ? '+' : '';
            elHigh.textContent = `${hCam.camera_id} (Z: ${sign}${zVal.toFixed(1)})`;
          } else {
            elHigh.textContent = 'None';
          }
        }
        if (elEvts) elEvts.textContent = `${anomData.active_anomaly_events_count ?? anomData.active_events_count ?? 0} unack`;
      }
    } catch (_) {}

    // Load Anomaly Events List (Stage 12.3.3)
    await loadAnomalyEvents();

    // Poll Real-Time Anomaly Alerts & Notifications (Feature Integration)
    await pollRealtimeAnomalyEvents();

    // Load Multi-Camera Correlation & Activity Sequences (Stage 12.3.4)
    await loadCorrelationData();

    // Load Environmental Robustness & Standardized Camera Health (Stage 12.3.6)
    await loadRobustnessData();

    // Update per-camera cards
    if (status.is_running && liveState.cameras.length > 0) {
      for (const cam of liveState.cameras) {
        const cid = cam.camera_id;
        try {
          const cRes = await fetch(`/api/live/cameras/${cid}/analytics`);
          if (!cRes.ok) continue;
          const cData = await cRes.json();
          updateCameraCardMotionUI(cid, cData);
        } catch (_) {}
      }
    } else {
      for (const cam of liveState.cameras) {
        resetCameraCardMotionUI(cam.camera_id);
      }
    }

    // Refresh temporal chart if running
    if (status.is_running) {
      await updateTemporalChart();
    }

    // Refresh preview modal if currently open
    if (liveState.analyticsPreviewCameraId) {
      const pImg = document.getElementById('analytics-preview-img');
      const pTelem = document.getElementById('analytics-preview-telemetry');
      if (pImg) {
        pImg.src = `/api/live/cameras/${liveState.analyticsPreviewCameraId}/analytics/preview?type=${liveState.analyticsPreviewType}&t=${Date.now()}`;
      }
      try {
        const pRes = await fetch(`/api/live/cameras/${liveState.analyticsPreviewCameraId}/analytics`);
        if (pRes.ok) {
          const pStats = await pRes.json();
          if (pTelem) {
            pTelem.textContent = `Motion: ${pStats.motion_percentage}% | ${pStats.motion_contour_count} regions @ ${pStats.analysis_fps} fps`;
          }
        }
      } catch (_) {}
    }

    // Refresh detailed camera modal if currently open
    if (liveState.detailedModalCameraId) {
      await updateDetailedModalData(liveState.detailedModalCameraId);
    }

    // Stage 12.3.8: Refresh ROI Anomaly Dashboard
    await loadRoiAnomalyDashboard();
    await loadPerformanceDiagnostics();
  } catch (err) {
    console.debug('Analytics poll note:', err);
  }
}

function updateCameraCardMotionUI(cid, stats) {
  const badge = document.getElementById(`motion-badge-${cid}`);
  const pctEl = document.getElementById(`motion-pct-${cid}`);
  const cntEl = document.getElementById(`motion-cnt-${cid}`);
  const fpsEl = document.getElementById(`motion-fps-${cid}`);

  const barEl = document.getElementById(`motion-energy-bar-${cid}`);
  const energyValEl = document.getElementById(`motion-energy-val-${cid}`);
  const intensityEl = document.getElementById(`motion-intensity-badge-${cid}`);
  const trendEl = document.getElementById(`motion-trend-${cid}`);
  const durationEl = document.getElementById(`motion-duration-${cid}`);

  const baseStatusEl = document.getElementById(`motion-baseline-status-${cid}`);
  const baseValEl = document.getElementById(`motion-baseline-val-${cid}`);
  const zscoreEl = document.getElementById(`motion-zscore-${cid}`);
  const anomBadgeEl = document.getElementById(`motion-anomaly-badge-${cid}`);

  if (pctEl) pctEl.textContent = `Motion: ${stats.motion_percentage}%`;
  if (cntEl) cntEl.textContent = `(${stats.motion_contour_count} reg)`;
  if (fpsEl) fpsEl.textContent = `@ ${stats.analysis_fps} fps`;

  const energy = Number(stats.motion_energy || 0);
  const intensity = stats.motion_intensity || 'Minimal';
  const intensityClass = `intensity-${intensity.toLowerCase()}`;

  const intensityColors = {
    minimal: '#10b981',
    low: '#06b6d4',
    moderate: '#f59e0b',
    high: '#f97316',
  };

  if (barEl) {
    barEl.style.width = `${Math.max(0, Math.min(100, energy))}%`;
    barEl.style.background = intensityColors[intensity.toLowerCase()] || '#10b981';
  }

  if (energyValEl) {
    energyValEl.textContent = energy.toFixed(1);
    energyValEl.style.color = intensityColors[intensity.toLowerCase()] || '#10b981';
  }

  if (intensityEl) {
    intensityEl.textContent = intensity;
    intensityEl.className = `intensity-pill ${intensityClass}`;
  }

  if (trendEl) {
    const trend = stats.activity_trend || 'STABLE';
    const trendMap = {
      INCREASING: { text: '↑ INC', cls: 'trend-increasing' },
      DECREASING: { text: '↓ DEC', cls: 'trend-decreasing' },
      STABLE: { text: '→ STABLE', cls: 'trend-stable' },
      INSUFFICIENT_DATA: { text: '— DATA', cls: 'trend-insufficient' },
    };
    const tInfo = trendMap[trend] || trendMap.STABLE;
    trendEl.textContent = tInfo.text;
    trendEl.className = `trend-badge ${tInfo.cls}`;
    trendEl.title = `Activity Trend: ${trend}`;
  }

  if (durationEl) {
    const dur = Number(stats.continuous_motion_duration || 0);
    durationEl.textContent = `${dur.toFixed(1)}s`;
    durationEl.title = `Continuous Movement: ${dur.toFixed(1)}s`;
  }

  // Adaptive Baseline & Anomaly badges (Stage 12.3.3)
  const baseline = stats.baseline || {};
  const anomaly = stats.anomaly || {};

  if (baseStatusEl) {
    const bStatus = baseline.status || baseline.learning_status || 'INITIALIZING';
    const bStatusMap = {
      INITIALIZING: { text: 'INIT', cls: 'baseline-init' },
      LEARNING: { text: 'LEARN', cls: 'baseline-learn' },
      READY: { text: 'READY', cls: 'baseline-ready' },
      PAUSED: { text: 'PAUSED', cls: 'baseline-paused' },
      INSUFFICIENT_DATA: { text: 'DATA', cls: 'baseline-init' },
    };
    const bInfo = bStatusMap[bStatus] || bStatusMap.INITIALIZING;
    const sCount = baseline.samples_count ?? baseline.observations ?? 0;
    baseStatusEl.textContent = bInfo.text;
    baseStatusEl.className = `baseline-status-badge ${bInfo.cls}`;
    baseStatusEl.title = `Adaptive Baseline Status: ${bStatus} (${sCount} samples, ${((baseline.confidence || 0) * 100).toFixed(0)}% conf)`;
  }

  if (baseValEl) {
    const median = Number(baseline.baseline_median ?? baseline.median_energy ?? 0);
    const mad = Number(baseline.baseline_mad ?? baseline.mad ?? 0);
    baseValEl.textContent = `Base: ${median.toFixed(1)}`;
    baseValEl.title = `Median Baseline: ${median.toFixed(1)} (MAD: ${mad.toFixed(1)})`;
  }

  if (zscoreEl) {
    const z = Number(anomaly.robust_z_score || 0);
    const sign = z > 0 ? '+' : '';
    zscoreEl.textContent = `Z: ${sign}${z.toFixed(1)}`;
    zscoreEl.title = `Robust Z-Score: ${sign}${z.toFixed(2)}`;
  }

  if (anomBadgeEl) {
    const anomLevel = anomaly.anomaly_level || 'NORMAL';
    const anomMap = {
      NORMAL: { text: 'NORMAL', cls: 'anomaly-normal' },
      LOW_DEVIATION: { text: 'LOW DEV', cls: 'anomaly-low' },
      MODERATE_DEVIATION: { text: 'MOD DEV', cls: 'anomaly-moderate' },
      HIGH_DEVIATION: { text: 'HIGH DEV', cls: 'anomaly-high' },
    };
    const aInfo = anomMap[anomLevel] || anomMap.NORMAL;
    anomBadgeEl.textContent = aInfo.text;
    anomBadgeEl.className = `anomaly-pill ${aInfo.cls}`;
    anomBadgeEl.title = `Anomaly Level: ${anomLevel} (State: ${anomaly.temporal_state || 'NORMAL'})`;
  }

  if (badge) {
    const textEl = badge.querySelector('.motion-text');
    if (stats.status === 'ERROR') {
      badge.style.background = 'rgba(239, 68, 68, 0.15)';
      badge.style.color = '#ef4444';
      badge.style.borderColor = 'rgba(239, 68, 68, 0.35)';
      if (textEl) textEl.textContent = 'ERROR';
    } else if (stats.motion_detected) {
      badge.style.background = 'rgba(245, 158, 11, 0.15)';
      badge.style.color = '#f59e0b';
      badge.style.borderColor = 'rgba(245, 158, 11, 0.35)';
      if (textEl) textEl.textContent = 'MOTION';
    } else {
      badge.style.background = 'rgba(16, 185, 129, 0.15)';
      badge.style.color = '#10b981';
      badge.style.borderColor = 'rgba(16, 185, 129, 0.35)';
      if (textEl) textEl.textContent = 'CLEAN';
    }
  }

  // Stage 12.3.7: Update ROI badge count
  const roiBadgeEl = document.getElementById(`roi-badge-${cid}`);
  if (roiBadgeEl) {
    const roiList = stats.rois || [];
    if (roiList.length > 0) {
      roiBadgeEl.textContent = `ROI: ${roiList.length}`;
      roiBadgeEl.style.display = 'inline-block';
    } else {
      roiBadgeEl.style.display = 'none';
    }
  }
}

function resetCameraCardMotionUI(cid) {
  const roiBadgeEl = document.getElementById(`roi-badge-${cid}`);
  if (roiBadgeEl) roiBadgeEl.style.display = 'none';
  const badge = document.getElementById(`motion-badge-${cid}`);
  const pctEl = document.getElementById(`motion-pct-${cid}`);
  const cntEl = document.getElementById(`motion-cnt-${cid}`);
  const fpsEl = document.getElementById(`motion-fps-${cid}`);

  const barEl = document.getElementById(`motion-energy-bar-${cid}`);
  const energyValEl = document.getElementById(`motion-energy-val-${cid}`);
  const intensityEl = document.getElementById(`motion-intensity-badge-${cid}`);
  const trendEl = document.getElementById(`motion-trend-${cid}`);
  const durationEl = document.getElementById(`motion-duration-${cid}`);

  const baseStatusEl = document.getElementById(`motion-baseline-status-${cid}`);
  const baseValEl = document.getElementById(`motion-baseline-val-${cid}`);
  const zscoreEl = document.getElementById(`motion-zscore-${cid}`);
  const anomBadgeEl = document.getElementById(`motion-anomaly-badge-${cid}`);

  if (pctEl) pctEl.textContent = 'Motion: 0.0%';
  if (cntEl) cntEl.textContent = '(0 reg)';
  if (fpsEl) fpsEl.textContent = '@ 0.0 fps';

  if (barEl) {
    barEl.style.width = '0%';
    barEl.style.background = '#10b981';
  }
  if (energyValEl) {
    energyValEl.textContent = '0.0';
    energyValEl.style.color = '#10b981';
  }
  if (intensityEl) {
    intensityEl.textContent = 'Minimal';
    intensityEl.className = 'intensity-pill intensity-minimal';
  }
  if (trendEl) {
    trendEl.textContent = '— DATA';
    trendEl.className = 'trend-badge trend-insufficient';
    trendEl.title = 'Activity Trend: INSUFFICIENT_DATA';
  }
  if (durationEl) {
    durationEl.textContent = '0.0s';
  }

  if (baseStatusEl) {
    baseStatusEl.textContent = 'INIT';
    baseStatusEl.className = 'baseline-status-badge baseline-init';
    baseStatusEl.title = 'Adaptive Baseline Status: INITIALIZING';
  }
  if (baseValEl) {
    baseValEl.textContent = 'Base: --';
  }
  if (zscoreEl) {
    zscoreEl.textContent = 'Z: 0.00';
  }
  if (anomBadgeEl) {
    anomBadgeEl.textContent = 'NORMAL';
    anomBadgeEl.className = 'anomaly-pill anomaly-normal';
  }

  if (badge) {
    badge.style.background = 'rgba(100, 116, 139, 0.2)';
    badge.style.color = '#94a3b8';
    badge.style.borderColor = 'rgba(148, 163, 184, 0.3)';
    const textEl = badge.querySelector('.motion-text');
    if (textEl) textEl.textContent = 'INACTIVE';
  }
}

function openAnalyticsPreviewModal(cid) {
  liveState.analyticsPreviewCameraId = cid;
  const modal = document.getElementById('analytics-preview-modal');
  const title = document.getElementById('analytics-preview-title');
  const cidTag = document.getElementById('analytics-preview-cid');
  const pImg = document.getElementById('analytics-preview-img');

  const cam = liveState.cameras.find((c) => c.camera_id === cid);
  if (title && cam) title.textContent = `Motion Preview: ${cam.camera_name}`;
  if (cidTag) cidTag.textContent = cid;

  if (pImg) {
    pImg.src = `/api/live/cameras/${cid}/analytics/preview?type=${liveState.analyticsPreviewType}&t=${Date.now()}`;
  }

  if (modal) modal.style.display = 'flex';
}

function closeAnalyticsPreviewModal() {
  liveState.analyticsPreviewCameraId = null;
  const modal = document.getElementById('analytics-preview-modal');
  if (modal) modal.style.display = 'none';
}

/* Temporal Activity Chart & History Controls (Stage 12.3.2) */

function populateChartCameraDropdown() {
  const select = document.getElementById('select-chart-camera');
  if (!select) return;

  const currentVal = liveState.selectedChartCameraId || 'all';
  const onlineCameras = liveState.cameras.filter((c) => c.status === 'connected');

  let html = `<option value="all">All Active Cameras (${onlineCameras.length})</option>`;
  onlineCameras.forEach((cam) => {
    html += `<option value="${cam.camera_id}">${escapeHtml(cam.camera_name)} (${cam.camera_id})</option>`;
  });
  select.innerHTML = html;

  if (currentVal === 'all' || onlineCameras.some((c) => c.camera_id === currentVal)) {
    select.value = currentVal;
  } else {
    select.value = 'all';
    liveState.selectedChartCameraId = 'all';
  }
}

async function updateTemporalChart() {
  const chartEl = document.getElementById('temporal-plotly-chart');
  if (!chartEl || !window.Plotly) return;

  const win = liveState.chartWindowSeconds || 60;
  const palette = [
    '#06b6d4', '#a855f7', '#10b981', '#f59e0b',
    '#3b82f6', '#ec4899', '#14b8a6', '#8b5cf6', '#f97316',
  ];

  const onlineCameras = liveState.cameras.filter((c) => c.status === 'connected');

  let targetCameras = [];
  if (liveState.selectedChartCameraId === 'all') {
    targetCameras = onlineCameras;
  } else {
    const singleCam = onlineCameras.find((c) => c.camera_id === liveState.selectedChartCameraId);
    if (singleCam) targetCameras = [singleCam];
  }

  const traces = [];
  for (let i = 0; i < targetCameras.length; i++) {
    const cam = targetCameras[i];
    try {
      const res = await fetch(`/api/live/cameras/${cam.camera_id}/activity-history?window=${win}`);
      if (!res.ok) continue;
      const data = await res.json();
      const history = data.history || [];

      traces.push({
        x: history.map((s) => (s.timestamp ? s.timestamp.substring(11, 19) : '')),
        y: history.map((s) => s.motion_energy),
        type: 'scatter',
        mode: 'lines',
        name: cam.camera_name || cam.camera_id,
        line: { color: palette[i % palette.length], width: 2 },
        hoverinfo: 'name+y+x',
      });
    } catch (_) {}
  }

  // Stage 12.3.3: Baseline Threshold Band & Anomaly Markers
  if (targetCameras.length === 1 && liveState.showAnomalyThresholds) {
    const singleCam = targetCameras[0];
    try {
      const bRes = await fetch(`/api/live/cameras/${singleCam.camera_id}/baseline`);
      if (bRes.ok) {
        const bData = await bRes.json();
        const median = Number(bData.baseline_median || 0);
        const rng = bData.normal_activity_range || [0, 0];
        const low = Number(rng[0] || 0);
        const high = Number(rng[1] || 0);

        if (traces.length > 0 && traces[0].x && traces[0].x.length > 0) {
          const xTimes = traces[0].x;
          traces.unshift({
            x: xTimes,
            y: xTimes.map(() => high),
            type: 'scatter',
            mode: 'lines',
            line: { color: 'rgba(16, 185, 129, 0.25)', width: 1, dash: 'dot' },
            name: 'Normal Range (Upper)',
            hoverinfo: 'none',
            showlegend: false,
          });
          traces.unshift({
            x: xTimes,
            y: xTimes.map(() => low),
            type: 'scatter',
            mode: 'lines',
            fill: 'tonexty',
            fillcolor: 'rgba(16, 185, 129, 0.08)',
            line: { color: 'rgba(16, 185, 129, 0.25)', width: 1, dash: 'dot' },
            name: 'Normal Activity Band',
            hoverinfo: 'none',
            showlegend: true,
          });
          traces.push({
            x: xTimes,
            y: xTimes.map(() => median),
            type: 'scatter',
            mode: 'lines',
            line: { color: 'rgba(6, 182, 212, 0.75)', width: 1.5, dash: 'dash' },
            name: `Baseline Median (${median.toFixed(1)})`,
            hoverinfo: 'name+y',
          });
        }
      }
    } catch (_) {}

    try {
      const aRes = await fetch(`/api/live/cameras/${singleCam.camera_id}/anomaly/history?window=${win}`);
      if (aRes.ok) {
        const aData = await aRes.json();
        const anomHistory = aData.history || [];
        const anomPoints = anomHistory.filter((p) => p.is_anomaly || Math.abs(p.robust_z_score) >= 2.0);
        if (anomPoints.length > 0) {
          const colorMap = {
            LOW_DEVIATION: '#06b6d4',
            MODERATE_DEVIATION: '#f59e0b',
            HIGH_DEVIATION: '#f97316',
          };
          traces.push({
            x: anomPoints.map((p) => (p.timestamp ? p.timestamp.substring(11, 19) : '')),
            y: anomPoints.map((p) => p.current_energy),
            type: 'scatter',
            mode: 'markers',
            marker: {
              size: 8,
              color: anomPoints.map((p) => colorMap[p.anomaly_level] || '#06b6d4'),
              symbol: 'diamond',
              line: { color: '#ffffff', width: 1 },
            },
            name: 'Deviations',
            hovertext: anomPoints.map(
              (p) => `${p.anomaly_level} (Z: ${p.robust_z_score > 0 ? '+' : ''}${p.robust_z_score.toFixed(2)})`
            ),
            hoverinfo: 'text+y+x',
          });
        }
      }
    } catch (_) {}
  }

  const layout = {
    margin: { t: 20, r: 24, b: 35, l: 45 },
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'rgba(7, 9, 14, 0.6)',
    font: {
      family: 'system-ui, -apple-system, sans-serif',
      size: 11,
      color: '#94a3b8',
    },
    xaxis: {
      title: { text: `Past ${win} Seconds (Time HH:MM:SS)`, font: { size: 10, color: '#64748b' } },
      gridcolor: 'rgba(255, 255, 255, 0.06)',
      zerolinecolor: 'rgba(255, 255, 255, 0.08)',
      showline: true,
      linecolor: 'rgba(255, 255, 255, 0.1)',
    },
    yaxis: {
      range: [0, 100],
      title: { text: 'Motion Energy (0–100)', font: { size: 10, color: '#64748b' } },
      gridcolor: 'rgba(255, 255, 255, 0.06)',
      zerolinecolor: 'rgba(255, 255, 255, 0.08)',
      tickvals: [0, 20, 50, 100],
      showline: true,
      linecolor: 'rgba(255, 255, 255, 0.1)',
    },
    showlegend: traces.length > 1,
    legend: {
      orientation: 'h',
      x: 0,
      y: 1.15,
      font: { size: 10, color: '#94a3b8' },
    },
    hovermode: 'x unified',
  };

  if (traces.length === 0 || traces.every((t) => t.y.length === 0)) {
    layout.annotations = [
      {
        text: liveState.analyticsRunning
          ? 'Collecting temporal activity samples...'
          : 'Motion analytics inactive. Click "Start Analytics" to monitor energy.',
        xref: 'paper',
        yref: 'paper',
        x: 0.5,
        y: 0.5,
        showarrow: false,
        font: { color: '#64748b', size: 12 },
      },
    ];
  }

  window.Plotly.react('temporal-plotly-chart', traces, layout, {
    responsive: true,
    displayModeBar: false,
  });
}

/* Detailed Camera Analytics Modal Handlers (Stage 12.3.2) */

async function openCameraAnalyticsModal(cid) {
  liveState.detailedModalCameraId = cid;
  const modal = document.getElementById('camera-analytics-modal');
  const cam = liveState.cameras.find((c) => c.camera_id === cid);
  const title = document.getElementById('modal-analytics-title');
  const cidTag = document.getElementById('modal-analytics-cid');

  if (title && cam) title.textContent = `Camera Analytics: ${cam.camera_name}`;
  if (cidTag) cidTag.textContent = cid;

  await updateDetailedModalData(cid);

  if (modal) modal.style.display = 'flex';
}

function closeCameraAnalyticsModal() {
  liveState.detailedModalCameraId = null;
  const modal = document.getElementById('camera-analytics-modal');
  if (modal) modal.style.display = 'none';
}

async function updateDetailedModalData(cid) {
  if (!cid) return;
  try {
    const res = await fetch(`/api/live/cameras/${cid}/activity-summary`);
    if (!res.ok) return;
    const summary = await res.json();

    const energyEl = document.getElementById('modal-kpi-energy');
    const intensityEl = document.getElementById('modal-kpi-intensity');
    const trendEl = document.getElementById('modal-kpi-trend');
    const durEl = document.getElementById('modal-kpi-duration');
    const act60El = document.getElementById('modal-kpi-active60');

    const ma5El = document.getElementById('modal-ma-5s');
    const ma15El = document.getElementById('modal-ma-15s');
    const ma30El = document.getElementById('modal-ma-30s');
    const ma60El = document.getElementById('modal-ma-60s');

    const varMean = document.getElementById('modal-var-mean');
    const varStd = document.getElementById('modal-var-std');
    const varMin = document.getElementById('modal-var-min');
    const varMax = document.getElementById('modal-var-max');
    const varRange = document.getElementById('modal-var-range');

    const intensity = summary.current_intensity || 'Minimal';
    const intensityColors = {
      minimal: '#10b981',
      low: '#06b6d4',
      moderate: '#f59e0b',
      high: '#f97316',
    };

    if (energyEl) {
      energyEl.textContent = (summary.current_energy || 0).toFixed(1);
      energyEl.style.color = intensityColors[intensity.toLowerCase()] || '#10b981';
    }
    if (intensityEl) {
      intensityEl.textContent = intensity;
      intensityEl.className = `intensity-pill intensity-${intensity.toLowerCase()}`;
    }
    if (trendEl) {
      const trend = summary.activity_trend || 'STABLE';
      const trendMap = {
        INCREASING: { text: '↑ INCREASING', cls: 'trend-increasing' },
        DECREASING: { text: '↓ DECREASING', cls: 'trend-decreasing' },
        STABLE: { text: '→ STABLE', cls: 'trend-stable' },
        INSUFFICIENT_DATA: { text: '— INSUFFICIENT DATA', cls: 'trend-insufficient' },
      };
      const tInfo = trendMap[trend] || trendMap.STABLE;
      trendEl.textContent = tInfo.text;
      trendEl.className = `trend-badge ${tInfo.cls}`;
    }
    if (durEl) durEl.textContent = `${(summary.continuous_motion_duration ?? summary.duration?.continuous_motion_duration ?? 0).toFixed(1)}s`;
    if (act60El) act60El.textContent = `${(summary.active_time_60s ?? summary.duration?.active_time_60s ?? 0).toFixed(1)}s`;

    if (ma5El) ma5El.textContent = (summary.moving_averages?.ma_5s || 0).toFixed(1);
    if (ma15El) ma15El.textContent = (summary.moving_averages?.ma_15s || 0).toFixed(1);
    if (ma30El) ma30El.textContent = (summary.moving_averages?.ma_30s || 0).toFixed(1);
    if (ma60El) ma60El.textContent = (summary.moving_averages?.ma_60s || 0).toFixed(1);

    if (varMean) varMean.textContent = (summary.variability?.mean_energy || 0).toFixed(1);
    if (varStd) varStd.textContent = (summary.variability?.std_energy || 0).toFixed(1);
    if (varMin) varMin.textContent = (summary.variability?.min_energy || 0).toFixed(1);
    if (varMax) varMax.textContent = (summary.variability?.max_energy || 0).toFixed(1);
    if (varRange) varRange.textContent = (summary.variability?.energy_range || 0).toFixed(1);

    // Baseline & Anomaly Engine Telemetry (Stage 12.3.3)
    let baseline = summary.baseline;
    let anomaly = summary.anomaly;
    if (!baseline) {
      try {
        const bRes = await fetch(`/api/live/cameras/${cid}/baseline`);
        if (bRes.ok) baseline = await bRes.json();
      } catch (_) {}
    }
    if (!anomaly) {
      try {
        const aRes = await fetch(`/api/live/cameras/${cid}/anomaly`);
        if (aRes.ok) anomaly = await aRes.json();
      } catch (_) {}
    }

    const baseStatusEl = document.getElementById('modal-baseline-status');
    const anomPillEl = document.getElementById('modal-anomaly-pill');
    const baseMedEl = document.getElementById('modal-base-median');
    const baseMadEl = document.getElementById('modal-base-mad');
    const baseRangeEl = document.getElementById('modal-base-range');
    const baseZEl = document.getElementById('modal-base-zscore');
    const baseConfEl = document.getElementById('modal-base-conf');

    if (baseStatusEl && baseline) {
      const bStatus = baseline.status || 'INITIALIZING';
      const bStatusMap = {
        INITIALIZING: { text: 'INIT', cls: 'baseline-init' },
        LEARNING: { text: 'LEARN', cls: 'baseline-learn' },
        READY: { text: 'READY', cls: 'baseline-ready' },
        PAUSED: { text: 'PAUSED', cls: 'baseline-paused' },
        INSUFFICIENT_DATA: { text: 'DATA', cls: 'baseline-init' },
      };
      const bInfo = bStatusMap[bStatus] || bStatusMap.INITIALIZING;
      baseStatusEl.textContent = bInfo.text;
      baseStatusEl.className = `baseline-status-badge ${bInfo.cls}`;
    }

    if (anomPillEl && anomaly) {
      const anomLevel = anomaly.anomaly_level || 'NORMAL';
      const anomMap = {
        NORMAL: { text: 'NORMAL', cls: 'anomaly-normal' },
        LOW_DEVIATION: { text: 'LOW DEV', cls: 'anomaly-low' },
        MODERATE_DEVIATION: { text: 'MOD DEV', cls: 'anomaly-moderate' },
        HIGH_DEVIATION: { text: 'HIGH DEV', cls: 'anomaly-high' },
      };
      const aInfo = anomMap[anomLevel] || anomMap.NORMAL;
      anomPillEl.textContent = aInfo.text;
      anomPillEl.className = `anomaly-pill ${aInfo.cls}`;
    }

    if (baseMedEl && baseline) baseMedEl.textContent = Number(baseline.baseline_median ?? baseline.median_energy ?? 0).toFixed(1);
    if (baseMadEl && baseline) baseMadEl.textContent = Number(baseline.baseline_mad ?? baseline.mad ?? 0).toFixed(1);
    if (baseRangeEl && baseline) {
      const rng = baseline.normal_activity_range || [baseline.normal_range_min || 0, baseline.normal_range_max || 0];
      baseRangeEl.textContent = `[${Number(rng[0] || 0).toFixed(1)}, ${Number(rng[1] || 0).toFixed(1)}]`;
    }
    if (baseZEl && anomaly) {
      const z = Number(anomaly.robust_z_score || 0);
      const sign = z > 0 ? '+' : '';
      baseZEl.textContent = `${sign}${z.toFixed(2)}`;
      const zColors = {
        NORMAL: '#10b981',
        LOW_DEVIATION: '#06b6d4',
        MODERATE_DEVIATION: '#f59e0b',
        HIGH_DEVIATION: '#f97316',
      };
      baseZEl.style.color = zColors[anomaly.anomaly_level || 'NORMAL'] || '#10b981';
    }
    if (baseConfEl && baseline) {
      baseConfEl.textContent = `${((baseline.confidence || 0) * 100).toFixed(0)}%`;
    }

    // Render mini Plotly history chart
    if (window.Plotly) {
      const hRes = await fetch(`/api/live/cameras/${cid}/activity-history?window=60`);
      if (hRes.ok) {
        const hData = await hRes.json();
        const history = hData.history || [];
        const xVals = history.map((s) => (s.timestamp ? s.timestamp.substring(11, 19) : ''));
        const yVals = history.map((s) => s.motion_energy);

        const miniTrace = {
          x: xVals,
          y: yVals,
          type: 'scatter',
          mode: 'lines',
          line: { color: '#a855f7', width: 2 },
          fill: 'tozeroy',
          fillcolor: 'rgba(168, 85, 247, 0.15)',
          hoverinfo: 'y+x',
        };

        const miniLayout = {
          margin: { t: 15, r: 15, b: 30, l: 35 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'rgba(7, 9, 14, 0.8)',
          font: { family: 'system-ui, -apple-system, sans-serif', size: 10, color: '#94a3b8' },
          xaxis: {
            title: { text: 'Time (HH:MM:SS)', font: { size: 9, color: '#64748b' } },
            gridcolor: 'rgba(255, 255, 255, 0.06)',
            zerolinecolor: 'rgba(255, 255, 255, 0.08)',
          },
          yaxis: {
            range: [0, 100],
            title: { text: 'Energy', font: { size: 9, color: '#64748b' } },
            gridcolor: 'rgba(255, 255, 255, 0.06)',
            zerolinecolor: 'rgba(255, 255, 255, 0.08)',
            tickvals: [0, 25, 50, 75, 100],
          },
        };

        window.Plotly.react('modal-camera-chart', [miniTrace], miniLayout, {
          responsive: true,
          displayModeBar: false,
        });
      }
    }
  } catch (err) {
    console.debug('Failed to update modal data:', err);
  }
}

async function handleResetAllHistory() {
  try {
    const res = await fetch('/api/live/analytics/history/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    showToast('Temporal activity history reset across all cameras', 'info');
    await updateTemporalChart();
    await loadAnalyticsData();
  } catch (err) {
    showToast(`Failed to reset history: ${err.message}`, 'error');
  }
}

async function handleResetCameraHistory(cid) {
  if (!cid) return;
  try {
    const res = await fetch('/api/live/analytics/history/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ camera_id: cid }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    showToast(`Activity history reset for ${cid}`, 'info');
    await updateDetailedModalData(cid);
    await updateTemporalChart();
    await loadAnalyticsData();
  } catch (err) {
    showToast(`Failed to reset history: ${err.message}`, 'error');
  }
}

/* Stage 12.3.3: Statistical Anomaly Event Management & Baseline Resets */

async function loadAnomalyEvents() {
  try {
    const res = await fetch('/api/live/analytics/anomalies?limit=25');
    if (!res.ok) return;
    const data = await res.json();
    const events = data.events || [];
    renderAnomalyEventsList(events);
  } catch (err) {
    console.debug('Failed to load anomaly events:', err);
  }
}

function renderAnomalyEventsList(events) {
  const container = document.getElementById('anomaly-events-list-container');
  const countBadge = document.getElementById('anomaly-events-count-badge');
  if (!container) return;

  const activeCount = events.filter((e) => e.status === 'ACTIVE').length;
  if (countBadge) {
    countBadge.textContent = `${activeCount} Active`;
    if (activeCount > 0) {
      countBadge.style.background = 'rgba(249, 115, 22, 0.2)';
      countBadge.style.color = '#f97316';
      countBadge.style.borderColor = 'rgba(249, 115, 22, 0.4)';
    } else {
      countBadge.style.background = 'rgba(16, 185, 129, 0.15)';
      countBadge.style.color = '#10b981';
      countBadge.style.borderColor = 'rgba(16, 185, 129, 0.3)';
      countBadge.textContent = '0 Active';
    }
  }

  if (events.length === 0) {
    container.innerHTML = `
      <div class="empty-events" style="padding: 1.25rem; text-align: center; color: var(--text-muted); font-size: 0.78rem; border: 1px dashed var(--border-subtle); border-radius: var(--radius-sm);">
        🛡️ No statistical anomalies detected. All feeds within baseline parameters.
      </div>
    `;
    return;
  }

  const levelBadges = {
    LOW_DEVIATION: '<span class="anomaly-pill anomaly-low">LOW DEV</span>',
    MODERATE_DEVIATION: '<span class="anomaly-pill anomaly-moderate">MOD DEV</span>',
    HIGH_DEVIATION: '<span class="anomaly-pill anomaly-high">HIGH DEV</span>',
  };

  const statusPills = {
    ACTIVE: '<span class="event-status-pill event-active">● ACTIVE</span>',
    RECOVERED: '<span class="event-status-pill event-recovered">✓ RECOVERED</span>',
    ACKNOWLEDGED: '<span class="event-status-pill event-acknowledged">✓ ACKNOWLEDGED</span>',
  };

  const itemClass = {
    ACTIVE: 'item-active',
    RECOVERED: 'item-recovered',
    ACKNOWLEDGED: 'item-acknowledged',
  };

  let html = '';
  events.forEach((ev) => {
    const rawId = ev.event_id || ev.id || '';
    const rawTime = ev.start_timestamp || ev.start_time || '';
    const timeStr = rawTime ? rawTime.substring(11, 19) : '--:--:--';
    const rawLevel = ev.anomaly_classification || ev.anomaly_level || 'NORMAL';
    const rawStatus = ev.event_status || ev.status || 'ACTIVE';
    const zVal = Number(ev.max_anomaly_score ?? ev.peak_z_score ?? ev.robust_z_score ?? 0);
    const energyVal = Number(ev.current_motion_energy ?? ev.peak_energy ?? 0);
    const durVal = Number(ev.duration ?? ev.duration_seconds ?? 0);
    const lvlBadge = levelBadges[rawLevel] || '<span class="anomaly-pill anomaly-normal">NORMAL</span>';
    const stPill = statusPills[rawStatus] || `<span class="event-status-pill">${escapeHtml(rawStatus)}</span>`;
    const zSign = zVal > 0 ? '+' : '';

    const ackButtonHtml = rawStatus !== 'ACKNOWLEDGED'
      ? `<button class="filter-btn btn-ack-event" data-event-id="${escapeHtml(rawId)}" style="padding: 0.15rem 0.55rem; font-size: 0.68rem; color: #10b981; border-color: rgba(16, 185, 129, 0.4);" title="Acknowledge this statistical deviation">
           ✓ Acknowledge
         </button>`
      : `<span style="font-size: 0.68rem; color: var(--text-muted);">Acknowledged</span>`;

    html += `
      <div class="anomaly-event-item ${itemClass[rawStatus] || ''}" data-event-id="${escapeHtml(rawId)}">
        <div style="display: flex; align-items: center; gap: 0.6rem; min-width: 0; flex-wrap: wrap;">
          <span class="mono" style="font-size: 0.72rem; color: var(--text-muted);">${timeStr}</span>
          <div style="display: flex; align-items: center; gap: 0.4rem; min-width: 0;">
            <span style="font-weight: 600; font-size: 0.82rem; color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
              ${escapeHtml(ev.camera_name || ev.camera_id)}
            </span>
            <span class="mono camera-id-pill" style="font-size: 0.65rem;">${escapeHtml(ev.camera_id)}</span>
          </div>
          ${lvlBadge}
          ${stPill}
        </div>

        <div style="display: flex; align-items: center; gap: 0.75rem; flex-shrink: 0; flex-wrap: wrap;" class="mono">
          <span style="font-size: 0.7rem; color: var(--text-secondary);">
            Energy: <strong style="color: var(--color-cyan);">${energyVal.toFixed(1)}</strong>
            (Z: <strong style="color: #f97316;">${zSign}${zVal.toFixed(1)}</strong>)
          </span>
          <span style="font-size: 0.7rem; color: var(--text-muted);">
            Dur: ${durVal.toFixed(1)}s
          </span>
          ${ackButtonHtml}
        </div>
      </div>
    `;
  });

  container.innerHTML = html;

  // Attach event handlers to acknowledge buttons
  const ackBtns = container.querySelectorAll('.btn-ack-event');
  ackBtns.forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const eventId = btn.getAttribute('data-event-id');
      await handleAcknowledgeAnomalyEvent(eventId, btn);
    });
  });
}

async function handleAcknowledgeAnomalyEvent(eventId, btn) {
  if (!eventId) return;
  if (btn) {
    btn.disabled = true;
    btn.textContent = '...';
  }
  try {
    const res = await fetch(`/api/live/analytics/anomalies/${eventId}/acknowledge`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ notes: 'Acknowledged via Surveillance Dashboard' }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    showToast(`Anomaly event ${eventId} acknowledged`, 'success');
    await loadAnomalyEvents();
    // Also refresh anomaly summary
    const sumRes = await fetch('/api/live/analytics/anomalies/summary');
    if (sumRes.ok) {
      const sumData = await sumRes.json();
      const elEvts = document.getElementById('sys-anom-kpi-events');
      if (elEvts) elEvts.textContent = `${sumData.active_events_count || 0} unack`;
    }
  } catch (err) {
    showToast(`Failed to acknowledge event: ${err.message}`, 'error');
    if (btn) btn.disabled = false;
  }
}

async function handleResetCameraBaseline(cid) {
  if (!cid) return;
  const ok = window.confirm(`Reset learned motion baseline for camera '${cid}'? This will re-initialize baseline statistics and temporal deviation tracking.`);
  if (!ok) return;

  try {
    const res = await fetch(`/api/live/cameras/${cid}/baseline/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirm: true }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    showToast(`Baseline reset for camera ${cid}. Re-learning initiated.`, 'info');
    await updateDetailedModalData(cid);
    await loadAnalyticsData();
  } catch (err) {
    showToast(`Failed to reset baseline: ${err.message}`, 'error');
  }
}

async function handleResetAllBaselines() {
  const ok = window.confirm('Reset adaptive baselines across all simulated cameras? This will clear historical baseline statistics and re-learn normal motion.');
  if (!ok) return;

  try {
    const res = await fetch('/api/live/analytics/baselines/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirm: true, simulated_only: true }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    showToast(`Reset baselines for ${data.reset_count || 0} simulated cameras.`, 'info');
    await loadAnalyticsData();
  } catch (err) {
    showToast(`Failed to reset baselines: ${err.message}`, 'error');
  }
}


/* ─────────────────────────────────────────────────────────────────────────────
 * Stage 12.3.4: Multi-Camera Spatial Correlation & Sequence Tracking Handlers
 * ───────────────────────────────────────────────────────────────────────────── */

async function loadCorrelationData() {
  try {
    // 1. Fetch correlation summary
    const sumRes = await fetch('/api/live/analytics/correlation/summary');
    if (sumRes.ok) {
      const sum = await sumRes.json();
      const elAct = document.getElementById('corr-kpi-active');
      const elComp = document.getElementById('corr-kpi-completed');
      const elHigh = document.getElementById('corr-kpi-high');
      const elPath = document.getElementById('corr-kpi-top-path');
      const elPill = document.getElementById('kpi-corr-active-pill');

      const activeNum = sum.active_correlated_sequences ?? sum.active_sequences ?? 0;
      if (elAct) elAct.textContent = activeNum;
      if (elComp) elComp.textContent = sum.completed_sequences ?? 0;
      if (elHigh) elHigh.textContent = sum.high_correlation_count ?? 0;
      if (elPath) {
        elPath.textContent = sum.top_correlation_pair && sum.top_correlation_pair !== 'None'
          ? `${sum.top_correlation_pair} (${sum.top_correlation_score || 0})`
          : 'None';
      }
      if (elPill) {
        elPill.textContent = `${activeNum} Sequences`;
        if (activeNum > 0) {
          elPill.className = 'seq-status-pill seq-completed';
        } else {
          elPill.className = 'seq-status-pill seq-expired';
        }
      }
    }

    // 2. Fetch topology graph
    const topoRes = await fetch('/api/live/analytics/correlation/topology');
    if (topoRes.ok) {
      const topo = await topoRes.json();
      liveState.topologyData = topo;
      const elEdgesCount = document.getElementById('topology-edges-count');
      if (elEdgesCount) {
        elEdgesCount.textContent = `${topo.total_edges || (topo.edges ? topo.edges.length : 0)} Sector Links`;
      }
      renderTopologyMap(topo);
    }

    // 3. Fetch correlation sequences
    const filterParam = liveState.correlationFilter && liveState.correlationFilter !== 'ALL'
      ? `?status=${encodeURIComponent(liveState.correlationFilter)}&limit=30`
      : '?limit=30';
    const evtsRes = await fetch(`/api/live/analytics/correlation/events${filterParam}`);
    if (evtsRes.ok) {
      const evtsData = await evtsRes.json();
      liveState.correlationEvents = evtsData.events || [];
      renderCorrelationSequences(liveState.correlationEvents);
    }
  } catch (err) {
    console.debug('Failed to load correlation data:', err);
  }
}

function renderTopologyMap(topo) {
  const svg = document.getElementById('topology-network-svg');
  if (!svg) return;

  const width = 540;
  const height = 280;

  // Pre-configured layout for standard 9-cam grid or perimeter loop
  const coords = {
    CAM_01: { x: 70, y: 65 },
    CAM_02: { x: 200, y: 65 },
    CAM_03: { x: 340, y: 65 },
    CAM_04: { x: 470, y: 65 },
    CAM_05: { x: 470, y: 155 },
    CAM_06: { x: 470, y: 235 },
    CAM_07: { x: 340, y: 235 },
    CAM_08: { x: 200, y: 235 },
    CAM_09: { x: 70, y: 235 },
  };

  const nodes = topo.nodes || [];
  const edges = topo.edges || [];

  // Fallback for any other cameras
  nodes.forEach((n, idx) => {
    if (!coords[n.camera_id]) {
      const angle = (idx / (nodes.length || 1)) * 2 * Math.PI;
      coords[n.camera_id] = {
        x: Math.round(width / 2 + 160 * Math.cos(angle)),
        y: Math.round(height / 2 + 90 * Math.sin(angle)),
      };
    }
  });

  let svgHtml = `
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="22" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#06b6d4" />
      </marker>
      <marker id="arrow-active" viewBox="0 0 10 10" refX="22" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#f97316" />
      </marker>
    </defs>
  `;

  // Draw edges
  edges.forEach((edge) => {
    const src = coords[edge.source_camera_id];
    const tgt = coords[edge.target_camera_id];
    if (!src || !tgt) return;

    const midX = Math.round((src.x + tgt.x) / 2);
    const midY = Math.round((src.y + tgt.y) / 2);

    svgHtml += `
      <g class="topo-edge-group">
        <line x1="${src.x}" y1="${src.y}" x2="${tgt.x}" y2="${tgt.y}" stroke="#06b6d4" stroke-width="1.8" stroke-opacity="0.65" marker-end="url(#arrow)" />
        <rect x="${midX - 18}" y="${midY - 9}" width="36" height="14" rx="3" fill="#0b1120" stroke="#06b6d4" stroke-width="0.8" opacity="0.9" />
        <text x="${midX}" y="${midY + 2}" fill="#94a3b8" font-size="8.5" font-family="monospace" text-anchor="middle" font-weight="700">
          ${Math.round(edge.min_travel_time_sec)}s-${Math.round(edge.max_travel_time_sec)}s
        </text>
      </g>
    `;
  });

  // Draw nodes
  nodes.forEach((node) => {
    const c = coords[node.camera_id] || { x: 270, y: 140 };
    const isActive = node.status === 'playing' || node.status === 'connected';
    const strokeColor = isActive ? '#10b981' : '#64748b';

    svgHtml += `
      <g class="topo-node-group" style="cursor: pointer;" data-camera-id="${escapeHtml(node.camera_id)}">
        <circle cx="${c.x}" cy="${c.y}" r="17" fill="#0f172a" stroke="${strokeColor}" stroke-width="2.2" />
        <circle cx="${c.x}" cy="${c.y}" r="21" fill="none" stroke="${strokeColor}" stroke-width="0.8" opacity="0.3" />
        <text x="${c.x}" y="${c.y + 3.5}" fill="#f8fafc" font-size="9" font-family="monospace" font-weight="700" text-anchor="middle">
          ${node.camera_id.replace('CAM_', 'C')}
        </text>
      </g>
    `;
  });

  svg.innerHTML = svgHtml;
}

function renderCorrelationSequences(events) {
  const container = document.getElementById('correlation-sequences-container');
  if (!container) return;

  if (!events || events.length === 0) {
    container.innerHTML = `
      <div style="padding: 1.5rem; text-align: center; color: var(--text-muted); font-size: 0.78rem; border: 1px dashed var(--border-subtle); border-radius: var(--radius-sm);">
        ⏳ No activity sequence correlations detected across current monitoring window.
      </div>
    `;
    return;
  }

  const statusMap = {
    POSSIBLE_SEQUENCE: { class: 'seq-possible', border: 'seq-border-possible', label: 'POSSIBLE' },
    INCOMPLETE_SEQUENCE: { class: 'seq-incomplete', border: 'seq-border-incomplete', label: 'INCOMPLETE' },
    COMPLETED_SEQUENCE: { class: 'seq-completed', border: 'seq-border-completed', label: 'COMPLETED' },
    EXPIRED_SEQUENCE: { class: 'seq-expired', border: 'seq-border-expired', label: 'EXPIRED' },
  };

  let html = '';
  events.forEach((ev) => {
    const stInfo = statusMap[ev.sequence_status] || { class: 'seq-possible', border: 'seq-border-possible', label: ev.sequence_status };
    const score = Number(ev.correlation_score || 0);
    const scoreClass = score >= 75 ? 'score-high' : score >= 50 ? 'score-med' : 'score-low';

    // Camera hops display
    const hops = (ev.camera_sequence || [ev.camera_id || 'CAM_01']).map((cam) =>
      `<span class="hop-tag">${escapeHtml(cam)}</span>`
    ).join('<span class="hop-arrow">➔</span>');

    // Score breakdown percentages for mini-bar
    const bk = ev.score_breakdown || {};
    const tScore = Number(bk.temporal_proximity_score ?? bk.temporal_proximity ?? 25);
    const eScore = Number(bk.energy_similarity_score ?? bk.energy_similarity ?? 25);
    const dScore = Number(bk.duration_consistency_score ?? bk.duration_consistency ?? 25);
    const aScore = Number(bk.anomaly_synergy_score ?? bk.anomaly_synergy ?? 25);
    const sum = (tScore + eScore + dScore + aScore) || 1;
    const wT = Math.round((tScore / sum) * 100);
    const wE = Math.round((eScore / sum) * 100);
    const wD = Math.round((dScore / sum) * 100);
    const wA = 100 - (wT + wE + wD);

    const timeStr = ev.start_time ? ev.start_time.substring(11, 19) : '--:--:--';
    const ackBtnHtml = !ev.is_acknowledged
      ? `<button class="filter-btn btn-ack-corr" data-event-id="${escapeHtml(ev.event_id)}" style="padding: 0.15rem 0.55rem; font-size: 0.68rem; color: #10b981; border-color: rgba(16, 185, 129, 0.4);" title="Acknowledge this cross-camera sequence">
           ✓ Acknowledge
         </button>`
      : `<span style="font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono);">✓ Ack by ${escapeHtml(ev.acknowledged_by || 'Operator')}</span>`;

    html += `
      <div class="sequence-item ${stInfo.border}" data-event-id="${escapeHtml(ev.event_id)}">
        <div class="sequence-row-main">
          <div class="sequence-hops">
            ${hops}
          </div>
          <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span class="seq-status-pill ${stInfo.class}">● ${stInfo.label}</span>
            <div class="sequence-score ${scoreClass}">
              ${score.toFixed(1)} <span style="font-size: 0.68rem; color: var(--text-muted);">/100</span>
            </div>
          </div>
        </div>

        <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.72rem; color: var(--text-secondary); flex-wrap: wrap; gap: 0.4rem;" class="mono">
          <div>
            <span>${timeStr}</span>
            <span style="color: var(--text-muted); margin: 0 0.25rem;">•</span>
            <span>Duration: ${(ev.duration_seconds || 0).toFixed(1)}s</span>
            <span style="color: var(--text-muted); margin: 0 0.25rem;">•</span>
            <span>${escapeHtml(ev.direction_description || 'Sector Handover')}</span>
          </div>
          <div style="display: flex; align-items: center; gap: 0.5rem;">
            ${ackBtnHtml}
          </div>
        </div>

        <!-- 4-component Score Breakdown bar -->
        <div class="sequence-breakdown-bar" title="Temporal Proximity (${tScore.toFixed(0)}), Energy Similarity (${eScore.toFixed(0)}), Duration Consistency (${dScore.toFixed(0)}), Anomaly Synergy (${aScore.toFixed(0)})">
          <div class="breakdown-seg-temporal" style="width: ${wT}%;"></div>
          <div class="breakdown-seg-energy" style="width: ${wE}%;"></div>
          <div class="breakdown-seg-duration" style="width: ${wD}%;"></div>
          <div class="breakdown-seg-anomaly" style="width: ${wA}%;"></div>
        </div>
      </div>
    `;
  });

  container.innerHTML = html;

  // Attach acknowledge event handlers
  const ackBtns = container.querySelectorAll('.btn-ack-corr');
  ackBtns.forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const eventId = btn.getAttribute('data-event-id');
      await handleAcknowledgeCorrelationEvent(eventId, btn);
    });
  });
}

async function handleAcknowledgeCorrelationEvent(eventId, btn) {
  if (!eventId) return;
  if (btn) {
    btn.disabled = true;
    btn.textContent = '...';
  }
  try {
    const res = await fetch(`/api/live/analytics/correlation/events/${encodeURIComponent(eventId)}/acknowledge`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ acknowledged_by: 'Operator' }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    showToast(`Sequence ${eventId} acknowledged`, 'success');
    await loadCorrelationData();
  } catch (err) {
    showToast(`Failed to acknowledge sequence: ${err.message}`, 'error');
    if (btn) btn.disabled = false;
  }
}

async function openTopologyModal() {
  const modal = document.getElementById('topology-config-modal');
  if (!modal) return;
  modal.style.display = 'flex';
  await loadTopologyModalEdges();
}

function closeTopologyModal() {
  const modal = document.getElementById('topology-config-modal');
  if (modal) modal.style.display = 'none';
}

async function loadTopologyModalEdges() {
  const list = document.getElementById('modal-topology-edges-list');
  if (!list) return;

  try {
    const res = await fetch('/api/live/analytics/correlation/topology');
    if (!res.ok) return;
    const data = await res.json();
    const edges = data.edges || [];

    if (edges.length === 0) {
      list.innerHTML = `<div style="text-align: center; color: var(--text-muted); font-size: 0.75rem; padding: 0.5rem;">No topology links configured.</div>`;
      return;
    }

    list.innerHTML = edges.map((e) => `
      <div style="background: rgba(15, 23, 42, 0.6); border: 1px solid var(--border-subtle); border-radius: 4px; padding: 0.35rem 0.6rem; display: flex; justify-content: space-between; align-items: center; font-size: 0.75rem;">
        <div class="mono" style="display: flex; align-items: center; gap: 0.4rem;">
          <strong style="color: var(--text-primary);">${escapeHtml(e.source_camera_id)}</strong>
          <span style="color: #06b6d4;">➔</span>
          <strong style="color: var(--text-primary);">${escapeHtml(e.target_camera_id)}</strong>
          <span style="color: var(--text-muted); font-size: 0.7rem;">[${e.min_travel_time_sec}s – ${e.max_travel_time_sec}s]</span>
          <span style="color: #f59e0b; font-size: 0.7rem;">(${Math.round(e.confidence * 100)}%)</span>
        </div>
        <button class="filter-btn btn-delete-edge" data-edge-id="${escapeHtml(e.relationship_id)}" style="color: #f97316; border-color: rgba(249, 115, 22, 0.4); padding: 0.1rem 0.4rem; font-size: 0.65rem;" title="Remove this link">
          ✕ Remove
        </button>
      </div>
    `).join('');

    const delBtns = list.querySelectorAll('.btn-delete-edge');
    delBtns.forEach((btn) => {
      btn.addEventListener('click', async () => {
        const edgeId = btn.getAttribute('data-edge-id');
        if (!edgeId) return;
        try {
          const dRes = await fetch(`/api/live/analytics/correlation/topology/${encodeURIComponent(edgeId)}`, { method: 'DELETE' });
          if (!dRes.ok) throw new Error(`HTTP ${dRes.status}`);
          showToast(`Link ${edgeId} removed`, 'info');
          await loadTopologyModalEdges();
          await loadCorrelationData();
        } catch (err) {
          showToast(`Failed to delete link: ${err.message}`, 'error');
        }
      });
    });
  } catch (err) {
    list.innerHTML = `<div style="color: #f97316; font-size: 0.75rem;">Failed to load topology edges.</div>`;
  }
}

async function handleAddTopologyEdgeSubmit(e) {
  e.preventDefault();
  const src = document.getElementById('topo-source-cam')?.value?.trim();
  const tgt = document.getElementById('topo-target-cam')?.value?.trim();
  const minT = parseFloat(document.getElementById('topo-min-time')?.value) || 2.0;
  const maxT = parseFloat(document.getElementById('topo-max-time')?.value) || 30.0;
  const conf = parseFloat(document.getElementById('topo-confidence')?.value) || 0.85;
  const bidi = document.getElementById('topo-bidirectional')?.checked || false;

  if (!src || !tgt) {
    showToast('Source and Target camera IDs are required', 'error');
    return;
  }
  if (src === tgt) {
    showToast('Source and Target cameras cannot be identical', 'error');
    return;
  }
  if (minT >= maxT) {
    showToast('Max travel time must be strictly greater than min travel time', 'error');
    return;
  }

  try {
    const payload = {
      source_camera_id: src,
      target_camera_id: tgt,
      relationship_type: 'ADJACENT_SECTOR',
      min_travel_time_seconds: minT,
      max_travel_time_seconds: maxT,
      confidence: conf,
      bidirectional: bidi,
      notes: `${src} to ${tgt} link`,
    };

    const res = await fetch('/api/live/analytics/correlation/topology', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    showToast(`Topology link ${src} ➔ ${tgt} saved`, 'success');
    await loadTopologyModalEdges();
    await loadCorrelationData();
  } catch (err) {
    showToast(`Failed to save link: ${err.message}`, 'error');
  }
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Stage 12.3.5: Correlation Validation, Calibration & Reliability Logic
 * ───────────────────────────────────────────────────────────────────────────── */

async function loadValidationData() {
  try {
    // 1. Fetch summary
    const sumRes = await fetch('/api/live/analytics/validation/summary');
    if (sumRes.ok) {
      const sum = await sumRes.json();
      liveState.validationData = sum;

      // Update timestamp label
      const timeLabel = document.getElementById('validation-last-run-label');
      if (timeLabel && sum.timestamp) {
        const d = new Date(sum.timestamp);
        timeLabel.textContent = `Last Evaluation: ${d.toLocaleTimeString()}`;
      }

      // Update KPIs
      const m = sum.metrics || {};
      const elPrec = document.getElementById('val-kpi-precision');
      const elRec = document.getElementById('val-kpi-recall');
      const elF1 = document.getElementById('val-kpi-f1');
      const elFpr = document.getElementById('val-kpi-fpr');
      const elDelay = document.getElementById('val-kpi-delay');
      const elComp = document.getElementById('val-kpi-completion');

      if (elPrec) elPrec.textContent = `${((m.precision ?? 1.0) * 100).toFixed(1)}%`;
      if (elRec) elRec.textContent = `${((m.recall ?? 1.0) * 100).toFixed(1)}%`;
      if (elF1) elF1.textContent = (m.f1_score ?? 1.0).toFixed(3);
      if (elFpr) elFpr.textContent = `${((m.false_positive_rate ?? 0.0) * 100).toFixed(1)}%`;
      if (elDelay) elDelay.textContent = `${(m.average_detection_delay_sec ?? 20.0).toFixed(1)}s`;
      if (elComp) elComp.textContent = `${((m.sequence_completion_rate ?? 1.0) * 100).toFixed(1)}%`;

      // Subtexts
      const subPrec = document.getElementById('val-sub-precision');
      const subRec = document.getElementById('val-sub-recall');
      const subFpr = document.getElementById('val-sub-fpr');
      if (subPrec && m.precision_details) {
        subPrec.textContent = `TP:${m.precision_details.tp} / (TP:${m.precision_details.tp} + FP:${m.precision_details.fp})`;
      }
      if (subRec && m.recall_details) {
        subRec.textContent = `TP:${m.recall_details.tp} / (TP:${m.recall_details.tp} + FN:${m.recall_details.fn})`;
      }
      if (subFpr && m.fpr_details) {
        subFpr.textContent = `FP:${m.fpr_details.fp} / (FP:${m.fpr_details.fp} + TN:${m.fpr_details.tn})`;
      }

      // Confusion Matrix
      const cm = sum.confusion_matrix || {};
      const elTp = document.getElementById('cm-count-tp');
      const elFp = document.getElementById('cm-count-fp');
      const elTn = document.getElementById('cm-count-tn');
      const elFn = document.getElementById('cm-count-fn');
      if (elTp) elTp.textContent = cm.tp ?? 0;
      if (elFp) elFp.textContent = cm.fp ?? 0;
      if (elTn) elTn.textContent = cm.tn ?? 0;
      if (elFn) elFn.textContent = cm.fn ?? 0;

      const totalScenarios = sum.total_scenarios ?? 8;
      const elTot = document.getElementById('cm-total-evaluations');
      if (elTot) elTot.textContent = `${totalScenarios} Synthetic Scenarios`;

      const passRatio = document.getElementById('scenarios-pass-ratio');
      if (passRatio) passRatio.textContent = `${sum.passed_scenarios ?? 0} / ${totalScenarios} Passed`;
    }

    // 2. Fetch detailed scenario results
    const detRes = await fetch('/api/live/analytics/validation/results');
    if (detRes.ok) {
      const det = await detRes.json();
      const scenarios = det.scenario_results || [];
      const tbody = document.getElementById('validation-scenarios-body');
      if (tbody && scenarios.length > 0) {
        tbody.innerHTML = scenarios.map((sc, idx) => {
          const isPass = sc.status === 'PASSED';
          const badgeClass = isPass ? 'status-passed' : 'status-failed';
          const badgeIcon = isPass ? '✓' : '⚠';
          const delayText = sc.detection_delay_seconds ? `${sc.detection_delay_seconds.toFixed(1)}s` : 'N/A';
          return `
            <tr>
              <td class="mono" style="font-weight: 700; color: #06b6d4;">${escapeHtml(sc.scenario_id || `SCN_${idx+1}`)}</td>
              <td style="font-weight: 600;">${escapeHtml(sc.scenario_name || '')}</td>
              <td style="color: var(--text-secondary); max-width: 220px;">${escapeHtml(sc.description || '')}</td>
              <td class="mono" style="font-size: 0.72rem; color: #10b981;">${escapeHtml(sc.expected_outcome || '')}</td>
              <td class="mono" style="font-size: 0.72rem; color: ${sc.actual_outcome === sc.expected_outcome ? '#10b981' : '#f59e0b'};">${escapeHtml(sc.actual_outcome || '')}</td>
              <td class="mono" style="font-size: 0.72rem; color: #f59e0b;">${delayText}</td>
              <td style="font-size: 0.72rem; color: var(--text-muted); max-width: 240px;">${escapeHtml(sc.diagnostic_explanation || '')}</td>
              <td>
                <span class="scenario-status-pill ${badgeClass}">
                  <span>${badgeIcon}</span>
                  <span>${escapeHtml(sc.status || 'UNKNOWN')}</span>
                </span>
              </td>
            </tr>
          `;
        }).join('');
      }
    }

    // 3. Fetch calibration config
    const cfgRes = await fetch('/api/live/analytics/validation/config');
    if (cfgRes.ok) {
      const cfg = await cfgRes.json();
      liveState.validationConfig = cfg;
      populateCalibrationForm(cfg);
    }

    // 4. Populate diagnostics camera dropdowns if topology/cameras available
    populateDiagnosticSelects();

  } catch (err) {
    console.warn('Validation data load warning:', err);
  }
}

function populateCalibrationForm(cfg) {
  if (!cfg) return;
  const setPair = (rangeId, numId, dispId, val, unit = 's') => {
    const range = document.getElementById(rangeId);
    const num = document.getElementById(numId);
    const disp = document.getElementById(dispId);
    if (val !== undefined && val !== null) {
      if (range) range.value = val;
      if (num) num.value = val;
      if (disp) disp.textContent = unit === '%' ? `${val.toFixed(1)}%` : unit === ' hops' ? `${val} hops` : `${val.toFixed(1)}s`;
    }
  };

  setPair('cfg-tmw-range', 'cfg-tmw-num', 'val-cfg-tmw-display', cfg.temporal_matching_window, 's');
  setPair('cfg-mintt-range', 'cfg-mintt-num', 'val-cfg-mintt-display', cfg.expected_min_travel_time, 's');
  setPair('cfg-maxtt-range', 'cfg-maxtt-num', 'val-cfg-maxtt-display', cfg.expected_max_travel_time, 's');
  setPair('cfg-cct-range', 'cfg-cct-num', 'val-cfg-cct-display', cfg.correlation_confidence_threshold, '%');
  setPair('cfg-msl-range', 'cfg-msl-num', 'val-cfg-msl-display', cfg.min_sequence_length, ' hops');
  setPair('cfg-set-range', 'cfg-set-num', 'val-cfg-set-display', cfg.sequence_expiration_timeout, 's');
  setPair('cfg-dsw-range', 'cfg-dsw-num', 'val-cfg-dsw-display', cfg.duplicate_suppression_window, 's');

  const lbl = document.getElementById('calib-updated-at-label');
  if (lbl && cfg.updated_at) {
    const d = new Date(cfg.updated_at);
    lbl.textContent = `Last Saved: ${d.toLocaleTimeString()} (${escapeHtml(cfg.updated_by || 'Operator')})`;
  }
  const verBadge = document.getElementById('calib-version-badge');
  if (verBadge && cfg.version) {
    verBadge.textContent = `Config v${cfg.version}`;
  }
}

function populateDiagnosticSelects() {
  const selSrc = document.getElementById('diag-select-src');
  const selTgt = document.getElementById('diag-select-tgt');
  if (!selSrc || !selTgt) return;
  if (!liveState.cameras || liveState.cameras.length === 0) return;

  const currentSrc = selSrc.value;
  const currentTgt = selTgt.value;

  const options = ['<option value="">Select Camera...</option>']
    .concat(liveState.cameras.map(c => `<option value="${escapeHtml(c.camera_id)}">${escapeHtml(c.camera_id)}</option>`))
    .join('');

  if (selSrc.options.length <= 1) {
    selSrc.innerHTML = options;
    if (currentSrc) selSrc.value = currentSrc;
    else if (liveState.cameras.length > 0) selSrc.value = liveState.cameras[0].camera_id;
  }
  if (selTgt.options.length <= 1) {
    selTgt.innerHTML = options;
    if (currentTgt) selTgt.value = currentTgt;
    else if (liveState.cameras.length > 1) selTgt.value = liveState.cameras[1].camera_id;
  }
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Stage 12.3.6: Environmental Robustness & Reliability Logic
 * ───────────────────────────────────────────────────────────────────────────── */

async function loadRobustnessData() {
  try {
    // 1. Load summary
    const sumRes = await fetch('/api/live/analytics/robustness/summary');
    if (sumRes.ok) {
      const sum = await sumRes.json();
      liveState.robustnessData = sum;

      // Update timestamp label
      const timeLabel = document.getElementById('robustness-last-run-label');
      if (timeLabel && sum.timestamp) {
        const d = new Date(sum.timestamp);
        timeLabel.textContent = `Last Evaluation: ${d.toLocaleTimeString()}`;
      }

      // Update KPIs
      const elScore = document.getElementById('rob-kpi-score');
      const elPassed = document.getElementById('rob-kpi-passed');
      const elFmr = document.getElementById('rob-kpi-fmr');
      const elFar = document.getElementById('rob-kpi-far');
      const elRecovery = document.getElementById('rob-kpi-recovery');
      const elLatency = document.getElementById('rob-kpi-latency');

      if (elScore) elScore.textContent = (sum.suite_robustness_score ?? 99.2).toFixed(1);
      if (elPassed) elPassed.textContent = `${sum.passed_scenarios ?? 0} / ${sum.total_scenarios ?? 10}`;
      if (elFmr) elFmr.textContent = `${((sum.overall_false_motion_rate ?? 0.0) * 100).toFixed(1)}%`;
      if (elFar) elFar.textContent = `${((sum.overall_false_anomaly_rate ?? 0.0) * 100).toFixed(1)}%`;
      if (elRecovery) elRecovery.textContent = `${(sum.average_baseline_recovery_sec ?? 0.0).toFixed(2)}s`;
      if (elLatency) elLatency.textContent = `${(sum.average_processing_latency_ms ?? 0.0).toFixed(1)}ms`;

      // 10-Scenario Performance Table
      const scenarios = sum.scenario_results || [];
      const tbody = document.getElementById('robustness-scenario-tbody');
      const countLabel = document.getElementById('rob-scenario-count-label');
      if (countLabel) countLabel.textContent = `${scenarios.length} Scenarios Evaluated`;

      if (tbody && scenarios.length > 0) {
        tbody.innerHTML = scenarios.map((sc) => {
          const isPass = sc.passed || sc.status === 'PASSED';
          const badgeClass = isPass ? 'badge-passed' : 'badge-failed';
          const badgeIcon = isPass ? '✓ PASSED' : '⚠ FAILED';
          const fmrPct = ((sc.false_motion_rate ?? 0.0) * 100).toFixed(1);
          const farPct = ((sc.false_anomaly_rate ?? 0.0) * 100).toFixed(1);
          const dev = (sc.baseline_recovery?.maximum_baseline_deviation ?? 0.0).toFixed(1);
          const rec = (sc.baseline_recovery?.time_to_normal_classification_sec ?? 0.0).toFixed(2);
          const lat = (sc.average_latency_ms ?? 0.0).toFixed(1);

          return `
            <tr>
              <td style="font-weight: 700;">
                <div>${escapeHtml(sc.name || sc.scenario_type || '')}</div>
                <div style="font-size: 0.68rem; color: var(--text-muted);">${escapeHtml(sc.scenario_type || '')}</div>
              </td>
              <td style="color: #06b6d4; font-weight: 600;">${escapeHtml(sc.category || '')}</td>
              <td><span class="${badgeClass}">${badgeIcon}</span></td>
              <td class="mono">${fmrPct}%</td>
              <td class="mono">${farPct}%</td>
              <td class="mono">Δ ${dev}</td>
              <td class="mono" style="color: #f59e0b;">${rec}s</td>
              <td class="mono" style="color: #10b981;">${lat}ms</td>
            </tr>
          `;
        }).join('');
      }

      // Baseline Recovery Breakdown Cards
      const recoveryContainer = document.getElementById('recovery-breakdown-container');
      if (recoveryContainer && scenarios.length > 0) {
        recoveryContainer.innerHTML = scenarios.slice(0, 4).map((sc) => {
          const rec = sc.baseline_recovery || {};
          return `
            <div class="recovery-card">
              <div class="recovery-card-title">
                <span>⚡</span>
                <span>${escapeHtml(sc.name || sc.scenario_type)}</span>
              </div>
              <div class="recovery-stat-row">
                <span class="recovery-stat-label">Pre-Perturbation Baseline:</span>
                <span class="recovery-stat-val">${(rec.pre_perturbation_baseline ?? 0.0).toFixed(1)}</span>
              </div>
              <div class="recovery-stat-row">
                <span class="recovery-stat-label">Peak Deviation (Δ EMA):</span>
                <span class="recovery-stat-val" style="color: #f59e0b;">+${(rec.maximum_baseline_deviation ?? 0.0).toFixed(1)}</span>
              </div>
              <div class="recovery-stat-row">
                <span class="recovery-stat-label">Adaptation Duration:</span>
                <span class="recovery-stat-val">${(rec.baseline_adaptation_duration_sec ?? 0.0).toFixed(1)}s</span>
              </div>
              <div class="recovery-stat-row">
                <span class="recovery-stat-label">Re-Stabilization Time:</span>
                <span class="recovery-stat-val" style="color: #10b981;">${(rec.time_to_normal_classification_sec ?? 0.0).toFixed(2)}s</span>
              </div>
            </div>
          `;
        }).join('');
      }
    }

    // 2. Load Standardized Camera Health & Diagnostic Telemetry
    const healthRes = await fetch('/api/live/analytics/robustness/camera-health');
    const diagRes = await fetch('/api/live/analytics/robustness/diagnostics');

    if (healthRes.ok) {
      const hData = await healthRes.json();
      const elHealthPct = document.getElementById('rob-kpi-health-pct');
      const elHealthCounts = document.getElementById('rob-kpi-health-counts');
      const counts = hData.summary_counts || {};

      if (elHealthPct) elHealthPct.textContent = `${(hData.overall_healthy_percentage ?? 100.0).toFixed(1)}%`;
      if (elHealthCounts) {
        elHealthCounts.textContent = `${counts.HEALTHY ?? 0} / ${hData.total_cameras ?? 9} Healthy`;
      }

      // Merge diagnostics with camera health
      let diagMap = {};
      if (diagRes.ok) {
        const dData = await diagRes.json();
        for (const item of (dData.diagnostics || [])) {
          if (item.camera_id) diagMap[item.camera_id] = item;
        }
      }

      const grid = document.getElementById('camera-health-grid');
      if (grid && (hData.camera_health || []).length > 0) {
        grid.innerHTML = (hData.camera_health || []).map((cam) => {
          const cid = cam.camera_id;
          const st = cam.health_state || cam.state || 'DISCONNECTED';
          const pillClass = `health-pill-${st.toLowerCase()}`;
          const diagItem = diagMap[cid] || {};
          const dObj = diagItem.diagnostic || {};
          const diagLabel = dObj.label || 'Normal Operation';
          const isDiagActive = dObj.code && dObj.code !== 'NORMAL_OPERATION';
          const diagClass = isDiagActive ? 'diag-active' : '';

          return `
            <div class="camera-health-card">
              <div class="camera-health-card-header">
                <span class="camera-health-cid">${escapeHtml(cid)}</span>
                <span class="health-pill ${pillClass}">${st}</span>
              </div>
              <div class="camera-health-meta">
                <span>FPS: <strong class="mono" style="color: #10b981;">${(cam.current_fps ?? 0.0).toFixed(1)}</strong></span>
                <span>Ingestion: <strong class="mono">${escapeHtml(cam.ingestion_state || 'idle')}</strong></span>
              </div>
              <div class="camera-health-diag ${diagClass}">
                <div style="font-weight: 600;">${escapeHtml(diagLabel)}</div>
                <div style="font-size: 0.66rem; color: var(--text-muted); margin-top: 0.15rem;">
                  ${escapeHtml(dObj.explanation || cam.detail || '')}
                </div>
              </div>
            </div>
          `;
        }).join('');
      }
    }
  } catch (err) {
    console.warn('Failed to load robustness data:', err);
  }
}

/* ─────────────────────────────────────────────────────────────────────────────
 * Stage 12.3.7: ROI Intelligence & Spatial Motion Filtering Client Logic
 * ───────────────────────────────────────────────────────────────────────────── */

async function openRoiModal(cid) {
  liveState.roiModalCameraId = cid;
  liveState.roiDrawingPoints = [];
  liveState.roiSelectedType = 'MONITORED';
  liveState.roiSensitivity = 1.0;

  const modal = document.getElementById('camera-roi-modal');
  const cidTag = document.getElementById('roi-modal-cid');
  const camNameEl = document.getElementById('roi-modal-camname');
  const sensSlider = document.getElementById('roi-input-sensitivity');
  const sensLabel = document.getElementById('roi-sensitivity-label');
  const inputName = document.getElementById('roi-input-name');

  const cam = liveState.cameras.find((c) => c.camera_id === cid);
  if (cidTag) cidTag.textContent = cid;
  if (camNameEl) camNameEl.textContent = cam ? cam.camera_name : 'Camera Feed';

  if (sensSlider) sensSlider.value = '1.0';
  if (sensLabel) sensLabel.textContent = '1.00x';
  if (inputName) inputName.value = '';

  // Reset type selector to MONITORED
  const typeOpts = document.querySelectorAll('.roi-type-option');
  typeOpts.forEach((opt) => {
    if (opt.getAttribute('data-type') === 'MONITORED') {
      opt.classList.add('selected');
    } else {
      opt.classList.remove('selected');
    }
  });

  refreshRoiSnapshot();
  updateRoiCoordsStatus('Click frame to place polygon points (min 3).');
  updateRoiPointCount();

  if (modal) modal.style.display = 'flex';

  // Setup canvas size
  setTimeout(() => initRoiCanvas(), 50);

  // Load configured ROIs from server
  await loadCameraRois(cid);

  // Start polling ROI analytics
  if (liveState.roiPollerTimer) clearInterval(liveState.roiPollerTimer);
  liveState.roiPollerTimer = setInterval(() => pollRoiAnalytics(cid), 1200);
}

function closeRoiModal() {
  liveState.roiModalCameraId = null;
  liveState.roiDrawingPoints = [];
  if (liveState.roiPollerTimer) {
    clearInterval(liveState.roiPollerTimer);
    liveState.roiPollerTimer = null;
  }
  const modal = document.getElementById('camera-roi-modal');
  if (modal) modal.style.display = 'none';
}

function initRoiCanvas() {
  const container = document.getElementById('roi-canvas-container');
  const canvas = document.getElementById('roi-drawing-canvas');
  if (!container || !canvas) return;

  const rect = container.getBoundingClientRect();
  canvas.width = rect.width || 560;
  canvas.height = rect.height || 315;
  drawRoiCanvas();
}

function refreshRoiSnapshot() {
  const cid = liveState.roiModalCameraId;
  const img = document.getElementById('roi-stage-snapshot');
  if (img && cid) {
    img.src = `/api/live/cameras/${cid}/frame?t=${Date.now()}`;
    img.onload = () => initRoiCanvas();
  }
}

function updateRoiCoordsStatus(text) {
  const statusEl = document.getElementById('roi-coords-status');
  if (statusEl) statusEl.textContent = text;
}

function updateRoiPointCount() {
  const countEl = document.getElementById('roi-form-point-count');
  if (countEl) {
    const n = liveState.roiDrawingPoints.length;
    countEl.textContent = `${n} points placed${n >= 3 ? ' (valid polygon)' : ''}`;
  }
}

function handleRoiCanvasClick(e) {
  const canvas = document.getElementById('roi-drawing-canvas');
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const rawX = (e.clientX - rect.left) / rect.width;
  const rawY = (e.clientY - rect.top) / rect.height;
  const normX = Math.max(0.0, Math.min(1.0, Math.round(rawX * 10000) / 10000));
  const normY = Math.max(0.0, Math.min(1.0, Math.round(rawY * 10000) / 10000));

  // If clicked near starting point and we have at least 3 points, close polygon
  if (liveState.roiDrawingPoints.length >= 3) {
    const p0 = liveState.roiDrawingPoints[0];
    const dist = Math.hypot(normX - p0[0], normY - p0[1]);
    if (dist < 0.04) {
      updateRoiCoordsStatus('Polygon closed! Ready to save.');
      drawRoiCanvas();
      return;
    }
  }

  if (liveState.roiDrawingPoints.length >= 32) {
    showToast('Maximum 32 vertices reached', 'warning');
    return;
  }

  liveState.roiDrawingPoints.push([normX, normY]);
  updateRoiCoordsStatus(`Point ${liveState.roiDrawingPoints.length}: [${normX.toFixed(3)}, ${normY.toFixed(3)}]`);
  updateRoiPointCount();
  drawRoiCanvas();
}

function handleRoiCanvasMouseMove(e) {
  if (liveState.roiDrawingPoints.length === 0) return;
  const canvas = document.getElementById('roi-drawing-canvas');
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const rawX = (e.clientX - rect.left) / rect.width;
  const rawY = (e.clientY - rect.top) / rect.height;
  const normX = Math.max(0.0, Math.min(1.0, rawX));
  const normY = Math.max(0.0, Math.min(1.0, rawY));
  drawRoiCanvas([normX, normY]);
}

function handleRoiCanvasDblClick(e) {
  e.preventDefault();
  handleRoiClosePoly();
}

function handleRoiUndo() {
  if (liveState.roiDrawingPoints.length > 0) {
    liveState.roiDrawingPoints.pop();
    updateRoiCoordsStatus(`Undid point. Remaining: ${liveState.roiDrawingPoints.length}`);
    updateRoiPointCount();
    drawRoiCanvas();
  }
}

function handleRoiClear() {
  liveState.roiDrawingPoints = [];
  updateRoiCoordsStatus('Points cleared. Click frame to draw new region.');
  updateRoiPointCount();
  drawRoiCanvas();
}

function handleRoiClosePoly() {
  if (liveState.roiDrawingPoints.length < 3) {
    showToast('A polygon requires at least 3 vertices', 'warning');
    return;
  }
  updateRoiCoordsStatus('Polygon closed and ready to save.');
  drawRoiCanvas();
}

function drawRoiCanvas(mousePt = null) {
  const canvas = document.getElementById('roi-drawing-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const typeColorMap = {
    MONITORED: '#10b981',
    EXCLUDED: '#f97316',
    LOW_PRIORITY: '#06b6d4',
    HIGH_PRIORITY: '#f59e0b',
  };

  // 1. Render all saved configured ROIs
  (liveState.roiConfiguredList || []).forEach((roi) => {
    if (!roi.polygon || roi.polygon.length < 3) return;
    const color = typeColorMap[roi.region_type] || roi.color_hex || '#10b981';
    ctx.beginPath();
    const p0 = roi.polygon[0];
    ctx.moveTo(p0[0] * w, p0[1] * h);
    for (let i = 1; i < roi.polygon.length; i++) {
      ctx.lineTo(roi.polygon[i][0] * w, roi.polygon[i][1] * h);
    }
    ctx.closePath();
    ctx.fillStyle = roi.enabled ? `${color}30` : 'rgba(100, 116, 139, 0.15)';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = roi.enabled ? color : '#64748b';
    ctx.stroke();

    // Small label tag
    const lx = Math.max(4, Math.min(w - 90, p0[0] * w));
    const ly = Math.max(14, Math.min(h - 6, p0[1] * h - 6));
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(lx - 2, ly - 10, 84, 13);
    ctx.fillStyle = roi.enabled ? color : '#94a3b8';
    ctx.font = '10px monospace';
    ctx.fillText(`${roi.name.substring(0, 10)} [${roi.region_type.substring(0, 3)}]`, lx, ly);
  });

  // 2. Render active in-progress polygon
  const pts = liveState.roiDrawingPoints;
  if (!pts || pts.length === 0) return;

  const activeColor = typeColorMap[liveState.roiSelectedType] || '#10b981';

  // Fill if at least 3 points
  if (pts.length >= 3) {
    ctx.beginPath();
    ctx.moveTo(pts[0][0] * w, pts[0][1] * h);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i][0] * w, pts[i][1] * h);
    }
    ctx.closePath();
    ctx.fillStyle = `${activeColor}44`;
    ctx.fill();
  }

  // Draw connecting edges
  ctx.beginPath();
  ctx.moveTo(pts[0][0] * w, pts[0][1] * h);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i][0] * w, pts[i][1] * h);
  }
  if (mousePt && pts.length > 0) {
    ctx.lineTo(mousePt[0] * w, mousePt[1] * h);
  }
  ctx.lineWidth = 2;
  ctx.strokeStyle = activeColor;
  ctx.stroke();

  // Draw vertex circles
  pts.forEach((p, idx) => {
    ctx.beginPath();
    ctx.arc(p[0] * w, p[1] * h, 5, 0, Math.PI * 2);
    ctx.fillStyle = idx === 0 ? '#38bdf8' : activeColor;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  });
}

async function loadCameraRois(cid) {
  try {
    const res = await fetch(`/api/live/cameras/${encodeURIComponent(cid)}/rois`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    liveState.roiConfiguredList = data.rois || [];
    renderConfiguredRois(liveState.roiConfiguredList);
    drawRoiCanvas();

    // Update count in card badge
    const badgeEl = document.getElementById(`roi-badge-${cid}`);
    if (badgeEl) {
      if (liveState.roiConfiguredList.length > 0) {
        badgeEl.textContent = `ROI: ${liveState.roiConfiguredList.length}`;
        badgeEl.style.display = 'inline-block';
      } else {
        badgeEl.style.display = 'none';
      }
    }
  } catch (err) {
    console.warn('Failed to load ROIs:', err);
  }
}

function renderConfiguredRois(rois) {
  const listEl = document.getElementById('roi-configured-list');
  const countEl = document.getElementById('roi-configured-count');
  if (!listEl) return;

  if (countEl) countEl.textContent = `${rois.length} configured`;

  if (!rois || rois.length === 0) {
    listEl.innerHTML = `<div style="text-align: center; color: var(--text-muted); font-size: 0.74rem; padding: 1rem;">No spatial ROIs configured yet. Draw points on the camera frame to create one.</div>`;
    return;
  }

  const typeBadgeMap = {
    MONITORED: 'roi-badge-monitored',
    EXCLUDED: 'roi-badge-excluded',
    LOW_PRIORITY: 'roi-badge-low',
    HIGH_PRIORITY: 'roi-badge-high',
  };

  listEl.innerHTML = rois.map((roi) => {
    const badgeCls = typeBadgeMap[roi.region_type] || 'roi-badge-monitored';
    const isEn = Boolean(roi.enabled);
    return `
      <div class="roi-card-item" id="roi-item-${escapeHtml(roi.roi_id)}">
        <div class="roi-card-header">
          <div class="roi-card-title">
            <span class="roi-badge-pill ${badgeCls}">${escapeHtml(roi.region_type)}</span>
            <span style="font-size: 0.82rem; font-weight: 700; color: var(--text-primary);">${escapeHtml(roi.name)}</span>
            <span class="mono" style="font-size: 0.65rem; color: var(--text-muted);">(${roi.vertices_count || (roi.polygon ? roi.polygon.length : 0)} pts)</span>
          </div>
          <div style="display: flex; align-items: center; gap: 0.4rem;">
            <button class="filter-btn btn-toggle-roi" data-roi-id="${escapeHtml(roi.roi_id)}" data-enabled="${isEn ? 'true' : 'false'}" style="padding: 0.15rem 0.45rem; font-size: 0.68rem; color: ${isEn ? '#10b981' : '#94a3b8'}; border-color: ${isEn ? 'rgba(16, 185, 129, 0.4)' : 'rgba(148, 163, 184, 0.3)'};">
              ${isEn ? '✓ Active' : '✕ Disabled'}
            </button>
            <button class="filter-btn btn-delete-roi" data-roi-id="${escapeHtml(roi.roi_id)}" style="padding: 0.15rem 0.45rem; font-size: 0.68rem; color: #f97316; border-color: rgba(249, 115, 22, 0.4);" title="Delete ROI">
              🗑
            </button>
          </div>
        </div>

        <div class="roi-card-stats" id="roi-stats-${escapeHtml(roi.roi_id)}">
          <span style="color: var(--text-muted);">Sens: ${(roi.sensitivity || 1.0).toFixed(2)}x</span>
          <div class="roi-stat-meter">
            <div class="roi-stat-fill" id="roi-meter-${escapeHtml(roi.roi_id)}" style="width: 0%; background: #10b981;"></div>
          </div>
          <span class="mono" id="roi-energy-${escapeHtml(roi.roi_id)}" style="color: #10b981; font-weight: 700;">0.0</span>
          <span class="mono" id="roi-trend-${escapeHtml(roi.roi_id)}" style="color: var(--text-secondary); margin-left: 0.4rem;">→ STABLE</span>
        </div>
      </div>
    `;
  }).join('');

  // Attach button events
  listEl.querySelectorAll('.btn-toggle-roi').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const roiId = btn.getAttribute('data-roi-id');
      const curEn = btn.getAttribute('data-enabled') === 'true';
      await toggleRoiEnabled(roiId, curEn);
    });
  });

  listEl.querySelectorAll('.btn-delete-roi').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const roiId = btn.getAttribute('data-roi-id');
      await deleteRoi(roiId);
    });
  });
}

async function handleSaveRoiSubmit(e) {
  e.preventDefault();
  const cid = liveState.roiModalCameraId;
  if (!cid) return;

  const nameInput = document.getElementById('roi-input-name');
  const name = nameInput ? nameInput.value.trim() : '';

  if (!name) {
    showToast('Region name is required', 'warning');
    return;
  }

  if (liveState.roiDrawingPoints.length < 3) {
    showToast('At least 3 vertex points are required for a spatial region', 'warning');
    return;
  }

  const payload = {
    name: name,
    polygon: liveState.roiDrawingPoints,
    region_type: liveState.roiSelectedType || 'MONITORED',
    sensitivity: liveState.roiSensitivity || 1.0,
    enabled: true,
  };

  try {
    const res = await fetch(`/api/live/cameras/${encodeURIComponent(cid)}/rois`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const created = await res.json();
    showToast(`ROI '${created.name}' created successfully`, 'success');

    // Reset input and drawn points
    if (nameInput) nameInput.value = '';
    liveState.roiDrawingPoints = [];
    updateRoiCoordsStatus('Region saved. Click frame to create another.');
    updateRoiPointCount();

    // Reload list and redraw canvas
    await loadCameraRois(cid);
  } catch (err) {
    showToast(`Failed to save ROI: ${err.message}`, 'error');
  }
}

async function deleteRoi(roiId) {
  const cid = liveState.roiModalCameraId;
  if (!cid || !roiId) return;

  try {
    const res = await fetch(`/api/live/cameras/${encodeURIComponent(cid)}/rois/${encodeURIComponent(roiId)}`, {
      method: 'DELETE',
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    showToast(`ROI '${roiId}' removed`, 'info');
    await loadCameraRois(cid);
  } catch (err) {
    showToast(`Failed to delete ROI: ${err.message}`, 'error');
  }
}

async function toggleRoiEnabled(roiId, isCurrentlyEnabled) {
  const cid = liveState.roiModalCameraId;
  if (!cid || !roiId) return;

  const action = isCurrentlyEnabled ? 'disable' : 'enable';
  try {
    const res = await fetch(`/api/live/cameras/${encodeURIComponent(cid)}/rois/${encodeURIComponent(roiId)}/${action}`, {
      method: 'POST',
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    showToast(`ROI ${isCurrentlyEnabled ? 'disabled' : 'enabled'}`, 'info');
    await loadCameraRois(cid);
  } catch (err) {
    showToast(`Failed to toggle ROI: ${err.message}`, 'error');
  }
}

async function pollRoiAnalytics(cid) {
  if (!cid || liveState.roiModalCameraId !== cid) return;

  try {
    const res = await fetch(`/api/live/cameras/${encodeURIComponent(cid)}/rois/analytics`);
    if (!res.ok) return;
    const data = await res.json();
    const analyticsList = data.rois || [];

    analyticsList.forEach((stat) => {
      const roiId = stat.roi_id;
      const energyEl = document.getElementById(`roi-energy-${roiId}`);
      const meterEl = document.getElementById(`roi-meter-${roiId}`);
      const trendEl = document.getElementById(`roi-trend-${roiId}`);

      const energy = Number(stat.motion_energy || 0);
      const isDet = Boolean(stat.motion_detected);

      if (energyEl) {
        energyEl.textContent = `${energy.toFixed(1)}`;
        energyEl.style.color = isDet ? '#f59e0b' : '#10b981';
      }
      if (meterEl) {
        meterEl.style.width = `${Math.min(100, Math.max(0, energy))}%`;
        meterEl.style.background = isDet ? '#f59e0b' : '#10b981';
      }
      if (trendEl) {
        const tr = stat.activity_trend || 'STABLE';
        const trMap = {
          INCREASING: '↑ INC',
          DECREASING: '↓ DEC',
          STABLE: '→ STABLE',
        };
        trendEl.textContent = trMap[tr] || tr;
      }
    });
  } catch (_) {}
}



// ─────────────────────────────────────────────────────────────────────────────
// Stage 12.3.8: ROI Anomaly Intelligence & Spatial Event Localization Handlers
// ─────────────────────────────────────────────────────────────────────────────

let currentRoiEventFilter = 'ALL';
let inspectModalEventId = null;

async function loadRoiAnomalyDashboard() {
  try {
    const [sumRes, seqRes] = await Promise.all([
      fetch('/api/live/analytics/roi-anomalies/summary'),
      fetch('/api/live/analytics/roi-correlation/summary').catch(() => null),
    ]);

    if (sumRes.ok) {
      const sum = await sumRes.json();
      const elMon = document.getElementById('roi-kpi-monitored');
      const elSubExc = document.getElementById('roi-sub-excluded');
      const elAct = document.getElementById('roi-kpi-active');
      const elAnom = document.getElementById('roi-kpi-anomalies');
      const elRec = document.getElementById('roi-kpi-recovered');
      const elHigh = document.getElementById('roi-kpi-highpri');
      const elEn = document.getElementById('roi-kpi-energy');
      const elBase = document.getElementById('roi-kpi-baselines');
      const elSubLrn = document.getElementById('roi-sub-learning');

      if (elMon) elMon.textContent = sum.total_monitored_rois ?? 0;
      if (elSubExc) elSubExc.textContent = `${sum.total_excluded_rois ?? 0} excluded zones`;
      if (elAct) elAct.textContent = liveState.systemSummary?.active_motion_camera_count ?? 0;
      if (elAnom) elAnom.textContent = sum.active_sustained_anomalies ?? 0;
      if (elRec) elRec.textContent = sum.recovered_events ?? 0;
      if (elHigh) elHigh.textContent = sum.high_deviations ?? 0;
      if (elEn) elEn.textContent = (liveState.systemSummary?.average_system_motion_energy || 0).toFixed(1);
      if (elBase) elBase.textContent = sum.baselines_ready ?? 0;
      if (elSubLrn) elSubLrn.textContent = `${sum.baselines_learning ?? 0} learning`;
    }

    if (seqRes && seqRes.ok) {
      const seqData = await seqRes.json();
      const elSeq = document.getElementById('roi-kpi-sequences');
      if (elSeq) elSeq.textContent = seqData.completed_roi_sequences ?? seqData.total_correlation_events ?? 0;
    }

    await loadRoiCameraMeters();
    await loadRoiEventsTable(currentRoiEventFilter);
  } catch (err) {
    console.debug('ROI anomaly dashboard update note:', err);
  }
}

async function loadRoiCameraMeters() {
  const container = document.getElementById('roi-camera-anom-grid');
  if (!container) return;

  try {
    const res = await fetch('/api/live/analytics/roi-anomalies/cameras-overview');
    if (!res.ok) return;
    const data = await res.json();
    const cameraList = data.cameras || [];

    if (cameraList.length === 0) {
      container.innerHTML = `
        <div style="text-align: center; color: var(--text-muted); font-size: 0.75rem; padding: 2.5rem 1rem; background: var(--bg-surface); border-radius: var(--radius-md); border: 1px dashed var(--border-subtle);">
          <div style="font-size: 1.8rem; margin-bottom: 0.4rem;">📐</div>
          <div style="color: var(--text-primary); font-weight: 600; margin-bottom: 0.25rem;">No Spatial ROIs Configured</div>
          Click <strong>📐</strong> on any camera card above to define perimeter gates, watchtower zones, or foliage exclusion zones.
        </div>
      `;
      return;
    }

    let cardsHtml = '';
    let totalRoisFound = 0;

    for (const cam of cameraList) {
      const rois = cam.rois || [];
      if (rois.length === 0) continue;
      totalRoisFound += rois.length;
      let roisHtml = '';

      for (const r of rois) {
        const bl = r.baseline;
        const anom = r.anomaly;

        const curEnergy = anom ? anom.raw_energy : (bl ? bl.current_motion_energy : 0.0);
        const median = bl ? bl.rolling_median : 0.0;
        const mad = bl ? bl.mad : 0.0;
        const zscore = anom ? anom.robust_z_score : 0.0;
        const anomLevel = anom ? anom.anomaly_level : 'NORMAL';

        let badgeClass = 'roi-level-normal';
        let badgeText = 'NORMAL';
        if (r.region_type === 'EXCLUDED') {
          badgeClass = 'roi-level-suppressed';
          badgeText = 'EXCLUDED';
        } else if (anomLevel === 'HIGH_DEVIATION') {
          badgeClass = 'roi-level-high';
          badgeText = 'HIGH DEV';
        } else if (anomLevel === 'MODERATE_DEVIATION') {
          badgeClass = 'roi-level-moderate';
          badgeText = 'MODERATE';
        } else if (anomLevel === 'LOW_DEVIATION') {
          badgeClass = 'roi-level-low';
          badgeText = 'LOW DEV';
        } else if (anomLevel === 'INSUFFICIENT_DATA') {
          badgeClass = 'roi-level-suppressed';
          badgeText = 'LEARNING';
        }

        const typeBadgeClass = r.region_type === 'EXCLUDED' ? 'roi-badge-excluded' :
                               r.region_type === 'HIGH_PRIORITY' ? 'roi-badge-high' :
                               r.region_type === 'LOW_PRIORITY' ? 'roi-badge-low' : 'roi-badge-monitored';

        const fillWidth = Math.min(100, Math.max(0, curEnergy));
        const fillColor = (badgeClass === 'roi-level-high' || badgeClass === 'roi-level-moderate') ? '#f59e0b' : '#10b981';

        roisHtml += `
          <div class="roi-cam-roi-row">
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 0.4rem;">
              <div style="display: flex; align-items: center; gap: 0.35rem;">
                <span class="roi-badge-pill ${typeBadgeClass}">${escapeHtml(r.region_type)}</span>
                <span style="font-size: 0.76rem; font-weight: 700; color: var(--text-primary);">${escapeHtml(r.name)}</span>
              </div>
              <div style="display: flex; align-items: center; gap: 0.35rem;">
                <span class="roi-level-badge ${badgeClass}">${badgeText}</span>
                <button type="button" class="filter-btn btn-reset-roi-bl" data-cam="${escapeHtml(cam.camera_id)}" data-roi="${escapeHtml(r.roi_id)}" title="Reset baseline for this ROI" style="padding: 0.1rem 0.35rem; font-size: 0.62rem; color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.3);">
                  ↺ Reset
                </button>
              </div>
            </div>

            <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.68rem; color: var(--text-muted); font-family: var(--font-mono);">
              <span>Energy: <strong style="color: ${fillColor};">${curEnergy.toFixed(1)}</strong></span>
              <span>Median: ${median.toFixed(1)} (MAD: ${mad.toFixed(1)})</span>
              <span>Robust Z: <strong style="color: ${zscore >= 3.0 ? '#f59e0b' : '#10b981'};">${zscore.toFixed(2)}</strong></span>
            </div>

            <div class="roi-dev-meter-bg">
              <div class="roi-dev-meter-fill" style="width: ${fillWidth}%; background: ${fillColor};"></div>
            </div>
          </div>
        `;
      }

      cardsHtml += `
        <div class="roi-cam-card" id="roi-card-cam-${escapeHtml(cam.camera_id)}">
          <div class="roi-cam-card-header">
            <div style="display: flex; align-items: center; gap: 0.4rem;">
              <span class="mono camera-id-pill">${escapeHtml(cam.camera_id)}</span>
              <span style="font-size: 0.78rem; font-weight: 700; color: var(--text-primary);">${escapeHtml(cam.camera_name || cam.camera_id)}</span>
            </div>
            <span class="mono" style="font-size: 0.68rem; color: var(--text-muted);">${rois.length} ROIs</span>
          </div>
          <div class="roi-cam-roi-list">
            ${roisHtml}
          </div>
        </div>
      `;
    }

    if (totalRoisFound === 0) {
      container.innerHTML = `
        <div style="text-align: center; color: var(--text-muted); font-size: 0.75rem; padding: 2.5rem 1rem; background: var(--bg-surface); border-radius: var(--radius-md); border: 1px dashed var(--border-subtle);">
          <div style="font-size: 1.8rem; margin-bottom: 0.4rem;">📐</div>
          <div style="color: var(--text-primary); font-weight: 600; margin-bottom: 0.25rem;">No Spatial ROIs Configured</div>
          Click <strong>📐</strong> on any camera card above to define perimeter gates, watchtower zones, or foliage exclusion zones.
        </div>
      `;
      return;
    }

    container.innerHTML = cardsHtml;

    container.querySelectorAll('.btn-reset-roi-bl').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const camId = btn.getAttribute('data-cam');
        const roiId = btn.getAttribute('data-roi');
        if (!camId || !roiId) return;
        try {
          const res = await fetch(`/api/live/cameras/${encodeURIComponent(camId)}/rois/${encodeURIComponent(roiId)}/baseline/reset`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ reset_reason: 'Operator manual recalibration' }),
          });
          if (res.ok) {
            showToast(`Baseline reset for ROI '${roiId}'`, 'info');
            await loadRoiAnomalyDashboard();
          }
        } catch (err) {
          showToast(`Failed to reset baseline: ${err.message}`, 'error');
        }
      });
    });
  } catch (err) {
    console.debug('Optimized loadRoiCameraMeters note:', err);
  }
}

async function loadRoiEventsTable(filter = 'ALL') {
  const tbody = document.getElementById('roi-events-tbody');
  if (!tbody) return;

  try {
    let url = '/api/live/analytics/roi-anomalies/events?limit=50';
    if (filter === 'ACTIVE') url += '&status=ACTIVE';
    else if (filter === 'RECOVERED') url += '&status=RECOVERED';
    else if (filter === 'ACKNOWLEDGED') url += '&status=ACKNOWLEDGED';
    else if (filter === 'HIGH_PRIORITY') url += '&region_type=HIGH_PRIORITY';
    else if (filter === 'MONITORED') url += '&region_type=MONITORED';

    const res = await fetch(url);
    if (!res.ok) return;
    const data = await res.json();
    const evts = data.events || [];

    if (evts.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 2rem;">
            No ${filter !== 'ALL' ? filter.toLowerCase() : ''} ROI anomaly events recorded.
          </td>
        </tr>
      `;
      return;
    }

    tbody.innerHTML = evts.map((e) => {
      const timeStr = e.start_time ? e.start_time.split('T')[1]?.substring(0, 8) || e.start_time : '--';
      const statusClass = e.status === 'ACTIVE' ? 'roi-status-active' :
                          e.status === 'RECOVERED' ? 'roi-status-recovered' : 'roi-status-acknowledged';

      const typeBadgeClass = e.region_type === 'EXCLUDED' ? 'roi-badge-excluded' :
                             e.region_type === 'HIGH_PRIORITY' ? 'roi-badge-high' :
                             e.region_type === 'LOW_PRIORITY' ? 'roi-badge-low' : 'roi-badge-monitored';

      return `
        <tr data-event-id="${escapeHtml(e.event_id)}" style="cursor: pointer;">
          <td class="mono" style="font-size: 0.7rem; color: var(--text-muted);">${escapeHtml(timeStr)}</td>
          <td><span class="mono camera-id-pill" style="font-size: 0.65rem;">${escapeHtml(e.camera_id)}</span></td>
          <td>
            <div style="display: flex; align-items: center; gap: 0.3rem;">
              <span class="roi-badge-pill ${typeBadgeClass}">${escapeHtml(e.region_type)}</span>
              <span style="font-weight: 600;">${escapeHtml(e.roi_name || e.roi_id)}</span>
            </div>
          </td>
          <td class="mono" style="font-weight: 700; color: #f59e0b;">${Number(e.peak_energy || 0).toFixed(1)}</td>
          <td class="mono" style="font-weight: 700; color: ${Number(e.robust_z_score || 0) >= 3 ? '#f59e0b' : '#10b981'};">
            ${Number(e.robust_z_score || 0).toFixed(2)}
          </td>
          <td><span class="roi-event-status-badge ${statusClass}">${escapeHtml(e.status)}</span></td>
          <td>
            <button type="button" class="filter-btn btn-inspect-roi-event" data-event-id="${escapeHtml(e.event_id)}" style="padding: 0.15rem 0.45rem; font-size: 0.68rem; color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.35);">
              Inspect
            </button>
          </td>
        </tr>
      `;
    }).join('');

    tbody.querySelectorAll('.btn-inspect-roi-event').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const eid = btn.getAttribute('data-event-id');
        if (eid) openRoiEventInspector(eid);
      });
    });

    tbody.querySelectorAll('tr').forEach((row) => {
      row.addEventListener('click', () => {
        const eid = row.getAttribute('data-event-id');
        if (eid) openRoiEventInspector(eid);
      });
    });
  } catch (err) {
    console.debug('Failed to load events table:', err);
  }
}

async function openRoiEventInspector(eventId) {
  try {
    const res = await fetch(`/api/live/analytics/roi-anomalies/events/${encodeURIComponent(eventId)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const evt = await res.json();

    inspectModalEventId = evt.event_id;

    const elId = document.getElementById('inspect-modal-event-id');
    const elCam = document.getElementById('inspect-modal-cam');
    const elRoi = document.getElementById('inspect-modal-roi');
    const elType = document.getElementById('inspect-modal-type');
    const elStatus = document.getElementById('inspect-modal-status');
    const elStart = document.getElementById('inspect-modal-start');
    const elDur = document.getElementById('inspect-modal-duration');
    const elPeak = document.getElementById('inspect-modal-peak');
    const elZ = document.getElementById('inspect-modal-zscore');
    const elExp = document.getElementById('inspect-modal-explanation');

    if (elId) elId.textContent = evt.event_id;
    if (elCam) elCam.textContent = evt.camera_id;
    if (elRoi) elRoi.textContent = `${evt.roi_name} (${evt.roi_id})`;
    if (elType) {
      elType.textContent = evt.region_type;
      elType.style.color = evt.region_type === 'HIGH_PRIORITY' ? '#f59e0b' : '#10b981';
    }
    if (elStatus) {
      elStatus.innerHTML = `<span class="roi-event-status-badge ${evt.status === 'ACTIVE' ? 'roi-status-active' : evt.status === 'RECOVERED' ? 'roi-status-recovered' : 'roi-status-acknowledged'}">${evt.status}</span>`;
    }
    if (elStart) elStart.textContent = evt.start_time;
    if (elDur) elDur.textContent = `${Number(evt.duration_sec || 0).toFixed(1)}s`;
    if (elPeak) elPeak.textContent = `${Number(evt.peak_energy || 0).toFixed(1)} / 100`;
    if (elZ) elZ.textContent = Number(evt.robust_z_score || 0).toFixed(2);
    if (elExp) elExp.textContent = evt.explanation || 'Anomaly detected based on robust statistical deviation from baseline.';

    const ackExisting = document.getElementById('inspect-ack-existing');
    const ackForm = document.getElementById('inspect-ack-form');
    if (evt.status === 'ACKNOWLEDGED' && evt.acknowledged_by) {
      if (ackExisting) {
        ackExisting.style.display = 'block';
        document.getElementById('inspect-ack-by').textContent = evt.acknowledged_by;
        document.getElementById('inspect-ack-note').textContent = evt.acknowledgement_note || 'No notes provided.';
      }
      if (ackForm) ackForm.style.display = 'none';
    } else {
      if (ackExisting) ackExisting.style.display = 'none';
      if (ackForm) ackForm.style.display = 'flex';
    }

    const camCard = document.querySelector(`.camera-card[data-camera-id="${evt.camera_id}"]`);
    if (camCard) {
      camCard.style.outline = '3px solid #f59e0b';
      camCard.style.boxShadow = '0 0 20px rgba(245, 158, 11, 0.4)';
      setTimeout(() => {
        camCard.style.outline = '';
        camCard.style.boxShadow = '';
      }, 3500);
    }

    const modal = document.getElementById('roi-event-inspect-modal');
    if (modal) modal.style.display = 'flex';
  } catch (err) {
    showToast(`Failed to open event: ${err.message}`, 'error');
  }
}

function closeInspectModal() {
  const modal = document.getElementById('roi-event-inspect-modal');
  if (modal) modal.style.display = 'none';
  inspectModalEventId = null;
}

async function handleAcknowledgeRoiEventSubmit(e) {
  e.preventDefault();
  if (!inspectModalEventId) return;

  const opInput = document.getElementById('inspect-input-operator');
  const noteInput = document.getElementById('inspect-input-note');
  const operator = opInput ? opInput.value.trim() : 'Operator';
  const note = noteInput ? noteInput.value.trim() : 'Verified by operator';

  try {
    const res = await fetch(`/api/live/analytics/roi-anomalies/events/${encodeURIComponent(inspectModalEventId)}/acknowledge`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        acknowledged_by: operator,
        note: note,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    showToast(`Event '${inspectModalEventId}' acknowledged`, 'success');
    closeInspectModal();
    await loadRoiAnomalyDashboard();
  } catch (err) {
    showToast(`Failed to acknowledge event: ${err.message}`, 'error');
  }
}

async function handleRunRoiValidationSuite() {
  const btn = document.getElementById('btn-run-roi-val-suite');
  const banner = document.getElementById('roi-val-suite-banner');
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = '<span>⏳</span> Evaluating 10 Scenarios...';
  }

  try {
    const res = await fetch('/api/live/analytics/roi-anomalies/validation/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ seed: 42 }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const val = await res.json();
    showToast(`ROI Validation complete: ${val.passed_scenarios}/${val.total_scenarios} scenarios passed`, 'success');

    if (banner) {
      banner.style.display = 'flex';
      const elTitle = document.getElementById('roi-val-banner-title');
      const elMetrics = document.getElementById('roi-val-banner-metrics');
      if (elTitle) {
        elTitle.textContent = `Synthetic ROI Validation Suite: ${val.passed_scenarios}/${val.total_scenarios} Passed`;
      }
      if (elMetrics) {
        const precPct = ((val.suite_precision || 1.0) * 100).toFixed(1);
        const recPct = ((val.suite_recall || 1.0) * 100).toFixed(1);
        const supPct = ((val.excluded_suppression_rate || 1.0) * 100).toFixed(1);
        const latMs = Number(val.avg_detection_latency_ms || 1.0).toFixed(1);
        elMetrics.textContent = `Precision: ${precPct}% • Recall: ${recPct}% • Suppression: ${supPct}% • Latency: ${latMs}ms`;
      }
    }

    await loadRoiAnomalyDashboard();
  } catch (err) {
    showToast(`Validation suite failed: ${err.message}`, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<span>🧪</span> Run 10-Scenario Synthetic Validation';
    }
  }
}


async function loadPerformanceDiagnostics() {
  try {
    const res = await fetch('/api/live/diagnostics/performance');
    if (!res.ok) return;
    const diag = await res.json();

    const elAct = document.getElementById('diag-active-cameras');
    const elTot = document.getElementById('diag-total-cameras');
    const elHlthSub = document.getElementById('diag-healthy-subtext');
    const elFps = document.getElementById('diag-total-fps');
    const elAvgLat = document.getElementById('diag-avg-latency');
    const elP95Sub = document.getElementById('diag-p95-subtext');
    const elCpu = document.getElementById('diag-cpu-pct');
    const elMem = document.getElementById('diag-mem-mb');
    const elDbMode = document.getElementById('diag-db-mode');
    const elDbSub = document.getElementById('diag-db-subtext');
    const elDrops = document.getElementById('diag-dropped-frames');

    if (elAct) elAct.textContent = diag.active_camera_count ?? 0;
    if (elTot) elTot.textContent = diag.total_cameras ?? 9;
    if (elHlthSub) elHlthSub.textContent = `${diag.healthy_camera_count ?? 0} healthy ingestion workers`;
    if (elFps) elFps.textContent = (diag.total_processing_fps || 0).toFixed(1);
    if (elAvgLat) elAvgLat.textContent = (diag.avg_pipeline_latency_ms || 0).toFixed(1);
    if (elP95Sub) elP95Sub.textContent = `P95: ${(diag.p95_pipeline_latency_ms || 0).toFixed(1)} ms`;
    if (elCpu) elCpu.textContent = (diag.cpu_utilization_pct || 0).toFixed(1);
    if (elMem) elMem.textContent = (diag.python_memory_mb || 0).toFixed(1);

    if (diag.db_status) {
      if (elDbMode) elDbMode.textContent = `${diag.db_status.journal_mode || 'WAL'} Active`;
      if (elDbSub) elDbSub.textContent = `${diag.db_status.busy_timeout_ms || 5000}ms timeout • ${diag.db_status.size_mb || 0} MB`;
    }
    if (elDrops) elDrops.textContent = `Dropped Frames: ${diag.dropped_frame_count ?? 0}`;

    // Update latency breakdown meters
    const bd = diag.latency_breakdown || {};
    const tIngest = bd.ingestion_ms || 0.5;
    const tDiff = bd.differencing_ms || 0.5;
    const tRoi = bd.roi_filtering_ms || 0.5;
    const tBase = bd.baseline_ms || 0.5;
    const tAnom = bd.anomaly_ms || 0.5;
    const tEvt = bd.event_ms || 0.5;
    const total = tIngest + tDiff + tRoi + tBase + tAnom + tEvt || 1.0;

    const barIng = document.getElementById('bar-ingest');
    const barDif = document.getElementById('bar-diff');
    const barRoi = document.getElementById('bar-roi');
    const barBas = document.getElementById('bar-base');
    const barAnom = document.getElementById('bar-anom');
    const barEvt = document.getElementById('bar-event');

    if (barIng) barIng.style.width = `${(tIngest / total * 100).toFixed(1)}%`;
    if (barDif) barDif.style.width = `${(tDiff / total * 100).toFixed(1)}%`;
    if (barRoi) barRoi.style.width = `${(tRoi / total * 100).toFixed(1)}%`;
    if (barBas) barBas.style.width = `${(tBase / total * 100).toFixed(1)}%`;
    if (barAnom) barAnom.style.width = `${(tAnom / total * 100).toFixed(1)}%`;
    if (barEvt) barEvt.style.width = `${(tEvt / total * 100).toFixed(1)}%`;

    const lblIng = document.getElementById('lbl-ingest');
    const lblDif = document.getElementById('lbl-diff');
    const lblRoi = document.getElementById('lbl-roi');
    const lblBas = document.getElementById('lbl-base');
    const lblAnom = document.getElementById('lbl-anom');
    const lblEvt = document.getElementById('lbl-event');

    if (lblIng) lblIng.textContent = `${tIngest.toFixed(1)}ms`;
    if (lblDif) lblDif.textContent = `${tDiff.toFixed(1)}ms`;
    if (lblRoi) lblRoi.textContent = `${tRoi.toFixed(1)}ms`;
    if (lblBas) lblBas.textContent = `${tBase.toFixed(1)}ms`;
    if (lblAnom) lblAnom.textContent = `${tAnom.toFixed(1)}ms`;
    if (lblEvt) lblEvt.textContent = `${tEvt.toFixed(1)}ms`;
  } catch (err) {
    console.debug('Performance diagnostics poll note:', err);
  }
}

/* ==========================================================================
   Real-Time Anomaly Alerts, Audio Chime & Events Drawer (Feature Integration)
   ========================================================================== */

async function pollRealtimeAnomalyEvents() {
  try {
    const [camRes, roiRes] = await Promise.allSettled([
      fetch('/api/live/analytics/anomalies?limit=50'),
      fetch('/api/live/analytics/roi-anomalies/events?limit=50'),
    ]);

    let camEvents = [];
    if (camRes.status === 'fulfilled' && camRes.value.ok) {
      const data = await camRes.value.json();
      camEvents = (data.events || []).map((e) => {
        const camObj = liveState.cameras.find((c) => c.camera_id === e.camera_id);
        const z = e.max_anomaly_score !== undefined ? e.max_anomaly_score : (e.robust_z_score !== undefined ? e.robust_z_score : (e.peak_z_score !== undefined ? e.peak_z_score : (e.z_score || 0)));
        const nrg = e.current_motion_energy !== undefined ? e.current_motion_energy : (e.peak_energy !== undefined ? e.peak_energy : (e.peak_motion_energy !== undefined ? e.peak_motion_energy : (e.motion_energy || 0)));
        return {
          id: e.event_id,
          camera_id: e.camera_id,
          camera_name: e.camera_name || (camObj ? camObj.camera_name : e.camera_id),
          region: 'Camera-Level',
          level: e.anomaly_classification || e.anomaly_level || 'MODERATE_DEVIATION',
          z_score: z,
          energy: nrg,
          status: e.event_status || e.status || 'ACTIVE',
          start_time: e.start_timestamp || e.start_time || new Date().toISOString(),
          is_roi: false,
        };
      });
    }

    let roiEvents = [];
    if (roiRes.status === 'fulfilled' && roiRes.value.ok) {
      const data = await roiRes.value.json();
      roiEvents = (data.events || []).map((e) => {
        const camObj = liveState.cameras.find((c) => c.camera_id === e.camera_id);
        const z = e.robust_z_score !== undefined ? e.robust_z_score : (e.max_anomaly_score !== undefined ? e.max_anomaly_score : (e.peak_z_score !== undefined ? e.peak_z_score : (e.z_score || 0)));
        const nrg = e.peak_energy !== undefined ? e.peak_energy : (e.current_motion_energy !== undefined ? e.current_motion_energy : (e.peak_motion_energy !== undefined ? e.peak_motion_energy : (e.motion_energy || 0)));
        return {
          id: e.event_id,
          camera_id: e.camera_id,
          camera_name: (camObj ? camObj.camera_name : null) || e.camera_name || e.camera_id,
          region: e.roi_name || e.roi_id || 'Monitored ROI',
          level: e.anomaly_classification || e.anomaly_level || 'HIGH_DEVIATION',
          z_score: z,
          energy: nrg,
          status: e.status || e.event_status || 'ACTIVE',
          start_time: e.start_time || e.start_timestamp || new Date().toISOString(),
          is_roi: true,
        };
      });
    }

    // Combine and sort by start_time descending
    const combined = [...camEvents, ...roiEvents].sort((a, b) => {
      return (b.start_time || '').localeCompare(a.start_time || '');
    });

    liveState.allRecentAnomalyEvents = combined;
    const nowMs = Date.now();
    const isFreshEvent = (e, maxAgeMs) => {
      if (!e.start_time) return false;
      const t = Date.parse(e.start_time);
      return Number.isFinite(t) && (nowMs - t) <= maxAgeMs;
    };

    const activeEvents = combined.filter((e) => e.status === 'ACTIVE');
    // Unacknowledged alerts currently active OR sustained bursts that completed within the last 15s
    const highlightedEvents = combined.filter(
      (e) => e.status === 'ACTIVE' || (e.status === 'RECOVERED' && isFreshEvent(e, 15000))
    );
    liveState.activeAnomalyEvents = highlightedEvents;

    // Duplicate Prevention & Initial Load Seeding
    if (!liveState.hasInitializedAlerts) {
      // Seed historical records without flooding; alert on active/just-occurred events (<10s)
      combined.forEach((e) => {
        if (e.status === 'ACTIVE' || (e.status === 'RECOVERED' && isFreshEvent(e, 10000))) {
          if (!liveState.notifiedEventIds.has(e.id)) {
            liveState.notifiedEventIds.add(e.id);
            displayAnomalyNotificationPopup(e);
            playAlertChime();
          }
        } else {
          liveState.notifiedEventIds.add(e.id);
        }
      });
      liveState.hasInitializedAlerts = true;
    } else {
      // Subsequent polls: notify for any newly created unacknowledged event (active or brief sustained burst)
      combined.forEach((e) => {
        if (e.status !== 'ACKNOWLEDGED' && !liveState.notifiedEventIds.has(e.id)) {
          liveState.notifiedEventIds.add(e.id);
          if (e.status === 'ACTIVE' || isFreshEvent(e, 30000)) {
            displayAnomalyNotificationPopup(e);
            playAlertChime();
          }
        }
      });
    }

    // Update Toolbar Active Alerts Counter
    updateToolbarAlertCounter(activeEvents.length, highlightedEvents.length);

    // Update Camera Grid Tile Indicators
    updateCameraTileAlertIndicators(highlightedEvents);

    // Refresh Events Drawer if open
    if (liveState.eventsDrawerOpen) {
      renderEventsDrawerList();
    }
  } catch (err) {
    console.debug('Error polling real-time anomaly alerts:', err);
  }
}

function updateToolbarAlertCounter(activeCount, highlightedCount = activeCount) {
  const btn = document.getElementById('btn-active-alerts-counter');
  const lbl = document.getElementById('lbl-active-alerts-count');
  const drawerBadge = document.getElementById('events-drawer-count-badge');
  if (!btn || !lbl) return;

  const badgeCount = Math.max(activeCount, highlightedCount);
  if (badgeCount > 0) {
    btn.classList.add('has-active');
    btn.title = activeCount > 0
      ? `${activeCount} active anomaly events detected`
      : `${highlightedCount} recent unacknowledged anomaly alert(s)`;
    lbl.textContent = activeCount > 0 ? `${activeCount} ACTIVE` : `${highlightedCount} ALERT`;
  } else {
    btn.classList.remove('has-active');
    btn.title = '0 active anomaly events';
    lbl.textContent = '0 ACTIVE';
  }

  if (drawerBadge) {
    drawerBadge.textContent = activeCount > 0 ? `${activeCount} Active` : `${highlightedCount} Recent`;
    if (badgeCount > 0) {
      drawerBadge.style.background = 'rgba(249, 115, 22, 0.2)';
      drawerBadge.style.color = '#f97316';
      drawerBadge.style.borderColor = 'rgba(249, 115, 22, 0.4)';
    } else {
      drawerBadge.style.background = 'rgba(16, 185, 129, 0.15)';
      drawerBadge.style.color = '#10b981';
      drawerBadge.style.borderColor = 'rgba(16, 185, 129, 0.3)';
    }
  }
}

function updateCameraTileAlertIndicators(activeEvents) {
  const container = document.getElementById('cameras-grid-container');
  if (!container) return;

  const cards = container.querySelectorAll('.camera-card');
  cards.forEach((card) => {
    const camId = card.getAttribute('data-camera-id');
    const anomBadge = card.querySelector(`#camera-anomaly-badge-${camId}`);
    const activeEvt = (activeEvents || []).find((e) => e.camera_id === camId);

    if (activeEvt) {
      card.classList.add('has-active-anomaly');
      if (anomBadge) {
        const zVal = Number(activeEvt.peak_z_score !== undefined ? activeEvt.peak_z_score : (activeEvt.z_score || 0));
        const zSign = zVal > 0 ? '+' : '';
        anomBadge.textContent = `⚠ ACTIVE DEV (Z: ${zSign}${zVal.toFixed(1)})`;
        anomBadge.style.display = 'inline-flex';
      }
    } else {
      card.classList.remove('has-active-anomaly');
      if (anomBadge) {
        anomBadge.style.display = 'none';
      }
    }
  });
}

function displayAnomalyNotificationPopup(event) {
  const popupContainer = document.getElementById('anomaly-alert-popup-container');
  if (!popupContainer) return;

  // Enforce max 3 toasts: remove oldest if limit reached
  const existingToasts = popupContainer.querySelectorAll('.anomaly-alert-toast');
  if (existingToasts.length >= 3) {
    existingToasts[0].remove();
  }

  const toast = document.createElement('div');
  toast.className = 'anomaly-alert-toast';
  toast.setAttribute('data-event-id', event.id);
  toast.setAttribute('data-camera-id', event.camera_id);

  const zVal = Number(event.peak_z_score !== undefined ? event.peak_z_score : (event.z_score || 0));
  const zSign = zVal > 0 ? '+' : '';
  const timeStr = event.start_time ? event.start_time.substring(11, 19) : new Date().toLocaleTimeString();
  const lvlClass = (event.level || 'MODERATE').toLowerCase().replace('_deviation', '');

  toast.innerHTML = `
    <div class="anomaly-toast-header">
      <div class="anomaly-toast-title">
        <span class="anomaly-toast-icon">⚠️</span>
        <span class="anomaly-toast-cam">${escapeHtml(event.camera_id)}: ${escapeHtml(event.camera_name || event.camera_id)}</span>
      </div>
      <button class="anomaly-toast-close" title="Dismiss alert" aria-label="Dismiss alert">&times;</button>
    </div>
    <div class="anomaly-toast-body">
      <div class="anomaly-toast-meta">
        <span class="anomaly-toast-region">📍 ${escapeHtml(event.region || 'Camera-Level')}</span>
        <span class="anomaly-badge-pill ${lvlClass}">${escapeHtml(event.level || 'DEVIATION')}</span>
        <span class="mono anomaly-toast-z">Z: ${zSign}${zVal.toFixed(1)}</span>
        <span class="mono" style="font-size: 0.72rem; color: var(--color-cyan);">Energy: ${Number(event.energy || 0).toFixed(1)}</span>
      </div>
      <div class="anomaly-toast-time">${timeStr} &bull; <span style="color: #f97316; font-weight: 700;">● ${escapeHtml(event.status || 'ACTIVE')}</span></div>
    </div>
    <div class="anomaly-toast-actions">
      <button class="btn-toast-view" data-camera-id="${escapeHtml(event.camera_id)}">🎯 View Camera</button>
      <button class="btn-toast-ack" data-event-id="${escapeHtml(event.id)}" data-is-roi="${event.is_roi ? 'true' : 'false'}">✓ Acknowledge</button>
    </div>
  `;

  const closeBtn = toast.querySelector('.anomaly-toast-close');
  if (closeBtn) {
    closeBtn.addEventListener('click', () => dismissAnomalyToast(event.id));
  }

  const viewBtn = toast.querySelector('.btn-toast-view');
  if (viewBtn) {
    viewBtn.addEventListener('click', () => {
      focusCameraTile(event.camera_id);
    });
  }

  const ackBtn = toast.querySelector('.btn-toast-ack');
  if (ackBtn) {
    ackBtn.addEventListener('click', async () => {
      await handleAcknowledgeUnifiedEvent(event.id, event.is_roi);
      dismissAnomalyToast(event.id);
    });
  }

  popupContainer.appendChild(toast);

  // Auto-dismiss after 8 seconds
  setTimeout(() => {
    dismissAnomalyToast(event.id);
  }, 8000);
}

function dismissAnomalyToast(eventId) {
  const popupContainer = document.getElementById('anomaly-alert-popup-container');
  if (!popupContainer) return;
  const toast = popupContainer.querySelector(`.anomaly-alert-toast[data-event-id="${eventId}"]`);
  if (!toast) return;
  toast.classList.add('dismissing');
  setTimeout(() => {
    if (toast.parentElement) toast.remove();
  }, 250);
}

function focusCameraTile(cameraId) {
  const container = document.getElementById('cameras-grid-container');
  if (!container) return;

  const card = container.querySelector(`.camera-card[data-camera-id="${cameraId}"]`);
  if (!card) return;

  // In 1-Cam mode, make this card the active focus card
  if (liveState.gridLayout === 'grid-1') {
    container.querySelectorAll('.camera-card').forEach((c) => {
      c.classList.remove('active-focus');
      c.style.display = 'none';
    });
    card.classList.add('active-focus');
    card.style.display = 'flex';
  }

  // Smooth scroll
  card.scrollIntoView({ behavior: 'smooth', block: 'center' });

  // Apply pulse animation highlight
  card.classList.remove('camera-card-target-highlight');
  void card.offsetWidth; // Force reflow
  card.classList.add('camera-card-target-highlight');

  setTimeout(() => {
    card.classList.remove('camera-card-target-highlight');
  }, 4000);
}

async function handleAcknowledgeUnifiedEvent(eventId, isRoi) {
  try {
    const url = isRoi
      ? `/api/live/analytics/roi-anomalies/events/${encodeURIComponent(eventId)}/acknowledge`
      : `/api/live/analytics/anomalies/${encodeURIComponent(eventId)}/acknowledge`;

    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ acknowledged_by: 'Operator' }),
    });

    if (res.ok) {
      showToast(`Event ${eventId} acknowledged`, 'success', 2000);

      const evt = liveState.allRecentAnomalyEvents.find((e) => e.id === eventId);
      if (evt) {
        evt.status = 'ACKNOWLEDGED';
      }
      liveState.activeAnomalyEvents = liveState.activeAnomalyEvents.filter((e) => e.id !== eventId);

      updateToolbarAlertCounter(liveState.activeAnomalyEvents.length);
      updateCameraTileAlertIndicators(liveState.activeAnomalyEvents);

      if (liveState.eventsDrawerOpen) {
        renderEventsDrawerList();
      }

      dismissAnomalyToast(eventId);
    } else {
      showToast('Failed to acknowledge event', 'warning');
    }
  } catch (err) {
    showToast(`Error acknowledging event: ${err.message}`, 'warning');
  }
}

function openEventsDrawer() {
  const drawer = document.getElementById('activity-events-drawer');
  if (!drawer) return;
  drawer.style.display = 'flex';
  requestAnimationFrame(() => {
    drawer.classList.add('open');
  });
  liveState.eventsDrawerOpen = true;
  renderEventsDrawerList();
}

function closeEventsDrawer() {
  const drawer = document.getElementById('activity-events-drawer');
  if (!drawer) return;
  drawer.classList.remove('open');
  liveState.eventsDrawerOpen = false;
  setTimeout(() => {
    if (!liveState.eventsDrawerOpen) {
      drawer.style.display = 'none';
    }
  }, 250);
}

function toggleEventsDrawer() {
  if (liveState.eventsDrawerOpen) {
    closeEventsDrawer();
  } else {
    openEventsDrawer();
  }
}

function renderEventsDrawerList() {
  const container = document.getElementById('events-drawer-list-container');
  if (!container) return;

  let events = liveState.allRecentAnomalyEvents || [];
  const filter = liveState.eventsFilter || 'ALL';

  if (filter === 'ACTIVE') {
    events = events.filter((e) => e.status === 'ACTIVE');
  } else if (filter === 'RECOVERED') {
    events = events.filter((e) => e.status === 'RECOVERED');
  } else if (filter === 'ACKNOWLEDGED') {
    events = events.filter((e) => e.status === 'ACKNOWLEDGED');
  }

  if (events.length === 0) {
    container.innerHTML = `
      <div style="padding: 2.5rem 1rem; text-align: center; color: var(--text-muted); font-size: 0.82rem; border: 1px dashed var(--border-subtle); border-radius: var(--radius-sm); margin: 0.5rem 0;">
        🛡️ No ${filter !== 'ALL' ? filter.toLowerCase() : ''} anomaly events recorded.
      </div>
    `;
    return;
  }

  const statusBadges = {
    ACTIVE: '<span class="event-status-pill event-active">● ACTIVE</span>',
    RECOVERED: '<span class="event-status-pill event-recovered">✓ RECOVERED</span>',
    ACKNOWLEDGED: '<span class="event-status-pill event-acknowledged">✓ ACKNOWLEDGED</span>',
  };

  const levelBadges = {
    LOW_DEVIATION: '<span class="anomaly-pill anomaly-low">LOW DEV</span>',
    MODERATE_DEVIATION: '<span class="anomaly-pill anomaly-moderate">MOD DEV</span>',
    HIGH_DEVIATION: '<span class="anomaly-pill anomaly-high">HIGH DEV</span>',
  };

  container.innerHTML = events
    .map((ev) => {
      const timeStr = ev.start_time ? ev.start_time.substring(11, 19) : '--:--:--';
      const stPill = statusBadges[ev.status] || `<span class="event-status-pill">${escapeHtml(ev.status)}</span>`;
      const lvlPill = levelBadges[ev.level] || `<span class="anomaly-pill anomaly-moderate">${escapeHtml(ev.level)}</span>`;
      const zVal = Number(ev.peak_z_score !== undefined ? ev.peak_z_score : (ev.z_score || 0));
      const zSign = zVal > 0 ? '+' : '';
      const isAck = ev.status === 'ACKNOWLEDGED';

      return `
        <div class="drawer-event-item status-${ev.status.toLowerCase()}" data-event-id="${escapeHtml(ev.id)}">
          <div class="drawer-event-top">
            <div class="drawer-event-title">
              <span class="drawer-event-cam">${escapeHtml(ev.camera_id)}: ${escapeHtml(ev.camera_name || ev.camera_id)}</span>
              <span class="drawer-event-region">📍 ${escapeHtml(ev.region || 'Camera-Level')}</span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.35rem;">
              ${lvlPill}
              ${stPill}
            </div>
          </div>
          <div class="drawer-event-details mono">
            <span>Z-Score: <strong style="color: #f59e0b;">${zSign}${zVal.toFixed(1)}</strong></span>
            <span>Energy: ${(Number(ev.energy || 0)).toFixed(1)}</span>
            <span style="color: var(--text-muted);">${timeStr}</span>
          </div>
          <div class="drawer-event-actions">
            <button class="filter-btn btn-drawer-view" data-camera-id="${escapeHtml(ev.camera_id)}" style="padding: 0.2rem 0.55rem; font-size: 0.72rem;">
              🎯 View Camera
            </button>
            ${
              !isAck
                ? `<button class="filter-btn btn-drawer-ack" data-event-id="${escapeHtml(ev.id)}" data-is-roi="${ev.is_roi ? 'true' : 'false'}" style="padding: 0.2rem 0.55rem; font-size: 0.72rem; color: #10b981; border-color: rgba(16, 185, 129, 0.4);">
                    ✓ Acknowledge
                  </button>`
                : ''
            }
          </div>
        </div>
      `;
    })
    .join('');

  container.querySelectorAll('.btn-drawer-view').forEach((btn) => {
    btn.addEventListener('click', () => {
      const camId = btn.getAttribute('data-camera-id');
      if (camId) focusCameraTile(camId);
    });
  });

  container.querySelectorAll('.btn-drawer-ack').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const id = btn.getAttribute('data-event-id');
      const isRoi = btn.getAttribute('data-is-roi') === 'true';
      if (id) await handleAcknowledgeUnifiedEvent(id, isRoi);
    });
  });
}

function playAlertChime() {
  if (!liveState.soundEnabled) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(587.33, ctx.currentTime); // D5
    osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.15); // A5
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.35);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + 0.35);
  } catch (_) {}
}

function toggleSoundAlert() {
  liveState.soundEnabled = !liveState.soundEnabled;
  try {
    localStorage.setItem('surveillance_alert_sound', liveState.soundEnabled ? 'true' : 'false');
  } catch (_) {}

  const lbl = document.getElementById('lbl-sound-icon');
  const btn = document.getElementById('btn-sound-toggle');
  if (lbl) {
    lbl.textContent = liveState.soundEnabled ? '🔊' : '🔇';
  }
  if (btn) {
    btn.title = liveState.soundEnabled ? 'Alert Sound Enabled (click to mute)' : 'Alert Sound Muted (click to enable)';
  }
  showToast(liveState.soundEnabled ? 'Alert audio chiming enabled' : 'Alert audio muted', 'info', 1200);
}

// Expose key notification helpers to window for tests & external trigger
if (typeof window !== 'undefined') {
  window.displayAnomalyNotificationPopup = displayAnomalyNotificationPopup;
  window.dismissAnomalyToast = dismissAnomalyToast;
  window.focusCameraTile = focusCameraTile;
  window.pollRealtimeAnomalyEvents = pollRealtimeAnomalyEvents;
}
