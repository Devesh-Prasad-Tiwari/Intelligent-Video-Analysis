/**
 * web/js/pages/live.js
 * ====================
 * Stage 12.1 & 12.2 – Live Surveillance Camera Management & Real-Time CCTV Video Streaming
 *
 * Requirements:
 * - Multi-camera responsive grid layouts (1-cam, 2-cam, 4-cam 2x2, 9-cam 3x3).
 * - Real-time MJPEG live stream display via /api/live/cameras/{id}/stream.
 * - Top & bottom HUD overlays: Live indicator, camera name, ID, location, actual FPS, resolution.
 * - Simulated CCTV demo streams: Looping surveillance videos, pause/resume controls.
 * - 1-Click Quick Setup for 4 Border Surveillance Cameras.
 * - Fullscreen video view overlay.
 * - Stream offline/error placeholders with reconnect controls.
 * - Camera registration, editing, and deletion with masked credentials.
 * - Polling for telemetry updates without flickering or restarting active video streams.
 */

import { showToast } from '../app.js';

let liveState = {
  cameras: [],
  totalCameras: 0,
  onlineCameras: 0,
  offlineCameras: 0,
  gridLayout: 'grid-4', // 'grid-1' | 'grid-2' | 'grid-4' | 'grid-9'
  pollTimer: null,
  activeModalMode: null, // 'register' | 'edit' | 'demo' | null
  editingCameraId: null,
  sampleVideos: [],
  fullscreenCameraId: null,
};

export async function renderLivePage(container) {
  // Clear any existing poll timer
  if (liveState.pollTimer) {
    clearInterval(liveState.pollTimer);
    liveState.pollTimer = null;
  }

  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">📹 Real-Time CCTV Surveillance & Camera Grid</h1>
        <p class="page-caption">
          Monitor multi-sector perimeter feeds, manage IP/RTSP streams, inspect live frame rates, and simulate border CCTV operations.
        </p>
      </div>
      <div style="display: flex; gap: 0.6rem; align-items: center; flex-wrap: wrap;">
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
        <button id="btn-quick-demo-cameras" class="filter-btn" style="color: var(--color-cyan); border-color: rgba(6, 182, 212, 0.4); display: inline-flex; align-items: center; gap: 0.35rem;" title="1-Click Launch 4 Border Sector Cameras">
          <span>⚡</span>
          <span>Quick 4-Cam Demo</span>
        </button>
        <button id="btn-open-demo-modal" class="filter-btn" style="display: inline-flex; align-items: center; gap: 0.35rem;" title="Add simulated camera from dataset">
          <span>🎥</span>
          <span>Add Demo Stream</span>
        </button>
        <button id="btn-open-register-modal" class="btn-primary" style="display: inline-flex; align-items: center; gap: 0.35rem;" title="Register IP / RTSP Camera">
          <span>➕</span>
          <span>Register Camera</span>
        </button>
      </div>
    </div>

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

    <!-- Surveillance Grid Section -->
    <section style="margin-top: 1.5rem;">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.85rem;">
        <div style="display: flex; align-items: center; gap: 0.5rem; font-weight: 700; font-size: 1.05rem;">
          <span>📺</span>
          <span>Live CCTV Surveillance Grid</span>
          <span class="mono" style="font-size: 0.72rem; color: var(--text-muted); background: var(--bg-surface); padding: 0.15rem 0.45rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);" id="grid-layout-label">
            Layout: 4-Cam Grid
          </span>
        </div>
        <div style="display: flex; gap: 0.5rem; align-items: center;">
          <button id="btn-refresh-cameras" class="filter-btn" style="padding: 0.35rem 0.75rem;" title="Refresh camera telemetry">
            🔄 Refresh
          </button>
        </div>
      </div>

      <!-- Main Video Grid Container -->
      <div id="cameras-grid-container" class="camera-grid ${liveState.gridLayout}">
        <div class="skeleton" style="height: 280px; border-radius: var(--radius-md);"></div>
        <div class="skeleton" style="height: 280px; border-radius: var(--radius-md);"></div>
      </div>
    </section>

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
            Select a held-out border surveillance video from the dataset to stream as a continuously looping live CCTV feed.
          </p>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Camera Identifier:
            </label>
            <input type="text" id="demo-input-camera-id" class="input-field" placeholder="e.g. DEMO_SECTOR_01" required>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Camera Name:
            </label>
            <input type="text" id="demo-input-camera-name" class="input-field" placeholder="e.g. East Perimeter Simulated Tower" required>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Surveillance Video Source:
            </label>
            <select id="demo-select-video" class="input-field" style="width: 100%;" required>
              <option value="">Loading surveillance videos...</option>
            </select>
            <span style="font-size: 0.72rem; color: var(--text-muted); display: block; margin-top: 0.2rem;">
              Videos are sourced strictly from held-out test split in data/ (read-only mode).
            </span>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Location / Sector:
            </label>
            <input type="text" id="demo-input-location" class="input-field" placeholder="e.g. Forward Operating Base Alpha">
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

    <!-- Fullscreen Video Modal -->
    <div id="camera-fullscreen-modal" class="camera-fullscreen-modal" style="display: none;">
      <div class="camera-fullscreen-header">
        <div style="display: flex; align-items: center; gap: 0.8rem;">
          <div id="fs-live-badge" class="live-indicator live">
            <span class="live-dot"></span>
            <span id="fs-live-text">LIVE</span>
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
  `;

  // Attach event handlers
  setupLivePageEvents(container);

  // Initial data load
  await loadCamerasData();
  await loadSampleVideos();

  // Polling every 3 seconds while active
  liveState.pollTimer = setInterval(loadCamerasData, 3000);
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

  const quickDemoBtn = container.querySelector('#btn-quick-demo-cameras');
  const refreshBtn = container.querySelector('#btn-refresh-cameras');

  // Fullscreen elements
  const fsModal = container.querySelector('#camera-fullscreen-modal');
  const closeFsBtn = container.querySelector('#btn-close-fullscreen');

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

  if (openModalBtn) {
    openModalBtn.addEventListener('click', () => openCameraModal('register'));
  }
  if (closeModalBtn) closeModalBtn.addEventListener('click', closeCameraModal);
  if (cancelModalBtn) cancelModalBtn.addEventListener('click', closeCameraModal);
  if (modalBackdrop) {
    modalBackdrop.addEventListener('click', (e) => {
      if (e.target === modalBackdrop) closeCameraModal();
    });
  }
  if (form) form.addEventListener('submit', handleCameraFormSubmit);

  if (openDemoModalBtn) {
    openDemoModalBtn.addEventListener('click', openDemoModal);
  }
  if (closeDemoModalBtn) closeDemoModalBtn.addEventListener('click', closeDemoModal);
  if (cancelDemoModalBtn) cancelDemoModalBtn.addEventListener('click', closeDemoModal);
  if (demoModalBackdrop) {
    demoModalBackdrop.addEventListener('click', (e) => {
      if (e.target === demoModalBackdrop) closeDemoModal();
    });
  }
  if (demoForm) demoForm.addEventListener('submit', handleDemoCameraSubmit);

  if (quickDemoBtn) {
    quickDemoBtn.addEventListener('click', handleQuickDemoSetup);
  }

  if (closeFsBtn) {
    closeFsBtn.addEventListener('click', closeFullscreenModal);
  }

  // Keyboard shortcut: Esc closes modals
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
}

function handleGlobalKeyDown(e) {
  if (e.key === 'Escape') {
    closeFullscreenModal();
    closeCameraModal();
    closeDemoModal();
  }
}

function setGridLayout(layoutClass) {
  liveState.gridLayout = layoutClass;
  const grid = document.getElementById('cameras-grid-container');
  const label = document.getElementById('grid-layout-label');
  if (grid) {
    grid.className = `camera-grid ${layoutClass}`;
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

async function loadSampleVideos() {
  try {
    const res = await fetch('/api/videos/samples');
    if (!res.ok) return;
    const data = await res.json();
    liveState.sampleVideos = data.samples || [];

    const select = document.getElementById('demo-select-video');
    if (select && liveState.sampleVideos.length > 0) {
      select.innerHTML = liveState.sampleVideos
        .map((s, idx) => `
          <option value="${s.video_id}">${s.video_id} — ${escapeHtml(s.filename)} (${s.class_name || 'Normal/Surveillance'})</option>
        `)
        .join('');
    }
  } catch (e) {
    console.warn('Failed to load sample videos for demo selector:', e);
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

/**
 * Smart DOM reconciliation:
 * If cards already exist, update telemetry (FPS, resolution, status badges) without
 * re-injecting <img> elements, preventing stream flicker and reconnect delays.
 */
function updateCamerasGrid(container, cameras, previousCameras) {
  if (cameras.length === 0) {
    container.innerHTML = `
      <div style="text-align: center; padding: 4rem 1.5rem; background: var(--bg-surface); border-radius: var(--radius-md); border: 1px dashed var(--border-subtle); grid-column: 1 / -1;">
        <div style="font-size: 2.75rem; margin-bottom: 0.75rem;">📹</div>
        <h3 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem; color: var(--text-primary);">
          No CCTV Cameras Active in Registry
        </h3>
        <p style="color: var(--text-secondary); max-width: 520px; margin: 0 auto 1.5rem auto; font-size: 0.88rem; line-height: 1.5;">
          Launch simulated border sector streams from the test dataset or register physical IP RTSP cameras to establish real-time surveillance monitoring.
        </p>
        <div style="display: flex; gap: 0.75rem; justify-content: center; flex-wrap: wrap;">
          <button class="btn-primary" id="btn-empty-quick-demo" style="display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.5rem 1.25rem;">
            <span>⚡</span>
            <span>Launch 4 Border Sector Cameras</span>
          </button>
          <button class="filter-btn" id="btn-empty-register" style="display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.5rem 1.25rem;">
            <span>➕</span>
            <span>Register IP Camera</span>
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

  // Check if camera IDs set matches current DOM cards
  const existingCardIds = new Set(
    Array.from(container.querySelectorAll('.camera-card')).map((el) => el.getAttribute('data-camera-id'))
  );
  const currentCameraIds = new Set(cameras.map((c) => c.camera_id));

  const needsFullRender =
    existingCardIds.size !== currentCameraIds.size ||
    ![...currentCameraIds].every((id) => existingCardIds.has(id));

  if (needsFullRender) {
    // Full render of grid cards
    container.innerHTML = cameras.map((cam) => renderCameraCardHtml(cam)).join('');
    attachGridCardHandlers(container, cameras);
  } else {
    // Incremental update of dynamic telemetry (status, fps, resolution, timestamps)
    cameras.forEach((cam) => {
      const card = container.querySelector(`.camera-card[data-camera-id="${cam.camera_id}"]`);
      if (!card) return;

      const isOnline = cam.status === 'connected';
      const isConnecting = cam.status === 'connecting';
      const isError = cam.status === 'error';

      // Update card border class
      card.className = `camera-card ${isOnline ? 'online' : isError ? 'error' : ''}`;

      // Update Live Indicator
      const liveBadge = card.querySelector('.live-indicator');
      if (liveBadge) {
        if (isOnline) {
          liveBadge.className = `live-indicator ${cam.is_demo ? 'demo' : 'live'}`;
          liveBadge.innerHTML = `<span class="live-dot"></span><span>${cam.is_demo ? 'SIMULATED LIVE' : 'LIVE'}</span>`;
        } else if (isConnecting) {
          liveBadge.className = 'live-indicator connecting';
          liveBadge.innerHTML = `<span>⏳ CONNECTING...</span>`;
        } else if (isError) {
          liveBadge.className = 'live-indicator error';
          liveBadge.innerHTML = `<span>⚠️ STREAM ERROR</span>`;
        } else {
          liveBadge.className = 'live-indicator offline';
          liveBadge.innerHTML = `<span>⏹️ OFFLINE</span>`;
        }
      }

      // Update FPS & Resolution in top HUD
      const fpsEl = card.querySelector('.card-fps-val');
      const resEl = card.querySelector('.card-res-val');
      if (fpsEl && cam.fps) fpsEl.textContent = `${cam.fps} fps`;
      if (resEl && cam.resolution) resEl.textContent = cam.resolution;

      // Update Pause / Resume button if demo camera
      const pauseBtn = card.querySelector(`#btn-pause-${cam.camera_id}`);
      if (pauseBtn) {
        pauseBtn.innerHTML = cam.is_paused ? '▶️ Resume' : '⏸️ Pause';
        pauseBtn.title = cam.is_paused ? 'Resume simulated playback' : 'Pause simulated playback';
      }

      // If camera went offline and stage was showing an image, switch stage to placeholder
      const stage = card.querySelector('.camera-video-stage');
      const hasImage = stage && stage.querySelector('img.camera-feed');
      if (isOnline && !hasImage) {
        // Needs image stage
        stage.innerHTML = renderStageContent(cam);
        attachStageHandlers(card, cam);
      } else if (!isOnline && hasImage) {
        // Needs offline placeholder
        stage.innerHTML = renderStageContent(cam);
        attachStageHandlers(card, cam);
      }
    });
  }

  // Also update fullscreen view if currently open
  if (liveState.fullscreenCameraId) {
    const fsCam = cameras.find((c) => c.camera_id === liveState.fullscreenCameraId);
    if (fsCam) {
      const fsFps = document.getElementById('fs-camera-fps');
      const fsRes = document.getElementById('fs-camera-res');
      if (fsFps && fsCam.fps) fsFps.textContent = `${fsCam.fps} fps`;
      if (fsRes && fsCam.resolution) fsRes.textContent = fsCam.resolution;
    }
  }
}

function renderCameraCardHtml(cam) {
  const isOnline = cam.status === 'connected';
  const isError = cam.status === 'error';

  return `
    <div class="camera-card ${isOnline ? 'online' : isError ? 'error' : ''}" data-camera-id="${cam.camera_id}">
      <!-- Video Stage -->
      <div class="camera-video-stage" id="stage-${cam.camera_id}">
        ${renderStageContent(cam)}
      </div>

      <!-- Card Footer / Controls -->
      <div style="padding: 0.85rem 1rem; display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; background: var(--bg-surface); border-top: 1px solid var(--border-subtle); flex-wrap: wrap;">
        <div>
          <div style="font-size: 0.78rem; color: var(--text-secondary); display: flex; align-items: center; gap: 0.4rem;">
            <span>📍</span>
            <span style="font-weight: 500;">${escapeHtml(cam.location_description || 'Border Surveillance Zone')}</span>
          </div>
          <div class="mono" style="font-size: 0.7rem; color: var(--text-muted); margin-top: 0.2rem;">
            RTSP: ${escapeHtml(cam.rtsp_url)}
          </div>
        </div>

        <div style="display: flex; align-items: center; gap: 0.4rem;">
          ${
            cam.is_demo && isOnline
              ? `<button id="btn-pause-${cam.camera_id}" class="filter-btn" style="padding: 0.35rem 0.65rem; font-size: 0.75rem;" title="${cam.is_paused ? 'Resume playback' : 'Pause playback'}">
                   ${cam.is_paused ? '▶️ Resume' : '⏸️ Pause'}
                 </button>`
              : ''
          }
          ${
            isOnline
              ? `<button id="btn-disconnect-${cam.camera_id}" class="filter-btn" style="color: var(--color-danger); border-color: rgba(239, 68, 68, 0.4); padding: 0.35rem 0.65rem; font-size: 0.75rem;" title="Disconnect stream">
                   ⏹️ Stop
                 </button>`
              : `<button id="btn-connect-${cam.camera_id}" class="btn-primary" style="padding: 0.35rem 0.75rem; font-size: 0.75rem;" title="Start / Connect stream">
                   ▶️ Connect
                 </button>`
          }
          <button id="btn-edit-${cam.camera_id}" class="filter-btn" style="padding: 0.35rem 0.6rem; font-size: 0.75rem;" title="Edit camera configuration">
            ✏️
          </button>
          <button id="btn-delete-${cam.camera_id}" class="filter-btn" style="padding: 0.35rem 0.55rem; color: var(--text-muted); font-size: 0.75rem;" title="Delete camera">
            🗑️
          </button>
        </div>
      </div>
    </div>
  `;
}

function renderStageContent(cam) {
  const isOnline = cam.status === 'connected';
  const isConnecting = cam.status === 'connecting';
  const isError = cam.status === 'error';

  const liveBadgeClass = isOnline
    ? cam.is_demo
      ? 'live-indicator demo'
      : 'live-indicator live'
    : isConnecting
    ? 'live-indicator connecting'
    : isError
    ? 'live-indicator error'
    : 'live-indicator offline';

  const liveBadgeText = isOnline
    ? cam.is_demo
      ? 'SIMULATED LIVE'
      : 'LIVE'
    : isConnecting
    ? 'CONNECTING...'
    : isError
    ? 'STREAM ERROR'
    : 'OFFLINE';

  const fpsText = cam.fps ? `${cam.fps} fps` : '-- fps';
  const resText = cam.resolution || '--';

  return `
    <!-- Top HUD Overlay -->
    <div class="camera-hud-top">
      <div style="display: flex; align-items: center; gap: 0.5rem;">
        <div class="${liveBadgeClass}">
          <span class="live-dot"></span>
          <span>${liveBadgeText}</span>
        </div>
        <div style="display: flex; flex-direction: column;">
          <span style="font-size: 0.82rem; font-weight: 700; color: #fff; text-shadow: 0 1px 3px rgba(0,0,0,0.8);">
            ${escapeHtml(cam.camera_name)}
          </span>
          <span class="mono" style="font-size: 0.68rem; color: rgba(255,255,255,0.7);">
            ${escapeHtml(cam.camera_id)}
          </span>
        </div>
      </div>

      <div style="display: flex; align-items: center; gap: 0.4rem;">
        <div class="mono" style="font-size: 0.7rem; color: var(--color-cyan); background: rgba(0,0,0,0.6); padding: 0.15rem 0.45rem; border-radius: var(--radius-sm); border: 1px solid rgba(255,255,255,0.15);">
          <span class="card-res-val">${resText}</span> @ <span class="card-fps-val">${fpsText}</span>
        </div>
        <button id="btn-fs-${cam.camera_id}" class="filter-btn" style="padding: 0.2rem 0.5rem; background: rgba(0,0,0,0.6); font-size: 0.75rem; border-color: rgba(255,255,255,0.2);" title="Fullscreen view">
          ⛶
        </button>
      </div>
    </div>

    <!-- Video Feed or Standby Placeholder -->
    ${
      isOnline
        ? `<img src="/api/live/cameras/${cam.camera_id}/stream" class="camera-feed" alt="${escapeHtml(cam.camera_name)}" />`
        : `<div class="camera-placeholder">
             <div class="camera-placeholder-icon">${isError ? '⚠️' : isConnecting ? '⏳' : '📹'}</div>
             <div class="camera-placeholder-title">${isError ? 'Stream Connection Error' : isConnecting ? 'Establishing Connection...' : 'Camera Feed Offline'}</div>
             <div class="camera-placeholder-msg">
               ${escapeHtml(cam.error_message || (isConnecting ? 'Opening RTSP capture handle...' : 'Click Connect below to start live stream.'))}
             </div>
             ${
               !isConnecting
                 ? `<button id="btn-stage-connect-${cam.camera_id}" class="btn-primary" style="margin-top: 0.5rem; padding: 0.35rem 0.85rem; font-size: 0.78rem;">
                      ▶️ Connect Feed
                    </button>`
                 : ''
             }
           </div>`
    }
  `;
}

function attachGridCardHandlers(container, cameras) {
  cameras.forEach((cam) => {
    const card = container.querySelector(`.camera-card[data-camera-id="${cam.camera_id}"]`);
    if (card) attachStageHandlers(card, cam);
  });
}

function attachStageHandlers(card, cam) {
  const cid = cam.camera_id;
  const fsBtn = card.querySelector(`#btn-fs-${cid}`);
  const connectBtn = card.querySelector(`#btn-connect-${cid}`);
  const stageConnectBtn = card.querySelector(`#btn-stage-connect-${cid}`);
  const disconnectBtn = card.querySelector(`#btn-disconnect-${cid}`);
  const pauseBtn = card.querySelector(`#btn-pause-${cid}`);
  const editBtn = card.querySelector(`#btn-edit-${cid}`);
  const deleteBtn = card.querySelector(`#btn-delete-${cid}`);

  if (fsBtn) {
    fsBtn.addEventListener('click', () => openFullscreenModal(cam));
  }
  if (connectBtn) {
    connectBtn.addEventListener('click', () => handleConnectCamera(cid));
  }
  if (stageConnectBtn) {
    stageConnectBtn.addEventListener('click', () => handleConnectCamera(cid));
  }
  if (disconnectBtn) {
    disconnectBtn.addEventListener('click', () => handleDisconnectCamera(cid));
  }
  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => handleTogglePauseCamera(cid, cam.is_paused));
  }
  if (editBtn) {
    editBtn.addEventListener('click', () => openCameraModal('edit', cam));
  }
  if (deleteBtn) {
    deleteBtn.addEventListener('click', () => handleDeleteCamera(cid, cam.camera_name));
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
  if (fps) fps.textContent = cam.fps ? `${cam.fps} fps` : '25.0 fps';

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
  if (img) img.src = ''; // Clean up stream connection
}

/* Camera Action Handlers */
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

async function handleTogglePauseCamera(cameraId, currentIsPaused) {
  try {
    const action = currentIsPaused ? 'resume' : 'pause';
    const res = await fetch(`/api/live/cameras/${cameraId}/${action}`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    showToast(`Simulated camera ${action}d`, 'info', 1500);
    await loadCamerasData();
  } catch (err) {
    showToast(`Pause/Resume failed: ${err.message}`, 'error');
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

/* Quick 4-Camera Demo Setup */
async function handleQuickDemoSetup() {
  const quickBtn = document.getElementById('btn-quick-demo-cameras');
  if (quickBtn) {
    quickBtn.disabled = true;
    quickBtn.textContent = '⏳ Launching 4 Feeds...';
  }

  try {
    showToast('Configuring 4 Border Surveillance Cameras...', 'info', 2500);

    const demoSectors = [
      { id: 'CAM_SECTOR_NORTH', name: 'Sector 1 — North Perimeter Tower', loc: 'North Fence Line Watchpoint' },
      { id: 'CAM_SECTOR_EAST',  name: 'Sector 2 — East Outpost Gate',     loc: 'East Checkpoint Corridor' },
      { id: 'CAM_SECTOR_SOUTH', name: 'Sector 3 — South Border Pass',     loc: 'South Valley Observation Post' },
      { id: 'CAM_SECTOR_WEST',  name: 'Sector 4 — West Canyon Bunker',    loc: 'West Perimeter Tactical Bunker' },
    ];

    // Ensure sample videos loaded
    if (liveState.sampleVideos.length === 0) {
      await loadSampleVideos();
    }

    for (let i = 0; i < demoSectors.length; i++) {
      const sec = demoSectors[i];
      const vid = liveState.sampleVideos[i % liveState.sampleVideos.length];
      const videoId = vid ? vid.video_id : null;

      await fetch('/api/live/cameras/demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          camera_id: sec.id,
          camera_name: sec.name,
          video_id: videoId,
          location_description: sec.loc,
          auto_connect: true,
        }),
      });
    }

    // Switch to 4-Cam layout
    setGridLayout('grid-4');
    const b4 = document.querySelector('#layout-switchers button[data-layout="grid-4"]');
    if (b4) {
      document.querySelectorAll('#layout-switchers button').forEach((b) => b.classList.remove('active'));
      b4.classList.add('active');
    }

    showToast('4 Border CCTV streams launched successfully', 'success');
    await loadCamerasData();
  } catch (err) {
    showToast(`Quick demo setup failed: ${err.message}`, 'error');
  } finally {
    if (quickBtn) {
      quickBtn.disabled = false;
      quickBtn.innerHTML = '<span>⚡</span><span>Quick 4-Cam Demo</span>';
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
  const vidId = selectVid.value;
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
        video_id: vidId || null,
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
