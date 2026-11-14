/**
 * web/js/pages/live.js
 * ====================
 * Stage 12.1 – Live Surveillance Camera Management Foundation
 *
 * Requirements:
 * - Registered camera count, online count, offline count.
 * - Camera registration modal / form with client-side validation.
 * - Camera list with status badges, resolution, fps, location, last-seen timestamp.
 * - Masked RTSP stream URLs (passwords protected).
 * - Connect / Disconnect controls per camera.
 * - Empty state when no cameras are registered.
 * - Maintain dark dashboard design system.
 */

import { showToast } from '../app.js';

let liveState = {
  cameras: [],
  totalCameras: 0,
  onlineCameras: 0,
  offlineCameras: 0,
  pollTimer: null,
  activeModalMode: null, // 'register' | 'edit' | null
  editingCameraId: null,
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
        <h1 class="page-title">📹 Live Surveillance Camera Management</h1>
        <p class="page-caption">
          Register IP/CCTV cameras, manage RTSP stream connections, and verify video feed health across border sectors.
        </p>
      </div>
      <div style="display: flex; gap: 0.75rem; align-items: center;">
        <button id="btn-open-register-modal" class="btn-primary" style="display: inline-flex; align-items: center; gap: 0.4rem;">
          <span>➕</span>
          <span>Register New Camera</span>
        </button>
      </div>
    </div>

    <!-- Top KPI Comparison Cards -->
    <section>
      <div class="kpi-summary-grid" id="live-kpi-grid">
        <div class="kpi-card">
          <div class="kpi-title">Registered Cameras</div>
          <div class="kpi-num" id="kpi-total-cameras">-</div>
          <div class="kpi-ci">Total CCTV & IP stream endpoints</div>
          <div class="kpi-subtext">Configured in SQLite camera registry</div>
        </div>
        <div class="kpi-card featured">
          <div class="kpi-title">Online / Connected</div>
          <div class="kpi-num cyan" id="kpi-online-cameras">-</div>
          <div class="kpi-ci">Active live frame ingestion</div>
          <div class="kpi-subtext">Independent stream worker threads</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-title">Offline / Disconnected</div>
          <div class="kpi-num" style="color: var(--text-muted);" id="kpi-offline-cameras">-</div>
          <div class="kpi-ci">Standby or unreachable streams</div>
          <div class="kpi-subtext">Automatic reconnection with backoff</div>
        </div>
      </div>
    </section>

    <!-- Cameras List / Workspace Section -->
    <section class="detail-card" style="margin-top: 1.5rem;">
      <div class="section-title" style="display: flex; justify-content: space-between; align-items: center;">
        <div style="display: flex; align-items: center; gap: 0.5rem;">
          <span>🎥</span>
          <span>Surveillance Camera Roster</span>
        </div>
        <button id="btn-refresh-cameras" class="filter-btn" style="padding: 0.35rem 0.75rem;" title="Refresh camera telemetry">
          🔄 Refresh
        </button>
      </div>

      <div id="cameras-container" style="margin-top: 1rem;">
        <div class="skeleton" style="height: 120px; border-radius: var(--radius-md); margin-bottom: 1rem;"></div>
        <div class="skeleton" style="height: 120px; border-radius: var(--radius-md);"></div>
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
  `;

  // Attach event handlers
  setupLivePageEvents(container);

  // Initial data load
  await loadCamerasData();

  // Polling every 3 seconds while active
  liveState.pollTimer = setInterval(loadCamerasData, 3000);
}

function setupLivePageEvents(container) {
  const openModalBtn = container.querySelector('#btn-open-register-modal');
  const closeModalBtn = container.querySelector('#btn-close-modal');
  const cancelModalBtn = container.querySelector('#btn-cancel-modal');
  const modalBackdrop = container.querySelector('#camera-modal');
  const form = container.querySelector('#camera-form');
  const refreshBtn = container.querySelector('#btn-refresh-cameras');

  if (openModalBtn) {
    openModalBtn.addEventListener('click', () => openCameraModal('register'));
  }

  if (closeModalBtn) {
    closeModalBtn.addEventListener('click', closeCameraModal);
  }

  if (cancelModalBtn) {
    cancelModalBtn.addEventListener('click', closeCameraModal);
  }

  if (modalBackdrop) {
    modalBackdrop.addEventListener('click', (e) => {
      if (e.target === modalBackdrop) closeCameraModal();
    });
  }

  if (refreshBtn) {
    refreshBtn.addEventListener('click', async () => {
      refreshBtn.disabled = true;
      refreshBtn.textContent = '⏳ Loading...';
      await loadCamerasData();
      refreshBtn.disabled = false;
      refreshBtn.textContent = '🔄 Refresh';
      showToast('Camera roster refreshed', 'info', 1500);
    });
  }

  if (form) {
    form.addEventListener('submit', handleCameraFormSubmit);
  }
}

async function loadCamerasData() {
  const container = document.getElementById('cameras-container');
  const kpiTotal = document.getElementById('kpi-total-cameras');
  const kpiOnline = document.getElementById('kpi-online-cameras');
  const kpiOffline = document.getElementById('kpi-offline-cameras');

  try {
    const res = await fetch('/api/live/cameras');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    liveState.cameras = data.cameras || [];
    liveState.totalCameras = data.total_cameras || 0;
    liveState.onlineCameras = data.online_cameras || 0;
    liveState.offlineCameras = data.offline_cameras || 0;

    if (kpiTotal) kpiTotal.textContent = liveState.totalCameras;
    if (kpiOnline) kpiOnline.textContent = liveState.onlineCameras;
    if (kpiOffline) kpiOffline.textContent = liveState.offlineCameras;

    if (container) {
      renderCamerasList(container, liveState.cameras);
    }
  } catch (err) {
    if (container && liveState.cameras.length === 0) {
      container.innerHTML = `
        <div style="color: var(--color-danger); padding: 2rem; text-align: center;">
          Failed to load camera registry: ${err.message}. Check backend API connection.
        </div>
      `;
    }
  }
}

function renderCamerasList(container, cameras) {
  if (cameras.length === 0) {
    container.innerHTML = `
      <div style="text-align: center; padding: 3.5rem 1.5rem; background: var(--bg-surface); border-radius: var(--radius-md); border: 1px dashed var(--border-subtle);">
        <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">📹</div>
        <h3 style="font-size: 1.15rem; font-weight: 600; margin-bottom: 0.5rem; color: var(--text-primary);">
          No Surveillance Cameras Registered
        </h3>
        <p style="color: var(--text-secondary); max-width: 480px; margin: 0 auto 1.5rem auto; font-size: 0.85rem;">
          Register an IP camera RTSP endpoint or simulated video stream to establish continuous monitoring and verify frame feed health.
        </p>
        <button class="btn-primary" id="btn-empty-register" style="display: inline-flex; align-items: center; gap: 0.4rem;">
          <span>➕</span>
          <span>Register First Camera</span>
        </button>
      </div>
    `;
    const emptyBtn = container.querySelector('#btn-empty-register');
    if (emptyBtn) {
      emptyBtn.addEventListener('click', () => openCameraModal('register'));
    }
    return;
  }

  container.innerHTML = `
    <div style="display: flex; flex-direction: column; gap: 1rem;">
      ${cameras.map((cam) => renderCameraCardHtml(cam)).join('')}
    </div>
  `;

  // Attach card action handlers
  cameras.forEach((cam) => {
    const cid = cam.camera_id;
    const connectBtn = container.querySelector(`#btn-connect-${cid}`);
    const disconnectBtn = container.querySelector(`#btn-disconnect-${cid}`);
    const editBtn = container.querySelector(`#btn-edit-${cid}`);
    const deleteBtn = container.querySelector(`#btn-delete-${cid}`);

    if (connectBtn) {
      connectBtn.addEventListener('click', () => handleConnectCamera(cid));
    }
    if (disconnectBtn) {
      disconnectBtn.addEventListener('click', () => handleDisconnectCamera(cid));
    }
    if (editBtn) {
      editBtn.addEventListener('click', () => openCameraModal('edit', cam));
    }
    if (deleteBtn) {
      deleteBtn.addEventListener('click', () => handleDeleteCamera(cid, cam.camera_name));
    }
  });
}

function renderCameraCardHtml(cam) {
  const statusLabels = {
    connected: 'CONNECTED',
    connecting: 'CONNECTING...',
    disconnected: 'DISCONNECTED',
    error: 'ERROR',
  };

  const status = cam.status || 'disconnected';
  const label = statusLabels[status] || status.toUpperCase();
  const isOnline = status === 'connected';
  const isConnecting = status === 'connecting';

  const resText = cam.resolution ? `${cam.resolution}` : 'N/A';
  const fpsText = cam.fps ? `${cam.fps} fps` : 'N/A';
  const lastSeenText = formatLastSeen(cam.last_seen);

  return `
    <div class="detail-card" style="margin-bottom: 0; padding: 1.25rem; border: 1px solid ${isOnline ? 'rgba(16, 185, 129, 0.4)' : 'var(--border-subtle)'}; background: var(--bg-surface);">
      <div style="display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; flex-wrap: wrap;">
        <div>
          <div style="display: flex; align-items: center; gap: 0.6rem;">
            <h3 style="font-size: 1.05rem; font-weight: 700; color: var(--text-primary); margin: 0;">${escapeHtml(cam.camera_name)}</h3>
            <span class="mono card-id-badge" style="font-size: 0.72rem;">${escapeHtml(cam.camera_id)}</span>
            <span class="status-pill ${status}" style="font-size: 0.7rem;">${label}</span>
          </div>
          <div style="font-size: 0.8rem; color: var(--text-secondary); margin-top: 0.35rem;">
            📍 <strong>Location:</strong> ${escapeHtml(cam.location_description || 'Unspecified location')}
          </div>
        </div>

        <!-- Action Controls -->
        <div style="display: flex; align-items: center; gap: 0.5rem;">
          ${
            isOnline || isConnecting
              ? `<button id="btn-disconnect-${cam.camera_id}" class="filter-btn" style="color: var(--color-danger); border-color: rgba(239, 68, 68, 0.4); padding: 0.4rem 0.8rem;" title="Disconnect stream">
                   ⏹️ Disconnect
                 </button>`
              : `<button id="btn-connect-${cam.camera_id}" class="btn-primary" style="padding: 0.4rem 0.85rem;" title="Connect RTSP stream">
                   ▶️ Connect Stream
                 </button>`
          }
          <button id="btn-edit-${cam.camera_id}" class="filter-btn" style="padding: 0.4rem 0.75rem;" title="Edit configuration">
            ✏️ Edit
          </button>
          <button id="btn-delete-${cam.camera_id}" class="filter-btn" style="padding: 0.4rem 0.65rem; color: var(--text-muted);" title="Delete camera">
            🗑️
          </button>
        </div>
      </div>

      <!-- Telemetry Strip -->
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; margin-top: 1rem; padding: 0.75rem; background: var(--bg-base); border-radius: var(--radius-sm); border: 1px solid var(--border-subtle); font-size: 0.8rem;">
        <div>
          <span style="color: var(--text-muted); font-size: 0.72rem; text-transform: uppercase; font-weight: 600; display: block;">RTSP Stream (Protected)</span>
          <span class="mono" style="color: var(--color-cyan); word-break: break-all;">${escapeHtml(cam.rtsp_url)}</span>
        </div>
        <div>
          <span style="color: var(--text-muted); font-size: 0.72rem; text-transform: uppercase; font-weight: 600; display: block;">Resolution / Framerate</span>
          <span class="mono" style="font-weight: 600;">${resText} @ ${fpsText}</span>
        </div>
        <div>
          <span style="color: var(--text-muted); font-size: 0.72rem; text-transform: uppercase; font-weight: 600; display: block;">Last Signal</span>
          <span class="mono">${lastSeenText}</span>
        </div>
      </div>

      ${
        cam.error_message
          ? `<div style="margin-top: 0.75rem; padding: 0.5rem 0.75rem; background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.3); border-radius: var(--radius-sm); color: var(--color-danger); font-size: 0.78rem;">
               ⚠️ <strong>Stream Alert:</strong> ${escapeHtml(cam.error_message)}
             </div>`
          : ''
      }
    </div>
  `;
}

function formatLastSeen(isoStr) {
  if (!isoStr) return 'Never connected';
  try {
    const d = new Date(isoStr);
    const now = new Date();
    const diffSec = Math.floor((now - d) / 1000);
    if (diffSec < 5) return 'Just now (live)';
    if (diffSec < 60) return `${diffSec}s ago`;
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  } catch (e) {
    return isoStr;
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
    inputId.disabled = true; // ID cannot be mutated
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

  // Basic client validation
  if (!/^[a-zA-Z0-9_\-]{2,64}$/.test(cid)) {
    showToast('Camera ID must be 2–64 characters with alphanumeric, underscore, or hyphens only.', 'error');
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
      // Edit mode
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

async function handleConnectCamera(cameraId) {
  try {
    showToast(`Connecting to camera '${cameraId}'...`, 'info', 2000);
    const res = await fetch(`/api/live/cameras/${cameraId}/connect`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    if (data.status === 'already_connected') {
      showToast(`Camera '${cameraId}' is already active.`, 'info');
    } else {
      showToast(`Connection initiated for '${cameraId}'`, 'success');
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
