/**
 * web/js/pages/umap.js
 * ====================
 * UMAP 2D Feature Map Workspace.
 *
 * Requirements:
 * - Plotly scatter from /api/umap.
 * - Colors by cluster id only (never by ground-truth label).
 * - Representatives drawn as larger markers (size 15, diamond).
 * - Train vs test shown by marker shape with a toggle (circle for test, square for train).
 * - Hover shows a thumbnail via /api/segments/{segment_id}/thumbnail.
 * - Click a point or quick group pill to open that group in the Review page.
 * - Caption: "2D projection for visualization only; distances in this map are not exact."
 * - No use of is_unusual.
 */

import { showToast } from '../app.js';

let umapData = [];
let distinguishSplit = false;
let lastInspectedPoint = null;
let inspectorRenderToken = 0;

// 10 distinct high-contrast colors for discovered activity groups
const CLUSTER_COLORS = [
  '#06b6d4', // Grp 00 - cyan
  '#f59e0b', // Grp 01 - amber
  '#10b981', // Grp 02 - emerald
  '#ec4899', // Grp 03 - pink
  '#8b5cf6', // Grp 04 - purple
  '#f97316', // Grp 05 - orange
  '#3b82f6', // Grp 06 - blue
  '#14b8a6', // Grp 07 - teal
  '#eab308', // Grp 08 - yellow
  '#a855f7', // Grp 09 - violet
];

export async function renderUmapPage(container) {
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">🗺️ UMAP 2D Feature Space</h1>
        <p class="page-caption">
          Two-dimensional manifold projection of 512-dimensional CLIP ViT-B/32 visual embeddings.
        </p>
      </div>
      <div id="umap-status-badge" class="status-indicator">
        Loading UMAP manifold...
      </div>
    </div>

    <!-- Mandatory projection notice -->
    <div class="notice-banner info" style="margin-bottom: 1.25rem;">
      <span>ℹ️</span>
      <div>
        <strong>Manifold Notice:</strong> 2D projection for visualization only; distances in this map are not exact.
        Clustering decisions and representative clips are computed in the native 512-dimensional embedding space.
      </div>
    </div>

    <div class="umap-workspace">
      <!-- Main Scatter Plot Column -->
      <div class="umap-plot-card">
        <div class="umap-controls-bar">
          <label style="display: flex; align-items: center; gap: 0.5rem; font-size: 0.85rem; font-weight: 600; cursor: pointer; user-select: none;">
            <input type="checkbox" id="toggle-marker-split" ${distinguishSplit ? 'checked' : ''} style="accent-color: var(--color-cyan); cursor: pointer;">
            <span>Distinguish Train vs Test marker shapes (Circle: Test, Square: Train)</span>
          </label>
          <span class="umap-caption-text">2D projection for visualization only; distances in this map are not exact.</span>
        </div>

        <div id="umap-plotly-container" style="width: 100%; height: 600px;"></div>

        <!-- Quick Jump to Group Bar -->
        <div style="margin-top: 0.5rem; border-top: 1px solid var(--border-subtle); padding-top: 0.75rem;">
          <div style="font-size: 0.78rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 0.35rem; text-transform: uppercase;">
            Jump to Group in Review Workspace:
          </div>
          <div class="group-jump-grid" id="group-jump-container">
            ${Array.from({ length: 10 })
              .map((_, i) => `
              <button class="group-jump-btn" data-group-id="${i}" title="Open Group ${String(i).padStart(2, '0')} in Review">
                Grp ${String(i).padStart(2, '0')}
              </button>
            `)
              .join('')}
          </div>
        </div>
      </div>

      <!-- Right Column: Interactive Thumbnail Inspector Card -->
      <aside class="umap-inspector-card" id="umap-inspector-panel">
        <h3 style="font-size: 1rem; font-weight: 700; display: flex; align-items: center; gap: 0.4rem;">
          <span>🔍</span>
          <span>Segment Inspector</span>
        </h3>
        <p style="font-size: 0.8rem; color: var(--text-secondary);" id="umap-inspector-hint">
          Hover over any point to inspect its surveillance key frame thumbnail. Click to open its group.
        </p>

        <div class="umap-thumb-box" id="umap-thumb-box">
          <div class="umap-thumb-placeholder">
            <span style="font-size: 1.35rem; opacity: 0.75;">🎞️</span>
            <span>Hover over a UMAP point to preview keyframe</span>
          </div>
        </div>

        <div id="umap-thumb-details" style="font-size: 0.82rem; display: flex; flex-direction: column; gap: 0.35rem;">
          <div>Segment: <strong class="mono" id="insp-segment-id" style="color: var(--color-cyan);">—</strong></div>
          <div>Camera: <strong class="mono" id="insp-video-id">—</strong></div>
          <div>Activity Group: <strong id="insp-group-name">—</strong></div>
          <div>Centroid Dist: <strong class="mono" id="insp-dist">—</strong></div>
          <div>Split: <strong class="mono" id="insp-split">—</strong></div>
        </div>

        <button id="btn-open-selected-group" class="btn-primary" style="width: 100%; display: none; margin-top: 0.5rem;">
          <span>📁 Open Group in Review</span>
        </button>
      </aside>
    </div>
  `;

  // Attach controls
  const splitToggle = container.querySelector('#toggle-marker-split');
  if (splitToggle) {
    splitToggle.addEventListener('change', (e) => {
      distinguishSplit = e.target.checked;
      renderUmapPlot();
    });
  }

  // Attach group jump buttons
  container.querySelectorAll('.group-jump-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const gid = parseInt(btn.getAttribute('data-group-id'), 10);
      sessionStorage.setItem('sih26187_selected_group', gid);
      window.location.hash = '#review';
      showToast(`Navigated to Activity Group ${String(gid).padStart(2, '0')}`, 'info', 2000);
    });
  });

  const openBtn = container.querySelector('#btn-open-selected-group');
  if (openBtn) {
    openBtn.addEventListener('click', () => {
      const gid = openBtn.getAttribute('data-group-id');
      if (gid !== null) {
        sessionStorage.setItem('sih26187_selected_group', gid);
        window.location.hash = '#review';
      }
    });
  }

  // Reset inspector state on fresh page mount
  lastInspectedPoint = null;
  inspectorRenderToken += 1;

  await loadUmapData();
}

async function loadUmapData() {
  const badge = document.getElementById('umap-status-badge');
  try {
    const res = await fetch('/api/umap');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    umapData = data.points || [];

    // Guard against user navigating away before fetch completes
    if (!document.getElementById('umap-plotly-container')) return;

    if (badge) {
      badge.innerHTML = `
        <span class="status-dot"></span>
        <span>Points: <strong>${umapData.length}</strong></span>
      `;
    }

    renderUmapPlot();
  } catch (err) {
    if (badge) {
      badge.innerHTML = `<span class="status-dot error"></span><span>Error loading manifold</span>`;
    }
    showToast(`Failed to load UMAP data: ${err.message}`, 'error');
  }
}

function resolveEventPoint(eventPoint) {
  if (!eventPoint) return null;
  if (eventPoint.customdata && eventPoint.customdata.segment_id) {
    return eventPoint.customdata;
  }
  const trace = eventPoint.data;
  if (trace && Array.isArray(trace.customdata) && typeof eventPoint.pointNumber === 'number') {
    const candidate = trace.customdata[eventPoint.pointNumber];
    if (candidate && candidate.segment_id) return candidate;
  }
  return null;
}

function renderUmapPlot() {
  const plotElem = document.getElementById('umap-plotly-container');
  if (!plotElem || !window.Plotly) return;

  // Group data by cluster_id (0..9)
  const clusters = {};
  for (let i = 0; i < 10; i++) {
    clusters[i] = [];
  }

  umapData.forEach((pt) => {
    const cid = pt.cluster_id;
    if (clusters[cid]) {
      clusters[cid].push(pt);
    }
  });

  const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
  const textColor = isDark ? '#e2e8f0' : '#1e293b';
  const gridColor = isDark ? 'rgba(255, 255, 255, 0.06)' : 'rgba(0, 0, 0, 0.06)';

  // Build Plotly traces: draw all regular points first, then representative diamonds on top
  const regularTraces = [];
  const repTraces = [];

  for (let cid = 0; cid < 10; cid++) {
    const pts = clusters[cid] || [];
    if (pts.length === 0) continue;

    const regulars = pts.filter((p) => !p.is_representative);
    const reps = pts.filter((p) => p.is_representative);
    const color = CLUSTER_COLORS[cid % CLUSTER_COLORS.length];

    // Regular points trace
    if (regulars.length > 0) {
      const symbols = regulars.map((p) => {
        if (!distinguishSplit) return 'circle';
        return p.split === 'train' ? 'square' : 'circle';
      });

      regularTraces.push({
        x: regulars.map((p) => p.x),
        y: regulars.map((p) => p.y),
        mode: 'markers',
        name: `Grp ${String(cid).padStart(2, '0')} (${pts.length})`,
        legendgroup: `group_${cid}`,
        marker: {
          size: 7,
          color: color,
          symbol: symbols,
          opacity: 0.85,
          line: { width: 0.5, color: isDark ? 'rgba(0,0,0,0.5)' : 'rgba(255,255,255,0.8)' },
        },
        customdata: regulars,
        hovertemplate:
          '<b>%{customdata.segment_id}</b><br>' +
          'Activity Group: Grp ' + String(cid).padStart(2, '0') + '<br>' +
          'Camera: %{customdata.video_id}<br>' +
          'Centroid Distance: %{customdata.distance_to_centroid:.4f}<br>' +
          'Split: %{customdata.split}<br>' +
          '<extra></extra>',
      });
    }

    // Medoid representative points trace (drawn larger and on top)
    if (reps.length > 0) {
      repTraces.push({
        x: reps.map((p) => p.x),
        y: reps.map((p) => p.y),
        mode: 'markers',
        name: `Grp ${String(cid).padStart(2, '0')} Rep`,
        legendgroup: `group_${cid}`,
        showlegend: regularTraces.length === 0, // share legend with regular trace
        marker: {
          size: 15,
          color: color,
          symbol: 'diamond',
          opacity: 1.0,
          line: { width: 2.5, color: '#ffffff' },
        },
        customdata: reps,
        hovertemplate:
          '<b>⭐ Representative: %{customdata.segment_id}</b><br>' +
          'Activity Group: Grp ' + String(cid).padStart(2, '0') + '<br>' +
          'Camera: %{customdata.video_id}<br>' +
          'Centroid Distance: %{customdata.distance_to_centroid:.4f}<br>' +
          'Split: %{customdata.split}<br>' +
          '<extra></extra>',
      });
    }
  }

  const traces = [...regularTraces, ...repTraces];

  const layout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    margin: { t: 30, r: 20, b: 50, l: 50 },
    font: {
      color: textColor,
      family: 'system-ui, -apple-system, sans-serif',
    },
    xaxis: {
      title: { text: 'UMAP Dimension 1', font: { size: 12, color: textColor } },
      tickfont: { size: 10, color: textColor },
      gridcolor: gridColor,
      zeroline: false,
    },
    yaxis: {
      title: { text: 'UMAP Dimension 2', font: { size: 12, color: textColor } },
      tickfont: { size: 10, color: textColor },
      gridcolor: gridColor,
      zeroline: false,
    },
    hovermode: 'closest',
    hoverdistance: 25,
    autosize: true,
    legend: {
      font: { color: textColor, size: 10 },
      orientation: 'h',
      yanchor: 'bottom',
      y: 1.02,
      xanchor: 'right',
      x: 1,
    },
  };

  const config = {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d'],
  };

  window.Plotly.newPlot(plotElem, traces, layout, config).then(() => {
    if (typeof plotElem.removeAllListeners === 'function') {
      plotElem.removeAllListeners('plotly_hover');
      plotElem.removeAllListeners('plotly_unhover');
      plotElem.removeAllListeners('plotly_click');
      plotElem.removeAllListeners('plotly_legendclick');
    }

    // Attach hover listener for thumbnail preview
    plotElem.on('plotly_hover', (eventData) => {
      if (!eventData || !eventData.points || eventData.points.length === 0) return;
      const pt = resolveEventPoint(eventData.points[0]);
      if (!pt) return;

      lastInspectedPoint = pt;
      updateInspectorPanel(pt, false);
    });

    // Retain last inspected segment cleanly when moving away from a point
    plotElem.on('plotly_unhover', () => {
      if (lastInspectedPoint) {
        const hintElem = document.getElementById('umap-inspector-hint');
        if (hintElem) {
          hintElem.textContent = 'Retained last inspected segment — hover another point to update or click to open group.';
        }
      }
    });

    // Attach click listener for group review navigation
    plotElem.on('plotly_click', (eventData) => {
      if (!eventData || !eventData.points || eventData.points.length === 0) return;
      const pt = resolveEventPoint(eventData.points[0]);
      if (!pt) return;

      lastInspectedPoint = pt;
      updateInspectorPanel(pt, false);
      sessionStorage.setItem('sih26187_selected_group', pt.cluster_id);
      window.location.hash = '#review';
      showToast(`Opening Activity Group ${String(pt.cluster_id).padStart(2, '0')} in Review`, 'info', 2000);
    });

    // Legend click navigation option
    plotElem.on('plotly_legendclick', (eventData) => {
      const curveIdx = eventData.curveNumber;
      const trace = traces[curveIdx];
      if (trace && trace.customdata && trace.customdata.length > 0) {
        const cid = trace.customdata[0].cluster_id;
        sessionStorage.setItem('sih26187_selected_group', cid);
      }
      return true; // allow normal legend toggle
    });

    // Restore retained selection after toggle re-render if one existed
    if (lastInspectedPoint) {
      updateInspectorPanel(lastInspectedPoint, true);
    }
  });
}

function updateInspectorPanel(pt, isRetained = false) {
  const thumbBox = document.getElementById('umap-thumb-box');
  const sidElem = document.getElementById('insp-segment-id');
  const vidElem = document.getElementById('insp-video-id');
  const grpElem = document.getElementById('insp-group-name');
  const distElem = document.getElementById('insp-dist');
  const splitElem = document.getElementById('insp-split');
  const openBtn = document.getElementById('btn-open-selected-group');
  const hintElem = document.getElementById('umap-inspector-hint');

  const currentToken = ++inspectorRenderToken;

  if (hintElem) {
    hintElem.textContent = isRetained
      ? 'Retained last inspected segment — hover another point to update or click to open group.'
      : 'Inspecting hovered segment. Click point or button below to open its group.';
  }

  if (sidElem) sidElem.textContent = pt.segment_id + (pt.is_representative ? ' (⭐ Representative)' : '');
  if (vidElem) vidElem.textContent = pt.video_id || '—';
  if (grpElem) grpElem.textContent = `Group ${String(pt.cluster_id).padStart(2, '0')}`;

  if (distElem) {
    const distNum = Number(pt.distance_to_centroid);
    distElem.textContent = Number.isFinite(distNum) ? distNum.toFixed(4) : '—';
  }
  if (splitElem) splitElem.textContent = pt.split || 'test';

  if (openBtn) {
    openBtn.style.display = 'inline-flex';
    openBtn.setAttribute('data-group-id', pt.cluster_id);
    openBtn.innerHTML = `<span>📁 Open Group ${String(pt.cluster_id).padStart(2, '0')} in Review</span>`;
  }

  if (thumbBox) {
    thumbBox.innerHTML = '';
    const loadingEl = document.createElement('div');
    loadingEl.className = 'umap-thumb-placeholder';
    loadingEl.textContent = 'Loading keyframe...';
    thumbBox.appendChild(loadingEl);

    const img = document.createElement('img');
    img.alt = `Thumbnail for ${pt.segment_id}`;
    img.style.display = 'none';
    img.onload = () => {
      if (currentToken !== inspectorRenderToken) return;
      loadingEl.remove();
      img.style.display = 'block';
    };
    img.onerror = () => {
      if (currentToken !== inspectorRenderToken) return;
      thumbBox.innerHTML = '<div class="umap-thumb-placeholder">Thumbnail not available on disk</div>';
    };
    img.src = `/api/segments/${encodeURIComponent(pt.segment_id)}/thumbnail`;
    thumbBox.appendChild(img);
  }
}

