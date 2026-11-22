/**
 * web/js/pages/review.js
 * =====================
 * Activity Groups Review Workspace (Purity-Free Reviewer View)
 *
 * Requirements:
 * - Responsive card grid for 10 activity groups
 * - Large player for representative clip with start/end bounds
 * - Group size, share, source videos metrics
 * - Member browser with table of member clips
 * - Reviewer buttons (relevant, irrelevant, flag, rename) with notes
 * - "Split this group" action for broad groups
 * - Keyboard shortcuts (J/K next/prev group, R, I, F)
 * - Saved review state displayed on each card
 * - NO ground-truth labels on this page
 */

import { showToast } from '../app.js';

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

let reviewState = {
  groups: [],
  selectedGroupId: null,
  activeFilter: 'all',
  members: [],
  membersLoading: false,
  memberFilter: '',
  subgroups: [],
  subgroupsLoading: false,
};

export async function renderReviewPage(container) {
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">📁 Activity Groups Review</h1>
        <p class="page-caption">
          Inspect unsupervised CCTV activity clusters, review centroid-nearest representative clips,
          validate activity signatures, and partition broad patterns.
        </p>
      </div>
      <div id="review-header-stats" class="status-indicator">
        Loading group profiles...
      </div>
    </div>

    <div class="review-workspace">
      <!-- Left Column: Responsive Card Grid / List -->
      <aside class="groups-sidebar">
        <div class="sidebar-summary">
          <span id="groups-count-summary">10 Clusters Discovered</span>
          <span style="font-family: var(--font-mono); font-size: 0.72rem; color: var(--color-cyan);">k=10</span>
        </div>

        <!-- Filter Bar -->
        <div class="filter-bar" id="review-filter-bar">
          <button class="filter-btn active" data-filter="all">All (10)</button>
          <button class="filter-btn" data-filter="unreviewed">Unreviewed</button>
          <button class="filter-btn" data-filter="relevant">Relevant</button>
          <button class="filter-btn" data-filter="irrelevant">Irrelevant</button>
          <button class="filter-btn" data-filter="flag_followup">Flag for follow-up</button>
        </div>

        <!-- Cards Container -->
        <div class="group-cards-list" id="group-cards-container">
          <div class="skeleton" style="height: 80px; margin-bottom: 0.5rem;"></div>
          <div class="skeleton" style="height: 80px; margin-bottom: 0.5rem;"></div>
          <div class="skeleton" style="height: 80px; margin-bottom: 0.5rem;"></div>
        </div>
      </aside>

      <!-- Right Column: Detail & Inspection Workspace -->
      <section class="review-detail-col" id="group-detail-workspace">
        <div class="detail-card skeleton" style="height: 500px;"></div>
      </section>
    </div>
  `;

  // Attach filter buttons
  container.querySelectorAll('#review-filter-bar .filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#review-filter-bar .filter-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      reviewState.activeFilter = btn.getAttribute('data-filter');
      renderGroupCards();
    });
  });

  // Fetch groups
  await loadGroupsData();
}

async function loadGroupsData() {
  try {
    const res = await fetch('/api/groups');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    reviewState.groups = data.groups || [];

    const storedGroupId = sessionStorage.getItem('sih26187_selected_group');
    if (storedGroupId !== null) {
      reviewState.selectedGroupId = parseInt(storedGroupId, 10);
      sessionStorage.removeItem('sih26187_selected_group');
    } else if (reviewState.selectedGroupId === null && reviewState.groups.length > 0) {
      reviewState.selectedGroupId = reviewState.groups[0].group_id;
    }

    updateHeaderStats();
    renderGroupCards();
    await renderDetailWorkspace();
  } catch (err) {
    showToast(`Failed to load groups: ${err.message}`, 'error');
    const container = document.getElementById('group-cards-container');
    if (container) {
      container.innerHTML = `<div style="color: var(--color-danger); padding: 1rem;">Failed to load activity groups. Check API connection.</div>`;
    }
  }
}

function updateHeaderStats() {
  const statsElem = document.getElementById('review-header-stats');
  if (!statsElem) return;

  const total = reviewState.groups.length;
  const reviewed = reviewState.groups.filter((g) => g.review && g.review.action && g.review.action !== 'unreviewed').length;
  const broad = reviewState.groups.filter((g) => g.is_broad_group).length;

  statsElem.innerHTML = `
    <span>Total: <strong>${total}</strong></span>
    <span>|</span>
    <span>Reviewed: <strong style="color: var(--color-success);">${reviewed}/${total}</strong></span>
    <span>|</span>
    <span title="Broad group rule: cluster containing > 25.0% of all relevant segments. Currently 0 groups exceed 25%.">Broad Groups (>25%): <strong style="color: var(--color-warning);">${broad}</strong> <span style="font-size: 0.72rem; opacity: 0.7;">ℹ️</span></span>
  `;
}

function renderGroupCards() {
  const container = document.getElementById('group-cards-container');
  if (!container) return;

  const filtered = reviewState.groups.filter((g) => {
    const act = (g.review && g.review.action) || 'unreviewed';
    if (reviewState.activeFilter === 'all') return true;
    if (reviewState.activeFilter === 'unreviewed') return act === 'unreviewed';
    return act === reviewState.activeFilter;
  });

  if (filtered.length === 0) {
    container.innerHTML = `<div style="color: var(--text-muted); font-size: 0.85rem; padding: 1.5rem; text-align: center;">No activity groups match the filter.</div>`;
    return;
  }

  container.innerHTML = '';
  filtered.forEach((g) => {
    const card = document.createElement('div');
    card.className = `group-card ${g.group_id === reviewState.selectedGroupId ? 'active' : ''}`;
    card.setAttribute('data-group-id', g.group_id);

    const act = (g.review && g.review.action) || 'unreviewed';
    const statusLabels = {
      unreviewed: 'Unreviewed',
      relevant: 'Relevant',
      irrelevant: 'Irrelevant',
      flag_followup: 'Flag for follow-up',
      rename: 'Renamed',
    };

    const statusPillClass = `status-pill ${act}`;
    const statusText = statusLabels[act] || act;

    // Use textContent safely
    const headerLine = document.createElement('div');
    headerLine.className = 'card-header-line';

    const titleSpan = document.createElement('span');
    titleSpan.className = 'card-title';
    titleSpan.textContent = g.display_name; // Safe against XSS

    const idBadge = document.createElement('span');
    idBadge.className = 'card-id-badge';
    idBadge.textContent = `Grp ${String(g.group_id).padStart(2, '0')}`;

    headerLine.appendChild(titleSpan);
    headerLine.appendChild(idBadge);

    const metaLine = document.createElement('div');
    metaLine.className = 'card-meta-line';
    metaLine.innerHTML = `
      <span class="card-meta-item">📁 <strong>${g.size}</strong> clips (${g.pct_of_dataset.toFixed(1)}%)</span>
      <span class="card-meta-item">📹 <strong>${g.n_source_videos}</strong> cams</span>
    `;

    // Data-Driven Pattern Summary section on Group Card
    const ps = g.pattern_summary || {};
    const motionProfile = ps.motion_profile || {};
    const varProfile = ps.variability_profile || {};
    const cohesionProfile = ps.visual_consistency || {};
    const rep = g.representative || {};

    const motionClass = (motionProfile.classification || '').toLowerCase();
    const motionSlug = motionClass.includes('above')
      ? 'chip-above'
      : motionClass.includes('below')
      ? 'chip-below'
      : 'chip-comparable';

    const varClass = (varProfile.classification || '').toLowerCase();
    const varSlug = varClass.includes('high')
      ? 'chip-high'
      : varClass.includes('low')
      ? 'chip-low'
      : 'chip-moderate';

    const cohesionClass = (cohesionProfile.classification || '').toLowerCase();
    const cohesionSlug = cohesionClass.includes('compact')
      ? 'chip-compact'
      : cohesionClass.includes('diffuse')
      ? 'chip-diffuse'
      : 'chip-moderate';

    const patternSection = document.createElement('div');
    patternSection.className = 'card-pattern-summary';
    patternSection.innerHTML = `
      <div class="pattern-summary-header">
        <span class="pattern-summary-title">Pattern Summary</span>
        ${motionProfile.ratio_to_baseline ? `<span class="pattern-ratio-tag mono">${(motionProfile.ratio_to_baseline * 100).toFixed(0)}% base</span>` : ''}
      </div>
      <p class="pattern-summary-desc">${escapeHtml(ps.summary_text || 'Empirical motion and visual characteristics for this cluster.')}</p>
      <div class="pattern-chips-row">
        <span class="pattern-chip ${motionSlug}" title="Motion Energy: ${motionProfile.median !== undefined && motionProfile.median !== null ? motionProfile.median : '--'} vs baseline ${motionProfile.baseline_median !== undefined && motionProfile.baseline_median !== null ? motionProfile.baseline_median : '--'}">
          ⚡ ${escapeHtml(motionProfile.classification || 'Motion')}
        </span>
        <span class="pattern-chip ${varSlug}" title="Motion IQR: ${varProfile.iqr !== undefined && varProfile.iqr !== null ? varProfile.iqr : '--'}">
          📊 ${escapeHtml(varProfile.classification || 'Variability')}
        </span>
        <span class="pattern-chip ${cohesionSlug}" title="Centroid Distance: ${cohesionProfile.mean_distance !== undefined && cohesionProfile.mean_distance !== null ? cohesionProfile.mean_distance : '--'}">
          🎯 ${escapeHtml(cohesionProfile.classification || 'Cohesion')}
        </span>
      </div>
      <div class="pattern-rep-clip">
        <span>🎬 Rep:</span>
        <strong class="mono" style="color: var(--color-cyan);">${escapeHtml(rep.segment_id || 'N/A')}</strong>
        <span class="mono" style="opacity: 0.75;">(${escapeHtml(rep.video_id || '')})</span>
      </div>
    `;

    const statusLine = document.createElement('div');
    statusLine.className = 'card-status-line';

    const pillSpan = document.createElement('span');
    pillSpan.className = statusPillClass;
    pillSpan.textContent = statusText;

    statusLine.appendChild(pillSpan);

    if (g.is_broad_group) {
      const broadSpan = document.createElement('span');
      broadSpan.className = 'badge-broad';
      broadSpan.textContent = 'Broad >25%';
      statusLine.appendChild(broadSpan);
    }

    card.appendChild(headerLine);
    card.appendChild(metaLine);
    card.appendChild(patternSection);
    card.appendChild(statusLine);

    card.addEventListener('click', async () => {
      reviewState.selectedGroupId = g.group_id;
      renderGroupCards();
      await renderDetailWorkspace();
    });

    container.appendChild(card);
  });
}

async function renderDetailWorkspace() {
  const container = document.getElementById('group-detail-workspace');
  if (!container) return;

  const group = reviewState.groups.find((g) => g.group_id === reviewState.selectedGroupId);
  if (!group) {
    container.innerHTML = `<div class="detail-card">Select an activity group to inspect.</div>`;
    return;
  }

  const rep = group.representative || {};
  const rev = group.review || { action: 'unreviewed', custom_name: '', notes: '' };
  const ps = group.pattern_summary || {};
  const motion = ps.motion_profile || {};
  const variability = ps.variability_profile || {};
  const cohesion = ps.visual_consistency || {};
  const camDist = ps.camera_distribution || {};

  const motionClass = (motion.classification || '').toLowerCase();
  const motionSlug = motionClass.includes('above')
    ? 'pill-above'
    : motionClass.includes('below')
    ? 'pill-below'
    : 'pill-comparable';

  const varClass = (variability.classification || '').toLowerCase();
  const varSlug = varClass.includes('high')
    ? 'pill-high'
    : varClass.includes('low')
    ? 'pill-low'
    : 'pill-moderate';

  const cohesionClass = (cohesion.classification || '').toLowerCase();
  const cohesionSlug = cohesionClass.includes('compact')
    ? 'pill-compact'
    : cohesionClass.includes('diffuse')
    ? 'pill-diffuse'
    : 'pill-moderate';

  container.innerHTML = `
    <div class="detail-card">
      <div class="detail-header">
        <div class="detail-title-group">
          <h2>
            <span id="detail-display-title"></span>
            <span class="card-id-badge" style="font-size: 0.85rem;">Group ${String(group.group_id).padStart(2, '0')}</span>
            ${group.is_broad_group ? '<span class="badge-broad">Broad Pattern >25%</span>' : ''}
          </h2>
          <div style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 0.3rem;">
            Centroid-nearest representative segment: <strong class="mono" style="color: var(--color-cyan);">${rep.segment_id || 'N/A'}</strong>
          </div>
        </div>
        <div class="status-pill ${rev.action || 'unreviewed'}" style="font-size: 0.85rem; padding: 0.3rem 0.75rem;">
          ${(rev.action || 'unreviewed').replace('_', ' ').toUpperCase()}
        </div>
      </div>

      <!-- Metrics Strip with Explanatory Tooltips -->
      <div class="metrics-strip">
        <div class="metric-box" title="Total number of 8-second video segments assigned to this activity cluster in the held-out test split">
          <div class="metric-value">${group.size}</div>
          <div class="metric-label">Clips in Group <span style="font-size: 0.72rem; opacity: 0.7;">ℹ️</span></div>
        </div>
        <div class="metric-box" title="Percentage of all 605 test surveillance segments belonging to this cluster. Threshold for broad pattern is >25.0%.">
          <div class="metric-value">${group.pct_of_dataset.toFixed(1)}%</div>
          <div class="metric-label">Dataset Share <span style="font-size: 0.72rem; opacity: 0.7;">ℹ️</span></div>
        </div>
        <div class="metric-box" title="Number of distinct CCTV camera viewpoints contributing footage to this activity cluster (confirms cross-camera generality)">
          <div class="metric-value">${group.n_source_videos}</div>
          <div class="metric-label">Source Cameras <span style="font-size: 0.72rem; opacity: 0.7;">ℹ️</span></div>
        </div>
        <div class="metric-box" title="Mean Euclidean distance of group member embeddings from the cluster centroid in 512-d CLIP feature space. Lower values indicate tighter, more visually cohesive clusters.">
          <div class="metric-value">${group.mean_distance.toFixed(2)}</div>
          <div class="metric-label">Centroid Spread <span style="font-size: 0.72rem; opacity: 0.7;">ℹ️</span></div>
        </div>
      </div>

      <!-- Comprehensive Data-Driven Pattern Interpretation & Statistical Breakdown Section -->
      <section class="pattern-detail-section">
        <div class="pattern-detail-card">
          <div class="pattern-detail-header">
            <div style="display: flex; align-items: center; gap: 0.5rem;">
              <span style="font-size: 1.15rem;">🧠</span>
              <h3 style="margin: 0; font-size: 0.95rem; font-weight: 700; color: var(--text-primary);">
                Discovered Pattern Summary & Interpretation
              </h3>
            </div>
            <span class="mono" style="font-size: 0.68rem; padding: 0.12rem 0.45rem; border-radius: var(--radius-sm); background: rgba(6, 182, 212, 0.15); color: var(--color-cyan); border: 1px solid rgba(6, 182, 212, 0.3);">
              Unsupervised Optical Flow & CLIP Profile
            </span>
          </div>

          <!-- Highlight narrative summary -->
          <div class="pattern-narrative-box">
            <div class="pattern-narrative-quote">“</div>
            <div class="pattern-narrative-text">
              ${escapeHtml(ps.summary_text || 'Statistical visual and motion characteristics for this group.')}
            </div>
          </div>

          <!-- 4-Column Metric Decomposition Grid -->
          <div class="pattern-stats-grid">
            <!-- Box 1: Motion Intensity -->
            <div class="pattern-stat-box">
              <div class="pattern-stat-top">
                <span class="pattern-stat-label">Motion Intensity</span>
                <span class="pattern-pill ${motionSlug}">${escapeHtml(motion.classification || 'N/A')}</span>
              </div>
              <div class="pattern-stat-value mono">
                ${motion.median !== undefined && motion.median !== null ? motion.median.toFixed(2) : '--'}
                <span class="pattern-stat-sub">vs ${motion.baseline_median !== undefined && motion.baseline_median !== null ? motion.baseline_median.toFixed(2) : '--'} base</span>
              </div>
              <div class="pattern-stat-footer">
                <span>Mean: ${motion.mean !== undefined && motion.mean !== null ? motion.mean.toFixed(2) : '--'}</span>
                <span>Std: ±${motion.std !== undefined && motion.std !== null ? motion.std.toFixed(2) : '--'}</span>
              </div>
            </div>

            <!-- Box 2: Pattern Variability -->
            <div class="pattern-stat-box">
              <div class="pattern-stat-top">
                <span class="pattern-stat-label">Activity Variability</span>
                <span class="pattern-pill ${varSlug}">${escapeHtml(variability.classification || 'N/A')}</span>
              </div>
              <div class="pattern-stat-value mono">
                IQR: ${variability.iqr !== undefined && variability.iqr !== null ? variability.iqr.toFixed(2) : '--'}
                <span class="pattern-stat-sub">spread</span>
              </div>
              <div class="pattern-stat-footer">
                <span>Q25: ${variability.q25 !== undefined && variability.q25 !== null ? variability.q25.toFixed(2) : '--'}</span>
                <span>Q75: ${variability.q75 !== undefined && variability.q75 !== null ? variability.q75.toFixed(2) : '--'}</span>
              </div>
            </div>

            <!-- Box 3: Visual Cohesion -->
            <div class="pattern-stat-box">
              <div class="pattern-stat-top">
                <span class="pattern-stat-label">Visual Cohesion</span>
                <span class="pattern-pill ${cohesionSlug}">${escapeHtml(cohesion.classification || 'N/A')}</span>
              </div>
              <div class="pattern-stat-value mono">
                ${cohesion.mean_distance !== undefined && cohesion.mean_distance !== null ? cohesion.mean_distance.toFixed(2) : '--'}
                <span class="pattern-stat-sub">avg dist</span>
              </div>
              <div class="pattern-stat-footer">
                <span>Base: ${cohesion.baseline_mean_distance !== undefined && cohesion.baseline_mean_distance !== null ? cohesion.baseline_mean_distance.toFixed(2) : '21.52'}</span>
                <span>Std: ±${cohesion.std_distance !== undefined && cohesion.std_distance !== null ? cohesion.std_distance.toFixed(2) : '--'}</span>
              </div>
            </div>

            <!-- Box 4: Viewpoint Footprint -->
            <div class="pattern-stat-box">
              <div class="pattern-stat-top">
                <span class="pattern-stat-label">Spatial Footprint</span>
                <span class="pattern-pill info">${group.n_source_videos} Cameras</span>
              </div>
              <div class="pattern-stat-value mono">
                ${group.size} Clips
                <span class="pattern-stat-sub">(${group.pct_of_dataset.toFixed(1)}%)</span>
              </div>
              <div class="pattern-stat-footer">
                <span>8.0s per clip (240f)</span>
                <span>Unsupervised</span>
              </div>
            </div>
          </div>

          <!-- Scientific Methodology Note -->
          <div class="pattern-disclaimer-bar">
            <span>🛡️</span>
            <div>
              <strong>Scientific & Operational Context:</strong> ${escapeHtml(ps.derivation_method || 'Empirical comparison against held-out test split baselines.')}
              <span style="opacity: 0.85;">${escapeHtml(ps.scientific_disclaimer || 'Unsupervised cluster summaries describe empirical statistical distributions and do not infer operational incident types or threat levels.')}</span>
            </div>
          </div>
        </div>
      </section>

      <!-- Main Workspace: Video Player & Review Form -->
      <div class="video-workspace">
        <!-- Video Player Container -->
        <div class="video-container">
          <div class="video-wrapper">
            <video id="representative-video-player" controls preload="metadata" playsinline></video>
          </div>
          <div class="video-bounds-banner">
            <span>Bounds: <strong>${rep.start_sec}s – ${rep.end_sec}s</strong> (Frames ${rep.start_frame}–${rep.end_frame})</span>
            <span>Camera: <strong>${rep.video_id}</strong> (${rep.fps} fps)</span>
          </div>
          <div style="display: flex; gap: 0.5rem; margin-top: 0.25rem;">
            <button class="filter-btn" id="btn-replay-bounds" style="padding: 0.35rem 0.65rem;">
              🔄 Loop Representative Window (${rep.start_sec}s – ${rep.end_sec}s)
            </button>
          </div>
        </div>

        <!-- Reviewer Actions Form -->
        <div class="review-form-card">
          <div class="form-group-title">
            <span>Reviewer Decision</span>
            <span style="font-size: 0.75rem; color: var(--text-muted); font-family: var(--font-mono);">Shortcuts: R, I, F</span>
          </div>

          <!-- Dedicated Confirmation Message -->
          <div id="save-confirmation-msg" style="display: none; padding: 0.5rem 0.75rem; border-radius: var(--radius-sm); font-size: 0.82rem; font-weight: 500; margin-bottom: 0.75rem;"></div>

          <div class="action-options-grid">
            <label class="action-option-label ${rev.action === 'relevant' ? 'selected' : ''}">
              <input type="radio" name="review_action" value="relevant" ${rev.action === 'relevant' ? 'checked' : ''}>
              <span>✅ Relevant</span>
            </label>
            <label class="action-option-label ${rev.action === 'irrelevant' ? 'selected' : ''}">
              <input type="radio" name="review_action" value="irrelevant" ${rev.action === 'irrelevant' ? 'checked' : ''}>
              <span>❌ Irrelevant</span>
            </label>
            <label class="action-option-label ${rev.action === 'flag_followup' ? 'selected' : ''}">
              <input type="radio" name="review_action" value="flag_followup" ${rev.action === 'flag_followup' ? 'checked' : ''}>
              <span>⚠️ Flag for follow-up</span>
            </label>
            <label class="action-option-label ${rev.action === 'rename' ? 'selected' : ''}">
              <input type="radio" name="review_action" value="rename" ${rev.action === 'rename' ? 'checked' : ''}>
              <span>🏷️ Rename</span>
            </label>
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Custom Group Label (used if Rename selected):
            </label>
            <input type="text" id="input-custom-name" class="input-field" placeholder="e.g. Night Patrol, Gate Access, Perimeter Inspection" value="">
          </div>

          <div>
            <label style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); display: block; margin-bottom: 0.35rem;">
              Reviewer Notes / Assessment:
            </label>
            <textarea id="textarea-notes" class="textarea-field" placeholder="Enter notes or operational rationale..."></textarea>
          </div>

          <button id="btn-save-review" class="btn-primary" style="width: 100%;">
            <span>💾 Save Review Decision</span>
          </button>
        </div>
      </div>

      <!-- Broad Group Splitting (if applicable) -->
      ${group.is_broad_group ? `
        <div class="split-box" id="broad-split-section">
          <div class="split-header">
            <span>✂️</span>
            <span>Broad Activity Group Partitioning</span>
          </div>
          <p class="split-desc">
            <strong>Broad group rule:</strong> Any cluster containing > 25.0% of all surveillance segments in the dataset.
            This group accounts for <strong>${group.pct_of_dataset.toFixed(1)}%</strong> (${group.size} segments) of total footage.
            Re-cluster this group into 2–4 coherent sub-patterns using Agglomerative Clustering (Ward linkage).
          </p>
          <div class="split-controls">
            <label style="font-size: 0.85rem; font-weight: 600; color: var(--text-secondary);">Subgroups to Partition into:</label>
            <select id="select-n-subgroups" class="input-field" style="width: 100px;">
              <option value="2" selected>2</option>
              <option value="3">3</option>
              <option value="4">4</option>
            </select>
            <button id="btn-split-group" class="btn-primary" style="background: var(--color-warning); color: #000;">
              <span>✂️ Partition into Subgroups</span>
            </button>
          </div>
          <div id="subgroups-results-container" class="subgroups-grid"></div>
        </div>
      ` : ''}

      <!-- Members Browser Section -->
      <div class="members-card">
        <div class="members-header">
          <div>
            <h3 style="font-size: 1.05rem; font-weight: 600;">📁 Member Clips Browser (${group.size} clips)</h3>
            <p style="font-size: 0.8rem; color: var(--text-secondary);">Click any member clip to seek the video player to its timestamp.</p>
          </div>
          <div style="display: flex; gap: 0.5rem; align-items: center;">
            <input type="text" id="input-member-search" class="input-field" placeholder="Filter by Camera ID..." style="width: 220px;">
          </div>
        </div>
        <div class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Segment ID</th>
                <th>Camera ID</th>
                <th>Time Window</th>
                <th title="Euclidean distance in 512-d visual embedding space between this clip and the cluster centroid">Centroid Distance <span style="font-size: 0.72rem; opacity: 0.7;">ℹ️</span></th>
              </tr>
            </thead>
            <tbody id="members-table-body">
              <tr><td colspan="4" style="text-align: center; color: var(--text-muted); padding: 1.5rem;">Loading member clips...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  // Safely populate text values
  const titleElem = document.getElementById('detail-display-title');
  if (titleElem) titleElem.textContent = group.display_name;

  const customNameInput = document.getElementById('input-custom-name');
  if (customNameInput) customNameInput.value = rev.custom_name || '';

  const notesTextarea = document.getElementById('textarea-notes');
  if (notesTextarea) notesTextarea.value = rev.notes || '';

  // Setup video player
  const videoPlayer = document.getElementById('representative-video-player');
  if (videoPlayer && rep.video_id) {
    videoPlayer.src = `/api/videos/${rep.video_id}/stream`;
    videoPlayer.addEventListener('loadedmetadata', () => {
      videoPlayer.currentTime = rep.start_sec || 0;
    });

    const loopBtn = document.getElementById('btn-replay-bounds');
    if (loopBtn) {
      loopBtn.onclick = () => {
        videoPlayer.currentTime = rep.start_sec || 0;
        videoPlayer.play();
      };
    }
  }

  // Setup radio labels visual active state
  container.querySelectorAll('input[name="review_action"]').forEach((radio) => {
    radio.addEventListener('change', () => {
      container.querySelectorAll('.action-option-label').forEach((lbl) => lbl.classList.remove('selected'));
      radio.closest('.action-option-label').classList.add('selected');
    });
  });

  // Save review button handler
  const saveBtn = document.getElementById('btn-save-review');
  if (saveBtn) {
    saveBtn.addEventListener('click', async () => {
      const checkedRadio = container.querySelector('input[name="review_action"]:checked');
      const action = checkedRadio ? checkedRadio.value : 'relevant';
      const customName = customNameInput ? customNameInput.value.trim() : '';
      const notes = notesTextarea ? notesTextarea.value.trim() : '';

      saveBtn.disabled = true;
      saveBtn.innerHTML = `<span>⏳ Saving...</span>`;

      try {
        const res = await fetch('/api/reviews', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            group_id: group.group_id,
            action: action,
            custom_name: customName || null,
            notes: notes || null,
          }),
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        // Update local group review state
        const savedTimestamp = new Date().toISOString();
        group.review = {
          action: action,
          custom_name: customName || null,
          notes: notes || null,
          timestamp: savedTimestamp,
        };
        if (action === 'rename' && customName) {
          group.display_name = customName;
          if (titleElem) titleElem.textContent = customName;
        }

        // 1. Show dedicated in-card confirmation alert
        const confirmMsg = document.getElementById('save-confirmation-msg');
        if (confirmMsg) {
          confirmMsg.style.display = 'block';
          confirmMsg.style.background = 'rgba(16, 185, 129, 0.15)';
          confirmMsg.style.border = '1px solid var(--color-success)';
          confirmMsg.style.color = 'var(--color-success)';
          confirmMsg.innerHTML = `✅ <strong>Saved:</strong> Marked as <em>${action.replace('_', ' ').toUpperCase()}</em> (${new Date().toLocaleTimeString()})`;
        }

        // 2. Update status pill in detail header immediately
        const detailPill = container.querySelector('.detail-header .status-pill');
        if (detailPill) {
          detailPill.className = `status-pill ${action}`;
          detailPill.textContent = action.replace('_', ' ').toUpperCase();
        }

        // 3. Update button confirmation appearance
        saveBtn.style.background = 'var(--color-success)';
        saveBtn.style.borderColor = 'var(--color-success)';
        saveBtn.style.color = '#fff';
        saveBtn.innerHTML = `<span>✅ Decision Saved!</span>`;

        showToast(`✓ Decision saved for Activity Group ${String(group.group_id).padStart(2, '0')}`, 'success');
        updateHeaderStats();
        renderGroupCards();

        setTimeout(() => {
          if (saveBtn) {
            saveBtn.disabled = false;
            saveBtn.style.background = '';
            saveBtn.style.borderColor = '';
            saveBtn.style.color = '';
            saveBtn.innerHTML = `<span>💾 Save Review Decision</span>`;
          }
        }, 2200);
      } catch (err) {
        showToast(`Failed to save review: ${err.message}`, 'error');
        if (saveBtn) {
          saveBtn.disabled = false;
          saveBtn.innerHTML = `<span>💾 Save Review Decision</span>`;
        }
      }
    });
  }

  // Setup Broad Group Split
  if (group.is_broad_group) {
    setupBroadGroupSplitting(group.group_id);
  }

  // Load and render members
  loadAndRenderMembers(group.group_id);
}

async function setupBroadGroupSplitting(groupId) {
  const splitBtn = document.getElementById('btn-split-group');
  const nSelect = document.getElementById('select-n-subgroups');
  const resultsContainer = document.getElementById('subgroups-results-container');

  // Check if existing subgroups exist in DB
  try {
    const res = await fetch(`/api/groups/${groupId}/subgroups`);
    if (res.ok) {
      const data = await res.json();
      if (data.subgroups && data.subgroups.length > 0) {
        renderSubgroupsList(data.subgroups, resultsContainer);
      }
    }
  } catch (e) {
    // Non-blocking
  }

  if (splitBtn && nSelect) {
    splitBtn.addEventListener('click', async () => {
      const n = parseInt(nSelect.value, 10) || 2;
      splitBtn.disabled = true;
      splitBtn.innerHTML = `<span>⏳ Partitioning...</span>`;

      try {
        const res = await fetch(`/api/groups/${groupId}/split`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ n_subgroups: n }),
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        showToast(`Divided Group ${groupId} into ${n} coherent subgroups`, 'success');
        renderSubgroupsList(data.subgroups, resultsContainer);
      } catch (err) {
        showToast(`Partitioning failed: ${err.message}`, 'error');
      } finally {
        splitBtn.disabled = false;
        splitBtn.innerHTML = `<span>✂️ Partition into Subgroups</span>`;
      }
    });
  }
}

function renderSubgroupsList(subgroups, container) {
  if (!container) return;
  container.innerHTML = '';
  subgroups.forEach((sg, idx) => {
    const rep = sg.representative || {};
    const card = document.createElement('div');
    card.className = 'subgroup-card';
    card.innerHTML = `
      <div class="subgroup-title">Subgroup ${sg.subgroup_id || `${sg.parent_group_id}.${idx + 1}`}</div>
      <div style="font-size: 0.8rem; margin: 0.25rem 0;">Clips: <strong>${sg.size}</strong></div>
      <div style="font-size: 0.75rem; color: var(--text-secondary); font-family: var(--font-mono);">
        Representative: ${rep.segment_id || 'N/A'}<br>
        Time: ${rep.start_sec}s – ${rep.end_sec}s
      </div>
      <button class="filter-btn" style="margin-top: 0.5rem; width: 100%;" id="btn-play-subgroup-${idx}">
        ▶️ Play Representative Clip
      </button>
    `;

    const playBtn = card.querySelector(`#btn-play-subgroup-${idx}`);
    if (playBtn && rep.video_id) {
      playBtn.onclick = () => {
        const videoPlayer = document.getElementById('representative-video-player');
        if (videoPlayer) {
          videoPlayer.src = `/api/videos/${rep.video_id}/stream`;
          videoPlayer.currentTime = rep.start_sec || 0;
          videoPlayer.play();
        }
      };
    }

    container.appendChild(card);
  });
}

async function loadAndRenderMembers(groupId) {
  const tbody = document.getElementById('members-table-body');
  const searchInput = document.getElementById('input-member-search');
  if (!tbody) return;

  try {
    const res = await fetch(`/api/groups/${groupId}/members`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    reviewState.members = data.members || [];
    renderMembersTable(tbody, reviewState.members);

    if (searchInput) {
      searchInput.oninput = (e) => {
        const q = e.target.value.toLowerCase().trim();
        const filtered = reviewState.members.filter((m) =>
          m.video_id.toLowerCase().includes(q) || m.segment_id.toLowerCase().includes(q)
        );
        renderMembersTable(tbody, filtered);
      };
    }
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="5" style="color: var(--color-danger); text-align: center;">Failed to load member clips: ${err.message}</td></tr>`;
  }
}

function renderMembersTable(tbody, members) {
  if (members.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 1rem;">No member clips found.</td></tr>`;
    return;
  }

  tbody.innerHTML = '';
  // Show up to 100 members for performance
  members.slice(0, 100).forEach((m) => {
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    tr.title = 'Click to seek representative video player to this clip';

    tr.innerHTML = `
      <td class="mono" style="color: var(--color-cyan); font-weight: 500;">${m.segment_id}</td>
      <td class="mono">${m.video_id}</td>
      <td class="mono">${m.start_sec}s – ${m.end_sec}s</td>
      <td class="mono">${m.distance_to_centroid.toFixed(4)}</td>
    `;

    tr.addEventListener('click', () => {
      const videoPlayer = document.getElementById('representative-video-player');
      if (videoPlayer) {
        videoPlayer.src = `/api/videos/${m.video_id}/stream`;
        videoPlayer.currentTime = m.start_sec || 0;
        videoPlayer.play();
        showToast(`Playing ${m.segment_id} (${m.start_sec}s – ${m.end_sec}s)`, 'info', 2000);
      }
    });

    tbody.appendChild(tr);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Keyboard Shortcuts Dispatcher for Review Tab
// ─────────────────────────────────────────────────────────────────────────────

export function handleReviewKeyboardShortcut(e) {
  const key = e.key.toUpperCase();
  const currentIdx = reviewState.groups.findIndex((g) => g.group_id === reviewState.selectedGroupId);
  if (currentIdx === -1 && reviewState.groups.length > 0) return;

  if (key === 'J') {
    // Next group
    e.preventDefault();
    const nextIdx = (currentIdx + 1) % reviewState.groups.length;
    reviewState.selectedGroupId = reviewState.groups[nextIdx].group_id;
    renderGroupCards();
    renderDetailWorkspace();
    showToast(`Selected Activity Group ${String(reviewState.selectedGroupId).padStart(2, '0')}`, 'info', 1000);
  } else if (key === 'K') {
    // Previous group
    e.preventDefault();
    const prevIdx = (currentIdx - 1 + reviewState.groups.length) % reviewState.groups.length;
    reviewState.selectedGroupId = reviewState.groups[prevIdx].group_id;
    renderGroupCards();
    renderDetailWorkspace();
    showToast(`Selected Activity Group ${String(reviewState.selectedGroupId).padStart(2, '0')}`, 'info', 1000);
  } else if (key === 'R') {
    // Relevant shortcut
    e.preventDefault();
    triggerQuickAction('relevant');
  } else if (key === 'I') {
    // Irrelevant shortcut
    e.preventDefault();
    triggerQuickAction('irrelevant');
  } else if (key === 'F') {
    // Flag for follow-up shortcut
    e.preventDefault();
    triggerQuickAction('flag_followup');
  }
}

async function triggerQuickAction(actionName) {
  const group = reviewState.groups.find((g) => g.group_id === reviewState.selectedGroupId);
  if (!group) return;

  // Snapshot previous state to enable full 5 s undo restoration
  const prevSnapshot = {
    action: (group.review && group.review.action) || 'unreviewed',
    custom_name: (group.review && group.review.custom_name) || '',
    notes: (group.review && group.review.notes) || '',
    display_name: group.display_name,
  };

  const radio = document.querySelector(`input[name="review_action"][value="${actionName}"]`);
  if (radio) {
    radio.checked = true;
    document.querySelectorAll('.action-option-label').forEach((lbl) => lbl.classList.remove('selected'));
    radio.closest('.action-option-label').classList.add('selected');
  }

  const actionLabelsMap = {
    relevant: 'Relevant',
    irrelevant: 'Irrelevant',
    flag_followup: 'Flag for follow-up',
  };

  try {
    const res = await fetch('/api/reviews', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        group_id: group.group_id,
        action: actionName,
        custom_name: prevSnapshot.custom_name || null,
        notes: prevSnapshot.notes || null,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    group.review = {
      action: actionName,
      custom_name: prevSnapshot.custom_name || null,
      notes: prevSnapshot.notes || null,
      timestamp: new Date().toISOString(),
    };

    updateHeaderStats();
    renderGroupCards();
    await renderDetailWorkspace();

    showToast(
      `Group ${String(group.group_id).padStart(2, '0')} marked as ${actionLabelsMap[actionName] || actionName}`,
      'info',
      5000,
      {
        label: 'Undo',
        onClick: async () => {
          try {
            await fetch('/api/reviews', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                group_id: group.group_id,
                action: prevSnapshot.action,
                custom_name: prevSnapshot.custom_name || null,
                notes: prevSnapshot.notes || null,
              }),
            });
            group.review = {
              action: prevSnapshot.action,
              custom_name: prevSnapshot.custom_name || null,
              notes: prevSnapshot.notes || null,
              timestamp: new Date().toISOString(),
            };
            group.display_name = prevSnapshot.display_name;
            updateHeaderStats();
            renderGroupCards();
            await renderDetailWorkspace();
            showToast(`Restored Group ${String(group.group_id).padStart(2, '0')} previous decision`, 'info', 3000);
          } catch (err) {
            showToast(`Undo failed: ${err.message}`, 'error');
          }
        },
      }
    );
  } catch (err) {
    showToast(`Quick action failed: ${err.message}`, 'error');
  }
}

