/**
 * web/js/pages/metrics.js
 * =======================
 * Scientific Metrics & Evaluation Dashboard for models/v1e.
 *
 * Requirements:
 * - Read /api/metrics
 * - Purity, ARI, review-reduction KPI cards with 95% bootstrap CIs and 10-seed std
 * - Anomaly-only separation numbers clearly distinguished from full test
 * - Matched-k benchmark table (k = 5, 10, 20, 30) with Baseline, Random, Headline (v1e), Ablation (v1)
 * - Confusion matrix heatmap (5 rows ground-truth x 10 cols clusters) using offline Plotly
 * - Ground-truth labels appear ONLY on this page
 * - Motion-triggered clip recorder pilot evaluation section (4f/4g numbers, Poisson random control)
 * - Prominent notice: "Observed event recall is not distinguishable from random alerts..."
 * - Broad group computation rule (> 25% of all segments)
 * - Model limitations list
 */

import { showToast } from '../app.js';

export async function renderMetricsPage(container) {
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">📊 System Metrics & Scientific Validation</h1>
        <p class="page-caption">
          Comprehensive benchmark evaluation of <strong>models/v1e</strong> against random controls,
          matched-k configurations, bootstrap confidence intervals, and empirical pilot evaluations.
        </p>
      </div>
      <div id="metrics-status-badge" class="status-indicator">
        Loading evaluation metrics...
      </div>
    </div>

    <div class="metrics-container" id="metrics-content-container">
      <div class="skeleton" style="height: 120px; border-radius: var(--radius-md);"></div>
      <div class="skeleton" style="height: 350px; border-radius: var(--radius-md);"></div>
      <div class="skeleton" style="height: 400px; border-radius: var(--radius-md);"></div>
    </div>
  `;

  await loadMetricsData();
}

async function loadMetricsData() {
  const container = document.getElementById('metrics-content-container');
  const statusBadge = document.getElementById('metrics-status-badge');

  try {
    const res = await fetch('/api/metrics');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (statusBadge) {
      statusBadge.innerHTML = `
        <span class="status-dot"></span>
        <span>Headline Model: <strong>v1e (k=10)</strong></span>
      `;
    }

    renderMetricsDashboard(container, data);
  } catch (err) {
    if (statusBadge) {
      statusBadge.innerHTML = `<span class="status-dot error"></span><span>Error loading metrics</span>`;
    }
    if (container) {
      container.innerHTML = `
        <div class="detail-card" style="text-align: center; color: var(--color-danger); padding: 3rem;">
          <h3>Failed to load scientific metrics</h3>
          <p style="color: var(--text-secondary); margin: 0.5rem 0 1.5rem 0;">${err.message}</p>
          <button class="btn-primary" onclick="location.reload()" style="display: inline-flex;">
            <span>🔄 Retry</span>
          </button>
        </div>
      `;
    }
    showToast(`Metrics load failed: ${err.message}`, 'error');
  }
}

function renderMetricsDashboard(container, data) {
  if (!container) return;

  const perf = data.performance || {};
  const matchedK = data.matched_k_table || [];
  const cm = data.confusion_matrix || {};
  const perClass = data.per_class_stats || {};
  const pilot = data.motion_triggered_clip_recorder_pilot || {};
  const stage4f = pilot.stage4f_details || {};
  const stage4g = pilot.stage4g_details || {};
  const latency = stage4f.step4_latency || {};
  const limitations = data.limitations || [];
  const ablation = data.ablation_v1_cw05 || {};

  container.innerHTML = `
    <!-- Section 1: Primary KPI Summary Cards -->
    <section>
      <div class="section-title">
        <span>📈</span>
        <span>Headline Performance KPIs (models/v1e, k=10)</span>
      </div>
      <div class="kpi-summary-grid">
        <!-- Test ARI Comparison Card (k=10) -->
        <div class="kpi-card featured">
          <div class="kpi-title">Test ARI Comparison (k=10)</div>
          <div style="display: flex; align-items: baseline; justify-content: space-between; margin-top: 0.2rem;">
            <div>
              <span style="font-size: 0.72rem; color: var(--color-cyan); font-weight: 600; text-transform: uppercase;">Headline (v1e)</span>
              <div class="kpi-num cyan">${perf.test_ari.toFixed(4)}</div>
              <div class="kpi-ci">95% CI: [${perf.test_ari_95ci ? perf.test_ari_95ci[0].toFixed(4) : '0.1464'}, ${perf.test_ari_95ci ? perf.test_ari_95ci[1].toFixed(4) : '0.3161'}]</div>
            </div>
            <div style="text-align: right;">
              <span style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600; text-transform: uppercase;">Motion Baseline</span>
              <div class="mono" style="font-size: 1.15rem; color: var(--text-secondary); font-weight: 700;">${perf.baseline_k10_ari !== undefined ? perf.baseline_k10_ari.toFixed(4) : '0.0191'}</div>
              <div class="kpi-ci">CI: [0.0193, 0.0591]</div>
            </div>
          </div>
          <div class="kpi-subtext" style="border-top: 1px solid var(--border-subtle); padding-top: 0.4rem; margin-top: 0.4rem; font-size: 0.76rem; line-height: 1.4;">
            <div><strong>v1e 10-Seed Stability:</strong> <span class="mono">${perf.kmeans_10seeds_ari || '0.1808 ± 0.0246'}</span></div>
            <div style="margin-top: 0.2rem; color: var(--text-secondary);"><strong>Random Reference:</strong> <span class="mono">${perf.random_k10_ari !== undefined ? perf.random_k10_ari.toFixed(4) : '-0.0001'}</span> (95% CI [-0.0050, 0.0180])</div>
          </div>
        </div>

        <!-- Test Purity Comparison Card (k=10) -->
        <div class="kpi-card featured">
          <div class="kpi-title">Test Purity Comparison (k=10)</div>
          <div style="display: flex; align-items: baseline; justify-content: space-between; margin-top: 0.2rem;">
            <div>
              <span style="font-size: 0.72rem; color: var(--color-cyan); font-weight: 600; text-transform: uppercase;">Headline (v1e)</span>
              <div class="kpi-num cyan">${(perf.test_purity * 100).toFixed(1)}%</div>
              <div class="kpi-ci">95% CI: [${perf.test_purity_95ci ? (perf.test_purity_95ci[0] * 100).toFixed(1) : '50.6'}%, ${perf.test_purity_95ci ? (perf.test_purity_95ci[1] * 100).toFixed(1) : '67.6'}%]</div>
            </div>
            <div style="text-align: right;">
              <span style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600; text-transform: uppercase;">Motion Baseline</span>
              <div class="mono" style="font-size: 1.15rem; color: var(--text-secondary); font-weight: 700;">${perf.baseline_k10_purity !== undefined ? (perf.baseline_k10_purity * 100).toFixed(1) : '31.9'}%</div>
              <div class="kpi-ci">CI: [28.4%, 42.3%]</div>
            </div>
          </div>
          <div class="kpi-subtext" style="border-top: 1px solid var(--border-subtle); padding-top: 0.4rem; margin-top: 0.4rem; font-size: 0.76rem; line-height: 1.4;">
            <div><strong>v1e 10-Seed Stability:</strong> <span class="mono">${perf.kmeans_10seeds_purity || '0.5357 ± 0.0289'}</span> (${(0.5357 * 100).toFixed(1)}% ± 2.9%)</div>
            <div style="margin-top: 0.2rem; color: var(--text-secondary);"><strong>Random Reference:</strong> <span class="mono">${perf.random_k10_purity !== undefined ? (perf.random_k10_purity * 100).toFixed(1) : '26.9'}%</span> (95% CI [25.1%, 37.4%]) | <strong>Majority:</strong> 23.1%</div>
          </div>
        </div>

        <!-- Review Reduction Card -->
        <div class="kpi-card">
          <div class="kpi-title">Review Workload Reduction</div>
          <div class="kpi-num success">${perf.review_reduction_pct.toFixed(2)}%</div>
          <div class="kpi-ci">Triage: 605 clips → 10 centroid-nearest representatives</div>
          <div class="kpi-subtext">Review reduction is the share of clips not opened first, not a claim that groups are homogeneous.</div>
        </div>

        <!-- Largest Group Share Card (Beside Review Reduction) -->
        <div class="kpi-card">
          <div class="kpi-title">Largest Group Share</div>
          <div class="kpi-num" style="color: var(--color-cyan);">${perf.largest_group_share_pct !== undefined ? perf.largest_group_share_pct.toFixed(1) : '15.9'}%</div>
          <div class="kpi-ci">Group ${String(perf.largest_group_id !== undefined ? perf.largest_group_id : 8).padStart(2, '0')}: ${perf.largest_group_clips || 96} clips of ${perf.total_segments || 605} total</div>
          <div class="kpi-subtext">Broad group rule is &gt;25.0% of segments; currently ${perf.broad_groups_count !== undefined ? perf.broad_groups_count : 0} groups exceed this threshold (balanced clustering).</div>
        </div>

        <!-- Anomaly-Only Separation Card -->
        <div class="kpi-card">
          <div class="kpi-title">Anomaly-Only Separation</div>
          <div class="kpi-num" style="font-size: 1.6rem;">
            ${(perf.anomaly_only_purity * 100).toFixed(1)}% <span style="font-size: 0.82rem; color: var(--text-muted); font-weight: normal;">Pur</span> / ${perf.anomaly_only_ari.toFixed(3)} <span style="font-size: 0.82rem; color: var(--text-muted); font-weight: normal;">ARI</span>
          </div>
          <div class="kpi-ci">Evaluation-subset benchmark: Normal baseline excluded</div>
          <div class="kpi-subtext">Evaluates cluster structure across ${perf.anomaly_only_n_segments || 494} anomalous segments (${perf.anomaly_only_n_clusters || 9} clusters). This is an evaluation-subset metric, not a validated anomaly detector.</div>
        </div>
      </div>
    </section>

    <!-- Section 2: Matched-k Benchmark Table -->
    <section class="detail-card">
      <div class="section-title">
        <span>📋</span>
        <span>Matched-k Benchmark Comparison (k = 5, 10, 20, 30)</span>
      </div>
      <p style="font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 1rem;">
        Rigorous comparison of the deployed headline model (<code>models/v1e</code>) against random baselines and the optical flow ablation (<code>v1</code>).
        Baseline majority-class purity on the test split is <strong>23.14%</strong> (Arrest: 140 / 605 segments, ARI 0.0000).
      </p>

      <div class="table-wrapper">
        <table class="data-table">
          <thead>
            <tr>
              <th>k</th>
              <th>Pipeline / Method</th>
              <th>Role</th>
              <th>Test Purity</th>
              <th>Test ARI</th>
              <th>Review Reduction</th>
            </tr>
          </thead>
          <tbody>
            ${matchedK
              .map((row) => {
                const isHeadlineK10 = row.k === 10 && row.Role.includes('Headline');
                const rowClass = isHeadlineK10 ? 'table-highlight-row' : '';
                return `
                <tr class="${rowClass}">
                  <td class="mono" style="font-weight: 700;">k=${row.k}</td>
                  <td>${row.Method}</td>
                  <td><span class="status-pill ${isHeadlineK10 ? 'relevant' : 'irrelevant'}" style="font-size: 0.72rem;">${row.Role}</span></td>
                  <td class="mono" style="color: ${isHeadlineK10 ? 'var(--color-cyan)' : 'inherit'}; font-weight: ${isHeadlineK10 ? '700' : 'normal'};">${row['Test Purity']}</td>
                  <td class="mono" style="color: ${isHeadlineK10 ? 'var(--color-cyan)' : 'inherit'}; font-weight: ${isHeadlineK10 ? '700' : 'normal'};">${row['Test ARI']}</td>
                  <td class="mono">${row['Review Reduction']}</td>
                </tr>
              `;
              })
              .join('')}
          </tbody>
        </table>
      </div>

      <div class="callout-box" style="margin-top: 1rem;">
        <strong>Ablation Finding (Optical Flow v1 vs Embeddings v1e):</strong>
        Combined features (CLIP + Farneback optical flow) achieve Test Purity 0.5587 and ARI 0.2126 at k=10.
        However, the paired bootstrap difference 95% CI for purity is <code>[-0.0578, +0.0700]</code> and for ARI is <code>[-0.0521, +0.1177]</code>.
        Because both intervals span zero, optical flow does not provide a statistically significant improvement while adding ~0.85s of computational latency per window.
        Consequently, <code>models/v1e</code> is the deployed headline model.
      </div>
    </section>

    <!-- Section 3: Confusion Matrix Heatmap (Plotly) -->
    <section class="detail-card">
      <div class="section-title">
        <span>🗺️</span>
        <span>Ground-Truth Confusion Matrix (5 Classes × 10 Discovered Clusters)</span>
      </div>
      <p style="font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 0.5rem;">
        Interactive distribution of 605 test video segments across unsupervised activity clusters.
        <span style="color: var(--color-warning); font-weight: 600;">Ground-truth incident labels appear ONLY on this verification page.</span>
      </p>

      <div id="confusion-matrix-plot" style="width: 100%; height: 420px;"></div>

      <!-- Per-Class Recall Breakdown Table -->
      <div style="margin-top: 1.5rem;">
        <h4 style="font-size: 0.95rem; font-weight: 600; margin-bottom: 0.5rem; color: var(--text-primary);">Per-Class Modal Assignment & Recall</h4>
        <div class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Ground-Truth Class</th>
                <th>Total Test Segments</th>
                <th>Top Clustered Group</th>
                <th>Modal Segment Count</th>
                <th>Class Recall</th>
              </tr>
            </thead>
            <tbody>
              ${Object.entries(perClass)
                .map(([cls, info]) => {
                  return `
                  <tr>
                    <td style="font-weight: 600;">${cls}</td>
                    <td class="mono">${info.total_segments}</td>
                    <td class="mono" style="color: var(--color-cyan);">Group ${String(info.top_cluster).padStart(2, '0')}</td>
                    <td class="mono">${info.top_cluster_count}</td>
                    <td class="mono" style="font-weight: 600;">${(info.recall * 100).toFixed(1)}%</td>
                  </tr>
                `;
                })
                .join('')}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Section 4: Motion-Triggered Clip Recorder Pilot Evaluation (Stages 4f / 4g) -->
    <section class="detail-card">
      <div class="section-title">
        <span>📹</span>
        <span>Motion-Triggered Clip Recorder — Empirical Pilot Evaluation</span>
      </div>

      <div class="notice-banner warning" style="margin-bottom: 1.25rem;">
        <span>⚠️</span>
        <div>
          <strong>Operational Distinction:</strong> Motion alerts mean unusually high motion compared with this camera's recent baseline.
          Observed event recall is not distinguishable from random alerts at the same rate; this feature is a recording/triage aid, not a validated detector.
        </div>
      </div>

      <div class="pilot-metrics-grid">
        <!-- Event Recall vs Poisson Control -->
        <div class="pilot-card">
          <div class="label">Event Recall vs Control</div>
          <div class="val">${pilot.event_recall_observed || '14.3%'}</div>
          <div class="sub">
            Random Poisson Control: <strong>${pilot.random_control_recall || '5.7% (95% CI [0.0%, 19.0%])'}</strong>.
            The observed recall (3/21 events) is fully within the 95% random alert interval.
          </div>
        </div>

        <!-- Inside vs Outside Rate Ratio -->
        <div class="pilot-card">
          <div class="label">Inside vs Outside Rate</div>
          <div class="val">${pilot.rate_ratio || '2.69x'}</div>
          <div class="sub">
            Inside events: <strong>${pilot.inside_events_rate || '13.14 / hr'}</strong><br>
            Outside events: <strong>${pilot.outside_events_rate || '4.88 / hr'}</strong> (95% CI [0.0, 14.74])
          </div>
        </div>

        <!-- Pooled False Alert Rate -->
        <div class="pilot-card">
          <div class="label">Pooled False-Alert Rate</div>
          <div class="val" style="font-size: 1.35rem;">${stage4g.question3_pooled_false_alert_rate?.test_pool_34_videos?.rate_per_active_hour || '11.04'} / hr</div>
          <div class="sub">
            95% CI: <strong>[${stage4g.question3_pooled_false_alert_rate?.test_pool_34_videos?.rate_ci ? stage4g.question3_pooled_false_alert_rate.test_pool_34_videos.rate_ci.join(', ') : '2.12, 20.67'}]</strong> across 34 held-out test videos (5 false alerts over 0.453 active hours).
          </div>
        </div>

        <!-- Live Latency Benchmark -->
        <div class="pilot-card">
          <div class="label">Live Pipeline Latency</div>
          <div class="val">${latency.median_total_sec ? latency.median_total_sec.toFixed(2) : '0.88'} s</div>
          <div class="sub">
            Per 8s window: <strong>${latency.median_decode_sec ? latency.median_decode_sec.toFixed(2) : '0.22'}s</strong> decode +
            <strong>${latency.median_clip_sec ? latency.median_clip_sec.toFixed(2) : '0.64'}s</strong> CLIP +
            <strong>&lt;1ms</strong> assign.
          </div>
        </div>
      </div>

      <div class="callout-box" style="margin-top: 1rem;">
        <strong>Detection Rule Specification:</strong>
        Window size = 8 s, rolling baseline = 10 minutes, warm-up period = 2 minutes (no alerts during warm-up),
        trigger condition = motion energy z-score above <strong>z = 3.0</strong> for 2 consecutive windows, cooldown = 60 s.
        The threshold z=3.0 was selected on 35 training Normal videos to cap false alerts at ≤ 2 / hr.
      </div>
    </section>

    <!-- Section 5: Scientific Limitations & Operational Caveats -->
    <section class="detail-card">
      <div class="section-title">
        <span>⚠️</span>
        <span>Scientific Limitations & Operational Boundaries</span>
      </div>

      <div class="limitations-list">
        ${limitations
          .map(
            (item) => `
          <div class="limitation-item">
            <span class="bullet">▶</span>
            <span>${item}</span>
          </div>
        `
          )
          .join('')}
      </div>
    </section>
  `;

  // Render Confusion Matrix Heatmap via Plotly
  renderPlotlyConfusionMatrix(cm);
}

function renderPlotlyConfusionMatrix(cmData) {
  const plotElem = document.getElementById('confusion-matrix-plot');
  if (!plotElem) return;

  if (!window.Plotly) {
    plotElem.innerHTML = `
      <div style="display: flex; align-items: center; justify-content: center; height: 100%; color: var(--color-warning);">
        Plotly.js library loading... Please refresh.
      </div>
    `;
    return;
  }

  // Row classes in fixed canonical order
  const classes = ['Normal', 'Abuse', 'Arrest', 'Arson', 'Assault'];
  // Columns: Group 00 to Group 09
  const groups = [
    'Group 00',
    'Group 01',
    'Group 02',
    'Group 03',
    'Group 04',
    'Group 05',
    'Group 06',
    'Group 07',
    'Group 08',
    'Group 09',
  ];

  // Construct 2D array z [rows: classes, cols: groups]
  const zValues = [];
  const textValues = [];

  classes.forEach((cls) => {
    const rowZ = [];
    const rowText = [];
    groups.forEach((grp) => {
      const count = (cmData[grp] && cmData[grp][cls]) || 0;
      rowZ.push(count);
      rowText.push(count > 0 ? String(count) : '');
    });
    zValues.push(rowZ);
    textValues.push(rowText);
  });

  const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
  const textColor = isDark ? '#e2e8f0' : '#1e293b';
  const gridColor = isDark ? 'rgba(255, 255, 255, 0.08)' : 'rgba(0, 0, 0, 0.08)';

  const trace = {
    z: zValues,
    x: groups.map((g) => g.replace('Group ', 'Grp ')),
    y: classes,
    type: 'heatmap',
    hoverongaps: false,
    colorscale: [
      [0.0, isDark ? '#0f172a' : '#f8fafc'],
      [0.15, isDark ? '#1e293b' : '#e2e8f0'],
      [0.35, '#0284c7'],
      [0.65, '#06b6d4'],
      [1.0, '#38bdf8'],
    ],
    showscale: true,
    colorbar: {
      title: { text: 'Segments', side: 'right', font: { color: textColor, size: 11 } },
      tickfont: { color: textColor, size: 10 },
      len: 0.9,
    },
    text: textValues,
    texttemplate: '%{text}',
    textfont: {
      color: textColor,
      size: 11,
      family: 'monospace',
    },
    hovertemplate:
      '<b>%{y}</b> in <b>%{x}</b><br>Segments: %{z}<extra></extra>',
  };

  const layout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    margin: { t: 30, r: 40, b: 60, l: 80 },
    font: {
      color: textColor,
      family: 'system-ui, -apple-system, sans-serif',
    },
    xaxis: {
      title: { text: 'Discovered Activity Group (Cluster ID)', font: { size: 12, color: textColor } },
      tickfont: { size: 11, color: textColor },
      gridcolor: gridColor,
      zeroline: false,
    },
    yaxis: {
      title: { text: 'Ground-Truth Incident Label', font: { size: 12, color: textColor } },
      tickfont: { size: 11, color: textColor },
      gridcolor: gridColor,
      autorange: 'reversed', // Normal on top
      zeroline: false,
    },
    autosize: true,
  };

  const config = {
    responsive: true,
    displayModeBar: false,
  };

  window.Plotly.newPlot(plotElem, [trace], layout, config);
}

