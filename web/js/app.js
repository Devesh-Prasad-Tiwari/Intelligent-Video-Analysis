/**
 * web/js/app.js
 * =============
 * Core Application Shell, Hash Router, Theme Manager, and Toast System.
 */

import { renderReviewPage, handleReviewKeyboardShortcut } from './pages/review.js';
import { renderMetricsPage } from './pages/metrics.js';
import { renderUmapPage } from './pages/umap.js';
import { renderUploadPage } from './pages/upload.js';
import { renderLivePage, cleanupLivePage } from './pages/live.js';

// Application State
const state = {
  currentRoute: 'review',
  theme: localStorage.getItem('sih26187_theme') || 'dark',
  apiHealthy: false,
};

// ─────────────────────────────────────────────────────────────────────────────
// Toast Notification System (Safe with textContent)
// ─────────────────────────────────────────────────────────────────────────────

export function showToast(message, type = 'info', durationMs = 4000, action = null) {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;

  const msgSpan = document.createElement('span');
  msgSpan.className = 'toast-message';
  msgSpan.textContent = message; // Safe against XSS

  toast.appendChild(msgSpan);

  if (action && action.label && action.onClick) {
    const actionBtn = document.createElement('button');
    actionBtn.className = 'btn-icon';
    actionBtn.style.padding = '0.2rem 0.6rem';
    actionBtn.style.fontSize = '0.78rem';
    actionBtn.style.fontWeight = 'bold';
    actionBtn.style.color = 'var(--color-cyan)';
    actionBtn.style.border = '1px solid var(--color-cyan)';
    actionBtn.style.borderRadius = 'var(--radius-xs)';
    actionBtn.style.marginLeft = '0.5rem';
    actionBtn.style.cursor = 'pointer';
    actionBtn.textContent = action.label;
    actionBtn.onclick = (ev) => {
      ev.stopPropagation();
      action.onClick();
      dismissToast(toast);
    };
    toast.appendChild(actionBtn);
  }

  const closeBtn = document.createElement('button');
  closeBtn.className = 'toast-close';
  closeBtn.innerHTML = '&times;';
  closeBtn.setAttribute('aria-label', 'Close toast');
  closeBtn.onclick = () => dismissToast(toast);

  toast.appendChild(closeBtn);
  container.appendChild(toast);

  if (durationMs > 0) {
    setTimeout(() => dismissToast(toast), durationMs);
  }
}

function dismissToast(toast) {
  if (!toast || !toast.parentNode) return;
  toast.style.opacity = '0';
  toast.style.transform = 'translateX(100%)';
  toast.style.transition = 'all 0.2s ease-in';
  setTimeout(() => {
    if (toast.parentNode) toast.parentNode.removeChild(toast);
  }, 200);
}

// ─────────────────────────────────────────────────────────────────────────────
// Theme Management
// ─────────────────────────────────────────────────────────────────────────────

function initTheme() {
  const root = document.documentElement;
  const themeToggleBtn = document.getElementById('btn-theme-toggle');
  const themeIcon = document.getElementById('theme-icon');

  function applyTheme(t) {
    root.setAttribute('data-theme', t);
    localStorage.setItem('sih26187_theme', t);
    state.theme = t;
    if (themeIcon) {
      themeIcon.textContent = t === 'dark' ? '🌙' : '☀️';
    }
  }

  applyTheme(state.theme);

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener('click', () => {
      const nextTheme = state.theme === 'dark' ? 'light' : 'dark';
      applyTheme(nextTheme);
      showToast(`Switched to ${nextTheme} theme`, 'info', 2000);
      handleRoute();
    });
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// System Health Poller
// ─────────────────────────────────────────────────────────────────────────────

async function checkSystemHealth() {
  const dot = document.getElementById('system-status-dot');
  const text = document.getElementById('system-status-text');

  try {
    const res = await fetch('/api/health');
    if (res.ok) {
      const data = await res.json();
      state.apiHealthy = true;
      if (dot) {
        dot.className = 'status-dot';
      }
      if (text) {
        text.textContent = `Online (${data.model || 'v1e'})`;
      }
    } else {
      throw new Error(`HTTP ${res.status}`);
    }
  } catch (err) {
    state.apiHealthy = false;
    if (dot) {
      dot.className = 'status-dot error';
    }
    if (text) {
      text.textContent = 'Backend Offline';
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Hash Router & View Controller
// ─────────────────────────────────────────────────────────────────────────────

function updateNoticeBanner(route) {
  const container = document.getElementById('notice-container');
  if (!container) return;

  if (route === 'live' || route === 'upload') {
    container.innerHTML = `
      <div class="notice-banner warning">
        <span>🛡️</span>
        <div>
          <strong>Operational Notice:</strong> Motion alerts mean unusually high motion compared with this camera's recent baseline. They are not validated detections of incidents.
        </div>
      </div>
    `;
  } else if (route === 'metrics') {
    container.innerHTML = `
      <div class="notice-banner warning">
        <span>🛡️</span>
        <div>
          <strong>Scientific Notice:</strong> Observed event recall is not distinguishable from random alerts at the same rate; this feature is a recording/triage aid, not a validated detector.
        </div>
      </div>
    `;
  } else {
    container.innerHTML = '';
  }
}

function handleRoute() {
  let hash = window.location.hash.replace('#', '').trim().toLowerCase();
  if (!hash) {
    hash = 'review'; // Default landing page for Step 1
    window.location.hash = '#review';
  }

  state.currentRoute = hash;

  // Update nav tabs
  document.querySelectorAll('.nav-tab').forEach((tab) => {
    if (tab.getAttribute('data-tab') === hash) {
      tab.classList.add('active');
    } else {
      tab.classList.remove('active');
    }
  });

  // Update Notice
  updateNoticeBanner(hash);

  // Render view
  const appContainer = document.getElementById('app-container');
  if (!appContainer) return;

  if (hash !== 'live') {
    cleanupLivePage();
  }

  if (hash === 'review') {
    renderReviewPage(appContainer);
  } else if (hash === 'metrics') {
    renderMetricsPage(appContainer);
  } else if (hash === 'umap') {
    renderUmapPage(appContainer);
  } else if (hash === 'upload') {
    renderUploadPage(appContainer);
  } else if (hash === 'live') {
    renderLivePage(appContainer);
  } else {
    // Placeholder for pages to be built in subsequent steps
    renderPlaceholder(appContainer, hash);
  }
}

function renderPlaceholder(container, page) {
  const titles = {
    metrics: '📊 System Metrics & Scientific Validation',
    umap: '🗺️ UMAP 2D Feature Map',
    upload: '🚀 Upload & Video Analysis',
    live: '📹 Motion-Triggered Clip Recorder',
  };
  const title = titles[page] || page;

  container.innerHTML = `
    <div class="detail-card" style="text-align: center; padding: 4rem 2rem;">
      <h2 style="font-size: 1.5rem; margin-bottom: 0.75rem;">${title}</h2>
      <p style="color: var(--text-secondary); max-width: 600px; margin: 0 auto 1.5rem auto;">
        This page module is scheduled for implementation in the next build stage.
        The current build is showcasing <strong>Step 1: Groups Review</strong>.
      </p>
      <a href="#review" class="btn-primary" style="display: inline-flex;">
        <span>📁 Return to Groups Review</span>
      </a>
    </div>
  `;
}

// ─────────────────────────────────────────────────────────────────────────────
// Keyboard Shortcuts Modal & Global Dispatcher
// ─────────────────────────────────────────────────────────────────────────────

function initKeyboardShortcuts() {
  const modal = document.getElementById('shortcuts-modal');
  const openBtn = document.getElementById('btn-shortcuts-help');
  const closeBtn = document.getElementById('btn-close-shortcuts');

  function openModal() {
    if (modal) modal.style.display = 'flex';
  }

  function closeModal() {
    if (modal) modal.style.display = 'none';
  }

  if (openBtn) openBtn.addEventListener('click', openModal);
  if (closeBtn) closeBtn.addEventListener('click', closeModal);

  if (modal) {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });
  }

  window.addEventListener('keydown', (e) => {
    const target = e.target;
    // Shortcuts must be disabled when focus is in an input, textarea, select or contenteditable element
    const isInput =
      target.tagName === 'INPUT' ||
      target.tagName === 'TEXTAREA' ||
      target.tagName === 'SELECT' ||
      target.isContentEditable;

    // Shortcuts must be disabled when a modal is open
    const isModalOpen = Boolean(
      (modal && modal.style.display === 'flex') ||
      document.querySelector('.modal-backdrop:not([style*="display: none"])')
    );

    if (e.key === 'Escape') {
      closeModal();
      return;
    }

    // Block all shortcuts J/K/R/I/F/? if in input/select or if modal is open
    if (isInput || isModalOpen) {
      return;
    }

    if (e.key === '?' || (e.shiftKey && e.key === '/')) {
      e.preventDefault();
      openModal();
      return;
    }

    if (state.currentRoute === 'review') {
      handleReviewKeyboardShortcut(e);
    }
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Initialization
// ─────────────────────────────────────────────────────────────────────────────

window.addEventListener('DOMContentLoaded', () => {
  initTheme();
  initKeyboardShortcuts();
  checkSystemHealth();
  setInterval(checkSystemHealth, 10000);

  window.addEventListener('hashchange', handleRoute);
  handleRoute();
});

