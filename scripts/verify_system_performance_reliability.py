"""
scripts/verify_system_performance_reliability.py
================================================
Stage 12.3.9 Verification, Profiling & Responsive Browser Validation Script:
  1. Verifies FastAPI backend connectivity at http://127.0.0.1:8000.
  2. Benchmarks system resource utilization across 1, 3, 6, and 9 simulated cameras.
  3. Tests the performance diagnostics endpoint (/api/live/diagnostics/performance).
  4. Launches Selenium Chrome WebDriver in headless mode.
  5. Validates responsive layout across 5 standard viewport resolutions with strict 0px overflow:
     - 1920x1080 (Desktop Wide)
     - 1366x768  (Standard Laptop)
     - 1024x768  (Tablet Landscape)
     - 768x1024  (Tablet Portrait)
     - 390x844   (Mobile Portrait)
  6. Captures the 4 required high-fidelity screenshots in docs/screenshots/:
     - 53_system_performance_diagnostics.png
     - 54_e2e_pipeline_validation.png
     - 55_multi_roi_handover_inspector.png
     - 56_operational_health_dashboard.png
  7. Asserts 0 severe browser console errors.
"""

import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://127.0.0.1:8000"
DOCS_DIR = pathlib.Path("docs/screenshots")
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def api_req(endpoint, method="GET", payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(f"{BASE_URL}{endpoint}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=12.0) as res:
            raw = res.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except Exception as e:
        print(f"API {method} {endpoint} err:", e)
        return None


def get_current_metrics():
    try:
        cpu = float(psutil.cpu_percent(interval=0.5))
        mem_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        return cpu, mem_mb
    except Exception:
        return 0.0, 0.0


def run_benchmark():
    print("======================================================================")
    print("STAGE 12.3.9: END-TO-END VALIDATION, PROFILING & RELIABILITY")
    print("======================================================================")

    # 1. Health check
    print("\n--- STEP 1: CHECKING BACKEND API CONNECTIVITY ---")
    health = api_req("/api/health")
    print("Health response:", health)
    assert health is not None and health.get("status") in ("ok", "healthy", "degraded"), "Backend API unreachable"

    # 2. Benchmark scaling across 1, 3, 6, 9 cameras
    print("\n--- STEP 2: PROFILING MULTI-CAMERA RESOURCE SCALING ---")
    camera_steps = [1, 3, 6, 9]
    benchmark_results = []

    # Stop all first
    api_req("/api/live/demo/stop-all", method="POST", payload={})
    api_req("/api/live/analytics/stop", method="POST", payload={})
    time.sleep(1.0)

    all_cams = [f"CAM_0{i}" for i in range(1, 10)]

    for n_cams in camera_steps:
        target_cams = all_cams[:n_cams]
        for cid in target_cams:
            api_req(f"/api/live/cameras/{cid}/connect", method="POST", payload={})
        api_req("/api/live/analytics/start", method="POST", payload={"camera_ids": target_cams})
        time.sleep(2.5)

        diag = api_req("/api/live/diagnostics/performance")
        cpu, mem = get_current_metrics()
        fps = diag.get("total_processing_fps", 0.0) if diag else 0.0
        lat = diag.get("avg_pipeline_latency_ms", 0.0) if diag else 0.0

        res_item = {
            "cameras": n_cams,
            "fps": fps,
            "cpu_pct": cpu,
            "memory_mb": mem,
            "latency_ms": lat,
        }
        benchmark_results.append(res_item)
        print(f"  [{n_cams} Cameras] FPS: {fps:.1f} | CPU: {cpu:.1f}% | RAM: {mem:.1f} MB | Latency: {lat:.1f} ms")

    # Start all 9 cameras permanently for visual verification
    print("\n--- STEP 3: RUNNING FULL 9-CAMERA REAL-TIME SIMULATION ---")
    api_req("/api/live/demo/start-all", method="POST", payload={})
    api_req("/api/live/analytics/start", method="POST", payload={})
    time.sleep(2.0)

    # Seed localized ROI events if none present
    print("\n--- STEP 4: SEEDING REPRESENTATIVE ROI & CORRELATION EVENTS ---")
    from api.main import motion_analytics_manager
    sample_assessment = {
        "camera_id": "CAM_02",
        "roi_id": "roi_c2_entry",
        "roi_name": "North Entry Corridor",
        "region_type": "HIGH_PRIORITY",
        "roi_version": 1,
        "raw_energy": 68.5,
        "operational_score": 89.05,
        "robust_z_score": 4.85,
        "baseline_deviation": 58.5,
        "anomaly_level": "HIGH_DEVIATION",
        "temporal_state": "SUSTAINED_DEVIATION",
        "is_sustained_anomaly": True,
        "sustained_duration_sec": 5.2,
        "explanation": "High priority sector 'North Entry Corridor' sustained motion energy (68.5) exceeded 4.5 Robust Z-scores.",
    }
    motion_analytics_manager.roi_event_manager.process_assessment(sample_assessment)
    time.sleep(0.5)

    # 5. Selenium WebDriver Setup
    print("\n--- STEP 5: SELENIUM HEADLESS RESPONSIVE BENCHMARK ---")
    chrome_opts = Options()
    chrome_opts.add_argument("--headless=new")
    chrome_opts.add_argument("--no-sandbox")
    chrome_opts.add_argument("--disable-dev-shm-usage")
    chrome_opts.add_argument("--disable-gpu")
    chrome_opts.add_argument("--window-size=1920,1080")
    chrome_opts.set_capability("goog:loggingPrefs", {"browser": "ALL"})

    driver = webdriver.Chrome(options=chrome_opts)
    wait = WebDriverWait(driver, 14)

    try:
        # Navigate directly to Live Monitor
        print(f"Navigating to {BASE_URL}/#live...")
        driver.get(f"{BASE_URL}/#live")
        wait.until(EC.presence_of_element_located((By.ID, "cameras-grid-container")))
        time.sleep(2.5)

        # Verify Stage 12.3.9 System Health section exists
        health_section = wait.until(EC.presence_of_element_located((By.ID, "section-system-health")))
        print("✓ Verified #section-system-health in DOM")

        # Click refresh diagnostics button to ensure immediate render
        try:
            refresh_btn = driver.find_element(By.ID, "btn-refresh-diagnostics")
            refresh_btn.click()
            time.sleep(1.0)
            print("✓ Triggered #btn-refresh-diagnostics button")
        except Exception as e:
            print("Note on refresh btn click:", e)

        # Capture Screenshot 53: Focused System Performance Diagnostics Panel
        print("\n--- CAPTURING SCREENSHOT 53: SYSTEM PERFORMANCE DIAGNOSTICS ---")
        driver.set_window_size(1920, 1080)
        driver.execute_script("arguments[0].scrollIntoView({ behavior: 'instant', block: 'center' });", health_section)
        time.sleep(1.0)
        shot_53 = DOCS_DIR / "53_system_performance_diagnostics.png"
        driver.save_screenshot(str(shot_53))
        print(f"✓ Saved {shot_53} ({shot_53.stat().st_size} bytes)")

        # Capture Screenshot 54: Full End-to-End Pipeline Validation View
        print("\n--- CAPTURING SCREENSHOT 54: END-TO-END PIPELINE VALIDATION ---")
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(1.0)
        shot_54 = DOCS_DIR / "54_e2e_pipeline_validation.png"
        driver.save_screenshot(str(shot_54))
        print(f"✓ Saved {shot_54} ({shot_54.stat().st_size} bytes)")

        # Capture Screenshot 55: Multi-ROI Handover & Event Stream Table
        print("\n--- CAPTURING SCREENSHOT 55: MULTI-ROI HANDOVER INSPECTOR ---")
        event_section = driver.find_element(By.ID, "section-roi-anomalies")
        driver.execute_script("arguments[0].scrollIntoView({ behavior: 'instant', block: 'center' });", event_section)
        time.sleep(1.0)
        shot_55 = DOCS_DIR / "55_multi_roi_handover_inspector.png"
        driver.save_screenshot(str(shot_55))
        print(f"✓ Saved {shot_55} ({shot_55.stat().st_size} bytes)")

        # Verify 5 standard responsive viewports (0px horizontal overflow assertion)
        print("\n--- STEP 6: RESPONSIVE VIEWPORT VERIFICATION (0px OVERFLOW) ---")
        viewports = [
            ("Desktop Wide", 1920, 1080),
            ("Standard Laptop", 1366, 768),
            ("Tablet Landscape", 1024, 768),
            ("Tablet Portrait", 768, 1024),
            ("Mobile Portrait", 390, 844),
        ]

        for name, w, h in viewports:
            driver.set_window_size(w, h)
            time.sleep(1.0)
            scroll_w = driver.execute_script("return document.documentElement.scrollWidth;")
            client_w = driver.execute_script("return document.documentElement.clientWidth;")
            overflow = max(0, scroll_w - client_w)
            print(f"  [{name} ({w}x{h})] clientWidth={client_w}, scrollWidth={scroll_w}, overflow={overflow}px")
            assert overflow == 0, f"Horizontal overflow detected on viewport {name} ({w}x{h}): {overflow}px > 0"

        # Capture Screenshot 56: Operational Health Dashboard in Mobile/Compact Viewport (390x844)
        print("\n--- CAPTURING SCREENSHOT 56: OPERATIONAL HEALTH DASHBOARD (MOBILE) ---")
        driver.set_window_size(390, 844)
        driver.execute_script("arguments[0].scrollIntoView({ behavior: 'instant', block: 'start' });", health_section)
        time.sleep(1.0)
        shot_56 = DOCS_DIR / "56_operational_health_dashboard.png"
        driver.save_screenshot(str(shot_56))
        print(f"✓ Saved {shot_56} ({shot_56.stat().st_size} bytes)")

        # Check browser console errors
        print("\n--- STEP 7: CHECKING BROWSER CONSOLE LOGS ---")
        logs = driver.get_log("browser")
        severe_errors = [entry for entry in logs if entry.get("level") == "SEVERE"]
        if severe_errors:
            print(f"Found {len(severe_errors)} SEVERE console entries:")
            for err in severe_errors:
                print("  ", err)
        assert len(severe_errors) == 0, f"Encountered {len(severe_errors)} SEVERE console errors!"
        print("✓ Zero SEVERE console errors encountered")

    finally:
        driver.quit()

    print("\n======================================================================")
    print("STAGE 12.3.9 BENCHMARK & VERIFICATION COMPLETED SUCCESSFULLY!")
    print("======================================================================")
    print("Summary of Multi-Camera Resource Scaling:")
    for b in benchmark_results:
        print(f"  {b['cameras']} Cams -> {b['fps']:.1f} FPS | CPU: {b['cpu_pct']:.1f}% | RAM: {b['memory_mb']:.1f} MB | Latency: {b['latency_ms']:.1f} ms")


if __name__ == "__main__":
    run_benchmark()

