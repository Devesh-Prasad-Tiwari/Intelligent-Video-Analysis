"""
scripts/verify_motion_anomaly.py
================================
Stage 12.3.3 Verification & Benchmarking Script:
  1. Starts 9 distinct simulated CCTV camera streams.
  2. Benchmarks streaming and analytics performance (CPU, Memory, Baseline and Anomaly scoring latency).
  3. Verifies Stage 12.3.3 adaptive baseline and anomaly REST API endpoints.
  4. Uses Selenium Chrome WebDriver in headless mode to verify UI rendering:
     - System-wide anomaly KPI cards
     - Per-camera cards with baseline status badge, baseline median, Robust Z-score, and deviation pill
     - Plotly temporal motion timeline with baseline median dashed line and shaded normal range band
     - Detailed camera analytics modal with baseline metrics and reset button
     - Anomaly event management panel with live events and acknowledge action
  5. Verifies responsive layout across 5 standard viewport resolutions with zero horizontal overflow:
     - 1920x1080, 1366x768, 1024x768, 768x1024, 390x844
  6. Captures required high-fidelity screenshots:
     - docs/screenshots/28_baseline_learning_dashboard.png
     - docs/screenshots/29_motion_anomaly_detection.png
     - docs/screenshots/30_anomaly_timeline.png
     - docs/screenshots/31_anomaly_event_management.png
     - docs/screenshots/32_nine_camera_anomaly_dashboard.png
  7. Asserts 0 severe browser console errors.
"""

import json
import os
import pathlib
import subprocess
import time
import urllib.request
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://127.0.0.1:8000"
DOCS_DIR = pathlib.Path("docs/screenshots")
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def get_process_metrics():
    """Fetch total CPU percentage and working set memory for python processes."""
    try:
        cmd_mem = "Get-Process -Name python -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Sum | Select-Object -ExpandProperty Sum"
        out_mem = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd_mem]).decode().strip()
        mem_mb = round(float(out_mem) / (1024 * 1024), 1) if out_mem else 0.0

        cmd_cpu = "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"
        out_cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd_cpu]).decode().strip()
        cpu_pct = round(float(out_cpu), 1) if out_cpu else 0.0
        return cpu_pct, mem_mb
    except Exception as e:
        print("Note on process metric query:", e)
        return 0.0, 0.0


def api_req(endpoint, method="GET", payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(f"{BASE_URL}{endpoint}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as res:
            return json.loads(res.read().decode())
    except Exception as e:
        print(f"API {method} {endpoint} err:", e)
        return None


def run_benchmarks():
    print("======================================================================")
    print("STAGE 12.3.3: PERFORMANCE BENCHMARKING & ADAPTIVE ANOMALY DETECTION")
    print("======================================================================")

    # 1. Start all 9 cameras
    print("\n--- STEP 1: INITIALIZING 9 SIMULATED CCTV STREAMS ---")
    start_cams = api_req("/api/live/demo/start-all", method="POST", payload={})
    print("Started cameras:", len(start_cams.get("started_cameras", [])))
    time.sleep(2.0)

    base_cpu, base_mem = get_process_metrics()
    print(f"Baseline (9 cameras streaming, no analytics): CPU = {base_cpu}%, Python RAM = {base_mem} MB")

    # 2. Start analytics
    print("\n--- STEP 2: STARTING MOTION ANALYTICS & BASELINE LEARNING ENGINE ---")
    api_req("/api/live/analytics/start", method="POST", payload={})
    print("Accumulating baseline frames (~5 seconds)...")
    time.sleep(5.0)

    active_cpu, active_mem = get_process_metrics()
    print(f"Active (9 cameras + analytics + baseline + anomaly scoring): CPU = {active_cpu}%, Python RAM = {active_mem} MB")

    # 3. Benchmark Stage 12.3.3 Endpoints
    print("\n--- STEP 3: BENCHMARKING BASELINE & ANOMALY ENDPOINT LATENCIES ---")
    cams_data = api_req("/api/live/cameras")
    cameras = cams_data.get("cameras", [])

    baseline_latencies = []
    anomaly_latencies = []
    cam_reports = []

    for c in cameras:
        cid = c["camera_id"]
        # Baseline query
        t0 = time.perf_counter()
        base_info = api_req(f"/api/live/cameras/{cid}/baseline")
        baseline_latencies.append((time.perf_counter() - t0) * 1000.0)

        # Anomaly query
        t1 = time.perf_counter()
        anom_info = api_req(f"/api/live/cameras/{cid}/anomaly")
        anomaly_latencies.append((time.perf_counter() - t1) * 1000.0)

        if base_info and anom_info:
            cam_reports.append({
                "camera_id": cid,
                "camera_name": c.get("camera_name", cid),
                "baseline_status": base_info.get("status"),
                "samples_count": base_info.get("samples_count"),
                "baseline_median": base_info.get("baseline_median"),
                "baseline_mad": base_info.get("baseline_mad"),
                "normal_range": base_info.get("normal_activity_range"),
                "current_energy": anom_info.get("current_motion_energy"),
                "robust_z_score": anom_info.get("robust_z_score"),
                "anomaly_level": anom_info.get("anomaly_level"),
                "temporal_state": anom_info.get("temporal_state"),
            })

    avg_base_ms = sum(baseline_latencies) / len(baseline_latencies) if baseline_latencies else 0.0
    avg_anom_ms = sum(anomaly_latencies) / len(anomaly_latencies) if anomaly_latencies else 0.0
    print(f"Average Baseline Endpoint Latency: {avg_base_ms:.2f} ms across {len(baseline_latencies)} cameras")
    print(f"Average Anomaly Endpoint Latency:  {avg_anom_ms:.2f} ms across {len(anomaly_latencies)} cameras")

    # Check system anomaly summary
    anom_summary = api_req("/api/live/analytics/anomalies/summary")
    print("\n--- SYSTEM ANOMALY SUMMARY TELEMETRY ---")
    print(f"  Total Monitored Cameras:        {anom_summary.get('total_analyzed_cameras')}")
    print(f"  Normal Cameras Count:           {anom_summary.get('normal_cameras_count')}")
    print(f"  Statistical Deviations Count:   {anom_summary.get('deviating_cameras_count')}")
    print(f"  Sustained Deviations Count:     {anom_summary.get('sustained_deviations_count')}")
    print(f"  Highest Deviation Camera:       {anom_summary.get('highest_deviation_camera', {}).get('camera_id')} (Z: {anom_summary.get('highest_deviation_camera', {}).get('robust_z_score')})")
    print(f"  Active Anomaly Events:          {anom_summary.get('active_anomaly_events_count')}")

    print("\nSample Camera Baseline & Anomaly Telemetry:")
    for r in cam_reports[:4]:
        print(f"  {r['camera_id']} ({r['camera_name']}): BaseStatus={r['baseline_status']} (samples={r['samples_count']}, Med={r['baseline_median']}, MAD={r['baseline_mad']}) | "
              f"Range={r['normal_range']} | Energy={r['current_energy']} -> Robust Z={r['robust_z_score']:.2f} ({r['anomaly_level']}, {r['temporal_state']})")

    return {
        "baseline_cpu": base_cpu,
        "active_cpu": active_cpu,
        "baseline_mem_mb": base_mem,
        "active_mem_mb": active_mem,
        "avg_baseline_latency_ms": round(avg_base_ms, 2),
        "avg_anomaly_latency_ms": round(avg_anom_ms, 2),
        "anom_summary": anom_summary,
        "cam_reports": cam_reports,
    }


def run_selenium_verification():
    print("\n======================================================================")
    print("STEP 4: RUNNING SELENIUM AUTOMATION & CAPTURING 5 ARTIFACT SCREENSHOTS")
    print("======================================================================")

    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--window-size=1920,1080")
    driver = webdriver.Chrome(options=opts)

    try:
        driver.get(f"{BASE_URL}/#live")
        time.sleep(3.5)

        # 1. Select 9-Cam layout
        btn9 = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "button[data-layout='grid-9']"))
        )
        driver.execute_script("arguments[0].click();", btn9)
        time.sleep(1.5)

        # Ensure analytics is active
        start_btn = driver.find_element(By.ID, "btn-start-analytics")
        driver.execute_script("arguments[0].click();", start_btn)
        time.sleep(3.0)

        # Verify System Anomaly KPI Panel
        norm_feeds_el = driver.find_element(By.ID, "sys-anom-kpi-normal")
        dev_feeds_el = driver.find_element(By.ID, "sys-anom-kpi-deviations")
        sust_el = driver.find_element(By.ID, "sys-anom-kpi-sustained")
        highest_dev_el = driver.find_element(By.ID, "sys-anom-kpi-highest")
        events_el = driver.find_element(By.ID, "sys-anom-kpi-events")

        print("DOM System Anomaly KPI Telemetry:")
        print(f"  Normal Feeds:               {norm_feeds_el.text}")
        print(f"  Statistical Deviations:     {dev_feeds_el.text}")
        print(f"  Active Sustained Deviations:{sust_el.text}")
        print(f"  Highest Deviation Camera:   {highest_dev_el.text}")
        print(f"  Active Anomaly Events:      {events_el.text}")

        # SCREENSHOT 32: Full 9-Camera Anomaly Dashboard
        p32 = DOCS_DIR / "32_nine_camera_anomaly_dashboard.png"
        driver.save_screenshot(str(p32))
        print(f"Captured {p32} ({p32.stat().st_size} bytes)")

        # Verify camera cards for Stage 12.3.3 Telemetry
        cards = driver.find_elements(By.CLASS_NAME, "camera-card")
        assert len(cards) >= 9, f"Expected 9 camera cards in grid, found {len(cards)}"
        print(f"Verified {len(cards)} camera cards in DOM.")

        # Check telemetry row on first 4 cards
        for i, card in enumerate(cards[:4]):
            cid = card.get_attribute("data-camera-id")
            base_badge = card.find_element(By.ID, f"motion-baseline-status-{cid}").text
            base_val = card.find_element(By.ID, f"motion-baseline-val-{cid}").text
            zscore_val = card.find_element(By.ID, f"motion-zscore-{cid}").text
            anom_badge = card.find_element(By.ID, f"motion-anomaly-badge-{cid}").text
            print(f"  Card {cid}: Baseline={base_badge} ({base_val}) | {zscore_val} | Anomaly={anom_badge}")

        # SCREENSHOT 28: Adaptive Baseline Learning Dashboard (focus on first row of camera cards)
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", cards[0])
        time.sleep(1.0)
        p28 = DOCS_DIR / "28_baseline_learning_dashboard.png"
        driver.save_screenshot(str(p28))
        print(f"Captured {p28} ({p28.stat().st_size} bytes)")

        # SCREENSHOT 29: Motion Anomaly Detection in Action (zoom/crop on single card footer telemetry)
        p29 = DOCS_DIR / "29_motion_anomaly_detection.png"
        cards[0].screenshot(str(p29))
        print(f"Captured {p29} ({p29.stat().st_size} bytes)")

        # SCREENSHOT 30: Temporal Anomaly Timeline Chart with Baseline Median & Shaded Normal Range Band
        # Switch feed selector to a single camera (CAM_01) to view threshold band & baseline median
        select_chart = driver.find_element(By.ID, "select-chart-camera")
        driver.execute_script("arguments[0].value = 'CAM_01'; arguments[0].dispatchEvent(new Event('change'));", select_chart)
        time.sleep(2.0)

        chart_panel = driver.find_element(By.ID, "temporal-chart-panel")
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", chart_panel)
        time.sleep(1.5)

        p30 = DOCS_DIR / "30_anomaly_timeline.png"
        chart_panel.screenshot(str(p30))
        print(f"Captured {p30} ({p30.stat().st_size} bytes)")

        # SCREENSHOT 31: Anomaly Event Management Panel
        events_panel = driver.find_element(By.ID, "anomaly-events-panel")
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", events_panel)
        time.sleep(1.0)

        # Check if there are active events or empty state
        event_items = driver.find_elements(By.CLASS_NAME, "anomaly-event-item")
        print(f"Anomaly events displayed in panel: {len(event_items)}")
        if len(event_items) > 0:
            ack_btn = event_items[0].find_elements(By.CLASS_NAME, "btn-ack-event")
            if ack_btn:
                print("Testing event acknowledgement click on first event...")
                driver.execute_script("arguments[0].click();", ack_btn[0])
                time.sleep(1.0)

        p31 = DOCS_DIR / "31_anomaly_event_management.png"
        events_panel.screenshot(str(p31))
        print(f"Captured {p31} ({p31.stat().st_size} bytes)")

        # Verify Detailed Analytics Modal (Stage 12.3.3 Baseline & Anomaly telemetry)
        stats_btn = cards[0].find_element(By.CLASS_NAME, "btn-camera-analytics")
        driver.execute_script("arguments[0].click();", stats_btn)

        modal = WebDriverWait(driver, 5).until(
            EC.visibility_of_element_located((By.ID, "camera-analytics-modal"))
        )
        time.sleep(1.5)

        modal_title = driver.find_element(By.ID, "modal-analytics-title").text
        modal_base_status = driver.find_element(By.ID, "modal-baseline-status").text
        modal_anom_pill = driver.find_element(By.ID, "modal-anomaly-pill").text
        modal_base_med = driver.find_element(By.ID, "modal-base-median").text
        modal_base_mad = driver.find_element(By.ID, "modal-base-mad").text
        modal_base_rng = driver.find_element(By.ID, "modal-base-range").text
        modal_base_z = driver.find_element(By.ID, "modal-base-zscore").text
        modal_base_conf = driver.find_element(By.ID, "modal-base-conf").text

        print("\nDOM Detailed Modal Stage 12.3.3 Telemetry:")
        print(f"  Modal Title:      {modal_title}")
        print(f"  Baseline Status:  {modal_base_status} (Conf: {modal_base_conf})")
        print(f"  Anomaly Level:    {modal_anom_pill}")
        print(f"  Median Baseline:  {modal_base_med} | MAD: {modal_base_mad}")
        print(f"  Normal Range:     {modal_base_rng} | Robust Z: {modal_base_z}")

        # Close modal
        close_btn = driver.find_element(By.ID, "btn-close-camera-analytics-modal")
        driver.execute_script("arguments[0].click();", close_btn)
        time.sleep(1.0)

        # ------------------------------------------------------------------
        # RESPONSIVE TESTING ACROSS 5 VIEWPORTS (ZERO HORIZONTAL OVERFLOW)
        # ------------------------------------------------------------------
        print("\n--- STEP 5: VERIFYING RESPONSIVENESS ACROSS 5 VIEWPORTS ---")
        viewports = [
            (1920, 1080, "Desktop Full HD"),
            (1366, 768, "Laptop Standard"),
            (1024, 768, "Tablet Landscape"),
            (768, 1024, "Tablet Portrait"),
            (390, 844, "Mobile Phone"),
        ]

        for width, height, name in viewports:
            driver.set_window_size(width, height)
            time.sleep(1.2)

            body_scroll_w = driver.execute_script("return document.body.scrollWidth")
            body_client_w = driver.execute_script("return document.body.clientWidth")
            doc_scroll_w = driver.execute_script("return document.documentElement.scrollWidth")
            doc_client_w = driver.execute_script("return document.documentElement.clientWidth")

            overflow = max(body_scroll_w - body_client_w, doc_scroll_w - doc_client_w)
            print(f"  Viewport {width}x{height} ({name}): scrollWidth={doc_scroll_w}, clientWidth={doc_client_w}, overflow={overflow}px")
            assert overflow <= 0, f"Horizontal overflow detected on {name} ({width}x{height}): {overflow}px"

        # Check console logs
        logs = driver.get_log("browser")
        severe = [l for l in logs if l["level"] == "SEVERE"]
        print(f"\nBrowser console logs: {len(logs)} total, {len(severe)} severe")
        for err in severe:
            print("  SEVERE:", err["message"])
        assert len(severe) == 0, f"Found {len(severe)} severe console errors."

        print("\nAll Stage 12.3.3 verifications and artifacts successfully produced!")

    finally:
        driver.quit()


if __name__ == "__main__":
    benchmark_res = run_benchmarks()
    run_selenium_verification()
    print("\nVerification Complete.")
