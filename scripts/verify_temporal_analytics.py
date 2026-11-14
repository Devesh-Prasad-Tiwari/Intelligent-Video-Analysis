"""
scripts/verify_temporal_analytics.py
====================================
Stage 12.3.2 Verification & Benchmarking Script:
  1. Starts 9 distinct simulated CCTV camera streams.
  2. Benchmarks streaming and analytics performance (CPU, Memory, MA computation latency).
  3. Verifies temporal analytics API endpoints.
  4. Uses Selenium Chrome WebDriver in headless mode to verify UI rendering:
     - System analytics summary KPI cards
     - Per-camera cards with normalized energy bar, intensity pill, trend badge, continuous duration
     - Plotly temporal motion energy timeline
     - Detailed camera analytics modal with moving averages, variability, and mini chart
  5. Verifies responsive layout across 5 standard viewport resolutions with zero horizontal overflow:
     - 1920x1080, 1366x768, 1024x768, 768x1024, 390x844
  6. Captures required high-fidelity screenshots:
     - docs/screenshots/24_motion_energy_camera_cards.png
     - docs/screenshots/25_temporal_activity_chart.png
     - docs/screenshots/26_camera_activity_details.png
     - docs/screenshots/27_nine_camera_analytics_dashboard.png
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
    print("STAGE 12.3.2: PERFORMANCE BENCHMARKING & TEMPORAL ANALYTICS")
    print("======================================================================")

    # 1. Start all 9 cameras
    print("\n--- STEP 1: INITIALIZING 9 SIMULATED CCTV STREAMS ---")
    start_cams = api_req("/api/live/demo/start-all", method="POST", payload={})
    print("Started cameras:", len(start_cams.get("started_cameras", [])))
    time.sleep(2.0)

    base_cpu, base_mem = get_process_metrics()
    print(f"Baseline (9 cameras streaming, no analytics): CPU = {base_cpu}%, Python RAM = {base_mem} MB")

    # 2. Start analytics
    print("\n--- STEP 2: STARTING MOTION ANALYTICS & TEMPORAL TRACKER ---")
    api_req("/api/live/analytics/start", method="POST", payload={})
    time.sleep(4.0)  # Allow ~20 samples to accumulate across all feeds

    active_cpu, active_mem = get_process_metrics()
    print(f"Active (9 cameras streaming + temporal analytics): CPU = {active_cpu}%, Python RAM = {active_mem} MB")

    # 3. Benchmark Endpoint & MA Latency
    print("\n--- STEP 3: BENCHMARKING TEMPORAL ANALYTICS LATENCY ---")
    cams_data = api_req("/api/live/cameras")
    cameras = cams_data.get("cameras", [])

    ma_latencies = []
    cam_reports = []
    for c in cameras:
        cid = c["camera_id"]
        t0 = time.perf_counter()
        summary = api_req(f"/api/live/cameras/{cid}/activity-summary")
        t_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ma_latencies.append(t_elapsed_ms)

        if summary:
            cam_reports.append({
                "camera_id": cid,
                "energy": summary.get("current_energy"),
                "intensity": summary.get("current_intensity"),
                "trend": summary.get("activity_trend"),
                "duration": summary.get("continuous_motion_duration", 0.0),
                "ma_5s": summary.get("moving_averages", {}).get("ma_5s"),
                "ma_15s": summary.get("moving_averages", {}).get("ma_15s"),
                "ma_30s": summary.get("moving_averages", {}).get("ma_30s"),
                "ma_60s": summary.get("moving_averages", {}).get("ma_60s"),
            })

    avg_ma_ms = sum(ma_latencies) / len(ma_latencies) if ma_latencies else 0.0
    print(f"Average Activity Summary Request Latency: {avg_ma_ms:.2f} ms across {len(ma_latencies)} cameras")

    # Check system summary
    sys_summary = api_req("/api/live/analytics/system-summary")
    print("\n--- SYSTEM SUMMARY TELEMETRY ---")
    print(f"  Total Monitored Cameras: {sys_summary.get('total_analyzed_cameras')}")
    print(f"  Active Motion Feeds:     {sys_summary.get('active_motion_camera_count')}")
    print(f"  Avg System Motion Energy:{sys_summary.get('average_system_motion_energy')}")
    print(f"  Highest Activity Camera: {sys_summary.get('highest_motion_camera', {}).get('camera_id')}")
    print(f"  Increasing Trend Count:  {sys_summary.get('increasing_trend_camera_count')}")

    print("\nPer-Camera Sample Telemetry:")
    for r in cam_reports[:4]:
        print(f"  {r['camera_id']}: Energy={r['energy']} ({r['intensity']}) | Trend={r['trend']} | ContDur={r['duration']}s | MAs=[5s:{r['ma_5s']}, 15s:{r['ma_15s']}, 30s:{r['ma_30s']}, 60s:{r['ma_60s']}]")

    return {
        "baseline_cpu": base_cpu,
        "active_cpu": active_cpu,
        "baseline_mem_mb": base_mem,
        "active_mem_mb": active_mem,
        "avg_ma_latency_ms": round(avg_ma_ms, 2),
        "system_summary": sys_summary,
        "camera_reports": cam_reports,
    }


def run_selenium_verification():
    print("\n======================================================================")
    print("STEP 4: RUNNING SELENIUM AUTOMATION & CAPTURING 4 ARTIFACT SCREENSHOTS")
    print("======================================================================")

    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--window-size=1920,1080")
    driver = webdriver.Chrome(options=opts)

    try:
        driver.get(f"{BASE_URL}/#live")
        time.sleep(3.0)

        # 1. Select 9-Cam layout
        btn9 = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "button[data-layout='grid-9']"))
        )
        driver.execute_script("arguments[0].click();", btn9)
        time.sleep(1.5)

        # Ensure analytics is active
        start_btn = driver.find_element(By.ID, "btn-start-analytics")
        driver.execute_script("arguments[0].click();", start_btn)
        time.sleep(2.5)

        # Verify System Analytics Summary Panel
        avg_energy_el = driver.find_element(By.ID, "sys-kpi-avg-energy")
        active_feeds_el = driver.find_element(By.ID, "sys-kpi-active-cams")
        highest_cam_el = driver.find_element(By.ID, "sys-kpi-highest-cam")
        inc_cams_el = driver.find_element(By.ID, "sys-kpi-increasing-cams")

        print("DOM System KPI Telemetry:")
        print(f"  Avg System Motion Energy: {avg_energy_el.text}")
        print(f"  Active Movement Feeds:    {active_feeds_el.text}")
        print(f"  Highest Activity Camera:  {highest_cam_el.text}")
        print(f"  Increasing Trend Count:   {inc_cams_el.text}")

        # SCREENSHOT 27: Full 9-Camera Analytics Dashboard
        p27 = DOCS_DIR / "27_nine_camera_analytics_dashboard.png"
        driver.save_screenshot(str(p27))
        print(f"Captured {p27} ({p27.stat().st_size} bytes)")

        # SCREENSHOT 24: Focused Camera Cards with Motion Energy Progress Bars & Intensity Pills
        # Find a camera card with moderate or high activity, or scroll to the first row
        cards = driver.find_elements(By.CLASS_NAME, "camera-card")
        assert len(cards) >= 9, f"Expected 9 camera cards in grid, found {len(cards)}"
        print(f"Verified {len(cards)} camera cards in DOM.")

        # Inspect cards for energy bar and pills
        for i, card in enumerate(cards[:3]):
            cid = card.get_attribute("data-camera-id")
            energy_val = card.find_element(By.ID, f"motion-energy-val-{cid}").text
            intensity = card.find_element(By.ID, f"motion-intensity-badge-{cid}").text
            trend = card.find_element(By.ID, f"motion-trend-{cid}").text
            dur = card.find_element(By.ID, f"motion-duration-{cid}").text
            print(f"  Card {cid}: Energy={energy_val}, Intensity={intensity}, Trend={trend}, Continuous={dur}")

        # Capture Screenshot 24: Focus on first two camera cards
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", cards[0])
        time.sleep(1.0)
        p24 = DOCS_DIR / "24_motion_energy_camera_cards.png"
        cards[0].screenshot(str(p24))
        print(f"Captured {p24} ({p24.stat().st_size} bytes)")

        # SCREENSHOT 25: Temporal Activity Timeline Chart
        chart_panel = driver.find_element(By.ID, "temporal-chart-panel")
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", chart_panel)
        time.sleep(1.5)

        # Test window pills
        win30_btn = driver.find_element(By.CSS_SELECTOR, "#chart-window-pills button[data-window='30']")
        driver.execute_script("arguments[0].click();", win30_btn)
        time.sleep(1.0)

        win60_btn = driver.find_element(By.CSS_SELECTOR, "#chart-window-pills button[data-window='60']")
        driver.execute_script("arguments[0].click();", win60_btn)
        time.sleep(1.0)

        p25 = DOCS_DIR / "25_temporal_activity_chart.png"
        chart_panel.screenshot(str(p25))
        print(f"Captured {p25} ({p25.stat().st_size} bytes)")

        # SCREENSHOT 26: Detailed Camera Analytics Modal
        # Click stats button on first camera
        stats_btn = cards[0].find_element(By.CLASS_NAME, "btn-camera-analytics")
        driver.execute_script("arguments[0].click();", stats_btn)

        modal = WebDriverWait(driver, 5).until(
            EC.visibility_of_element_located((By.ID, "camera-analytics-modal"))
        )
        time.sleep(1.5)

        modal_title = driver.find_element(By.ID, "modal-analytics-title").text
        modal_energy = driver.find_element(By.ID, "modal-kpi-energy").text
        modal_intensity = driver.find_element(By.ID, "modal-kpi-intensity").text
        modal_trend = driver.find_element(By.ID, "modal-kpi-trend").text
        modal_5s = driver.find_element(By.ID, "modal-ma-5s").text
        modal_15s = driver.find_element(By.ID, "modal-ma-15s").text
        modal_mean = driver.find_element(By.ID, "modal-var-mean").text

        print("DOM Detailed Modal Telemetry:")
        print(f"  Title: {modal_title}")
        print(f"  Energy: {modal_energy} ({modal_intensity}) | Trend: {modal_trend}")
        print(f"  5s MA: {modal_5s} | 15s MA: {modal_15s} | Mean: {modal_mean}")

        p26 = DOCS_DIR / "26_camera_activity_details.png"
        driver.save_screenshot(str(p26))
        print(f"Captured {p26} ({p26.stat().st_size} bytes)")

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

            # Check horizontal overflow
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

        print("\nAll Stage 12.3.2 verifications and artifacts successfully produced!")

    finally:
        driver.quit()


if __name__ == "__main__":
    benchmark_res = run_benchmarks()
    run_selenium_verification()
    print("\nVerification Complete.")
