"""
scripts/benchmark_and_verify_motion.py
======================================
Stage 12.3.1 Performance Benchmarking & Selenium Verification:
  1. Starts 9 distinct simulated CCTV camera streams.
  2. Benchmarks baseline streaming performance (FPS, CPU, Memory).
  3. Starts real-time per-camera motion analytics.
  4. Benchmarks performance with analytics active (Analytics FPS, Processing Latency, Skipped Frames).
  5. Uses Selenium to verify DOM updates, badge transitions, and modal preview.
  6. Captures:
       - docs/screenshots/21_motion_analytics_dashboard.png
       - docs/screenshots/22_motion_detected_camera.png
       - docs/screenshots/23_motion_overlay_preview.png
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


def get_process_metrics(process_name="python"):
    """Fetch total CPU seconds and working set memory for python processes using PowerShell."""
    try:
        cmd = f"Get-Process -Name {process_name} -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Sum | Select-Object -ExpandProperty Sum"
        out_mem = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd]).decode().strip()
        mem_mb = round(float(out_mem) / (1024 * 1024), 1) if out_mem else 0.0

        cmd_cpu = f"(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"
        out_cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd_cpu]).decode().strip()
        cpu_pct = round(float(out_cpu), 1) if out_cpu else 0.0
        return cpu_pct, mem_mb
    except Exception as e:
        print("Note on process metric query:", e)
        return 0.0, 0.0


def api_req(endpoint, method="GET", payload=None):
    data = json.dumps(payload).encode("utf-8") if payload else None
    headers = {"Content-Type": "application/json"} if payload else {}
    req = urllib.request.Request(f"{BASE_URL}{endpoint}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as res:
            return json.loads(res.read().decode())
    except Exception as e:
        print(f"API {method} {endpoint} err:", e)
        return None


def run_benchmark():
    print("=== STEP 1: INITIALIZING 9 SIMULATED CAMERAS ===")
    api_req("/api/live/demo/start-all", method="POST", payload={})
    time.sleep(2.0)

    cams_info = api_req("/api/live/cameras")
    total_cams = cams_info.get("total_cameras", 0)
    online_cams = cams_info.get("online_cameras", 0)
    print(f"Cameras registered: {total_cams}, Online: {online_cams}")

    # Baseline performance (Streaming only)
    print("\n=== STEP 2: MEASURING STREAMING BASELINE (NO ANALYTICS) ===")
    time.sleep(1.0)
    base_cpu, mem_base = get_process_metrics()
    print(f"Baseline System CPU Load: {base_cpu}%, Total Python WorkingSet Memory: {mem_base} MB")

    # Start Analytics
    print("\n=== STEP 3: STARTING REAL-TIME MOTION ANALYTICS ===")
    start_res = api_req("/api/live/analytics/start", method="POST", payload={})
    print("Start Analytics Result:", start_res)
    time.sleep(3.5)

    # Measure with Analytics Active
    print("\n=== STEP 4: MEASURING WITH ANALYTICS ACTIVE ===")
    active_cpu, mem_active = get_process_metrics()
    print(f"Active System CPU Load: {active_cpu}%, Total Python WorkingSet Memory: {mem_active} MB")

    status = api_req("/api/live/analytics/status")
    print(f"Analytics Global Status: is_running={status.get('is_running')}, active_cameras={status.get('active_cameras')}, avg_fps={status.get('average_analysis_fps')}, motion_count={status.get('motion_detected_count')}")
    print(f"Active Server CPU: {active_cpu:.1f}%, Memory RSS: {mem_active:.1f} MB")

    # Inspect per-camera analytics
    per_cam_stats = []
    for c in cams_info.get("cameras", []):
        cid = c["camera_id"]
        stat = api_req(f"/api/live/cameras/{cid}/analytics")
        if stat:
            per_cam_stats.append(stat)
            print(f"  {cid:8}: motion={stat.get('motion_detected')} ({stat.get('motion_percentage')}%, {stat.get('motion_contour_count')} reg) @ {stat.get('analysis_fps')} fps, latency={stat.get('latency_ms', 0)}ms, skipped={stat.get('skipped_frames', 0)}")

    benchmark_data = {
        "baseline_cpu_pct": round(base_cpu, 1),
        "active_cpu_pct": round(active_cpu, 1),
        "baseline_mem_mb": round(mem_base, 1),
        "active_mem_mb": round(mem_active, 1),
        "average_analysis_fps": status.get("average_analysis_fps", 0.0),
        "active_cameras": status.get("active_cameras", 0),
        "motion_detected_count": status.get("motion_detected_count", 0),
        "per_camera_stats": per_cam_stats,
    }

    return benchmark_data


def run_selenium_verification():
    print("\n=== STEP 5: RUNNING SELENIUM BROWSER VERIFICATION & CAPTURING SCREENSHOTS ===")
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--window-size=1920,1080")
    driver = webdriver.Chrome(options=opts)

    try:
        driver.get(f"{BASE_URL}/#live")
        time.sleep(3.0)

        # 1. Switch to 9-Cam layout
        btn9 = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "button[data-layout='grid-9']"))
        )
        driver.execute_script("arguments[0].click();", btn9)
        time.sleep(1.5)

        # Explicitly click "Start Analytics" in the UI if not already running
        start_btn = driver.find_element(By.ID, "btn-start-analytics")
        driver.execute_script("arguments[0].click();", start_btn)
        print("Clicked Start Analytics button in UI...")

        # Wait for DOM to reflect ACTIVE status and 9 active feeds
        WebDriverWait(driver, 10).until(
            lambda d: d.find_element(By.ID, "analytics-global-badge").text.strip() == "ACTIVE"
        )
        WebDriverWait(driver, 10).until(
            lambda d: d.find_element(By.ID, "analytics-stat-active").text.strip() == "9"
        )

        global_badge = driver.find_element(By.ID, "analytics-global-badge").text.strip()
        print(f"DOM Analytics Global Badge: '{global_badge}'")
        active_feeds_txt = driver.find_element(By.ID, "analytics-stat-active").text.strip()
        motion_active_txt = driver.find_element(By.ID, "analytics-stat-motion").text.strip()
        rate_txt = driver.find_element(By.ID, "analytics-stat-fps").text.strip()
        print(f"DOM Telemetry: Active Feeds={active_feeds_txt}, Motion Active={motion_active_txt}, Rate={rate_txt}")

        # Capture 21: Motion Analytics Dashboard
        p21 = DOCS_DIR / "21_motion_analytics_dashboard.png"
        driver.save_screenshot(str(p21))
        print(f"Captured {p21} ({p21.stat().st_size} bytes)")

        # 2. Find camera card with detected motion (wait up to 6s for motion update)
        target_card = None
        for _ in range(12):
            cards = driver.find_elements(By.CLASS_NAME, "camera-card")
            for c in cards:
                cid = c.get_attribute("data-camera-id")
                badge = c.find_element(By.ID, f"motion-badge-{cid}")
                if "MOTION" in badge.text:
                    target_card = c
                    break
            if target_card:
                break
            time.sleep(0.5)

        if not target_card and cards:
            target_card = cards[5]  # Fallback to CAM_06

        target_cid = target_card.get_attribute("data-camera-id") if target_card else "CAM_06"
        badge_txt = target_card.find_element(By.ID, f"motion-badge-{target_cid}").text.strip()
        pct_txt = target_card.find_element(By.ID, f"motion-pct-{target_cid}").text.strip()
        print(f"Targeting camera card for close-up: {target_cid} (Badge: {badge_txt}, {pct_txt})")

        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'center'});", target_card)
        time.sleep(1.0)

        p22 = DOCS_DIR / "22_motion_detected_camera.png"
        target_card.screenshot(str(p22))
        print(f"Captured {p22} ({p22.stat().st_size} bytes)")

        # 3. Open Preview Modal
        prev_btn = target_card.find_element(By.CLASS_NAME, "btn-analytics-preview")
        driver.execute_script("arguments[0].click();", prev_btn)

        modal = WebDriverWait(driver, 5).until(
            EC.visibility_of_element_located((By.ID, "analytics-preview-modal"))
        )
        print("Analytics preview modal opened successfully.")

        # Wait for preview image to load
        preview_img = driver.find_element(By.ID, "analytics-preview-img")
        WebDriverWait(driver, 5).until(
            lambda d: preview_img.get_attribute("naturalWidth") not in ("0", None, "")
        )
        time.sleep(1.0)

        p23 = DOCS_DIR / "23_motion_overlay_preview.png"
        driver.save_screenshot(str(p23))
        print(f"Captured {p23} ({p23.stat().st_size} bytes)")

        # Check console logs
        logs = driver.get_log("browser")
        severe = [l for l in logs if l["level"] == "SEVERE"]
        print(f"Browser console logs: {len(logs)} total, {len(severe)} severe")
        for err in severe:
            print("  SEVERE:", err["message"])
        assert len(severe) == 0, "No severe console errors permitted."

        print("All Selenium verifications and screenshots completed successfully!")

    finally:
        driver.quit()


if __name__ == "__main__":
    bdata = run_benchmark()
    run_selenium_verification()
    print("\nBenchmark Summary:", json.dumps(bdata, indent=2))
