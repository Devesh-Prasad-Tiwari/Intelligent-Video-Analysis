"""
scripts/verify_and_screenshot_nine_grid.py
==========================================
Stage 12.2.2 Automated Verification & Responsive Viewport Screenshot Capture:
  - Configures 9 operational simulated CCTV cameras with distinct UCF-Crime surveillance video files.
  - Verifies all 9 streams operate simultaneously:
      Total: 9, Online: 9, Playing: 9, Paused: 0, Standby: 0
  - Verifies lightweight health telemetry for all cameras.
  - Tests 5 distinct responsive viewport sizes:
      1. 1920 × 1080 (Desktop)
      2. 1366 × 768 (Laptop)
      3. 1024 × 768 (Tablet Landscape)
      4. 768 × 1024 (Tablet Portrait)
      5. 390 × 844 (Mobile)
  - Checks for horizontal page overflow and browser console errors at every resolution.
  - Captures:
      1. docs/screenshots/14_nine_camera_health.png
      2. docs/screenshots/15_nine_camera_responsive_desktop.png
      3. docs/screenshots/16_nine_camera_responsive_laptop.png
      4. docs/screenshots/17_nine_camera_responsive_mobile.png
"""

import json
import pathlib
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


def api_request(endpoint, method="GET", payload=None):
    data = json.dumps(payload).encode("utf-8") if payload else None
    headers = {"Content-Type": "application/json"} if payload else {}
    req = urllib.request.Request(f"{BASE_URL}{endpoint}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as res:
            return json.loads(res.read().decode())
    except Exception as e:
        print(f"API {method} {endpoint} note:", e)
        return None


def setup_nine_simulated_cameras():
    print("Setting up 9 distinct simulated surveillance cameras...")

    # Fetch available sources
    src_data = api_request("/api/live/demo/sources")
    sources = src_data["sources"]
    print(f"  Found {len(sources)} available surveillance video sources.")

    # Distinct assignments across 5 categories
    cams_config = [
        {"id": "CAM_01", "name": "North Perimeter Tower", "loc": "North Border Sector", "idx": 0},
        {"id": "CAM_02", "name": "East Outpost Gate", "loc": "Eastern Border Sector", "idx": 50},
        {"id": "CAM_03", "name": "South Surveillance Tower", "loc": "Southern Border Sector", "idx": 100},
        {"id": "CAM_04", "name": "West Perimeter Checkpoint", "loc": "Western Border Sector", "idx": 150},
        {"id": "CAM_05", "name": "Sector 5 Tactical Station", "loc": "Tactical Sector 5 Outpost", "idx": 200},
        {"id": "CAM_06", "name": "Sector 6 Observation Post", "loc": "Perimeter Station 6", "idx": 25},
        {"id": "CAM_07", "name": "Sector 7 Depot Surveillance", "loc": "Logistics Depot 7", "idx": 75},
        {"id": "CAM_08", "name": "Sector 8 Fence Patrol", "loc": "Outer Perimeter 8", "idx": 125},
        {"id": "CAM_09", "name": "Sector 9 Buffer Zone", "loc": "Demarcation Sector 9", "idx": 175},
    ]

    for c in cams_config:
        src = sources[c["idx"] % len(sources)]
        api_request("/api/live/cameras/demo", method="POST", payload={
            "camera_id": c["id"],
            "camera_name": c["name"],
            "video_path": src["absolute_path"],
            "location_description": c["loc"],
            "auto_connect": True,
        })

    # Ensure all simulated cameras are started
    api_request("/api/live/demo/start-all", method="POST", payload={})
    time.sleep(1.5)

    # Verify status
    cams_info = api_request("/api/live/cameras")
    print(f"  Registered: {cams_info['total_cameras']}, Online: {cams_info['online_cameras']}, Playing: {cams_info.get('playing_cameras', 0)}, Standby: {cams_info.get('standby_cameras', 0)}")
    assert cams_info["total_cameras"] == 9
    assert cams_info["online_cameras"] == 9
    assert cams_info.get("standby_cameras", 0) == 0
    print("  All 9 cameras verified connected and operational.")


def main():
    print("=== STAGE 12.2.2 NINE-CAMERA RELIABILITY & RESPONSIVENESS VERIFICATION ===")

    setup_nine_simulated_cameras()

    # Launch Chrome
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--window-size=1920,1080")
    driver = webdriver.Chrome(options=opts)

    try:
        # 1. Desktop Viewport (1920 x 1080)
        print("\n--- 1. Testing Desktop Viewport (1920 x 1080) ---")
        driver.set_window_size(1920, 1080)
        driver.get(f"{BASE_URL}/#live")
        time.sleep(3.5)

        # Switch to 9-Cam layout
        btn9 = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, 'button[data-layout="grid-9"]'))
        )
        driver.execute_script("arguments[0].click();", btn9)
        time.sleep(2.5)

        # Verify telemetry in DOM
        total_txt = driver.find_element(By.ID, "demo-stat-total").text
        playing_txt = driver.find_element(By.ID, "demo-stat-playing").text
        paused_txt = driver.find_element(By.ID, "demo-stat-paused").text
        stopped_txt = driver.find_element(By.ID, "demo-stat-stopped").text
        print(f"  DOM Telemetry: Simulated={total_txt}, Playing={playing_txt}, Paused={paused_txt}, Standby={stopped_txt}")
        assert total_txt == "9"
        assert playing_txt == "9"
        assert paused_txt == "0"
        assert stopped_txt == "0"

        # Check horizontal overflow
        scroll_w = driver.execute_script("return document.documentElement.scrollWidth")
        client_w = driver.execute_script("return document.documentElement.clientWidth")
        print(f"  Desktop Widths: scrollWidth={scroll_w}, clientWidth={client_w}")
        assert scroll_w <= client_w, f"Horizontal overflow detected: {scroll_w} > {client_w}"

        # Capture 14: Nine Camera Health
        p14 = DOCS_DIR / "14_nine_camera_health.png"
        driver.save_screenshot(str(p14))
        print(f"  Captured: {p14} ({p14.stat().st_size} bytes)")

        # Capture 15: Responsive Desktop
        p15 = DOCS_DIR / "15_nine_camera_responsive_desktop.png"
        driver.save_screenshot(str(p15))
        print(f"  Captured: {p15} ({p15.stat().st_size} bytes)")

        # 2. Laptop Viewport (1366 x 768)
        print("\n--- 2. Testing Laptop Viewport (1366 x 768) ---")
        driver.set_window_size(1366, 768)
        time.sleep(2.0)
        scroll_w = driver.execute_script("return document.documentElement.scrollWidth")
        client_w = driver.execute_script("return document.documentElement.clientWidth")
        print(f"  Laptop Widths: scrollWidth={scroll_w}, clientWidth={client_w}")
        assert scroll_w <= client_w, f"Horizontal overflow on laptop: {scroll_w} > {client_w}"

        p16 = DOCS_DIR / "16_nine_camera_responsive_laptop.png"
        driver.save_screenshot(str(p16))
        print(f"  Captured: {p16} ({p16.stat().st_size} bytes)")

        # 3. Tablet Landscape (1024 x 768)
        print("\n--- 3. Testing Tablet Landscape Viewport (1024 x 768) ---")
        driver.set_window_size(1024, 768)
        time.sleep(1.5)
        scroll_w = driver.execute_script("return document.documentElement.scrollWidth")
        client_w = driver.execute_script("return document.documentElement.clientWidth")
        print(f"  Tablet Landscape Widths: scrollWidth={scroll_w}, clientWidth={client_w}")
        assert scroll_w <= client_w, f"Horizontal overflow on tablet landscape: {scroll_w} > {client_w}"

        # 4. Tablet Portrait (768 x 1024)
        print("\n--- 4. Testing Tablet Portrait Viewport (768 x 1024) ---")
        driver.set_window_size(768, 1024)
        time.sleep(1.5)
        scroll_w = driver.execute_script("return document.documentElement.scrollWidth")
        client_w = driver.execute_script("return document.documentElement.clientWidth")
        print(f"  Tablet Portrait Widths: scrollWidth={scroll_w}, clientWidth={client_w}")
        assert scroll_w <= client_w, f"Horizontal overflow on tablet portrait: {scroll_w} > {client_w}"

        # 5. Mobile Viewport (390 x 844)
        print("\n--- 5. Testing Mobile Viewport (390 x 844) ---")
        driver.set_window_size(390, 844)
        time.sleep(2.0)
        scroll_w = driver.execute_script("return document.documentElement.scrollWidth")
        client_w = driver.execute_script("return document.documentElement.clientWidth")
        print(f"  Mobile Widths: scrollWidth={scroll_w}, clientWidth={client_w}")
        assert scroll_w <= client_w, f"Horizontal overflow on mobile: {scroll_w} > {client_w}"

        p17 = DOCS_DIR / "17_nine_camera_responsive_mobile.png"
        driver.save_screenshot(str(p17))
        print(f"  Captured: {p17} ({p17.stat().st_size} bytes)")

        # Check console logs
        print("\n--- Checking Browser Console Logs ---")
        logs = driver.get_log("browser")
        severe = [l for l in logs if l["level"] == "SEVERE"]
        print(f"  Total console entries: {len(logs)}, Severe errors: {len(severe)}")
        for err in severe:
            print("    SEVERE:", err["message"])
        assert len(severe) == 0, f"Encountered {len(severe)} severe console errors."

        # Verify other routes
        print("\n--- Verifying All Dashboard Routes ---")
        for tab in ["#review", "#metrics", "#umap", "#upload", "#live"]:
            driver.get(f"{BASE_URL}/{tab}")
            time.sleep(1.0)
            page_title = driver.find_element(By.CLASS_NAME, "page-title").text
            print(f"  Route {tab}: OK -> '{page_title}'")

        print("\n=== ALL STAGE 12.2.2 VERIFICATIONS COMPLETED SUCCESSFULLY ===")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
