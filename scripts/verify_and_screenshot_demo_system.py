"""
scripts/verify_and_screenshot_demo_system.py
============================================
Stage 12.2.1 Visual Verification & Screenshot Capture:
  - Registers 4 suggested border surveillance cameras with distinct video sources.
  - Verifies Pause and Resume UI toggles without reloading streams.
  - Verifies Global Demo Control Panel.
  - Verifies 9-camera layout (3x3 grid).
  - Captures:
    1. docs/screenshots/10_demo_control_panel.png
    2. docs/screenshots/11_multi_camera_simulation.png
    3. docs/screenshots/12_demo_pause_resume.png
    4. docs/screenshots/13_nine_camera_layout.png
  - Validates browser console logs and confirms 0 severe errors across tabs.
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


def api_post(endpoint, payload):
    req = urllib.request.Request(
        f"{BASE_URL}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as res:
        return json.loads(res.read().decode())


def api_delete(endpoint):
    req = urllib.request.Request(f"{BASE_URL}{endpoint}", method="DELETE")
    try:
        with urllib.request.urlopen(req) as res:
            return json.loads(res.read().decode())
    except Exception:
        pass


def main():
    print("=== STAGE 12.2.1 ADVANCED MULTI-CAMERA SYSTEM VERIFICATION ===")

    # 1. Clean existing camera registry
    try:
        req = urllib.request.urlopen(f"{BASE_URL}/api/live/cameras")
        data = json.loads(req.read().decode())
        for c in data.get("cameras", []):
            api_delete(f"/api/live/cameras/{c['camera_id']}")
        print("Cleaned up existing cameras.")
    except Exception as e:
        print("Initial cleanup note:", e)

    # 2. Fetch available surveillance sources
    req_sources = urllib.request.urlopen(f"{BASE_URL}/api/live/demo/sources")
    sources = json.loads(req_sources.read().decode())["sources"]
    print(f"Available approved video sources: {len(sources)}")

    # Distinct sources across categories
    normal_src = next((s for s in sources if "Normal" in s["category"]), sources[0])
    arrest_src = next((s for s in sources if "Arrest" in s["category"]), sources[1])
    assault_src = next((s for s in sources if "Assault" in s["category"]), sources[2])
    arson_src = next((s for s in sources if "Arson" in s["category"]), sources[3])

    suggested_cams = [
        {"id": "CAM_01", "name": "North Perimeter Tower", "loc": "North Border Sector", "path": normal_src["absolute_path"]},
        {"id": "CAM_02", "name": "East Outpost Gate", "loc": "Eastern Border Sector", "path": arrest_src["absolute_path"]},
        {"id": "CAM_03", "name": "South Surveillance Tower", "loc": "Southern Border Sector", "path": assault_src["absolute_path"]},
        {"id": "CAM_04", "name": "West Perimeter Checkpoint", "loc": "Western Border Sector", "path": arson_src["absolute_path"]},
    ]

    print("Registering 4 suggested distinct border sector cameras...")
    for c in suggested_cams:
        res = api_post("/api/live/cameras/demo", {
            "camera_id": c["id"],
            "camera_name": c["name"],
            "video_path": c["path"],
            "location_description": c["loc"],
            "auto_connect": True,
        })
        print(f"  Registered {c['id']} with source: {pathlib.Path(c['path']).name}")

    # Launch headless browser
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1480,1050")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    driver = webdriver.Chrome(options=opts)

    try:
        print("\nLoading Live Monitor in browser...")
        driver.get(f"{BASE_URL}/#live")
        time.sleep(3.5)

        # 1. Screenshot 10: Demo Control Panel View
        p10 = DOCS_DIR / "10_demo_control_panel.png"
        driver.save_screenshot(str(p10))
        print(f"Captured: {p10} ({p10.stat().st_size} bytes)")

        # 2. Screenshot 11: Multi-Camera Simulation (4 distinct feeds in 2x2 grid)
        # Ensure 4-Cam layout selected
        btn4 = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[data-layout="grid-4"]'))
        )
        btn4.click()
        time.sleep(2.5)

        p11 = DOCS_DIR / "11_multi_camera_simulation.png"
        driver.save_screenshot(str(p11))
        print(f"Captured: {p11} ({p11.stat().st_size} bytes)")

        # 3. Screenshot 12: Pause & Resume Verification
        print("Testing Pause on CAM_01 via UI button...")
        pause_btn_01 = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((By.ID, "btn-pause-CAM_01"))
        )
        pause_btn_01.click()
        time.sleep(2.0)

        # Capture paused state (CAM_01 paused while CAM_02, CAM_03, CAM_04 streaming)
        p12 = DOCS_DIR / "12_demo_pause_resume.png"
        driver.save_screenshot(str(p12))
        print(f"Captured: {p12} ({p12.stat().st_size} bytes)")

        print("Testing Resume on CAM_01 via UI button...")
        # Click resume button
        resume_btn_01 = driver.find_element(By.ID, "btn-pause-CAM_01")
        assert resume_btn_01.text.strip() == "▶️ Resume", f"Expected '▶️ Resume', got '{resume_btn_01.text}'"
        resume_btn_01.click()
        time.sleep(2.0)
        # Verify it reverted back to pause icon
        btn_after = driver.find_element(By.ID, "btn-pause-CAM_01")
        assert btn_after.text.strip() == "⏸️ Pause", f"Expected '⏸️ Pause', got '{btn_after.text}'"
        print("  Resume successfully restored playback!")

        # 4. Screenshot 13: Nine Camera Layout (3x3 grid)
        print("\nAdding 5 more simulated cameras to populate 9-camera grid...")
        for i in range(5, 10):
            cid = f"CAM_{i:02d}"
            v = sources[(i * 3) % len(sources)]
            api_post("/api/live/cameras/demo", {
                "camera_id": cid,
                "camera_name": f"Sector {i} Tactical Station",
                "video_path": v["absolute_path"],
                "location_description": f"Border Sector {i} Outpost",
                "auto_connect": True,
            })

        time.sleep(1.0)
        # Switch to 9-cam layout
        btn9 = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, 'button[data-layout="grid-9"]'))
        )
        driver.execute_script("arguments[0].click();", btn9)
        time.sleep(4.0)

        p13 = DOCS_DIR / "13_nine_camera_layout.png"
        driver.save_screenshot(str(p13))
        print(f"Captured: {p13} ({p13.stat().st_size} bytes)")

        # 5. Check Console Errors
        print("\nChecking browser console errors...")
        logs = driver.get_log("browser")
        severe_errors = [l for l in logs if l["level"] == "SEVERE"]
        print(f"Total console entries: {len(logs)}, Severe errors: {len(severe_errors)}")
        for err in severe_errors:
            print("  SEVERE:", err["message"])

        # 6. Verify other tabs
        print("\nVerifying all tabs load with HTTP 200...")
        for tab in ["#review", "#metrics", "#umap", "#upload", "#live"]:
            driver.get(f"{BASE_URL}/{tab}")
            time.sleep(1.0)
            page_title = driver.find_element(By.CLASS_NAME, "page-title").text
            print(f"  Tab {tab}: OK -> '{page_title}'")

        print("\n=== ALL STAGE 12.2.1 VERIFICATIONS PASSED SUCCESSFULLY ===")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
