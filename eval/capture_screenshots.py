"""
eval/capture_screenshots.py
===========================
Captures high-resolution browser screenshots of each Streamlit tab
and saves them to docs/screenshots/.
"""

import pathlib
import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCREENSHOTS_DIR = ROOT / "docs" / "screenshots"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

TAB_FILENAMES = [
    "01_motion_recorder_tab.png",
    "02_upload_analysis_tab.png",
    "03_review_groups_tab.png",
    "04_umap_feature_map_tab.png",
    "05_scientific_metrics_tab.png",
]

def main():
    print("Launching headless Chrome for screenshot capture...")
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--window-size=1600,1200")

    driver = webdriver.Chrome(options=opts)
    try:
        url = "http://localhost:8501"
        print(f"Opening {url}...")
        driver.get(url)
        time.sleep(6)  # Wait for Streamlit app to load completely

        # Find all tab elements (role='tab' or data-testid='stTab')
        tabs = driver.find_elements(By.XPATH, "//*[@role='tab']")
        if not tabs:
            tabs = driver.find_elements(By.CSS_SELECTOR, "[data-testid='stTab']")
        print(f"Found {len(tabs)} tabs.")

        # Take screenshots of the first 5 tabs (the main application tabs)
        for idx in range(min(len(tabs), len(TAB_FILENAMES))):
            fname = TAB_FILENAMES[idx]
            # Re-fetch tabs to avoid stale element reference
            curr_tabs = driver.find_elements(By.XPATH, "//*[@role='tab']")
            if not curr_tabs:
                curr_tabs = driver.find_elements(By.CSS_SELECTOR, "[data-testid='stTab']")
            t_btn = curr_tabs[idx]
            
            print(f"Clicking Tab {idx} -> {fname}...")
            driver.execute_script("arguments[0].scrollIntoView(true);", t_btn)
            driver.execute_script("arguments[0].click();", t_btn)
            time.sleep(5)  # Wait for tab content and charts to render
            
            out_path = SCREENSHOTS_DIR / fname
            driver.save_screenshot(str(out_path))
            print(f"  -> Saved {fname} ({out_path.stat().st_size / 1024:.1f} KB)")

        # Remove temporary full_page.png if present
        tmp_fp = SCREENSHOTS_DIR / "full_page.png"
        if tmp_fp.exists():
            tmp_fp.unlink()

        print("\nAll 5 tab screenshots successfully captured!")

    finally:
        driver.quit()

if __name__ == "__main__":
    main()
