"""
scripts/verify_responsive_grid.py
Captures screenshots 18, 19, 20 with camera cards in clear view across Laptop, Tablet, and Mobile.
"""

import time
import pathlib
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "http://127.0.0.1:8000"
DOCS_DIR = pathlib.Path("docs/screenshots")
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    driver = webdriver.Chrome(options=opts)

    try:
        # 1. Laptop (1366 x 768)
        print("Testing Laptop Viewport (1366 x 768)...")
        driver.set_window_size(1366, 768)
        driver.get(f"{BASE_URL}/#live")
        time.sleep(3.0)

        # Click 9-cam layout
        btn9 = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "button[data-layout='grid-9']"))
        )
        driver.execute_script("arguments[0].click();", btn9)
        time.sleep(2.0)

        grid = driver.find_element(By.ID, "cameras-grid-container")
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'start'});", grid)
        time.sleep(1.0)
        p18 = DOCS_DIR / "18_camera_grid_laptop_full.png"
        driver.save_screenshot(str(p18))
        print(f"Captured {p18} ({p18.stat().st_size} bytes)")

        # 2. Tablet (1024 x 768)
        print("Testing Tablet Landscape Viewport (1024 x 768)...")
        driver.set_window_size(1024, 768)
        time.sleep(1.5)
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'start'});", grid)
        time.sleep(1.0)
        p19 = DOCS_DIR / "19_camera_grid_tablet.png"
        driver.save_screenshot(str(p19))
        print(f"Captured {p19} ({p19.stat().st_size} bytes)")

        # 3. Mobile (390 x 844)
        print("Testing Mobile Viewport (390 x 844)...")
        driver.set_window_size(390, 844)
        time.sleep(1.5)
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'instant', block: 'start'});", grid)
        time.sleep(1.0)
        p20 = DOCS_DIR / "20_camera_grid_mobile_full.png"
        driver.save_screenshot(str(p20))
        print(f"Captured {p20} ({p20.stat().st_size} bytes)")

        print("All responsive verification screenshots captured successfully.")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()

