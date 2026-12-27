"""Optional browser acceptance test. Start the server first, then run this file."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path(__file__).resolve().parents[1] / "visualizations"
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1360, "height": 980})
    page.goto("http://127.0.0.1:8503")
    page.get_by_role("button", name="Predict", exact=True).click(timeout=45000)
    page.get_by_text("77.6", exact=True).first.wait_for()
    page.wait_for_timeout(900)
    page.screenshot(path=out / "prediction.png", full_page=True)
    page.get_by_role("tab", name="Model comparison").click()
    page.get_by_text("Held-out results").wait_for()
    page.wait_for_timeout(1300)
    page.screenshot(path=out / "evaluation.png", full_page=True)
    browser.close()
