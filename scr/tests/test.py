from __future__ import annotations

import csv
import sys
import time
from typing import List

from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

# Google Travel URL for hotel reviews
URL = "https://www.google.com/travel/search?q=hotels&ved=0CCAQyvcEahcKEwjghab0_cGVAxUAAAAAHQAAAAAQWA&ts=CAEaSAoqEig6JkNpdHkgb2YgUGFycmFtYXR0YSBDb3VuY2lsLCBTeWRuZXkgTlNXEhoSFAoHCOoPEAcYExIHCOoPEAcYFBgBMgIQACoHCgU6A0FVRA&qs=CAAgACgAMiZDaGdJazRlcl9MNzI2cUh1QVJvTEwyY3ZNWFpmZHpKcU1qWVFBUTgNSAA&ap=MAA"


def scroll_panel_element(panel, step_px=400, pause_ms=400, max_no_growth=8):
    """Scroll the whole page, then let the review panel re-render content."""
    print("\n📜 Starting to scroll review panel...")
    page = panel.page
    no_growth = 0
    last_count = 0
    scroll_count = 0

    while no_growth < max_no_growth:
        scroll_count += 1
        page.mouse.wheel(0, step_px)
        time.sleep(pause_ms / 1000.0)

        # Re-read the review boxes from the panel after scroll
        boxes = panel.query_selector_all("div.Svr5cf.bKhjM")
        current_count = len(boxes)

        print(f"  Scroll #{scroll_count}: found {current_count} review boxes", end="")

        if current_count > last_count:
            print(" ✓ More content loaded!")
            last_count = current_count
            no_growth = 0
        else:
            no_growth += 1
            print(f" (no growth, attempt {no_growth}/{max_no_growth})")

    print("✓ Finished scrolling - reached end of reviews!\n")


def extract_reviews_from_panel(panel) -> List[str]:
    """Extract review text from all review boxes in the panel"""
    reviews: List[str] = []
    boxes = panel.query_selector_all("div.Svr5cf.bKhjM")
    
    print(f"📦 Found {len(boxes)} review boxes")
    
    for i, box in enumerate(boxes):
        try:
            el = None
            # Try the primary selector first
            el = box.query_selector(".STQFb.eoY5cb .K7oBsc span")
            if not el:
                el = box.query_selector(".K7oBsc span")
            if not el:
                el = box.query_selector("span")

            if el:
                text = el.inner_text().strip()
                if text and len(text) > 10:  # Filter out very short text
                    reviews.append(text)
                    if i < 3:  # Show first 3 reviews as preview
                        print(f"  [{i+1}] {text[:80]}...")
        except Exception as e:
            continue
    
    print(f"✓ Extracted {len(reviews)} reviews\n")
    return reviews


def crawl(url: str, max_reviews: int = 200, headless: bool = True) -> List[str]:
    print("\n🌐 Starting Playwright browser...")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page()
        
        print(f"📍 Navigating to URL...")
        page.goto(url, timeout=30000)

        # Wait for the review panel to appear
        print(f"⏳ Waiting for review panel...")
        try:
            page.wait_for_selector('div[jsname="Pa5DKe"]', timeout=15000)
        except PlaywrightTimeoutError:
            time.sleep(1)

        panel = page.query_selector('div[jsname="Pa5DKe"]')
        if not panel:
            browser.close()
            raise RuntimeError('❌ Review panel div[jsname="Pa5DKe"] not found')

        print("✓ Panel found!\n")
        
        # First scroll to load reviews
        scroll_panel_element(panel, step_px=400, pause_ms=400, max_no_growth=8)

        # Extract reviews
        reviews = extract_reviews_from_panel(panel)

        # Try to get more reviews if needed
        attempts = 0
        while len(reviews) < max_reviews and attempts < 3:
            attempts += 1
            print(f"🔄 Attempt {attempts} to get more reviews...")
            scroll_panel_element(panel, step_px=400, pause_ms=400, max_no_growth=5)
            reviews = extract_reviews_from_panel(panel)

        browser.close()
        print("🏁 Browser closed\n")
        return reviews[:max_reviews]


def save_csv(reviews: List[str], out_path: str):
    """Save reviews to CSV file"""
    with open(out_path, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["review"])
        for r in reviews:
            writer.writerow([r])
    print(f"💾 Saved {len(reviews)} reviews to {out_path}")


def main(argv=None):
    argv = argv or sys.argv[1:]
    
    # Use hardcoded URL by default, or accept URL from first argument
    url = argv[0] if argv and not argv[0].startswith("--") else URL
    out = argv[1] if len(argv) >= 2 and not argv[1].startswith("--") else "reviews_playwright.csv"
    headless = False
    max_reviews = 200

    for a in argv[1:]:
        if a.lower() == "--no-headless":
            headless = False
        elif a.isdigit():
            max_reviews = int(a)

    print("\n" + "="*70)
    print("GOOGLE TRAVEL REVIEWS SCRAPER")
    print("="*70)
    print(f"📌 Headless: {headless}")
    print(f"🎯 Max reviews: {max_reviews}")
    print("="*70)
    
    reviews = crawl(url, max_reviews=max_reviews, headless=headless)
    print(f"\n✅ COMPLETE: Collected {len(reviews)} reviews")
    save_csv(reviews, out)


if __name__ == "__main__":
    main()
