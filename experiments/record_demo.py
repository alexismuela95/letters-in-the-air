"""Record the demo page as an animation for the README. It needs Microsoft Edge, Playwright and Pillow.

Usage: python experiments/record_demo.py      (writes images/demo.gif)
"""
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
# Corners of each letter, as a fraction of the drawing area.
PATHS = {"Z": [(.2, .2), (.8, .19), (.22, .8), (.82, .79)], "V": [(.2, .15), (.49, .85), (.8, .14)]}


def main():
    frames, times = [], []

    def photo(page, duration):
        frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB").resize((900, 832), Image.LANCZOS))
        times.append(duration)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1060, "height": 980})
        page.goto((ROOT / "demo" / "index.html").as_uri())
        area = page.locator("#pad").bounding_box()
        for corners in PATHS.values():
            points = [(a[0] + (b[0] - a[0]) * i / 5, a[1] + (b[1] - a[1]) * i / 5) for a, b in zip(corners, corners[1:]) for i in range(5)] + [corners[-1]]
            for i, (x, y) in enumerate(points):
                page.mouse.move(area["x"] + x * area["width"], area["y"] + y * area["height"])
                if i == 0:
                    page.mouse.down()
                photo(page, 90)
            page.mouse.up()
            times[-1] = 1800
        page.evaluate("choose('live'); clearInterval(timer)")
        for n in (17, 38):
            for part in (.1, .25, .4, .55, .7, .85, 1):
                page.evaluate(f"chosen = {n}; showTest({part})")
                photo(page, 110)
            times[-1] = 2200
        browser.close()
    palette = frames[-1].quantize(64)
    small = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    small[0].save(ROOT / "images" / "demo.gif", save_all=True, append_images=small[1:], duration=times, loop=0, optimize=True)
    frames[-1].save(ROOT / ".tmp" / "last.png") if (ROOT / ".tmp").exists() else None


if __name__ == "__main__":
    main()
