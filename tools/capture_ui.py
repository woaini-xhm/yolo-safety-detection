"""Capture the running Gradio interface with a real uploaded result."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="docs/images/ui.png")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=1200)
    args = parser.parse_args()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=EDGE, headless=True)
        page = browser.new_page(
            viewport={"width": args.width, "height": args.height},
            device_scale_factor=1,
        )
        page.goto(args.url, wait_until="networkidle", timeout=120000)
        page.locator("input[type=file]").first.set_input_files(str(Path(args.image).resolve()))
        page.wait_for_timeout(3000)
        page.get_by_role("button", name="开始检测").click()
        # Poll explicitly; this is more robust than wait_for_function in some
        # Gradio 6 + headless Edge combinations.
        for _ in range(75):
            page.wait_for_timeout(2000)
            if "共检测到人员" in page.locator("body").inner_text():
                break
        else:
            raise TimeoutError("Detection result did not appear in the Gradio page")
        page.wait_for_timeout(1500)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(output), full_page=False)
        browser.close()
    print(f"Saved UI screenshot to {output}")


if __name__ == "__main__":
    main()
