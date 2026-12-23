import sys
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    if len(sys.argv) < 3:
        print("Usage: python render_pdf.py <input.html> <output.pdf>", file=sys.stderr)
        sys.exit(1)

    html_path = Path(sys.argv[1]).resolve()
    pdf_path = Path(sys.argv[2]).resolve()

    warnings = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--allow-file-access-from-files"])
        page = browser.new_page(viewport={"width": 560, "height": 794})
        page.on(
            "console",
            lambda m: warnings.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") else None,
        )

        page.goto(html_path.as_uri(), wait_until="networkidle")
        page.emulate_media(media="print")
        font_report = page.evaluate("""async () => {
            await document.fonts.ready;
            const list = [...document.fonts].map(f => `${f.family} (${f.weight}): ${f.status}`);
            const computed = getComputedStyle(document.querySelector('.book-wrapper')).fontFamily;
            return { list, computed };
        }""")

        page.pdf(
            path=str(pdf_path),
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()

    print("Computed font-family:", font_report["computed"])
    if font_report["list"]:
        print("Loaded @font-face entries:", ", ".join(font_report["list"]))
    if warnings:
        print("Chromium font/console warnings:\n" + "\n".join(warnings))


if __name__ == "__main__":
    main()