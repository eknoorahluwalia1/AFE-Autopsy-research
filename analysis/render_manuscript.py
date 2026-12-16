"""Render the internal Markdown manuscript to a paginated PDF using Chrome."""

from __future__ import annotations

import argparse
import base64
import html
import re
import tempfile
from pathlib import Path
from urllib.parse import quote, urlsplit

import fitz
from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

REPOSITORY = "https://github.com/therealkingcob/AFE-Autopsy-research"
CSS = """
@page { size: A4; margin: 18mm 17mm 19mm; }
* { box-sizing: border-box; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10pt;
       line-height: 1.38; color: #20242a; margin: 0; }
h1, h2, h3 { font-family: Arial, sans-serif; color: #17324d; line-height: 1.2;
             break-after: avoid; page-break-after: avoid; }
h1 { font-size: 21pt; margin: 0 0 14pt; }
h2 { font-size: 15pt; margin: 16pt 0 6pt; border-bottom: 1px solid #b4c3cf; }
h3 { font-size: 12pt; margin: 12pt 0 5pt; }
p { margin: 0 0 7pt; orphans: 3; widows: 3; }
li { margin-bottom: 3pt; } ul, ol { padding-left: 20pt; }
a { color: #17517e; text-decoration: none; overflow-wrap: anywhere; }
figure { margin: 9pt 0 10pt; break-inside: avoid; page-break-inside: avoid; }
figure img { display: block; max-width: 100%; max-height: 125mm; margin: 0 auto 4pt; }
figcaption { font-size: 8.7pt; color: #374452; line-height: 1.3; }
table { width: 100%; border-collapse: collapse; margin: 7pt 0 9pt; font-size: 8.5pt;
        line-height: 1.25; }
thead { display: table-header-group; }
tr { break-inside: avoid; } th, td { padding: 4pt; border-bottom: 1px solid #c7d1d9;
                                     vertical-align: top; text-align: left; }
th { background: #e8eff4; font-family: Arial, sans-serif; }
"""


def render(manuscript: Path, output: Path, ref: str) -> None:
    manuscript = manuscript.resolve()
    root = manuscript.parent.parent
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    body = markdown.render(manuscript.read_text(encoding="utf-8"))
    def vector_image(match: re.Match[str]) -> str:
        source = html.unescape(match.group(1))
        image = (manuscript.parent / source).resolve()
        image.relative_to(root)
        vector = image.with_suffix(".pdf")
        if not vector.is_file():
            return match.group(0)
        with fitz.open(vector) as pdf:
            if len(pdf) != 1:
                raise ValueError(f"Expected a single-page figure: {vector}")
            svg = pdf[0].get_svg_image().encode("utf-8")
        encoded = base64.b64encode(svg).decode("ascii")
        return f'src="data:image/svg+xml;base64,{encoded}"'

    body = re.sub(r'src="([^"]+)"', vector_image, body)
    body = re.sub(
        r"<p>(<img [^>]+>)</p>\s*<p>(<em>Figure \d+\..*?</em>)</p>",
        r"<figure>\1<figcaption>\2</figcaption></figure>", body, flags=re.DOTALL,
    )
    def link(match: re.Match[str]) -> str:
        href = html.unescape(match.group(1))
        if urlsplit(href).scheme or href.startswith("#"):
            return match.group(0)
        path, sep, anchor = href.partition("#")
        target = (manuscript.parent / path).resolve().relative_to(root).as_posix()
        url = f"{REPOSITORY}/blob/{quote(ref, safe='/')}/{quote(target)}"
        return f'<a href="{html.escape(url + (sep + anchor if sep else ""), quote=True)}">'

    body = re.sub(r'<a href="([^"]+)">', link, body)
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<base href="{manuscript.parent.as_uri()}/"><style>{CSS}</style></head><body>'
        f"{body}</body></html>"
    )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "manuscript.html"
        source.write_text(document, encoding="utf-8")
        with sync_playwright() as browser:
            chrome = browser.chromium.launch(channel="chrome", headless=True)
            page = chrome.new_page()
            page.goto(source.as_uri(), wait_until="load")
            broken = page.locator("img").evaluate_all(
                "images => images.filter(image => !image.complete || !image.naturalWidth)"
                ".map(image => image.src)"
            )
            if broken:
                raise ValueError(f"Images failed to load: {broken}")
            page.pdf(
                path=str(output), format="A4", prefer_css_page_size=True,
                print_background=True, display_header_footer=True,
                header_template="<span></span>",
                footer_template=(
                    '<div style="font:8px Arial;color:#52616d;width:100%;text-align:center">'
                    'Internal manuscript &nbsp; | &nbsp; <span class="pageNumber"></span>'
                    ' / <span class="totalPages"></span></div>'
                ),
            )
            chrome.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, default=Path("paper/manuscript.md"))
    parser.add_argument("--output", type=Path, default=Path("paper/manuscript.pdf"))
    parser.add_argument("--ref", default="codex/publication-integration")
    args = parser.parse_args()
    render(args.manuscript, args.output, args.ref)


if __name__ == "__main__":
    main()
