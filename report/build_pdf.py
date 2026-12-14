"""Build report/report.pdf from report/report.md (needs: pip install markdown; uses Microsoft Edge or Chrome).

    python3 report/build_pdf.py

The PDF contains the report (chapters 1 to 6) followed by appendices: A figures, B error analysis (Task 7),
C the worked Viterbi example. Everything is read from the repository files, so re-run it after any change.
"""
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
OUT_HTML = REPORT / "report_build.html"
OUT_PDF = REPORT / "report.pdf"

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.42; color: #1b1f24; }
h1 { font-size: 21pt; color: #1F2A44; border-bottom: 3px solid #0B7A75; padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 15pt; color: #1F2A44; margin-top: 22px; border-bottom: 1px solid #c9d3dd; padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 12pt; color: #0B7A75; margin-top: 16px; page-break-after: avoid; }
h4 { font-size: 10.5pt; margin-top: 12px; page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
table { border-collapse: collapse; margin: 8px 0 12px 0; width: 100%; font-size: 9.2pt; page-break-inside: avoid; }
th { background: #1F2A44; color: #fff; text-align: left; padding: 4px 6px; }
td { border: 1px solid #d5dde5; padding: 3px 6px; vertical-align: top; }
tr:nth-child(even) td { background: #f3f6f9; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; background: #eef2f6; padding: 0 3px; border-radius: 3px; }
pre { background: #f3f6f9; border: 1px solid #d5dde5; padding: 8px 10px; font-size: 8.6pt; line-height: 1.3; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid #0B7A75; margin: 10px 0; padding: 4px 12px; background: #eef6f5; color: #33414d; }
hr { border: 0; border-top: 1px solid #c9d3dd; margin: 14px 0; }
img { max-width: 100%; }
figure { margin: 10px 0 16px 0; text-align: center; page-break-inside: avoid; }
figcaption { font-size: 9pt; color: #55606b; margin-top: 4px; }
.appendix { page-break-before: always; }
.cover { text-align: center; padding-top: 70mm; page-break-after: always; }
.cover h1 { border: 0; font-size: 26pt; }
.cover p { font-size: 12pt; color: #33414d; }
.ethiopic, :lang(am) { font-family: Nyala, 'Noto Sans Ethiopic', 'Abyssinica SIL', sans-serif; }
"""


def md_to_html(text):
    # the markdown library needs a blank line before a list that follows a paragraph
    text = re.sub(r"^(?!- |\* |\d+\. |[|>#`])([^\n]+)\n(- |\d+\. )", r"\1\n\n\2", text, flags=re.M)
    return markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])


def demote(text, levels=1):
    """Shift markdown headings down so appendices nest under their own title."""
    return re.sub(r"^(#+) ", lambda m: "#" * (len(m.group(1)) + levels) + " ", text, flags=re.M)


def figure(path, caption):
    return (f'<figure><img src="{path.resolve().as_uri()}" alt="{html.escape(caption)}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def find_browser():
    for candidate in BROWSERS:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    sys.exit("No Edge or Chrome found; open report/report_build.html in a browser and print it to PDF.")


def main():
    main_text = (REPORT / "report.md").read_text(encoding="utf-8")
    title = main_text.splitlines()[0].lstrip("# ").strip()
    body = md_to_html(main_text)

    figures = "".join([
        figure(ROOT / "outputs" / "parameters" / "A_heatmap.png",
               "Figure A1. Transition probabilities A(previous tag to current tag) of the final model (alpha = 0.01, k = 1)."),
        figure(ROOT / "outputs" / "evaluation" / "confusion_matrix.png",
               "Figure A2. Row-normalised confusion matrix of the HMM on the WIC test set (rows: gold tag, columns: predicted tag)."),
    ])
    error_text = (REPORT / "error_analysis.md").read_text(encoding="utf-8")
    worked = (ROOT / "outputs" / "viterbi" / "worked_example.txt").read_text(encoding="utf-8")

    html_doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{CSS}</style></head><body>
{body}
<div class="appendix"><h2>Appendix A. Figures</h2>{figures}</div>
<div class="appendix"><h2>Appendix B. Error analysis (Task 7)</h2>{md_to_html(demote(error_text.split(chr(10), 1)[1], 1))}</div>
<div class="appendix"><h2>Appendix C. Worked Viterbi example (outputs/viterbi/worked_example.txt)</h2>
<pre>{html.escape(worked)}</pre></div>
</body></html>"""
    OUT_HTML.write_text(html_doc, encoding="utf-8")

    browser = find_browser()
    OUT_PDF.unlink(missing_ok=True)
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT_PDF}", OUT_HTML.resolve().as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    OUT_HTML.unlink()
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
