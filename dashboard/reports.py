"""Downloadable claim reports generated from grounded analysis text."""

from __future__ import annotations

import html
import io
import textwrap

from dashboard.storytelling import report_text


def html_report(analysis: dict, level: str = "simple") -> str:
    body = html.escape(report_text(analysis, level=level)).replace("\n", "<br>\n")
    title = html.escape(f"Claim analysis {analysis['claim_id']}")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: Georgia, serif; max-width: 760px; margin: 2rem auto; color: #142033; line-height: 1.5; }}
    h1 {{ font-size: 1.6rem; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p>{body}</p>
</body>
</html>
"""


def pdf_report(analysis: dict, level: str = "simple") -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    text = report_text(analysis, level=level)
    wrapped: list[str] = []
    for line in text.splitlines():
        wrapped.extend(textwrap.wrap(line, width=92) or [""])
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        for start in range(0, max(len(wrapped), 1), 42):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(0.08, 0.95, "\n".join(wrapped[start : start + 42]), va="top", family="sans-serif", fontsize=9)
            pdf.savefig(figure)
            plt.close(figure)
    return buffer.getvalue()
