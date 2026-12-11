"""Render terminal output into macOS-style terminal screenshot PNGs and build a DOCX report."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Sequence

from docx import Document
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw, ImageFont


def _load_mono_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_terminal_screenshots(
    terminal_text: str,
    out_dir: Path,
    lines_per_image: int = 38,
    max_cols: int = 104,
) -> list[Path]:
    """Render terminal text into dark-theme terminal screenshot PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _load_mono_font(16)
    title_font = _load_mono_font(14)

    wrapped_lines: list[str] = []
    for raw_line in terminal_text.splitlines():
        if not raw_line:
            wrapped_lines.append("")
        else:
            wrapped_lines.extend(textwrap.wrap(raw_line, width=max_cols, replace_whitespace=False) or [""])

    pages = [
        wrapped_lines[i : i + lines_per_image]
        for i in range(0, max(1, len(wrapped_lines)), lines_per_image)
    ]

    img_paths: list[Path] = []
    w = 1120
    line_h = 24
    header_h = 44
    pad_x = 24
    pad_y = 20

    for idx, page_lines in enumerate(pages, start=1):
        h = header_h + pad_y * 2 + max(len(page_lines), 10) * line_h
        img = Image.new("RGB", (w, h), color=(22, 27, 34))
        draw = ImageDraw.Draw(img)

        # Window title bar
        draw.rectangle([(0, 0), (w, header_h)], fill=(33, 38, 45))
        draw.line([(0, header_h), (w, header_h)], fill=(48, 54, 61), width=1)
        # macOS traffic lights
        draw.ellipse([(16, 15), (28, 27)], fill=(255, 95, 86))
        draw.ellipse([(36, 15), (48, 27)], fill=(255, 189, 46))
        draw.ellipse([(56, 15), (68, 27)], fill=(39, 201, 63))
        draw.text(
            (w // 2 - 150, 13),
            f"zsh — .venv/bin/python run_all.py  (Part {idx}/{len(pages)})",
            fill=(139, 148, 158),
            font=title_font,
        )

        y = header_h + pad_y
        for line in page_lines:
            color = (230, 237, 243)
            if line.startswith("===") or line.startswith("[STEP"):
                color = (88, 166, 255)
            elif line.startswith("Query:") or line.startswith("Answer:"):
                color = (126, 231, 135)
            elif line.startswith("|") or line.startswith("Method"):
                color = (255, 211, 105)
            draw.text((pad_x, y), line, fill=color, font=font)
            y += line_h

        out_path = out_dir / f"terminal_output_part_{idx}.png"
        img.save(out_path)
        img_paths.append(out_path)

    return img_paths


def build_output_document(
    docx_path: Path,
    pdf_report_path: Path,
    screenshot_paths: Sequence[Path],
    eval_results: dict[str, dict[str, float]],
    summary_stats: dict[str, str | int],
) -> None:
    """Create a DOCX report (and PDF copy of screenshots) with terminal screenshots."""
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    doc.add_heading("Hybrid RAG Pipeline — Execution & Evaluation Report", level=0)
    doc.add_paragraph(
        "This document contains the execution summary, 5-method evaluation results, "
        "and terminal output screenshots for the Hybrid RAG pipeline built on a 12-page "
        "image-based PDF."
    )

    doc.add_heading("1. Pipeline Configuration & Execution Summary", level=1)
    for key, val in summary_stats.items():
        p = doc.add_paragraph(style="List Bullet")
        run_k = p.add_run(f"{key}: ")
        run_k.bold = True
        p.add_run(str(val))

    doc.add_heading("2. Evaluation Results (5 Evaluation Methods)", level=1)
    metrics = list(next(iter(eval_results.values())).keys())
    table = doc.add_table(rows=1 + len(eval_results), cols=1 + len(metrics))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Retriever"
    for j, m in enumerate(metrics, start=1):
        hdr_cells[j].text = m

    for i, (method_name, scores) in enumerate(eval_results.items(), start=1):
        row_cells = table.rows[i].cells
        row_cells[0].text = method_name
        for j, m in enumerate(metrics, start=1):
            row_cells[j].text = f"{scores[m]:.4f}"

    doc.add_heading("3. Terminal Output Screenshots", level=1)
    for idx, img_path in enumerate(screenshot_paths, start=1):
        p = doc.add_paragraph(f"Screenshot {idx}: {img_path.name}")
        p.runs[0].bold = True
        p.runs[0].font.size = Pt(11)
        doc.add_picture(str(img_path), width=Inches(6.5))

    doc.save(str(docx_path))

    # Also save a multi-page PDF of the terminal screenshots for convenience
    if screenshot_paths:
        pil_imgs = [Image.open(p).convert("RGB") for p in screenshot_paths]
        pil_imgs[0].save(
            pdf_report_path,
            save_all=True,
            append_images=pil_imgs[1:],
            resolution=150.0,
        )
