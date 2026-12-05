"""Trace a 1-bit page bitmap to vector outlines and return a one-page PDF.

The PDF page is exactly the bitmap's size at `dpi`, so the caller can place it
with show_pdf_page into the same rectangle the bitmap would have filled.

Two engines:

- the `potrace` command, if it is on PATH (fast, ~1 s per page; Fedora:
  `sudo dnf install potrace`). Not on conda-forge.
- otherwise `potracer`, a pure-Python port (pip, in environment.yaml). It
  takes about a minute for a letter page at 600 dpi in one process, so the
  page is cut at fully blank rows (no symbol is ever split) and the strips
  are traced in parallel.
"""
from __future__ import annotations

import io
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pymupdf
from PIL import Image

TRACE_OPTS = dict(turdsize=2, alphamax=1.0, opttolerance=0.2)


def trace_to_pdf(ink: np.ndarray, dpi: int, engine: str = "auto") -> tuple[bytes, str]:
    """Trace `ink` (True = ink) and return (pdf_bytes, description)."""
    t0 = time.time()
    exe = shutil.which("potrace")
    if engine == "cli" or (engine == "auto" and exe):
        if not exe:
            raise RuntimeError("potrace command not found")
        data = _trace_cli(exe, ink, dpi)
        return data, f"vectorized (potrace command, {time.time() - t0:.0f}s)"
    data, ncurves = _trace_potracer(ink, dpi)
    return data, f"vectorized (potracer, {ncurves} outlines, {time.time() - t0:.0f}s)"


# --------------------------------------------------------------------------
# potrace command
# --------------------------------------------------------------------------

def _trace_cli(exe: str, ink: np.ndarray, dpi: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(~ink).convert("1").save(buf, "PPM")  # P4 PBM, black = ink
    cmd = [exe, "-", "-b", "pdf", "-o", "-", "-r", str(dpi), "-M", "0",
           "-t", str(TRACE_OPTS["turdsize"]), "-a", str(TRACE_OPTS["alphamax"]),
           "-O", str(TRACE_OPTS["opttolerance"])]
    out = subprocess.run(cmd, input=buf.getvalue(), capture_output=True, check=True).stdout
    # Normalize: guarantee the page is exactly the bitmap size.
    src = pymupdf.open("pdf", out)
    h, w = ink.shape
    doc = pymupdf.open()
    page = doc.new_page(width=w * 72.0 / dpi, height=h * 72.0 / dpi)
    page.show_pdf_page(page.rect, src, 0)
    return doc.tobytes(deflate=True, garbage=3)


# --------------------------------------------------------------------------
# potracer (pure Python), parallel over blank-row strips
# --------------------------------------------------------------------------

def _cut_rows(ink: np.ndarray, pieces: int) -> list[tuple[int, int]]:
    """Split rows into about `pieces` strips, cutting only at fully blank rows."""
    h = ink.shape[0]
    blank = np.where(~ink.any(axis=1))[0]
    if pieces <= 1 or blank.size == 0:
        return [(0, h)]
    cuts = []
    for k in range(1, pieces):
        target = k * h / pieces
        c = int(blank[np.argmin(np.abs(blank - target))])
        if (not cuts or c > cuts[-1]) and 0 < c < h:
            cuts.append(c)
    bounds = [0] + cuts + [h]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _trace_strip(args):
    """Worker: trace one strip; return curves as plain tuples in page pixels."""
    strip, y0 = args
    import potrace  # potracer
    if not strip.any():
        return []
    path = potrace.Bitmap(~strip).trace(**TRACE_OPTS)  # potracer traces False as shape
    curves = []
    for c in path.curves:
        segs = []
        for s in c.segments:
            if s.is_corner:
                segs.append(("L", (s.c.x, s.c.y + y0), (s.end_point.x, s.end_point.y + y0)))
            else:
                segs.append(("C", (s.c1.x, s.c1.y + y0), (s.c2.x, s.c2.y + y0),
                             (s.end_point.x, s.end_point.y + y0)))
        curves.append(((c.start_point.x, c.start_point.y + y0), segs))
    return curves


def _trace_potracer(ink: np.ndarray, dpi: int) -> tuple[bytes, int]:
    workers = max(1, (os.cpu_count() or 1))
    strips = _cut_rows(ink, workers * 4)
    jobs = [(np.ascontiguousarray(ink[a:b]), a) for a, b in strips]
    if workers > 1 and len(jobs) > 1 and sys.platform.startswith("linux"):
        with mp.get_context("fork").Pool(workers) as pool:
            results = pool.map(_trace_strip, jobs)
    else:
        results = [_trace_strip(j) for j in jobs]

    h, w = ink.shape
    k = 72.0 / dpi
    doc = pymupdf.open()
    page = doc.new_page(width=w * k, height=h * k)
    n = 0
    for curves in results:
        if not curves:
            continue
        shape = page.new_shape()
        for start, segs in curves:
            p = pymupdf.Point(start[0] * k, start[1] * k)
            for seg in segs:
                if seg[0] == "L":
                    c = pymupdf.Point(seg[1][0] * k, seg[1][1] * k)
                    e = pymupdf.Point(seg[2][0] * k, seg[2][1] * k)
                    shape.draw_line(p, c)
                    shape.draw_line(c, e)
                else:
                    c1 = pymupdf.Point(seg[1][0] * k, seg[1][1] * k)
                    c2 = pymupdf.Point(seg[2][0] * k, seg[2][1] * k)
                    e = pymupdf.Point(seg[3][0] * k, seg[3][1] * k)
                    shape.draw_bezier(p, c1, c2, e)
                p = e
            n += 1
        # Outlines and holes alternate in nesting: even-odd fills them right.
        shape.finish(color=None, fill=(0, 0, 0), even_odd=True, closePath=False)
        shape.commit()
    return doc.tobytes(deflate=True, garbage=3), n
