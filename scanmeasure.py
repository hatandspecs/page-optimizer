"""Measure a sheet-music scan: everything scanmodel.ScanProfile needs to
imitate it, and the numbers `synthetic_scan.py check` compares.

Spread is read from the music itself, which every lead sheet supplies:

- Edge spread (ESF), separately along y and x: edges of solid strokes 4 to
  8 px thick (at the half-ink level) with paper 3 to 6 px beyond, whose neighbors 2 px either side
  share the edge within 1 px, so the edge is straight and square to the
  axis. y edges come mostly from beams and horizontal strokes, x edges from
  vertical strokes of lettering and chord symbols. Each profile is aligned
  on its own 50% crossing and averaged on a 0.1 px grid, which recovers
  sub-pixel shape from many differently phased samples. The ESF does not
  depend on how thick the original stroke was, so it measures the scanner.
- Line spread along y from staff lines: columns where only the line crosses
  a window of +-0.5 staff space, aligned on their darkness centroid. This
  depends on the engraved line width as well as the scanner.
- Line spread along x from thin vertical lines (stems, barlines), for
  reference only; their width is the engraver's.

All profiles are in output gray, after the scanner's tone curve.
"""
from __future__ import annotations

import io

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage

import staff as staffmod

GRID = np.arange(-4, 4.001, 0.1)       # px across an edge or line
PAPER_MIN = 235                         # gray a pixel beyond an edge must reach
PROFILES = ("esf_y", "esf_x", "line_y", "line_x")


# --------------------------------------------------------------------------
# Reading a reference
# --------------------------------------------------------------------------

def reference_page(doc: pymupdf.Document, pno: int, scan_ppi: float | None = None) -> dict:
    """The scan image on a page at native pixels, with how the PDF shows it.
    The scan resolution comes from scan_ppi, else from assuming the scan
    covers a sheet the size of the PDF page."""
    page = doc[pno]
    images = page.get_images(full=True)
    if not images:
        raise ValueError(f"page {pno + 1} has no image")
    xref = max(images, key=lambda i: i[2] * i[3])[0]
    raw = doc.extract_image(xref)
    im = Image.open(io.BytesIO(raw["image"]))
    qtable = None
    if raw["ext"] in ("jpg", "jpeg") and getattr(im, "quantization", None):
        qtable = list(im.quantization[0])
    gray = np.asarray(im.convert("L")).astype(float)
    if scan_ppi is None:
        # the image's own density tag is unreliable (the reference book's
        # says 100 ppi, which would make its pages 12.75 in wide)
        scan_ppi = gray.shape[1] / (page.rect.width / 72)
    rect = page.get_image_rects(xref)[0]
    return dict(gray=gray, ppi=float(scan_ppi), qtable=qtable,
                page_pt=(page.rect.width, page.rect.height),
                display_box_pt=(rect.x0, rect.y0, rect.x1, rect.y1),
                sheet_in=(gray.shape[1] / scan_ppi, gray.shape[0] / scan_ppi))


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def edge_spread(g: np.ndarray, axis: int, ink: float, paper: float) -> tuple[np.ndarray, int]:
    """Mean edge profile across edges perpendicular to `axis` (0: profile
    along y), paper side first, aligned on the 50% crossing."""
    a = g if axis == 0 else g.T
    mask = a < (ink + paper) / 2
    half = (ink + paper) / 2
    runs = [_runs(mask[:, x]) for x in range(a.shape[1])]
    acc, n = np.zeros_like(GRID), 0
    for x in range(2, a.shape[1] - 2):
        col = a[:, x]
        for s, e in runs[x]:
            if not 4 <= e - s <= 8 or s < 7 or e > a.shape[0] - 7:
                continue
            # paper 3 to 6 px beyond the half-ink crossing (closer than that
            # a blurry scan has not reached paper yet)
            if col[s - 6:s - 2].min() < PAPER_MIN or col[e + 2:e + 6].min() < PAPER_MIN:
                continue
            if not all(any(abs(s2 - s) <= 1 and abs(e2 - e) <= 1 for s2, e2 in runs[x + d])
                       for d in (-2, 2)):
                continue
            for prof in (col[s - 6:s + 4], col[e + 5:e - 5:-1]):
                i = int(np.argmax(prof < half))
                if i == 0:
                    continue
                c = i - 1 + (prof[i - 1] - half) / (prof[i - 1] - prof[i])
                acc += np.interp(GRID, np.arange(len(prof)) - c, prof)
                n += 1
    return acc / max(n, 1), n


def staff_line_spread(g: np.ndarray, staves: list[dict], space: float,
                      paper: float) -> tuple[np.ndarray, int]:
    half = 0.5 * space
    off = np.arange(-int(np.ceil(half)) - 1, int(np.ceil(half)) + 2)
    acc, n = np.zeros_like(GRID), 0
    for st in staves:
        for i in range(5):
            for x in range(int(st["x0"]) + 3, int(st["x1"]) - 3):
                yc = st["a"][i] + st["b"][i] * x
                ys = yc + off
                col = ndimage.map_coordinates(g, [ys, np.full(len(ys), float(x))], order=1)
                if min(col[0], col[-1]) < paper - 12:
                    continue
                if min(g[int(round(yc + s * half)), x + dx] for s in (-1, 1) for dx in (-2, 2)) < paper - 12:
                    continue
                d = np.clip(paper - col, 0, None)
                if d.sum() <= 0:
                    continue
                c = (d * off).sum() / d.sum()
                acc += np.interp(GRID, off - c, col, left=col[0], right=col[-1])
                n += 1
    return acc / max(n, 1), n


def thin_x_spread(g: np.ndarray, ink: float, paper: float) -> tuple[np.ndarray, int]:
    mask = g < (ink + paper) / 2
    acc, n = np.zeros_like(GRID), 0
    for y in range(4, g.shape[0] - 4):
        row = g[y]
        for s, e in _runs(mask[y]):
            if not 1 <= e - s <= 3 or s < 6 or e > g.shape[1] - 6:
                continue
            if row[s - 5:s - 1].min() < PAPER_MIN or row[e + 1:e + 5].min() < PAPER_MIN:
                continue
            if not (mask[y - 3, s:e].any() and mask[y + 3, s:e].any()):
                continue
            seg = row[s - 5:e + 5]
            d = np.clip(paper - seg, 0, None)
            c = (d * np.arange(len(seg))).sum() / d.sum()
            acc += np.interp(GRID, np.arange(len(seg)) - c, seg)
            n += 1
    return acc / max(n, 1), n


def width_10_90(esf: np.ndarray) -> float:
    lo, hi = esf.min(), esf.max()
    f = (hi - esf) / (hi - lo)
    return float(GRID[np.argmax(f >= 0.9)] - GRID[np.argmax(f >= 0.1)])


# --------------------------------------------------------------------------
# One scan image
# --------------------------------------------------------------------------

def measure_gray(g: np.ndarray, ppi: float, profiles: bool = True) -> dict:
    """Scalars and (optionally) spread profiles for one scan image."""
    staves, space = staffmod.detect_staves_src(g, ppi)
    paper = float(np.percentile(g, 75))
    mask = g < (paper + np.percentile(g, 1)) / 2
    solid = ndimage.binary_erosion(mask, iterations=max(2, int(round(space * 0.25))))
    ink = float(np.median(g[solid])) if solid.any() else float(np.percentile(g, 1))
    blank = ~ndimage.binary_dilation(mask, iterations=8)
    noise = float((g - ndimage.median_filter(g, 5))[blank].std())
    # isolated marks: dust, or punctuation and dots; counted by size
    lab, nlab = ndimage.label(g < 200)
    sizes = ndimage.sum(np.ones_like(g), lab, range(1, nlab + 1))
    near = ndimage.binary_dilation(np.isin(lab, np.where(sizes > 30)[0] + 1), iterations=6)
    iso = [s for i, (s, o) in enumerate(zip(sizes, ndimage.find_objects(lab)))
           if s <= 30 and not near[o].any()]
    rows = np.where(mask.any(1))[0]
    out = dict(ppi=ppi, staves=len(staves), staff_space_px=float(space), paper=paper, ink=ink,
               noise=noise, specks_small=int(sum(s < 10 for s in iso)),
               specks_10_30=int(sum(s >= 10 for s in iso)),
               ink_top_in=float(rows[0] / ppi) if rows.size else 0.0)
    if staves:
        x0 = float(np.median([s["x0"] for s in staves]))
        x1 = float(np.median([s["x1"] for s in staves]))
        out.update(staff_x0_in=x0 / ppi, staff_x1_in=x1 / ppi,
                   staff_length_in=(x1 - x0) / ppi, staff_center_x_in=(x0 + x1) / 2 / ppi)
    if profiles:
        prof = dict(esf_y=edge_spread(g, 0, ink, paper), esf_x=edge_spread(g, 1, ink, paper),
                    line_y=staff_line_spread(g, staves, space, paper) if staves else (np.zeros_like(GRID), 0),
                    line_x=thin_x_spread(g, ink, paper))
        out["profiles"] = {k: v[0] for k, v in prof.items()}
        out["counts"] = {k: v[1] for k, v in prof.items()}
        lp = out["profiles"]["line_y"]
        if out["counts"]["line_y"]:
            edge = float(np.mean([lp[:5].mean(), lp[-5:].mean()]))
            depth = edge - lp
            above = GRID[depth >= depth.max() / 2]
            out.update(line_y_min=float(lp.min()), line_y_fwhm_px=float(above.max() - above.min()),
                       line_y_eqw_px=float(depth.sum() * 0.1 / (edge - ink)))
        for k in ("esf_y", "esf_x"):
            if out["counts"][k]:
                out[f"{k}_10_90_px"] = width_10_90(out["profiles"][k])
                out[f"{k}_plateau"] = float(out["profiles"][k].min())
    return out


def combine(results: list[dict]) -> dict:
    """Average several pages: scalars by mean, profiles weighted by count."""
    out = {}
    keys = {k for r in results for k, v in r.items() if isinstance(v, (int, float))}
    for k in sorted(keys):
        vals = [r[k] for r in results if k in r]
        out[k] = float(np.mean(vals))
    if all("profiles" in r for r in results):
        out["profiles"], out["counts"] = {}, {}
        for k in PROFILES:
            n = sum(r["counts"][k] for r in results)
            out["counts"][k] = int(n)
            if n:
                out["profiles"][k] = sum(r["profiles"][k] * r["counts"][k] for r in results) / n
    return out


def measure_reference(path: str, pages: list[int], scan_ppi: float | None = None) -> dict:
    """Measure 1-based `pages` of a scanned PDF; adds layout and the JPEG table."""
    doc = pymupdf.open(path)
    res, refs = [], []
    for p in pages:
        ref = reference_page(doc, p - 1, scan_ppi)
        refs.append(ref)
        res.append(measure_gray(ref["gray"], ref["ppi"]))
    out = combine(res)
    r0 = refs[0]
    out.update(qtable=r0["qtable"], page_pt=r0["page_pt"], display_box_pt=r0["display_box_pt"],
               sheet_in=r0["sheet_in"], pages=list(pages))
    return out
