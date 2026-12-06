#!/usr/bin/env python3
"""Crop, scale and resample PDF pages so their content fills a sheet of paper.

For each selected page:

1. Acquire the content at its best available quality.
   - A page that is one scanned image is read as the image's native pixels,
     not a render of the page, so nothing is resampled twice and the scan's own
     aspect ratio is kept even if the PDF displays it stretched.
   - A page with no images is pure vector content. It is placed as vectors and
     never rasterized, so it stays sharp at any size.
   - Anything else is rendered at the output resolution.
2. Find the content's bounding box: paper level and ink threshold estimated
   from the page itself, specks and scanner-edge shadows ignored.
3. Scale the box uniformly to the largest size that fits inside the margins of
   the target sheet, then center it.
4. Resample raster content to the output DPI. Line art is flattened (uneven
   paper tone removed), level-stretched, Lanczos-upsampled, and by default
   thresholded to 1-bit, which turns soft 150 dpi edges into clean 600 dpi
   edges. Photos and color are upsampled and lightly sharpened instead.
5. Write a new PDF with one sheet per selected page.

Content-aware steps for 1-bit line art (music), each in its own module:
staff.py redraws staff lines and barlines as vectors, symbols.py averages
repeated symbols for cleaner glyphs, lexicon.py guards that averaging with
OCR and word frequencies, retype.py sets settled lyric words in clean type,
and vectorize.py traces the page to outlines. Presets and the step list are
STEP_ORDER and PRESETS below; --vectorize is a separate switch, on by
default.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

# staff.py, symbols.py and vectorize.py live beside this script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

Image.MAX_IMAGE_PIXELS = None  # 600 dpi letter sheets exceed the default guard

PT_PER_IN = 72.0
MM_PER_IN = 25.4

PAPER_SIZES_IN = {
    "letter": (8.5, 11.0),
    "a4": (210 / MM_PER_IN, 297 / MM_PER_IN),
    "half-letter": (5.5, 8.5),
    "a5": (148 / MM_PER_IN, 210 / MM_PER_IN),
    "legal": (8.5, 14.0),
}
PAPER_ALIASES = {"halfletter": "half-letter", "statement": "half-letter", "us-letter": "letter"}

DETECT_PPI = 150  # resolution content detection works at


# --------------------------------------------------------------------------
# Argument parsing helpers
# --------------------------------------------------------------------------

def parse_pages(spec: str, page_count: int) -> list[int]:
    """Parse '1-10, 15, 17, 20-33, 35' into zero-based page indices.

    Pages are 1-based PDF page numbers (physical pages, not printed folios).
    Open ranges are allowed: '-5' is 1-5, '30-' is 30 to the last page.
    Order is kept as written; a page listed twice is emitted once.
    """
    spec = re.sub(r"\s*-\s*", "-", spec.strip())
    if not spec:
        raise ValueError("empty page specification")
    out: list[int] = []
    seen: set[int] = set()
    for part in re.split(r"[,\s]+", spec):
        if not part:
            continue
        m = re.fullmatch(r"(\d*)-(\d*)", part)
        if m:
            if not m[1] and not m[2]:
                raise ValueError(f"bad page range {part!r}")
            a = int(m[1]) if m[1] else 1
            b = int(m[2]) if m[2] else page_count
        elif part.isdigit():
            a = b = int(part)
        else:
            raise ValueError(f"bad page specification {part!r}")
        if a < 1 or b > page_count:
            raise ValueError(f"page range {part!r} outside 1-{page_count}")
        if a > b:
            raise ValueError(f"page range {part!r} runs backwards")
        for p in range(a, b + 1):
            if p not in seen:
                seen.add(p)
                out.append(p - 1)
    return out


_LENGTH_RE = re.compile(r"\s*([0-9]*\.?[0-9]+)\s*(in|mm|cm|pt)?\s*", re.I)
_UNIT_IN = {"in": 1.0, "mm": 1 / MM_PER_IN, "cm": 10 / MM_PER_IN, "pt": 1 / PT_PER_IN, None: 1.0}


def parse_length(text: str) -> float:
    """'0.25in', '6mm', '18pt' or a bare number (inches) -> inches."""
    m = _LENGTH_RE.fullmatch(text)
    if not m:
        raise ValueError(f"bad length {text!r}")
    unit = m[2].lower() if m[2] else None
    return float(m[1]) * _UNIT_IN[unit]


def parse_paper(text: str) -> tuple[float, float]:
    """Named size or 'WxH' with a unit (e.g. '6x9in', '210x297mm') -> inches."""
    key = text.strip().lower()
    key = PAPER_ALIASES.get(key, key)
    if key in PAPER_SIZES_IN:
        return PAPER_SIZES_IN[key]
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*x\s*([0-9]*\.?[0-9]+)\s*(in|mm|cm|pt)?", key)
    if not m:
        names = ", ".join(PAPER_SIZES_IN)
        raise ValueError(f"unknown paper {text!r}; use one of {names} or WxH[in|mm|cm|pt]")
    u = _UNIT_IN[m[3]] if m[3] else 1.0
    w, h = float(m[1]) * u, float(m[2]) * u
    return (min(w, h), max(w, h))


# --------------------------------------------------------------------------
# Content detection
# --------------------------------------------------------------------------

def to_gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def chroma_of(rgb: np.ndarray) -> np.ndarray | None:
    if rgb.ndim == 2:
        return None
    return (rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)).astype(np.float32)


def paper_and_ink(gray: np.ndarray) -> tuple[float, float]:
    """Paper level (90th percentile) and ink level of a grayscale page.

    Ink is the 5th percentile of the pixels at least 30 levels darker than
    paper, not a percentile of the whole page: on a sparse page (a diagram, a
    line of text) ink is well under 1% of pixels and any whole-page percentile
    lands on paper, which reads as a blank page. Returns ink == paper when
    nothing is darker than paper.
    """
    paper = float(np.percentile(gray, 90))
    darker = gray[gray < paper - 30]
    if darker.size < 16:
        return paper, paper
    return paper, float(np.percentile(darker, 5))


def detect_content(rgb: np.ndarray, ppi: float) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) of the page content in pixels, or None if blank.

    Paper and ink levels come from paper_and_ink(); anything darker than 40% of the way from paper to ink (or strongly
    colored) counts as content. That ignores light scanner smudges and JPEG
    noise. Connected components smaller than about 0.015 in square are specks
    and dropped, as are thin or small components touching the image border,
    which are scanner-edge shadows rather than content.
    """
    gray = to_gray(rgb)
    paper, dark = paper_and_ink(gray)
    mask = np.zeros(gray.shape, bool)
    if paper - dark >= 30:
        mask = gray < paper - max(30.0, 0.4 * (paper - dark))
    chroma = chroma_of(rgb)
    if chroma is not None:
        mask |= chroma > 48
    if not mask.any():
        return None

    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    objs = ndimage.find_objects(lab)
    areas = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    H, W = gray.shape
    min_area = max(4.0, (0.015 * ppi) ** 2)
    thin = 0.08 * ppi
    big = 0.01 * H * W
    x0, y0, x1, y1 = W, H, 0, 0
    for sl, area in zip(objs, areas):
        if sl is None or area < min_area:
            continue
        ys, xs = sl
        h, w = ys.stop - ys.start, xs.stop - xs.start
        touches = ys.start == 0 or xs.start == 0 or ys.stop == H or xs.stop == W
        if touches and (min(h, w) < thin or area < big):
            continue
        x0, y0 = min(x0, xs.start), min(y0, ys.start)
        x1, y1 = max(x1, xs.stop), max(y1, ys.stop)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def classify(rgb: np.ndarray, ppi: float) -> str:
    """'color', 'tone' (grayscale photo/halftone) or 'lineart'.

    Line art can carry plenty of midtones, since a soft or upsampled scan has
    wide gray stroke edges, but they all sit within a stroke-width of paper.
    Erode the non-paper mask by 0.03 in: what survives is thick regions, and a
    photo has midtones there while line art has only solid ink (bold type,
    beams, noteheads). On the 2026-12-05 test scans the thick-midtone fraction
    was 0.05% of the page, against 43% for a synthetic photo; the cutoff is 2%.
    """
    gray = to_gray(rgb)
    paper, dark = paper_and_ink(gray)
    rng = paper - dark
    chroma = chroma_of(rgb)
    if chroma is not None:
        colored = chroma > 40
        if colored.mean() > 0.002:
            nonpaper = gray < paper - 30
            if nonpaper.any() and colored[nonpaper].mean() > 0.05:
                return "color"
    if rng < 30:
        return "lineart"
    nonpaper = gray < paper - 0.2 * rng
    mid = nonpaper & (gray >= dark + 0.35 * rng)
    core = ndimage.binary_erosion(nonpaper, iterations=max(1, round(0.03 * ppi)))
    return "tone" if (mid & core).mean() > 0.02 else "lineart"


# --------------------------------------------------------------------------
# Raster processing
# --------------------------------------------------------------------------

def flatten_background(gray: np.ndarray, ppi: float) -> np.ndarray:
    """Divide out uneven paper tone (yellowing, shading, scanner falloff).

    The background is a grey closing with a 0.5 in element, which erases ink
    strokes narrower than that, on a ~25 ppi subsample. It is floored at 75% of
    the paper level so a large solid black area is never mistaken for paper.
    """
    f = max(1, int(round(ppi / 25)))
    small = gray[::f, ::f]
    k = max(3, int(round(0.5 * ppi / f)))
    bg = ndimage.grey_closing(small, size=(k, k))
    bg = ndimage.uniform_filter(bg, size=k)
    paper = float(np.percentile(gray, 90))
    bg = np.maximum(bg, 0.75 * paper)
    bg_full = np.asarray(
        Image.fromarray(bg.astype(np.float32), "F").resize(
            (gray.shape[1], gray.shape[0]), Image.BILINEAR))
    return np.clip(gray / np.maximum(bg_full, 1.0) * 255.0, 0, 255)


def level_stretch(gray: np.ndarray, white: float) -> np.ndarray:
    """Map ink to 0 and everything within (1-white) of paper to 255."""
    white_pt = 255.0 * white
    ink = gray[gray < 0.8 * white_pt]
    black_pt = float(np.percentile(ink, 2)) if ink.size > 100 else 0.0
    black_pt = min(black_pt, white_pt - 60)
    return np.clip((gray - black_pt) / (white_pt - black_pt) * 255.0, 0, 255)


def restore_thin_strokes(gray: np.ndarray, ppi: float, strength: float) -> np.ndarray:
    """Darken strokes that blur has lightened, before any threshold sees them.

    A blurred stroke keeps its total darkness but spreads it, so a 1-2 px
    staff line in a soft 150 dpi scan peaks at ~150 where solid ink is 0, and
    a global threshold erases it. The same blur grays the small counters of
    typewriter lyrics ('e', 'a'), so anything that darkens all gray near ink
    fills them in; a black top-hat did exactly that on 2026-12-05.

    An unsharp mask at source resolution (sigma ~0.008 in, about one source
    pixel at 150 dpi) separates the two: it darkens valleys, pixels darker
    than their surroundings such as thin lines, and lightens peaks, pixels
    lighter than their surroundings such as counters. Broad smudges and the
    interiors of thick strokes are flat at this scale and barely change.
    """
    if strength <= 0:
        return gray
    sigma = max(0.7, 0.008 * ppi)
    return np.clip(gray + strength * (gray - ndimage.gaussian_filter(gray, sigma)), 0, 255)


def resize_f(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Lanczos resample a float array to (width, height)."""
    return np.asarray(Image.fromarray(arr.astype(np.float32), "F").resize(size, Image.LANCZOS))


def despeckle(bw_ink: np.ndarray, max_area: int) -> np.ndarray:
    """Drop isolated ink specks of at most max_area pixels from a boolean ink mask."""
    if max_area < 1:
        return bw_ink
    lab, n = ndimage.label(bw_ink, structure=np.ones((3, 3), bool))
    if n == 0:
        return bw_ink
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    small = areas <= max_area
    small[0] = False
    return bw_ink & ~small[lab]


@dataclass
class Enhance:
    """Content-aware steps for 1-bit line art (see staff.py, symbols.py, vectorize.py)."""
    staff: bool = True          # redraw staff lines and barlines as vectors
    staff_weight: float = 1.0   # redrawn line thickness, relative to measured
    symbols: bool = False       # average repeated glyphs/symbols (super-resolution)
    symbols_chords: bool = False  # also average in the chord-symbol zone above staves
    lexicon: bool = False         # OCR + word list restrain and confirm symbol matches
    retype: bool = False          # set lyric words again in clean type
    vectorize: bool = False     # trace the final bitmap to vector outlines
    flatten: bool = True        # line art: divide out uneven paper tone
    levels: bool = True         # line art: stretch ink to black, near-paper to white
    debug_dir: str | None = None
    page_label: str = ""


@dataclass
class RasterOut:
    data: bytes | None          # encoded raster for insert_image, or None if vectorized
    mode: str                   # bw | gray | tone | color
    size: tuple[int, int]
    vector_pdf: bytes | None = None     # one-page PDF of traced outlines, sized to `size`
    staff: object | None = None         # staff.StaffResult to draw on top
    glyphs: list | None = None          # retype.Glyph list to write on top
    stats: list[str] = field(default_factory=list)


SYMBOL_SCALE = 4.0   # output px per scan px at which symbol matching was calibrated
SYMBOL_DPI = 600     # the dpi that calibration ran at (letter, 150 ppi scan)


def _bw_staff_symbols(clean, src_ppi, size, fx, fy, threshold, dpi, enhance, up=None):
    """Threshold to 1-bit at `size`, then staff redraw and symbol averaging.

    Returns (ink, staff_result, stats, retyped glyphs or None)."""
    if up is None:
        up = np.clip(resize_f(clean, size), 0, 255)
    ink = up < 255.0 * threshold
    ink = despeckle(ink, int((0.006 * dpi) ** 2))
    stats = []
    staff_res = None
    if enhance.staff or enhance.symbols:
        import staff as staffmod
        staff_res = staffmod.process_staves(clean, src_ppi, ink, fx, fy)
        if staff_res:
            nbar = sum(len(s.barlines) for s in staff_res.staves)
            stats.append(f"{len(staff_res.staves)} staves redrawn, {nbar} barlines")
            ink = despeckle(ink, int((0.01 * dpi) ** 2))
            if not enhance.staff:
                staff_res = None   # removed for matching only; never happens via the CLI
    glyphs = None
    if enhance.symbols:
        import symbols as symmod
        ctx: dict = {}
        stats.append(symmod.consolidate(ink, up, dpi, staff_res, enhance, threshold, ctx))
        if enhance.retype and ctx.get("words") is not None:
            import retype
            pl = retype.plan(ctx["lab"], ctx["clusters"], ctx["words"], staff_res,
                             chord_zone=not enhance.symbols_chords)
            retype.erase_marks(ink, ctx["lab"], pl.erase, ctx["erode"] + 2)
            glyphs = pl.glyphs
            stats.append(pl.summary())
    return ink, staff_res, stats, glyphs


def process_raster(img: Image.Image, src_ppi: float, size: tuple[int, int], kind: str,
                   mode: str, dpi: int, threshold: float, white: float,
                   sharpen: float, stroke_boost: float = 3.0,
                   enhance: Enhance | None = None) -> RasterOut:
    """Turn a cropped source image into the output raster, encoded for the PDF.

    `size` is the output size in pixels; `src_ppi` the source resolution in the
    units the content will be printed at, used to size filters.
    """
    enhance = enhance or Enhance(staff=False)
    if mode == "auto":
        mode = {"lineart": "bw", "tone": "tone", "color": "color"}[kind]
    elif mode == "gray" and kind != "lineart":
        mode = "tone"

    factor = size[0] / img.width

    if mode == "color":
        rgb = img.convert("RGB").resize(size, Image.LANCZOS)
        if sharpen > 0 and factor > 1:
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=0.5 * factor, percent=int(60 * sharpen), threshold=3))
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=92, subsampling=0, dpi=(dpi, dpi))
        return RasterOut(buf.getvalue(), mode, size)

    gray = to_gray(np.asarray(img.convert("RGB") if img.mode not in ("L", "RGB") else img))

    if mode == "tone":
        out = Image.fromarray(np.clip(resize_f(gray, size), 0, 255).astype(np.uint8), "L")
        if sharpen > 0 and factor > 1:
            out = out.filter(ImageFilter.UnsharpMask(radius=0.5 * factor, percent=int(60 * sharpen), threshold=3))
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=92, dpi=(dpi, dpi))
        return RasterOut(buf.getvalue(), mode, size)

    # Line art: clean at source resolution, then resample.
    clean = flatten_background(gray, src_ppi) if enhance.flatten else gray
    clean = restore_thin_strokes(clean, src_ppi, stroke_boost)
    if enhance.levels:
        clean = level_stretch(clean, white)
    up = np.clip(resize_f(clean, size), 0, 255)

    if mode == "bw":
        stats: list[str] = []
        fx, fy = size[0] / clean.shape[1], size[1] / clean.shape[0]
        if fx < SYMBOL_SCALE - 0.25:
            # Smaller paper. Never go below SYMBOL_SCALE output px per scan px:
            # threshold, staff, symbols and tracing all run on the same bitmap
            # letter gets, which is then embedded at a higher dpi and scaled
            # into the smaller rectangle by the PDF. No downsampling step.
            k = SYMBOL_SCALE
            big = (round(clean.shape[1] * k), round(clean.shape[0] * k))
            dpi = round(dpi * big[0] / size[0])
            size = big
            ink, staff_res, st_c, glyphs = _bw_staff_symbols(clean, src_ppi, size, k, k,
                                                             threshold, SYMBOL_DPI, enhance)
            stats += st_c
            stats.append(f"processed at {size[0]}x{size[1]}, embedded at {dpi} dpi")
        elif enhance.symbols and fx > SYMBOL_SCALE + 0.25:
            # Larger paper: symbol tolerances are calibrated at SYMBOL_SCALE,
            # so match there and resample the result up.
            k = SYMBOL_SCALE
            csize = (round(clean.shape[1] * k), round(clean.shape[0] * k))
            ink_c, staff_c, st_c, glyphs_c = _bw_staff_symbols(clean, src_ppi, csize, k, k,
                                                               threshold, SYMBOL_DPI, enhance)
            stats += st_c
            ink = np.asarray(Image.fromarray((~ink_c).astype(np.uint8) * 255).resize(
                size, Image.LANCZOS)) < 128
            staff_res = None
            if staff_c is not None:
                import staff as staffmod
                staff_res = staffmod.rescale(staff_c, size[0] / csize[0], size[1] / csize[1])
            glyphs = None
            if glyphs_c:
                import retype
                kx, ky = size[0] / csize[0], size[1] / csize[1]
                glyphs = [retype.Glyph(g.ch, g.x * kx, g.baseline * ky, g.size * ky,
                                       g.sx * kx / ky) for g in glyphs_c]
        else:
            ink, staff_res, st_c, glyphs = _bw_staff_symbols(clean, src_ppi, size, fx, fy,
                                                             threshold, dpi, enhance, up=up)
            stats += st_c
        if enhance.vectorize:
            import vectorize as vecmod
            pdf_bytes, how = vecmod.trace_to_pdf(ink, dpi)
            stats.append(how)
            return RasterOut(None, "vector", size, pdf_bytes, staff_res, glyphs, stats)
        out = Image.fromarray(~ink).convert("1")  # True = white
        buf = io.BytesIO()
        out.save(buf, "PNG", optimize=True, dpi=(dpi, dpi))
        return RasterOut(buf.getvalue(), mode, size, None, staff_res, glyphs, stats)

    out = Image.fromarray(up.astype(np.uint8), "L")
    if sharpen > 0 and factor > 1:
        out = out.filter(ImageFilter.UnsharpMask(radius=0.4 * factor, percent=int(100 * sharpen), threshold=2))
    buf = io.BytesIO()
    out.save(buf, "PNG", optimize=True, dpi=(dpi, dpi))
    return RasterOut(buf.getvalue(), "gray", size)


# --------------------------------------------------------------------------
# Page acquisition
# --------------------------------------------------------------------------

@dataclass
class Source:
    kind: str                  # image | vector | render
    page: pymupdf.Page
    image: Image.Image | None = None   # native pixels (image mode)
    ppi: float = 0.0           # native pixels per inch as printed (image mode)
    pt_per_px: tuple[float, float] = (1.0, 1.0)  # as-placed scale (image mode)
    notes: list[str] = field(default_factory=list)


def pixmap_to_pil(pix: pymupdf.Pixmap) -> Image.Image:
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.colorspace is None or pix.colorspace.n not in (1, 3):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    mode = "L" if pix.n == 1 else "RGB"
    return Image.frombytes(mode, (pix.width, pix.height), pix.samples)


def single_scan_xref(page: pymupdf.Page) -> tuple[int, pymupdf.Rect, tuple] | None:
    """The xref of the one upright image that carries the page, else None.

    Qualifies when the page has exactly one image placement, covering at least
    60% of the page, no vector drawings, no rotation, and any text sits inside
    the image (an invisible OCR layer, typically).
    """
    if page.rotation % 360:
        return None
    infos = page.get_image_info(xrefs=True)
    if len(infos) != 1 or page.get_drawings():
        return None
    info = infos[0]
    if not info.get("xref"):
        return None  # inline image; render instead
    bbox = pymupdf.Rect(info["bbox"])
    if bbox.get_area() < 0.6 * page.rect.get_area():
        return None
    a, b, c, d, _, _ = info["transform"]
    if abs(b) > 1e-6 or abs(c) > 1e-6 or a <= 0 or d <= 0:
        return None  # rotated or mirrored placement
    for block in page.get_text("blocks"):
        if not bbox.contains(pymupdf.Rect(block[:4])):
            return None
    return info["xref"], bbox, (info["width"], info["height"])


def acquire(doc: pymupdf.Document, pno: int, source: str) -> Source:
    page = doc[pno]
    if source in ("auto", "image"):
        scan = single_scan_xref(page)
        if scan:
            xref, bbox, (iw, ih) = scan
            img = pixmap_to_pil(pymupdf.Pixmap(doc, xref))
            sx, sy = bbox.width / img.width, bbox.height / img.height
            ppi = PT_PER_IN / math.sqrt(sx * sy)
            src = Source("image", page, img, ppi, (sx, sy))
            stretch = (sx / sy) - 1.0
            if abs(stretch) > 0.01:
                src.notes.append(
                    f"PDF displays the scan {'stretched' if stretch > 0 else 'squeezed'} "
                    f"{abs(stretch) * 100:.1f}% horizontally; using the scan's native aspect "
                    f"(--source render keeps the displayed shape)")
            return src
        if source == "image":
            raise SystemExit(f"page {pno + 1}: not a single-image page; use --source auto or render")
    if source in ("auto", "vector") and not page.get_images(full=True):
        return Source("vector", page)
    if source == "vector":
        raise SystemExit(f"page {pno + 1}: contains images; use --source auto or render")
    return Source("render", page)


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

@dataclass
class Layout:
    sheet: tuple[float, float]   # points
    rect: pymupdf.Rect           # placement on the sheet, points
    orientation: str


def fit_layout(content_aspect: float, paper_in: tuple[float, float], margin_in: float,
               orientation: str, valign: str) -> Layout:
    """Largest rect of the content's aspect (w/h) inside the sheet's margins."""
    pw, ph = paper_in
    options = {"portrait": [(pw, ph)], "landscape": [(ph, pw)],
               "auto": [(pw, ph), (ph, pw)]}[orientation]
    best = None
    for sw, sh in options:
        aw, ah = sw - 2 * margin_in, sh - 2 * margin_in
        if aw <= 0 or ah <= 0:
            raise ValueError("margins leave no printable area")
        w = min(aw, ah * content_aspect)
        h = w / content_aspect
        if best is None or w * h > best[0] * 1.0001:
            best = (w * h, sw, sh, w, h)
    _, sw, sh, w, h = best
    x0 = (sw - w) / 2
    y0 = margin_in if valign == "top" else (sh - h) / 2
    rect = pymupdf.Rect(x0, y0, x0 + w, y0 + h) * PT_PER_IN
    return Layout((sw * PT_PER_IN, sh * PT_PER_IN), rect, "portrait" if sw <= sh else "landscape")


# --------------------------------------------------------------------------
# Main per-page pipeline
# --------------------------------------------------------------------------

def downsample_for_detect(img: Image.Image, ppi: float) -> tuple[np.ndarray, int]:
    f = max(1, int(ppi // DETECT_PPI))
    small = img.reduce(f) if f > 1 else img
    if small.mode not in ("L", "RGB"):
        small = small.convert("RGB")
    return np.asarray(small), f


def pad_box(box, pad_px, w, h):
    x0, y0, x1, y1 = box
    return (max(0, x0 - pad_px), max(0, y0 - pad_px), min(w, x1 + pad_px), min(h, y1 + pad_px))


def save_debug(path: str, arr: np.ndarray, box, label: str) -> None:
    im = Image.fromarray(arr).convert("RGB")
    d = ImageDraw.Draw(im)
    if box:
        d.rectangle(box, outline=(255, 0, 0), width=3)
    d.text((10, 10), label, fill=(255, 0, 0))
    im.save(path)


def place_raster(out_page, rect, size, crop, print_ppi, kind, args, enhance: Enhance,
                 mode: str | None = None, sharpen: float | None = None,
                 stroke_boost: float | None = None) -> str:
    """Process `crop` and place it (plus any staff vectors) in `rect`. Returns a report."""
    ro = process_raster(crop, print_ppi, size, kind, args.mode if mode is None else mode,
                        args.dpi, args.threshold, args.white,
                        args.sharpen if sharpen is None else sharpen,
                        args.stroke_boost if stroke_boost is None else stroke_boost, enhance)
    if ro.vector_pdf is not None:
        vdoc = pymupdf.open("pdf", ro.vector_pdf)
        out_page.show_pdf_page(rect, vdoc, 0)
        nbytes = len(ro.vector_pdf)
    else:
        out_page.insert_image(rect, stream=ro.data)
        nbytes = len(ro.data)
    if ro.staff is not None:
        import staff as staffmod
        staffmod.draw_on_page(out_page, rect, ro.size, ro.staff, enhance.staff_weight)
    if ro.glyphs:
        import retype
        retype.draw_on_page(out_page, rect, ro.size, ro.glyphs)
    detail = f"output {ro.mode}, {nbytes / 1024:.0f} KiB"
    if ro.stats:
        detail += "; " + "; ".join(ro.stats)
    return detail


# Processing steps for scanned line art, in the order the pipeline applies
# them. Crop, fit and upsample always run; each step listed adds to them.
STEP_ORDER = ["cleanup", "thin", "bw", "staff", "symbols", "chords", "lexicon", "retype"]
STEP_LABEL = {
    "cleanup": "paper cleanup (flatten tone, level stretch)",
    "thin": "thin-stroke restoration",
    "bw": "1-bit (threshold, despeckle)",
    "staff": "staff line and barline redraw",
    "symbols": "repeated-symbol averaging",
    "chords": "symbol averaging extended to chord symbols",
    "lexicon": "word-frequency guard on symbol averaging (OCR + wordfreq)",
    "retype": "lyric words retyped in clean type where every letter is settled",
}
STEP_NEEDS = {"staff": "bw", "symbols": "bw", "chords": "symbols", "lexicon": "symbols",
              "retype": "lexicon"}
_LEAD = ["cleanup", "thin", "bw", "staff", "symbols"]
PRESETS = {
    # lead sheets without lyrics: nothing letter-shaped to protect, so symbol
    # averaging runs unguarded
    "lead-sheet": _LEAD,
    # lyrics, scanned letters kept: OCR and word frequencies stop symbol
    # averaging from merging e with o or s with a
    "lyrics": _LEAD + ["lexicon"],
    # lyrics, settled words set again in clean type
    "lyrics-retype": _LEAD + ["lexicon", "retype"],
}
DEFAULT_PRESET = "lead-sheet"


def resolve_steps(preset: str | None, steps: str | None) -> list[str]:
    """The steps to run, in pipeline order: --steps when given (argparse
    keeps it and an explicit --preset apart), else the preset.

    --steps lists steps explicitly (custom) and nothing is implied: a step
    whose prerequisite is missing is an error, not a silent addition."""
    if steps is None:
        return list(PRESETS[preset or DEFAULT_PRESET])
    names = [t.strip().lower() for t in steps.split(",") if t.strip()]
    bad = [t for t in names if t not in STEP_ORDER]
    if bad:
        raise ValueError(f"unknown step(s) {', '.join(bad)}; choose from {', '.join(STEP_ORDER)}")
    if len(set(names)) != len(names):
        raise ValueError("--steps lists a step twice")
    for t in names:
        need = STEP_NEEDS.get(t)
        if need and need not in names:
            raise ValueError(f"step '{t}' needs step '{need}'")
    ordered = [t for t in STEP_ORDER if t in names]
    if ordered != names:
        print("note: steps run in pipeline order: " + ",".join(ordered))
    return ordered


def step_config(steps, vectorize: bool, args) -> dict:
    """process_raster settings for a set of steps."""
    on = set(steps)
    mode = args.mode
    if "bw" not in on and mode in ("auto", "bw"):
        mode = "gray"    # 1-bit is a step of its own
    return dict(mode=mode, stroke_boost=args.stroke_boost if "thin" in on else 0.0,
                enhance=dict(staff="staff" in on, symbols="symbols" in on,
                             symbols_chords="chords" in on, lexicon="lexicon" in on,
                             retype="retype" in on, vectorize=vectorize,
                             flatten="cleanup" in on, levels="cleanup" in on))


LABEL_RESERVE_IN = 0.22   # extra top margin on stage pages for the label


def stage_list(steps, vectorize: bool) -> list[tuple[str, list[str] | None, bool]]:
    """(label, steps so far, vectorize) per sheet: the original, then crop
    and fit alone, then one sheet per selected step, then tracing."""
    out = [("Original PDF page, scaled to fit (no processing)", None, False),
           ("Crop to content + fit + Lanczos upsample (no cleanup)", [], False)]
    for i, t in enumerate(steps):
        out.append(("+ " + STEP_LABEL[t], steps[:i + 1], False))
    if vectorize:
        out.append(("+ vector tracing", list(steps), True))
    return out


def write_stages(args, src_doc, pno, src, crop, print_ppi, kind, aspect, paper_in, margin_in):
    """One PDF per source page: a sheet per cumulative step of the selected
    processing, labeled."""
    stem = re.sub(r"\.pdf$", "", args.output, flags=re.I)
    path = f"{stem}_p{pno + 1:04d}_stages.pdf"
    w_in, h_in = paper_in
    layout = fit_layout(aspect, (w_in, h_in - LABEL_RESERVE_IN), margin_in, "portrait", "center")
    rect = layout.rect + (0, LABEL_RESERVE_IN * PT_PER_IN, 0, LABEL_RESERVE_IN * PT_PER_IN)
    sheet = (w_in * PT_PER_IN, h_in * PT_PER_IN)
    size = (max(1, round(rect.width / PT_PER_IN * args.dpi)),
            max(1, round(rect.height / PT_PER_IN * args.dpi)))
    doc = pymupdf.open()
    stages = stage_list(args.step_list, args.vectorize)
    n = len(stages) - 1
    for i, (label, steps, vec) in enumerate(stages):
        page = doc.new_page(width=sheet[0], height=sheet[1])
        if steps is None:
            # the source page as it displays, fitted to the printable area
            src_rect = src_doc[pno].rect
            k = min((sheet[0] - 2 * margin_in * 72) / src_rect.width,
                    (sheet[1] - 2 * margin_in * 72 - LABEL_RESERVE_IN * 72) / src_rect.height)
            w, h = src_rect.width * k, src_rect.height * k
            x0 = (sheet[0] - w) / 2
            y0 = margin_in * 72 + LABEL_RESERVE_IN * 72
            page.show_pdf_page(pymupdf.Rect(x0, y0, x0 + w, y0 + h), src_doc, pno)
            detail = "source page"
        else:
            cfg = step_config(steps, vec, args)
            enh = Enhance(staff_weight=args.staff_weight, page_label=f"p{pno + 1:04d}",
                          **cfg["enhance"])
            detail = place_raster(page, rect, size, crop, print_ppi, kind, args, enh,
                                  mode=cfg["mode"], sharpen=0.0,
                                  stroke_boost=cfg["stroke_boost"])
        text = f"PDF page {pno + 1}  |  stage {i} of {n}: {label}"
        page.insert_text((margin_in * 72, margin_in * 72 + 9), text, fontsize=7.5,
                         fontname="helv", color=(0, 0, 0))
        print(f"page {pno + 1} stage {i}: {detail}")
    doc.save(path, garbage=3, deflate=True)
    print(f"wrote {path}: {len(stages)} stages")


def optimize(args: argparse.Namespace) -> int:
    paper_in = parse_paper(args.paper)
    margin_in = parse_length(args.margin)
    pad_in = parse_length(args.pad)
    if getattr(args, "step_list", None) is None:
        args.step_list = resolve_steps(args.preset, args.steps)

    if "lexicon" in args.step_list:
        import lexicon
        try:
            lexicon.tesseract_exe()
            lexicon.load_lexicon()
        except lexicon.MissingDependency as e:
            raise SystemExit(f"steps {','.join(args.step_list)} include the word-frequency "
                             f"guard (OCR): {e}")

    src_doc = pymupdf.open(args.input)
    pages = parse_pages(args.pages, src_doc.page_count)
    out_doc = pymupdf.open()

    for pno in pages:
        src = acquire(src_doc, pno, args.source)
        page = src.page

        if src.kind == "image":
            det, f = downsample_for_detect(src.image, src.ppi)
            det_ppi = src.ppi / f
            box = detect_content(det, det_ppi)
            if box is None:
                box = (0, 0, det.shape[1], det.shape[0])
            box = pad_box(box, round(pad_in * det_ppi), det.shape[1], det.shape[0])
            kind = classify(det[box[1]:box[3], box[0]:box[2]], det_ppi)
            # back to native pixels
            nbox = (box[0] * f, box[1] * f, min(src.image.width, box[2] * f), min(src.image.height, box[3] * f))
            cw, ch = nbox[2] - nbox[0], nbox[3] - nbox[1]
            aspect = cw / ch
            as_placed_w_pt = cw * src.pt_per_px[0]
        else:
            zoom = DETECT_PPI / PT_PER_IN
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
            det = np.asarray(pixmap_to_pil(pix))
            box = detect_content(det, DETECT_PPI)
            if box is None:
                box = (0, 0, det.shape[1], det.shape[0])
            box = pad_box(box, round(pad_in * DETECT_PPI), det.shape[1], det.shape[0])
            kind = classify(det[box[1]:box[3], box[0]:box[2]], DETECT_PPI)
            r0 = page.rect
            clip = pymupdf.Rect(box) / zoom + (r0.x0, r0.y0, r0.x0, r0.y0)
            clip &= page.rect
            aspect = clip.width / clip.height
            as_placed_w_pt = clip.width

        if args.debug_dir:
            import os
            os.makedirs(args.debug_dir, exist_ok=True)
            save_debug(os.path.join(args.debug_dir, f"detect_p{pno + 1:04d}.png"), det, box,
                       f"p{pno + 1} {src.kind} {kind}")

        layout = fit_layout(aspect, paper_in, margin_in, args.orientation, args.valign)
        out_page = out_doc.new_page(width=layout.sheet[0], height=layout.sheet[1])
        rect = layout.rect
        enlarge = rect.width / as_placed_w_pt
        size = (max(1, round(rect.width / PT_PER_IN * args.dpi)),
                max(1, round(rect.height / PT_PER_IN * args.dpi)))

        if src.kind == "vector":
            # show_pdf_page draws the page unrotated: clip in unrotated
            # coordinates, then turn it back to how the page displays.
            out_page.show_pdf_page(rect, src_doc, pno, clip=clip * page.derotation_matrix,
                                   rotate=-page.rotation)
            detail = "placed as vectors, no rasterizing"
        else:
            if src.kind == "image":
                crop = src.image.crop(nbox)
                # Resolution the scan itself reaches at the printed size; sizes
                # the background filter in source pixels.
                print_ppi = cw / (rect.width / PT_PER_IN)
                source_px = f"{cw}x{ch} native px"
            else:
                # Render the clip directly at the output size; vectors stay sharp
                # and embedded images are resampled once.
                zx, zy = size[0] / clip.width, size[1] / clip.height
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zx, zy), clip=clip,
                                      colorspace=pymupdf.csRGB, alpha=False)
                crop = pixmap_to_pil(pix)
                if crop.size != size:
                    crop = crop.resize(size, Image.LANCZOS)
                print_ppi = args.dpi
                source_px = f"rendered {crop.width}x{crop.height}"
            cfg = step_config(args.step_list, args.vectorize, args)
            enhance = Enhance(staff_weight=args.staff_weight, debug_dir=args.debug_dir,
                              page_label=f"p{pno + 1:04d}", **cfg["enhance"])
            if args.stages:
                if src.kind != "image":
                    print(f"page {pno + 1}: --stages needs a scanned (image) page; skipped")
                else:
                    write_stages(args, src_doc, pno, src, crop, print_ppi, kind, aspect,
                                 paper_in, margin_in)
                continue
            detail = (f"{source_px} -> {size[0]}x{size[1]} @ {args.dpi} dpi, "
                      + place_raster(out_page, rect, size, crop, print_ppi, kind, args, enhance,
                                     mode=cfg["mode"], stroke_boost=cfg["stroke_boost"]))

        print(f"page {pno + 1}: {src.kind} source, {kind}; {layout.orientation} "
              f"{layout.sheet[0] / PT_PER_IN:.2f}x{layout.sheet[1] / PT_PER_IN:.2f} in, "
              f"content {rect.width / PT_PER_IN:.2f}x{rect.height / PT_PER_IN:.2f} in "
              f"({enlarge:.2f}x as printed in the source); {detail}")
        for note in src.notes:
            print(f"  note: {note}")

    meta = dict(src_doc.metadata or {})
    meta["producer"] = "page_optimizer.py (PyMuPDF)"
    out_doc.set_metadata({k: v for k, v in meta.items() if k in
                          ("title", "author", "subject", "keywords", "creator", "producer")})
    if args.stages:
        return 0
    out_doc.save(args.output, garbage=3, deflate=True)
    print(f"wrote {args.output}: {len(pages)} page(s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Crop, scale and resample PDF pages to fill a target paper size.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", help="source PDF")
    p.add_argument("-p", "--pages", required=True,
                   help="1-based PDF page numbers, e.g. '1-10, 15, 17, 20-33, 35'")
    p.add_argument("-s", "--paper", default="letter",
                   help="letter, a4, half-letter, a5, legal, or WxH with unit (6x9in, 210x297mm)")
    p.add_argument("-o", "--output", help="output PDF (default: <input>_<paper>.pdf)")
    p.add_argument("-m", "--margin", default="0.25in",
                   help="margin on every side; 0.25in suits nearly all printers")
    p.add_argument("--pad", default="0.04in", help="breathing room kept around detected content")
    p.add_argument("--dpi", type=int, default=600, help="output resolution for raster content")
    p.add_argument("--mode", choices=["auto", "bw", "gray", "color"], default="auto",
                   help="auto: line art -> 1-bit, photos -> gray, color -> color")
    p.add_argument("--source", choices=["auto", "image", "vector", "render"], default="auto",
                   help="auto picks native scan pixels, vectors, or a render per page")
    p.add_argument("--orientation", choices=["portrait", "landscape", "auto"], default="portrait")
    p.add_argument("--valign", choices=["center", "top"], default="center")
    p.add_argument("--threshold", type=float, default=0.6,
                   help="bw mode: ink cutoff after level stretch (higher keeps faint lines)")
    p.add_argument("--white", type=float, default=0.90,
                   help="line art: fraction of paper brightness that becomes pure white")
    p.add_argument("--stroke-boost", type=float, default=3.0,
                   help="line art: darken thin strokes lightened by blur (staff lines), 0 disables")
    p.add_argument("--sharpen", type=float, default=1.0, help="unsharp-mask strength, 0 disables")
    g = p.add_argument_group(
        "processing (scanned pages; vector pages are placed as they are)",
        "Pick one preset, or list steps yourself with --steps. Presets:  "
        "lead-sheet: cleanup,thin,bw,staff,symbols -- lead sheets without lyrics (default).  "
        "lyrics: lead-sheet + lexicon -- OCR and word frequencies keep symbol averaging "
        "from merging different letters; lyrics stay as scanned.  "
        "lyrics-retype: lyrics + retype -- settled lyric words set again in clean type.  "
        "--vectorize/--no-vectorize works with any choice.")
    sel = g.add_mutually_exclusive_group()
    sel.add_argument("--preset", choices=list(PRESETS), default=DEFAULT_PRESET,
                     help="named set of steps")
    sel.add_argument("--steps",
                     help="custom: comma-separated steps from " + ",".join(STEP_ORDER)
                          + "; run in that pipeline order; prerequisites must be listed "
                          "(staff/symbols need bw, chords and lexicon need symbols, retype "
                          "needs lexicon)")
    g.add_argument("--vectorize", action=argparse.BooleanOptionalAction, default=True,
                   help="trace the final 1-bit bitmap to vector outlines (potrace if "
                        "installed, else the slower pure-Python potracer)")
    g.add_argument("--staff-weight", type=float, default=1.0,
                   help="redrawn staff-line thickness relative to the measured one")
    p.add_argument("--stages", action="store_true",
                   help="instead of one output, write <output>_pNNNN_stages.pdf per page: "
                        "the original, then one labeled sheet per cumulative step of the "
                        "selected processing, for print comparison")
    p.add_argument("--debug-dir", help="write detection overlays here")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.output:
        stem = re.sub(r"\.pdf$", "", args.input, flags=re.I)
        args.output = f"{stem}_{args.paper.lower().replace(' ', '')}.pdf"
    if not 0 < args.threshold < 1 or not 0 < args.white <= 1:
        raise SystemExit("--threshold and --white must be between 0 and 1")
    try:
        args.step_list = resolve_steps(args.preset, args.steps)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    try:
        return optimize(args)
    except ValueError as e:
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    sys.exit(main())
