"""A forward model of a book scan, for making test input with known content.

A clean vector page goes in; a page that looks like a scan of it comes out.
Every stage is a parameter in a ScanProfile, and scanmeasure.py plus
`synthetic_scan.py calibrate` set those parameters from real scans, so the
model can be matched to any reference and checked against it.

Stages, in order:

1. Layout. The page is scaled so its staves are as long as the reference's
   (or its staff space as large), and placed so the staves are centered
   where the reference's are and the ink starts as far down.
2. Rendering at OVERSAMPLE times the scan resolution, as ink coverage 0..1.
3. Dust: a few dark spots on the glass, added before the blur.
4. Point spread: an elliptical Gaussian core (sigma_y, sigma_x, in scan
   pixels) plus a fraction of a wide round Gaussian halo (scanner flare).
5. Sampling: box reduction to the scan resolution (the sensor's pixel
   aperture).
6. Sensor noise, added before the tone curve so it clips on paper as it
   does in a real scan.
7. Tone curve: coverage below t0 is paper (255), above t1 is full ink (the
   `ink` gray), linear between. This is the scanner's black and white point.
8. JPEG, with the reference's own luminance quantization table if known.
9. Display: the JPEG is placed on a PDF page inside the reference's display
   box (a scan shown inside margins, possibly at a different aspect).
"""
from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage

import staff as staffmod


@dataclass
class Layout:
    sheet_in: tuple[float, float] = (8.5, 11.0)   # scanned area
    staff_length_in: float = 6.9                  # match staves to this length...
    staff_space_in: float | None = None           # ...or, if set, to this staff space
    staff_center_x_in: float = 4.05
    ink_top_in: float = 0.12
    jitter_in: float = 0.02                       # placement wander, 1 sigma
    page_pt: tuple[float, float] = (612.0, 792.0)
    display_box_pt: tuple[float, float, float, float] = (72.0, 72.0, 540.0, 720.0)


@dataclass
class PSF:
    sigma_y: float = 1.0          # scan px
    sigma_x: float = 1.0
    halo_fraction: float = 0.0
    halo_sigma: float = 4.0       # scan px


@dataclass
class Tone:
    t0: float = 0.03              # coverage at and below which output is paper
    t1: float = 0.67              # coverage at and above which output is full ink
    ink: float = 12.0             # gray of full ink
    paper: float = 255.0
    noise: float = 6.0            # gray, 1 sigma, before the tone curve


@dataclass
class Dust:
    count: tuple[int, int] = (2, 8)               # per page, uniform
    radius_px: tuple[float, float] = (0.75, 1.25)  # scan px
    darkness: tuple[float, float] = (0.4, 1.0)     # coverage


@dataclass
class ScanProfile:
    description: str = ""
    scan_ppi: float = 150.0
    oversample: int = 4
    layout: Layout = field(default_factory=Layout)
    psf: PSF = field(default_factory=PSF)
    tone: Tone = field(default_factory=Tone)
    dust: Dust = field(default_factory=Dust)
    jpeg_qtable: list[int] | None = None          # 64 luminance entries, or None
    jpeg_quality: int = 90                        # used when there is no table
    measured: dict = field(default_factory=dict)  # the reference's numbers, for check

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
            f.write("\n")

    @classmethod
    def load(cls, path: str) -> "ScanProfile":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(description=d.get("description", ""),
                   scan_ppi=d.get("scan_ppi", 150.0), oversample=d.get("oversample", 4),
                   layout=Layout(**_tuples(d.get("layout", {}))),
                   psf=PSF(**d.get("psf", {})), tone=Tone(**d.get("tone", {})),
                   dust=Dust(**_tuples(d.get("dust", {}))),
                   jpeg_qtable=d.get("jpeg_qtable"), jpeg_quality=d.get("jpeg_quality", 90),
                   measured=d.get("measured", {}))


def _tuples(d: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


# --------------------------------------------------------------------------
# Image stages
# --------------------------------------------------------------------------

def psf_blur(cov: np.ndarray, psf: PSF, over: int) -> np.ndarray:
    c = ndimage.gaussian_filter(cov, (psf.sigma_y * over, psf.sigma_x * over))
    if psf.halo_fraction > 0:
        c = ((1 - psf.halo_fraction) * c
             + psf.halo_fraction * ndimage.gaussian_filter(cov, psf.halo_sigma * over))
    return c


def sample(c: np.ndarray, over: int) -> np.ndarray:
    h, w = (s // over for s in c.shape)
    return c[:h * over, :w * over].reshape(h, over, w, over).mean((1, 3))


def tone_curve(c: np.ndarray, tone: Tone, rng: np.random.Generator) -> np.ndarray:
    c = c + rng.normal(0, tone.noise / 255, c.shape)
    f = np.clip((c - tone.t0) / (tone.t1 - tone.t0), 0, 1)
    return (tone.paper - (tone.paper - tone.ink) * f).round().clip(0, 255).astype(np.uint8)


def add_dust(cov: np.ndarray, dust: Dust, over: int, rng: np.random.Generator) -> None:
    h, w = cov.shape
    for _ in range(int(rng.integers(dust.count[0], dust.count[1] + 1))):
        y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
        r = max(1, int(round(rng.uniform(*dust.radius_px) * over)))
        sl = (slice(max(0, y - r), y + r), slice(max(0, x - r), x + r))
        cov[sl] = np.maximum(cov[sl], rng.uniform(*dust.darkness))


def scan_array(cov: np.ndarray, profile: ScanProfile, rng: np.random.Generator) -> np.ndarray:
    """Coverage at oversampled resolution -> 8-bit scan pixels (no JPEG)."""
    over = profile.oversample
    return tone_curve(sample(psf_blur(cov, profile.psf, over), over), profile.tone, rng)


def encode_jpeg(gray: np.ndarray, profile: ScanProfile) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(gray)
    ppi = (profile.scan_ppi, profile.scan_ppi)
    if profile.jpeg_qtable:
        im.save(buf, "JPEG", qtables=[list(profile.jpeg_qtable)], dpi=ppi)
    else:
        im.save(buf, "JPEG", quality=profile.jpeg_quality, dpi=ppi)
    return buf.getvalue()


def decode(jpeg: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("L")).astype(float)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------

def page_geometry(page: pymupdf.Page) -> dict:
    """Staff and ink extents of a clean page, in points."""
    pix = page.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(float)
    staves, space = staffmod.detect_staves_src(g, 150)
    if not staves:
        raise ValueError("no staves found on the clean page")
    rows = np.where((g < 128).any(1))[0]
    k = 72 / 150
    return dict(x0=min(s["x0"] for s in staves) * k, x1=max(s["x1"] for s in staves) * k,
                space=space * k, ink_top=rows[0] * k, ink_bottom=rows[-1] * k)


def page_scale(geo: dict, layout: Layout) -> float:
    if layout.staff_space_in:
        return layout.staff_space_in * 72 / geo["space"]
    return layout.staff_length_in * 72 / (geo["x1"] - geo["x0"])


def page_coverage(page: pymupdf.Page, profile: ScanProfile, rng: np.random.Generator,
                  geo: dict | None = None) -> np.ndarray:
    """The clean page laid out on the scanned sheet, as oversampled coverage."""
    lay = profile.layout
    geo = geo or page_geometry(page)
    dpi = profile.oversample * profile.scan_ppi
    k = page_scale(geo, lay) * dpi / 72
    W, H = (round(s * dpi) for s in lay.sheet_in)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(k, k), colorspace=pymupdf.csGRAY, alpha=False)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ox = int(round(lay.staff_center_x_in * dpi - (geo["x0"] + geo["x1"]) / 2 * k
                   + rng.normal(0, lay.jitter_in) * dpi))
    oy = int(round(lay.ink_top_in * dpi - geo["ink_top"] * k + rng.normal(0, lay.jitter_in) * dpi))
    cov = np.zeros((H, W), np.float32)
    sy0, sx0 = max(0, -oy), max(0, -ox)
    sy1, sx1 = min(pix.height, H - oy), min(pix.width, W - ox)
    if sy1 > sy0 and sx1 > sx0:
        cov[oy + sy0:oy + sy1, ox + sx0:ox + sx1] = 1 - g[sy0:sy1, sx0:sx1] / 255
    return cov


def scan_page(page: pymupdf.Page, profile: ScanProfile, rng: np.random.Generator) -> bytes:
    """One clean page -> JPEG bytes of its simulated scan."""
    cov = page_coverage(page, profile, rng)
    add_dust(cov, profile.dust, profile.oversample, rng)
    return encode_jpeg(scan_array(cov, profile, rng), profile)


def degrade_pdf(src: pymupdf.Document, profile: ScanProfile, seed: int = 2026,
                pages: list[int] | None = None) -> pymupdf.Document:
    """Simulated scans of the given pages (0-based; all by default), each
    shown in the profile's display box on a page of the profile's size."""
    rng = np.random.default_rng(seed)
    out = pymupdf.open()
    lay = profile.layout
    for p in (range(src.page_count) if pages is None else pages):
        page = out.new_page(width=lay.page_pt[0], height=lay.page_pt[1])
        page.insert_image(pymupdf.Rect(*lay.display_box_pt), stream=scan_page(src[p], profile, rng),
                          keep_proportion=False)
    return out
