"""Figures for the README and the write-up, from public-domain material only:
The Public Domain Song Anthology (CC0), the synthetic pages made from it,
and their processed output. No other book's pages are used.

    python docs/make_figures.py anthology.pdf --work /tmp/figwork

Runs synthetic_scan.py examples (Jingle Bells and Alexander's Ragtime Band,
anthology PDF pages 189 and 28, lyrics at 11.5 px pitch), page_optimizer.py
--preset lyrics-retype on both synthetic scans (plus --stages on the first),
and synthetic_scan.py check --plot, then crops and labels into docs/images/.
Needs Tesseract (PAGE_OPTIMIZER_TESSERACT if not on PATH), the retext fonts,
and matplotlib. Takes about 5 minutes.
"""
import argparse
import io
import os
import subprocess
import sys

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import scanmodel as sc  # noqa: E402

LABEL_FONTS = ["/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
               "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
FONT = next((ImageFont.truetype(f, 26) for f in LABEL_FONTS if os.path.exists(f)), None) \
    or ImageFont.load_default(26)
INK = (25, 25, 25)


def render(path, pno, clip=None, dpi=200):
    d = pymupdf.open(path)
    pix = d[pno].get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples).convert("RGB")


def labeled(img, text, pad=10):
    h = 40
    out = Image.new("RGB", (img.width, img.height + h), "white")
    ImageDraw.Draw(out).text((pad, 7), text, font=FONT, fill=INK)
    out.paste(img, (0, h))
    return out


def stack(imgs, gap=18, border=1):
    w = max(i.width for i in imgs)
    out = Image.new("RGB", (w, sum(i.height for i in imgs) + gap * (len(imgs) - 1)), "white")
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + gap
    return out


def side(imgs, gap=30):
    h = max(i.height for i in imgs)
    out = Image.new("RGB", (sum(i.width for i in imgs) + gap * (len(imgs) - 1), h), "white")
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def frame(img):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width - 1, img.height - 1], outline=(190, 190, 190), width=2)
    return img


def fit_width(img, w):
    return img.resize((w, round(img.height * w / img.width)), Image.LANCZOS)




def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("anthology", help="The Public Domain Song Anthology, complete book PDF")
    ap.add_argument("--work", required=True, help="directory for intermediate PDFs")
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "images"))
    ap.add_argument("--skip-build", action="store_true", help="reuse the PDFs already in --work")
    a = ap.parse_args()
    anth = os.path.abspath(a.anthology)
    W, O = os.path.join(a.work, ""), os.path.join(a.out, "")
    os.makedirs(W, exist_ok=True); os.makedirs(O, exist_ok=True)
    ss, po = os.path.join(REPO, "synthetic_scan.py"), os.path.join(REPO, "page_optimizer.py")
    if not a.skip_build:
        run(ss, "examples", anth, "-p", "189,28", "--pitch-px", "11.5", "-o", W + "pd")
        for p in (1, 2):
            run(po, W + "pd_scan.pdf", "-p", str(p), "--preset", "lyrics-retype", "-o", W + f"proc_p{p}.pdf")
        run(po, W + "pd_scan.pdf", "-p", "1", "--preset", "lyrics-retype", "--stages", "-o", W + "st.pdf")
        run(ss, "check", W + "pd_scan.pdf", "--plot", O + "calibration.png",
            "--ref-label", "Fake book scans, 4 pages", "--syn-label", "Synthetic scans, 2 pages")

    # 1. Processing stages on one region of the synthetic Jingle Bells scan
    st = W + "st_p0001_stages.pdf"
    clip = pymupdf.Rect(30, 78, 330, 162)
    rows = [(1, "Synthetic scan, cropped and enlarged"), (4, "+ cleanup, thin-stroke restoration, 1-bit"),
            (5, "+ staff lines and barlines redrawn"), (6, "+ repeated symbols averaged"),
            (8, "+ OCR guard, lyrics retyped"), (9, "+ traced to vector outlines")]
    fig = stack([labeled(frame(render(st, i, clip, 220)), t) for i, t in rows])
    fit_width(fig, 1000).save(O + "stages.png", optimize=True)

    # 2. Full pages: synthetic scan as the PDF displays it, and the processed page
    for name, scan_p, proc in (("jingle_bells", 0, "proc_p1.pdf"), ("alexanders_ragtime_band", 1, "proc_p2.pdf")):
        a = frame(render(W + "pd_scan.pdf", scan_p, dpi=90))
        b = frame(render(W + "" + proc, 0, dpi=90))
        side([labeled(a, "Synthetic scan"), labeled(b, "Processed, lyrics-retype")]).save(
            O + f"full_{name}.png", optimize=True)

    # 3. Respacing: Alexander's Ragtime Band lines 3 and 4, engraved and respaced with typed lyrics
    clip = pymupdf.Rect(40, 277, 612, 438)
    a = labeled(frame(render(anth, 27, clip, 150)), "Engraved original (anthology page 8)")
    b = labeled(frame(render(W + "pd_clean.pdf", 1, clip, 150)),
                "Respaced, lyrics typed at the fake book's pitch, one measure moved down a line")
    fit_width(stack([a, b]), 1100).save(O + "respace.png", optimize=True)

    # 4. Scan model: the clean page laid out on the sheet (4x the scan's resolution,
    # same layout and jitter as degrade_pdf's first page) against the simulated scan
    prof = sc.ScanProfile.load(os.path.join(REPO, "scan_profiles", "fakebook_150ppi.json"))
    clean_doc = pymupdf.open(W + "pd_clean.pdf")
    cov = sc.page_coverage(clean_doc[0], prof, np.random.default_rng(2026))
    ideal = Image.fromarray((255 * (1 - cov)).clip(0, 255).astype(np.uint8)).convert("RGB")
    scan = pymupdf.open(W + "pd_scan.pdf")
    g = Image.open(io.BytesIO(pymupdf.Pixmap(scan, scan[0].get_images()[0][0]).tobytes("png"))).convert("RGB")
    box = (175, 140, 475, 225)
    z = 4
    sc_crop = g.crop(box).resize(((box[2] - box[0]) * z, (box[3] - box[1]) * z), Image.NEAREST)
    cl_crop = ideal.crop(tuple(4 * v for v in box)).resize(sc_crop.size, Image.LANCZOS)
    fit_width(stack([labeled(frame(cl_crop), "Clean page, laid out as the reference's scans are"),
                     labeled(frame(sc_crop), "Simulated scan at 150 ppi, each pixel enlarged")]), 1000).save(
        O + "scan_model.png", optimize=True)


if __name__ == "__main__":
    main()
