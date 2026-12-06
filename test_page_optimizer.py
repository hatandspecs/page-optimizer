"""Tests for page_optimizer. Run: python -m unittest -v test_page_optimizer

Synthetic PDFs exercise each acquisition path (scan image, vector, rotated
vector, mixed render) and check, by rendering the output independently, that
the content lands where the layout says and fills the sheet.
"""
import contextlib
import io
import os
import tempfile
import unittest

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter

import page_optimizer as po


def ink_bbox_in(pdf_path: str, pno: int = 0, dpi: int = 72):
    """Ink bounding box of an output page in inches, from a fresh render."""
    doc = pymupdf.open(pdf_path)
    pix = doc[pno].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ys, xs = np.where(a < 128)
    return (xs.min() / dpi, ys.min() / dpi, (xs.max() + 1) / dpi, (ys.max() + 1) / dpi), \
        (doc[pno].rect.width / 72, doc[pno].rect.height / 72)


def run(src: str, out: str, *extra: str) -> None:
    po.main([src, "-o", out, *extra])


class Steps(unittest.TestCase):
    def test_presets_nest(self):
        lead, lyr, rt = (po.resolve_steps(p, None) for p in ("lead-sheet", "lyrics", "lyrics-retype"))
        self.assertEqual(po.resolve_steps(None, None), lead)
        self.assertNotIn("lexicon", lead)
        self.assertEqual(lyr, lead + ["lexicon"])
        self.assertEqual(rt, lyr + ["retype"])

    def test_custom_steps_ordered_and_checked(self):
        self.assertEqual(po.resolve_steps(None, "staff, bw"), ["bw", "staff"])
        for bad in ("retype,lexicon,bw", "staff", "bw,bw", "nope"):
            with self.assertRaises(ValueError, msg=bad):
                po.resolve_steps(None, bad)

    def test_parser_defaults_and_exclusion(self):
        a = po.build_parser().parse_args(["x.pdf", "-p", "1"])
        self.assertEqual((a.preset, a.steps, a.vectorize), ("lead-sheet", None, True))
        a = po.build_parser().parse_args(["x.pdf", "-p", "1", "--no-vectorize"])
        self.assertFalse(a.vectorize)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            po.build_parser().parse_args(["x.pdf", "-p", "1", "--preset", "lyrics",
                                          "--steps", "bw"])

    def test_step_config(self):
        args = po.build_parser().parse_args(["x.pdf", "-p", "1"])
        c = po.step_config(["cleanup"], False, args)
        self.assertEqual((c["mode"], c["stroke_boost"]), ("gray", 0.0))
        self.assertTrue(c["enhance"]["flatten"])
        c = po.step_config(po.PRESETS["lyrics-retype"], True, args)
        self.assertEqual(c["mode"], "auto")
        e = c["enhance"]
        self.assertTrue(all(e[k] for k in ("staff", "symbols", "lexicon", "retype", "vectorize")))
        self.assertFalse(e["symbols_chords"])

    def test_stage_list(self):
        st = po.stage_list(["cleanup", "bw"], True)
        self.assertEqual([s[1] for s in st], [None, [], ["cleanup"], ["cleanup", "bw"],
                                              ["cleanup", "bw"]])
        self.assertEqual([s[2] for s in st], [False] * 4 + [True])


class LyricWords(unittest.TestCase):
    def test_vocabulary_file(self):
        import lexicon
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# comment\nSleigh-bells  # trailing\nev\u2019ry\n\n")
            v = lexicon.lyric_vocabulary(path)
        self.assertEqual(v, {"sleigh-bells", "sleighbells", "ev'ry"})

    def test_tesseract_copy_has_both_cases(self):
        import lexicon
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# comment\nsleigh-bells\n'twas\n")
            with open(lexicon.tesseract_user_words(path), encoding="utf-8") as f:
                got = set(f.read().split())
        self.assertEqual(got, {"sleigh-bells", "Sleigh-bells", "'twas"})

    def test_shipped_list_passes_audit(self):
        try:
            import wordfreq  # noqa: F401
        except ImportError:
            self.skipTest("wordfreq not installed")
        import check_lyric_words
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check_lyric_words.main(["check_lyric_words.py"]), 0,
                             "duplicates or flips in lyric_words.txt; run check_lyric_words.py")

    def test_shipped_list_covers_joined_compounds(self):
        import lexicon
        v = lexicon.lyric_vocabulary()
        for w in ("sleighbells", "ev'rywhere", "mistletoe", "yuletide"):
            self.assertIn(w, v)


class ParsePages(unittest.TestCase):
    def test_mixed_spec(self):
        got = po.parse_pages("1-10, 15, 17, 20-33, 35", 40)
        want = list(range(0, 10)) + [14, 16] + list(range(19, 33)) + [34]
        self.assertEqual(got, want)

    def test_spaces_around_hyphen_and_open_ranges(self):
        self.assertEqual(po.parse_pages("46 - 47", 232), [45, 46])
        self.assertEqual(po.parse_pages("-3", 10), [0, 1, 2])
        self.assertEqual(po.parse_pages("8-", 10), [7, 8, 9])

    def test_order_kept_duplicates_dropped(self):
        self.assertEqual(po.parse_pages("5,2,5,1-2", 9), [4, 1, 0])

    def test_errors(self):
        for bad in ("", "0", "11", "5-3", "a", "-", "3-12", "1--2"):
            with self.assertRaises(ValueError, msg=bad):
                po.parse_pages(bad, 10)


class ParseUnits(unittest.TestCase):
    def test_paper(self):
        self.assertEqual(po.parse_paper("letter"), (8.5, 11.0))
        self.assertEqual(po.parse_paper("Half-Letter"), (5.5, 8.5))
        w, h = po.parse_paper("a5")
        self.assertAlmostEqual(w * 25.4, 148)
        self.assertAlmostEqual(h * 25.4, 210)
        self.assertEqual(po.parse_paper("9x6in"), (6.0, 9.0))  # normalized to portrait
        w, h = po.parse_paper("210x297mm")
        self.assertAlmostEqual(w, po.PAPER_SIZES_IN["a4"][0])
        with self.assertRaises(ValueError):
            po.parse_paper("tabloidish")

    def test_length(self):
        self.assertAlmostEqual(po.parse_length("0.25in"), 0.25)
        self.assertAlmostEqual(po.parse_length("6.35mm"), 0.25)
        self.assertAlmostEqual(po.parse_length("18pt"), 0.25)
        self.assertAlmostEqual(po.parse_length("0.25"), 0.25)


class Layout(unittest.TestCase):
    def test_tall_content_fills_height(self):
        lay = po.fit_layout(0.5, (8.5, 11), 0.25, "portrait", "center")
        self.assertAlmostEqual(lay.rect.height / 72, 10.5)
        self.assertAlmostEqual(lay.rect.width / 72, 5.25)
        self.assertAlmostEqual((lay.rect.x0 + lay.rect.x1) / 2 / 72, 4.25)

    def test_wide_content_fills_width_top_aligned(self):
        lay = po.fit_layout(2.0, (8.5, 11), 0.25, "portrait", "top")
        self.assertAlmostEqual(lay.rect.width / 72, 8.0)
        self.assertAlmostEqual(lay.rect.y0 / 72, 0.25)

    def test_auto_orientation_picks_landscape_for_wide(self):
        lay = po.fit_layout(2.0, (8.5, 11), 0.25, "auto", "center")
        self.assertEqual(lay.orientation, "landscape")
        lay = po.fit_layout(0.7, (8.5, 11), 0.25, "auto", "center")
        self.assertEqual(lay.orientation, "portrait")


class Pipeline(unittest.TestCase):
    """End to end on synthetic PDFs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.d, name)

    def check_fills(self, out, paper=(8.5, 11), margin=0.25, pad=0.04, tol=0.08):
        (x0, y0, x1, y1), (pw, ph) = ink_bbox_in(out)
        self.assertAlmostEqual(pw, paper[0], places=2)
        self.assertAlmostEqual(ph, paper[1], places=2)
        # inside the margins
        self.assertGreaterEqual(x0, margin - 0.02)
        self.assertGreaterEqual(y0, margin - 0.02)
        self.assertLessEqual(x1, pw - margin + 0.02)
        self.assertLessEqual(y1, ph - margin + 0.02)
        # and filling one dimension, short of the pad
        fill_w = (x1 - x0) / (pw - 2 * margin)
        fill_h = (y1 - y0) / (ph - 2 * margin)
        self.assertGreater(max(fill_w, fill_h), 1 - tol, (fill_w, fill_h))
        return (x0, y0, x1, y1)

    def test_vector_page_placed_as_vectors(self):
        src = self.path("vec.pdf")
        doc = pymupdf.open()
        p = doc.new_page(width=612, height=792)
        # content: a 2x3 in box with text, well inside a letter page
        p.draw_rect(pymupdf.Rect(200, 300, 344, 516), color=(0, 0, 0), width=2)
        p.insert_text((210, 330), "Vector", fontsize=14)
        doc.save(src)
        out = self.path("vec_out.pdf")
        run(src, out, "-p", "1")
        self.check_fills(out)
        o = pymupdf.open(out)
        self.assertEqual(o[0].get_images(), [], "vector page should not be rasterized")
        self.assertIn("Vector", o[0].get_text())

    def rotated_source(self, name, with_image=False):
        """A /Rotate 90 page with a 150x300 pt box and an asymmetric marker."""
        src = self.path(name)
        doc = pymupdf.open()
        p = doc.new_page(width=612, height=792)
        p.draw_rect(pymupdf.Rect(100, 100, 250, 400), color=(0, 0, 0), width=2)
        p.draw_rect(pymupdf.Rect(105, 105, 140, 150), color=(0, 0, 0), fill=(0, 0, 0))
        if with_image:
            buf = io.BytesIO()
            Image.new("L", (40, 40), 90).save(buf, "PNG")
            p.insert_image(pymupdf.Rect(180, 330, 240, 390), stream=buf.getvalue())
        p.set_rotation(90)
        doc.save(src)
        return src

    def assert_matches_displayed(self, src, out):
        """Output content has the same shape and orientation as the source displays."""
        def content(path):
            page = pymupdf.open(path)[0]
            pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, alpha=False)
            a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
            ys, xs = np.where(a < 128)
            crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            return np.asarray(Image.fromarray(crop).resize((120, 60))) < 128
        self.assertGreater((content(src) == content(out)).mean(), 0.97)

    def test_rotated_vector_page(self):
        src = self.rotated_source("rot.pdf")
        out = self.path("rot_out.pdf")
        run(src, out, "-p", "1")
        x0, y0, x1, y1 = self.check_fills(out)
        # displayed page is landscape; the 150x300 pt box displays as 300x150
        self.assertGreater((x1 - x0) / (y1 - y0), 1.8, "rotation not honored")
        self.assert_matches_displayed(src, out)

    def test_rotated_mixed_page(self):
        src = self.rotated_source("rotmix.pdf", with_image=True)
        self.assertEqual(po.acquire(pymupdf.open(src), 0, "auto").kind, "render")
        out = self.path("rotmix_out.pdf")
        run(src, out, "-p", "1")
        self.check_fills(out)
        self.assert_matches_displayed(src, out)

    def test_scan_page_native_aspect_and_bw(self):
        # 150 dpi "scan" of line art, placed squeezed like the calibre book
        img = Image.new("L", (1275, 1650), 255)
        dr = ImageDraw.Draw(img)
        dr.rectangle((300, 400, 975, 1250), outline=0, width=4)
        for y in range(450, 1200, 12):  # faint thin "staff lines"
            dr.line((320, y, 955, y), fill=150, width=1)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        src = self.path("scan.pdf")
        doc = pymupdf.open()
        p = doc.new_page(width=612, height=792)
        p.insert_image(pymupdf.Rect(72, 72, 540, 720), stream=buf.getvalue(), keep_proportion=False)
        doc.save(src)

        acq = po.acquire(pymupdf.open(src), 0, "auto")
        self.assertEqual(acq.kind, "image")
        self.assertTrue(acq.notes and "squeezed" in acq.notes[0])

        out = self.path("scan_out.pdf")
        run(src, out, "-p", "1", "-s", "a5", "--no-vectorize")
        x0, y0, x1, y1 = self.check_fills(out, paper=po.PAPER_SIZES_IN["a5"])
        # native box aspect is 675/850 = 0.794; as displayed it would be 0.74
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 675 / 850, delta=0.02)
        o = pymupdf.open(out)
        info = o[0].get_images(full=True)[0]
        self.assertEqual(info[4], 1, "line art should come out 1-bit")

    def test_mixed_page_renders(self):
        img = Image.new("RGB", (300, 200), (200, 30, 30))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        src = self.path("mixed.pdf")
        doc = pymupdf.open()
        p = doc.new_page(width=612, height=792)
        p.insert_image(pymupdf.Rect(150, 150, 300, 250), stream=buf.getvalue())
        p.insert_text((150, 300), "caption text", fontsize=12)
        doc.save(src)
        self.assertEqual(po.acquire(pymupdf.open(src), 0, "auto").kind, "render")
        out = self.path("mixed_out.pdf")
        run(src, out, "-p", "1", "--orientation", "auto")
        self.check_fills(out)

    def test_page_selection_count(self):
        src = self.path("multi.pdf")
        doc = pymupdf.open()
        for i in range(6):
            p = doc.new_page(width=612, height=792)
            p.insert_text((100, 100 + 50 * i), f"page {i + 1}", fontsize=20)
        doc.save(src)
        out = self.path("multi_out.pdf")
        run(src, out, "-p", "5, 1-2")
        o = pymupdf.open(out)
        self.assertEqual(o.page_count, 3)
        self.assertEqual([o[i].get_text().strip() for i in range(3)], ["page 5", "page 1", "page 2"])


class Processing(unittest.TestCase):
    def test_classify(self):
        line = np.full((300, 300), 255, np.uint8)
        line[100:103, 20:280] = 0
        self.assertEqual(po.classify(line, 150), "lineart")
        y, x = np.mgrid[0:300, 0:300]
        photo = (128 + 100 * np.sin(x / 20) * np.cos(y / 15)).astype(np.uint8)
        self.assertEqual(po.classify(photo, 150), "tone")
        color = np.full((300, 300, 3), 255, np.uint8)
        color[50:250, 50:250] = (220, 40, 40)
        self.assertEqual(po.classify(color, 150), "color")

    def test_thin_faint_line_survives_bw(self):
        img = Image.new("L", (400, 100), 255)
        ImageDraw.Draw(img).line((10, 50, 390, 50), fill=165, width=1)
        ro = po.process_raster(img, 150, (1600, 400), "lineart", "bw", 600, 0.6, 0.9, 1.0, 3.0)
        out = np.asarray(Image.open(io.BytesIO(ro.data)).convert("L")) < 128
        cols = out[180:220, 80:1520].any(axis=0)
        self.assertGreater(cols.mean(), 0.98)

    def test_small_counter_stays_open(self):
        # a 3 px light gap between two dark strokes, as in a blurred 'e'
        img = Image.new("L", (60, 60), 255)
        d = ImageDraw.Draw(img)
        d.rectangle((20, 10, 22, 50), fill=0)
        d.rectangle((26, 10, 28, 50), fill=0)
        d.rectangle((23, 10, 25, 50), fill=170)  # blur-grayed counter
        ro = po.process_raster(img, 150, (240, 240), "lineart", "bw", 600, 0.6, 0.9, 1.0, 3.0)
        out = np.asarray(Image.open(io.BytesIO(ro.data)).convert("L")) < 128
        gap = out[100:140, 23 * 4 + 2:26 * 4 - 2]
        self.assertLess(gap.mean(), 0.5, "counter filled in")


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------
# Content-aware enhancement
# --------------------------------------------------------------------------

import staff as staffmod      # noqa: E402
import symbols as symmod      # noqa: E402
import vectorize as vecmod    # noqa: E402


def synthetic_music(ppi=150, w=1100, h=700, rise=5):
    """Clean grayscale 'scan' with 3 staves, barlines, notes and one tall stem.

    Returns (gray, truth) where truth lists staff line ys at x=0 and features.
    """
    # Pillow rounds line endpoints to whole pixels, so the slope is set by a
    # whole-pixel rise across the staff (980 px wide).
    slope = rise / 980
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    space, t = 10, 2
    tops = [100, 300, 500]
    truth = {"tops": tops, "space": space, "slope": slope, "barline_x": [], "stem_x": None,
             "notehead": None}
    for top in tops:
        for i in range(5):
            y0 = top + i * space
            d.line((60, y0, 1040, y0 + rise), fill=0, width=t)
        # barlines at start, two inside, end
        for bx in (60, 400, 720, 1038):
            ya = top + slope * (bx - 60)
            d.rectangle((bx, ya, bx + 2, ya + 4 * space), fill=0)
            if top == tops[0]:
                truth["barline_x"].append(bx)
        # notes: filled heads on lines/spaces with stems
        for k, nx in enumerate(range(120, 380, 40)):
            ny = top + (k % 5) * space * 0.5 + slope * (nx - 60)
            d.ellipse((nx - 6, ny - 4, nx + 6, ny + 4), fill=0)
            d.line((nx + 5, ny, nx + 5, ny - 32), fill=0, width=2)
    # a stem spanning the whole first staff, notehead at its bottom
    sx = 560
    ytop = tops[0] + slope * (sx - 60)
    d.ellipse((sx - 12, ytop + 4 * space - 4, sx, ytop + 4 * space + 4), fill=0)
    d.rectangle((sx - 1, ytop - 2, sx + 1, ytop + 4 * space), fill=0)
    truth["stem_x"] = sx
    truth["notehead"] = (sx - 6, ytop + 4 * space)
    return np.asarray(img).astype(np.float32), truth


class Staves(unittest.TestCase):
    def test_rescale_round_trip(self):
        import staff as staffmod
        st = staffmod.Staff(a=np.array([10.0, 20, 30, 40, 50]), b=np.full(5, 0.01),
                            x0=5.0, x1=900.0, barlines=[(100.0, 104.0)])
        res = staffmod.StaffResult([st], 3.0, 10.0, 4.0)
        k = 2.83 / 4.0
        down = staffmod.rescale(res, k, k)
        back = staffmod.rescale(down, 1 / k, 1 / k)
        for x in (5.0, 450.0, 900.0):
            # same physical point before and after a scale change
            self.assertAlmostEqual(down.staves[0].y(2, (x + 0.5) * k - 0.5),
                                   (st.y(2, x) + 0.5) * k - 0.5, places=6)
        np.testing.assert_allclose(back.staves[0].a, st.a)
        self.assertAlmostEqual(back.space, 10.0)

    def setUp(self):
        self.gray, self.truth = synthetic_music()

    def test_detection_positions(self):
        found, space = staffmod.detect_staves_src(self.gray, 150)
        self.assertEqual(len(found), 3)
        self.assertAlmostEqual(space, 10, delta=0.5)
        for st, top in zip(found, self.truth["tops"]):
            # line 0 at x=60 should be at `top` (2 px line drawn from top..top+1)
            y = st["a"][0] + st["b"][0] * 60
            self.assertAlmostEqual(y, top + 0.5, delta=0.75)
            self.assertAlmostEqual(st["b"][0], self.truth["slope"], delta=0.001)

    def test_removal_keeps_noteheads_and_finds_barlines_not_stem(self):
        f = 4
        size = (self.gray.shape[1] * f, self.gray.shape[0] * f)
        up = np.clip(po.resize_f(self.gray, size), 0, 255)
        ink = up < 153
        nx, ny = self.truth["notehead"]
        self.assertTrue(ink[int(ny * f), int(nx * f)])
        res = staffmod.process_staves(self.gray, 150, ink, f, f)
        self.assertIsNotNone(res)
        self.assertEqual(len(res.staves), 3)
        # notehead survives line removal
        self.assertTrue(ink[int(ny * f), int(nx * f)], "notehead cleared")
        # a bare stretch of staff line is gone from the bitmap
        st = res.staves[0]
        x = 470 * f
        self.assertFalse(ink[int(round(st.y(2, x))), x], "staff line not removed")
        # barlines found at the drawn positions; the tall stem is not one
        bx = sorted((xl + xr) / 2 / f for xl, xr in st.barlines)
        for want in (400, 720):
            self.assertTrue(any(abs(b - want - 1) < 3 for b in bx), (want, bx))
        self.assertFalse(any(abs(b - self.truth["stem_x"]) < 4 for b in bx), "stem taken as barline")
        self.assertAlmostEqual(res.thickness / f, 2, delta=1.0)

    def test_no_staves_on_text_page(self):
        img = Image.new("L", (800, 600), 255)
        ImageDraw.Draw(img).text((50, 50), "no music here " * 5, fill=0)
        found, _ = staffmod.detect_staves_src(np.asarray(img).astype(np.float32), 150)
        self.assertEqual(found, [])


def glyph_page(glyphs, copies, seed=0, size=64):
    """Grayscale 600-dpi-like page of repeated glyphs at random sub-pixel offsets,
    blurred and noisy like an upsampled soft scan. Returns (up, ink, layout)."""
    from PIL import ImageFont
    rng = np.random.default_rng(seed)
    font = ImageFont.load_default(size=size * 4)
    cell = size * 2
    n = len(glyphs) * copies
    cols = 10
    rows = (n + cols - 1) // cols
    big = Image.new("L", (cols * cell * 4, rows * cell * 4), 255)
    d = ImageDraw.Draw(big)
    layout = []
    order = [g for g in glyphs for _ in range(copies)]
    rng.shuffle(order)
    for i, g in enumerate(order):
        r, c = divmod(i, cols)
        ox, oy = rng.uniform(0, 4, 2)
        d.text((c * cell * 4 + 40 + ox, r * cell * 4 + 40 + oy), g, fill=0, font=font)
        layout.append((g, r, c))
    small = big.resize((big.width // 4, big.height // 4), Image.LANCZOS)
    up = np.asarray(small).astype(np.float32)
    from scipy import ndimage as ndi
    up = ndi.gaussian_filter(up, 2.0) + rng.normal(0, 6, up.shape)
    up = np.clip(up, 0, 255)
    return up, up < 153, layout, cell


class Symbols(unittest.TestCase):
    def identities(self, clusters, layout, cell):
        out = []
        for cl in clusters:
            ids = set()
            for m in cl.members:
                yc = (m.sl[0].start + m.sl[0].stop) / 2
                xc = (m.sl[1].start + m.sl[1].stop) / 2
                r, c = int(yc // cell), int(xc // cell)
                ids.add(next(g for g, rr, cc in layout if rr == r and cc == c))
            out.append((len(cl.members), ids))
        return out

    def test_distinct_glyphs_never_merge(self):
        up, ink, layout, cell = glyph_page(["e", "c", "7", "9", "o"], 6)
        clusters, *_ = symmod.find_clusters(ink, up, 600, None, True)
        for n, ids in self.identities(clusters, layout, cell):
            self.assertEqual(len(ids), 1, f"cluster of {n} mixes {ids}")

    def test_identical_copies_do_merge(self):
        up, ink, layout, cell = glyph_page(["a"], 8, seed=3)
        clusters, *_ = symmod.find_clusters(ink, up, 600, None, True)
        self.assertGreaterEqual(max(len(c.members) for c in clusters), 5)

    def test_consolidate_runs_and_only_touches_near_ink(self):
        up, ink, layout, cell = glyph_page(["e", "s", "a"], 5, seed=5)
        before = ink.copy()
        enh = po.Enhance(symbols=True, symbols_chords=True)
        msg = symmod.consolidate(ink, up, 600, None, enh, 0.6)
        self.assertIn("replaced", msg)
        from scipy import ndimage as ndi
        near = ndi.binary_dilation(before, iterations=6)
        self.assertFalse((ink & ~near).any(), "replacement added ink far from the original")


class Lexicon(unittest.TestCase):
    """Word-frequency guard logic. No Tesseract or wordfreq needed: a small
    frequency table and hand-made OCR words stand in for both."""

    ZIPF = {"the": 7.7, "tho": 4.4, "where": 6.0, "whore": 3.9, "year": 6.0,
            "sees": 4.6, "seas": 3.9, "chestnuts": 2.8, "being": 6.0}

    def setUp(self):
        import lexicon
        self.L = lexicon
        self.lex = lexicon.Lexicon(lambda w: self.ZIPF.get(w, 0.0))

    def word(self, text, x0=0, y0=0, w=10, conf=95.0):
        chars = [self.L.Char(ch, (x0 + i * w, y0, x0 + (i + 1) * w - 2, y0 + 12), conf)
                 for i, ch in enumerate(text)]
        return self.L.Word(chars, conf, (x0, y0, x0 + len(text) * w, y0 + 12))

    def test_frequencies_settle_letters(self):
        v = self.lex.letters("yoar")                    # unknown; "year" is one fix away
        self.assertEqual(v[1][0], "e")
        self.assertGreaterEqual(v[1][1], self.L.LABEL_MARGIN)
        v = self.lex.letters("the")                     # "tho" is rare and a fix away
        self.assertGreaterEqual(v[2][1], self.L.CONFIRM_MARGIN)
        v = self.lex.letters("whore")                   # "where" 6.0-2 vs 3.9: too close
        self.assertLess(v[2][1], self.L.LABEL_MARGIN)
        self.assertEqual(self.lex.letters("xqzt"), [None] * 4)

    def test_lyric_elisions_count_as_full_words(self):
        lex = self.L.Lexicon(lambda w: {"everybody": 4.8, "every": 5.8, "favorite": 5.0,
                                        "coming": 5.4, "flakes": 3.0}.get(w, 0.0))
        self.assertAlmostEqual(lex.freq("ev'rybody"), 4.8 - self.L.ELISION_PENALTY)
        self.assertAlmostEqual(lex.freq("fav'rite"), 5.0 - self.L.ELISION_PENALTY)
        self.assertAlmostEqual(lex.freq("comin'"), 5.4 - self.L.ELISION_PENALTY)
        self.assertEqual(lex.freq("flaxes"), 0.0, "no apostrophe, no expansion")
        self.assertEqual(lex.letters("ov'ry")[0][0], "e")   # o read for e, via "every"

    def test_hyphenated_syllables_rejoin(self):
        ws = [self.word("Chest", 0), self.word("-", 60, w=6), self.word("nuts", 80),
              self.word("be-", 200), self.word("ing", 240)]
        texts = [w.text for w in self.L.join_hyphenated(ws)]
        self.assertEqual(texts, ["Chestnuts", "being"])

    def test_labels_map_to_components(self):
        lab = np.zeros((20, 40), int)
        for i in range(3):                       # one mark under each letter
            lab[2:12, i * 10 + 2:i * 10 + 7] = i + 1
        g = self.L.label_marks(lab, {1, 2, 3}, [self.word("the")], self.lex)
        self.assertEqual(g.labels, {1: ("t", True), 2: ("h", True), 3: ("e", True)})
        g = self.L.label_marks(lab, {1, 2, 3}, [self.word("the", conf=60)], self.lex)
        self.assertEqual({k: v[1] for k, v in g.labels.items()}, {1: False, 2: False, 3: False},
                         "low-confidence reading confirmed letters")

    def test_guard_vetoes_mismatched_labels(self):
        up, ink, layout, cell = glyph_page(["a"], 8, seed=3)
        clusters, *_ = symmod.find_clusters(ink, up, 600, None, True)
        big = max(clusters, key=lambda c: len(c.members))
        # Same shapes, but half are confirmed as a different letter: they must split.
        split = {m.label: ("a" if i % 2 else "o", True) for i, m in enumerate(big.members)}
        guard = lambda lab, cand: self.L.GuardResult(labels=split)
        clusters2, *_, stats = symmod.find_clusters(ink, up, 600, None, True, guard)
        for cl in clusters2:
            self.assertLessEqual(len({split[m.label][0] for m in cl.members if m.label in split}), 1)

    def test_unconfirmed_labels_are_ignored(self):
        up, ink, layout, cell = glyph_page(["a"], 8, seed=3)
        clusters, *_ = symmod.find_clusters(ink, up, 600, None, True)
        n = max(len(c.members) for c in clusters)
        big = max(clusters, key=lambda c: len(c.members))
        split = {m.label: ("a" if i % 2 else "o", False) for i, m in enumerate(big.members)}
        guard = lambda lab, cand: self.L.GuardResult(labels=split)
        clusters2, *_ = symmod.find_clusters(ink, up, 600, None, True, guard)
        self.assertEqual(max(len(c.members) for c in clusters2), n)


class Retype(unittest.TestCase):
    """Group decoding and word checks, on a synthetic lyric line under a fake
    staff, with a small frequency table standing in for wordfreq."""

    ZIPF = {"the": 7.7, "tho": 4.4, "here": 6.0, "been": 6.0, "boon": 3.3,
            "lots": 4.5, "of": 7.4, "es": 2.5, "a": 7.4}

    def setUp(self):
        import lexicon, retype, staff
        self.L, self.R, self.S = lexicon, retype, staff
        self.lex = lexicon.Lexicon(lambda w: self.ZIPF.get(w, 0.0))

    def test_run_together_words(self):
        self.assertEqual(self.R._split(self.lex, "lotsof"), 4)    # break kept as a space
        self.assertEqual(self.R._split(self.lex, "here"), 0)
        self.assertTrue(self.R._is_words(self.lex, "lotsof"))
        self.assertFalse(self.R._is_words(self.lex, "lotses"), "rare piece 'es' accepted")
        self.assertFalse(self.R._is_words(self.lex, "tho" + "x"))

    def test_one_letter_words(self):
        lex = self.L.Lexicon(lambda w: {"d": 4.6, "a": 7.4, "i": 7.0}.get(w, 0.0))
        self.assertTrue(self.R._is_word(lex, "a"))
        self.assertTrue(self.R._is_word(lex, "i"))
        self.assertFalse(self.R._is_word(lex, "d"), "stray letter accepted as a word")

    def test_descender_check(self):
        # marks as (top, bottom, left, right); x-height 20, baseline at 100
        marks = {1: (80, 100, 0, 20), 2: (75, 112, 30, 50), 3: (70, 100, 60, 80)}
        ext = marks.__getitem__
        pos = lambda chs: [(("m", c), ch, c, 0) for c, ch in zip((1, 2, 3), chs)]
        chk = lambda chs, final: self.R._descender_check(pos(chs), final, ext, 20.0, 100.0)
        self.assertIsNone(chk("ojl", "ojl"))        # j over the deep mark
        self.assertIn("drops below", chk("osl", "osl"))   # s over the deep mark
        self.assertIn("drops below", chk("oSl", "osl"))   # capital S too
        self.assertIn("no descender", chk("ojj", "ojj"))  # second j over a mark on the line
        self.assertIsNone(chk("oJl", "ojl"))        # capital J may dip
        self.assertIsNone(chk("ljY", "ljy"))        # capital Y, a tall mark on the line

    def _page(self, readings):
        """One mark per letter, 22 px wide at a 26 px pitch (Courier's
        proportions), x-height 20 px; words 40 px apart.
        Returns lab, clusters (by true letter), OCR words with `readings`."""
        truth = ["the", "here", "been"]
        lab = np.zeros((200, 600), int)
        k, x = 0, 10
        groups, words = {}, []
        for word, read in zip(truth, readings):
            chars = []
            for ch, rd in zip(word, read):
                k += 1
                top = 100 if ch in "aceimnorsuvwxz" else 85
                lab[top:120, x:x + 22] = k
                groups.setdefault(ch, []).append(k)
                chars.append(self.L.Char(rd, (x, top, x + 22, 120), 99.0))
                x += 26
            words.append(self.L.Word(chars, 95.0, (chars[0].box[0], 85, x, 120)))
            x += 40
        class M:
            def __init__(s, k): s.label = k
        class Cl:
            def __init__(s, ks): s.members = [M(k) for k in ks]
        clusters = [Cl(v) for v in groups.values()]
        st = self.S.Staff(a=np.array([20.0, 30, 40, 50, 60]), b=np.zeros(5), x0=0.0, x1=600.0)
        return lab, clusters, words, self.S.StaffResult([st], 2.0, 10.0, 2.0)

    def test_group_decides_letter_against_ocr(self):
        # OCR reads the e group as "o" in two of the three words.
        lab, clusters, words, sr = self._page(["the", "horo", "boon"])
        pl = self.R.plan(lab, clusters, words, sr, self.lex)
        text = " ".join(g.ch for g in pl.glyphs)
        self.assertEqual(text, "the here been")
        self.assertEqual(pl.nretyped, 3)

    def test_phantom_letter_is_dropped(self):
        # OCR inserts an "x" over a gap with only a speck (a hyphen) in it.
        lab, clusters, words, sr = self._page(["the", "here", "been"])
        lab[110:113, 92:100] = 999                      # hyphen-sized speck after "the"
        w = words[0]
        w.chars.append(self.L.Char("x", (88, 100, 104, 120), 90.0))
        w.box = (w.box[0], w.box[1], 104, w.box[3])
        self.ZIPF["thex"] = 0.0
        pl = self.R.plan(lab, clusters, words, sr, self.lex)
        self.assertIn("the", [g.ch for g in pl.glyphs])
        self.assertNotIn(999, pl.erase)

    def test_capital_on_short_mark_prints_lowercase(self):
        ext = lambda comp: (100, 120, 0, 20) if comp == 1 else (85, 120, 0, 20)
        self.assertEqual(self.R._cased("m", "M", 1, ext, 20.0), "m")   # x-height mark
        self.assertEqual(self.R._cased("m", "M", 2, ext, 20.0), "M")   # cap-height mark
        self.assertEqual(self.R._cased("x", "x", 2, ext, 20.0), "x")   # height never raises

    def test_unsettled_word_stays_scanned(self):
        lab, clusters, words, sr = self._page(["thx", "hxrx", "bxxn"])
        pl = self.R.plan(lab, clusters, words, sr, self.lex)
        self.assertEqual(pl.glyphs, [])
        self.assertEqual(pl.erase, set())


class Vectorize(unittest.TestCase):
    def test_trace_matches_bitmap(self):
        ink = np.zeros((300, 400), bool)
        yy, xx = np.mgrid[0:300, 0:400]
        ink |= (yy - 150) ** 2 + (xx - 120) ** 2 < 80 ** 2
        ink &= ~((yy - 150) ** 2 + (xx - 120) ** 2 < 40 ** 2)   # ring with a hole
        ink[50:250, 260:300] = True
        pdf, how = vecmod.trace_to_pdf(ink, 600, engine="auto")
        doc = pymupdf.open("pdf", pdf)
        self.assertEqual(doc[0].get_images(), [])
        self.assertAlmostEqual(doc[0].rect.width, 400 * 72 / 600, places=3)
        pix = doc[0].get_pixmap(dpi=600, colorspace=pymupdf.csGRAY, alpha=False)
        back = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)[:300, :400] < 128
        self.assertFalse(back[150, 120], "hole filled")
        self.assertLess((back ^ ink).mean(), 0.02)

    def test_cut_rows_only_at_blank_rows(self):
        ink = np.zeros((100, 10), bool)
        ink[10:30] = True
        ink[50:90] = True
        for a, b in vecmod._cut_rows(ink, 8):
            if a > 0:
                self.assertFalse(ink[a - 1:a + 1].all(axis=1).any() and ink[a].any())
                self.assertFalse(ink[a].any(), f"cut through ink at row {a}")


class EnhancedPipeline(unittest.TestCase):
    def test_end_to_end_all_options(self):
        gray, _ = synthetic_music()
        # soften like a scan, add a few repeated glyphs below the staves
        img = Image.fromarray(gray.astype(np.uint8))
        img = img.filter(ImageFilter.GaussianBlur(0.7))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "music.pdf")
            doc = pymupdf.open()
            p = doc.new_page(width=612, height=792)
            p.insert_image(pymupdf.Rect(36, 36, 576, 380), stream=buf.getvalue())
            doc.save(src)
            out = os.path.join(d, "out.pdf")
            run(src, out, "-p", "1", "--preset", "lead-sheet", "--vectorize")
            o = pymupdf.open(out)
            self.assertEqual(o[0].get_images(), [], "vectorized output should have no images")
            # 15 redrawn staff lines plus barlines plus traced outlines
            self.assertGreater(len(o[0].get_drawings()), 15)
