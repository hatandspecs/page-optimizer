"""Tests for the synthetic scan tools (scanmodel, scanmeasure, synthetic_scan,
retext). Run: python -m unittest -v test_synthetic_scan

The central checks are that measurement recovers a known blur, and that
calibration recovers known model parameters from a reference made with them
(slow: PAGE_OPTIMIZER_SLOW=1 python -m unittest test_synthetic_scan).
"""
import os
import tempfile
import unittest

import numpy as np
import pymupdf

import scanmeasure as sm
import scanmodel as sc
import synthetic_scan as ss


def score_page(doc=None, w=612, h=792):
    """A vector page with what the measurements need: five staves of thin
    lines, filled noteheads, stems, thick beams (y edges) and thick vertical
    bars (x edges)."""
    doc = doc or pymupdf.open()
    page = doc.new_page(width=w, height=h)
    sp = 5.0
    for k in range(5):
        top = 120 + k * 110
        for i in range(5):
            page.draw_line((60, top + i * sp), (550, top + i * sp), width=0.7)
        for j in range(8):
            x = 90 + j * 55
            y = top + (j % 5) * sp
            page.draw_oval(pymupdf.Rect(x - 3.2, y - 2.4, x + 3.2, y + 2.4), color=None, fill=0)
            page.draw_line((x + 3, y), (x + 3, y - 17), width=0.8)
        page.draw_rect(pymupdf.Rect(93, top - 20, 260, top - 17.3), color=None, fill=0)
        page.draw_rect(pymupdf.Rect(310, top - 20, 480, top - 17.3), color=None, fill=0)
        for j in range(6):
            x = 100 + j * 70
            page.draw_rect(pymupdf.Rect(x, top + 40, x + 2.7, top + 60), color=None, fill=0)
    return doc


def linear_profile(**kw):
    p = sc.ScanProfile()
    p.tone = sc.Tone(t0=0.0, t1=1.0, ink=0.0, noise=0.0)
    p.dust = sc.Dust(count=(0, 0))
    p.layout.jitter_in = 0.0
    for k, v in kw.items():
        setattr(p.psf, k, v)
    return p


class Model(unittest.TestCase):
    def test_psf_moments(self):
        """A point spread by the core has the configured spread along y and x."""
        cov = np.zeros((161, 161))
        cov[80, 80] = 1
        out = sc.psf_blur(cov, sc.PSF(sigma_y=2.0, sigma_x=1.0), over=4)
        r = np.arange(161) - 80
        vy = (out.sum(1) * r ** 2).sum() / out.sum()
        vx = (out.sum(0) * r ** 2).sum() / out.sum()
        self.assertAlmostEqual(np.sqrt(vy) / 4, 2.0, places=2)
        self.assertAlmostEqual(np.sqrt(vx) / 4, 1.0, places=2)

    def test_halo_conserves_ink(self):
        cov = np.zeros((201, 201))
        cov[100, 100] = 1
        out = sc.psf_blur(cov, sc.PSF(1.0, 1.0, halo_fraction=0.2, halo_sigma=6.0), over=4)
        self.assertAlmostEqual(out.sum(), 1.0, places=3)

    def test_tone_curve(self):
        t = sc.Tone(t0=0.1, t1=0.6, ink=20, noise=0)
        out = sc.tone_curve(np.array([[0.0, 0.1, 0.35, 0.6, 1.0]]), t, np.random.default_rng(0))
        self.assertEqual(list(out[0]), [255, 255, round(255 - 235 * 0.5), 20, 20])

    def test_profile_round_trip(self):
        p = sc.ScanProfile(description="x", psf=sc.PSF(1.2, 0.9, 0.05, 5.0), jpeg_qtable=list(range(64)))
        p.layout.display_box_pt = (10.0, 20.0, 30.0, 40.0)
        with tempfile.TemporaryDirectory() as d:
            p.save(os.path.join(d, "p.json"))
            q = sc.ScanProfile.load(os.path.join(d, "p.json"))
        self.assertEqual(p, q)

    def test_layout_and_display_box(self):
        """Staves land at the profile's length and center; the scan is shown
        in the display box."""
        prof = linear_profile()
        prof.layout.staff_length_in, prof.layout.staff_center_x_in = 5.0, 4.0
        out = sc.degrade_pdf(score_page(), prof)
        xref = out[0].get_images()[0][0]
        for got, want in zip(out[0].get_image_rects(xref)[0], prof.layout.display_box_pt):
            self.assertAlmostEqual(got, want, delta=0.01)
        ref = sm.reference_page(out, 0, prof.scan_ppi)
        m = sm.measure_gray(ref["gray"], ref["ppi"], profiles=False)
        self.assertAlmostEqual(m["staff_length_in"], 5.0, delta=0.05)
        self.assertAlmostEqual(m["staff_center_x_in"], 4.0, delta=0.05)


class Measure(unittest.TestCase):
    def test_edge_width_recovers_blur(self):
        """With a linear tone curve, the 10-90% edge width is the blurred
        step's: 2.563 sigma for a Gaussian, widened slightly by the pixel
        aperture and interpolation; and x and y are measured separately."""
        prof = linear_profile(sigma_y=1.4, sigma_x=0.8)
        rng = np.random.default_rng(0)
        g = sc.scan_array(sc.page_coverage(score_page()[0], prof, rng), prof, rng).astype(float)
        m = sm.measure_gray(g, prof.scan_ppi)
        self.assertGreater(m["counts"]["esf_y"], 100)
        self.assertGreater(m["counts"]["esf_x"], 100)
        self.assertAlmostEqual(m["esf_y_10_90_px"], 2.563 * 1.4, delta=0.35)
        self.assertAlmostEqual(m["esf_x_10_90_px"], 2.563 * 0.8, delta=0.35)
        self.assertGreater(m["esf_y_10_90_px"], m["esf_x_10_90_px"] + 0.8)

    def test_isolated_marks(self):
        g = np.full((300, 300), 255.0)
        g[50:52, 50:52] = 0                    # 4 px speck
        g[200:204, 200:204] = 0                # 16 px mark
        m = sm.measure_gray(g, 150, profiles=False)
        self.assertEqual((m["specks_small"], m["specks_10_30"]), (1, 1))


@unittest.skipUnless(os.environ.get("PAGE_OPTIMIZER_SLOW"), "about 4 minutes; set PAGE_OPTIMIZER_SLOW=1")
class Calibration(unittest.TestCase):
    def test_recovers_known_parameters(self):
        """Make a reference with known spread and tone, start the fit away
        from them, and get them back."""
        truth = sc.ScanProfile()
        truth.psf = sc.PSF(sigma_y=1.3, sigma_x=0.9, halo_fraction=0.0, halo_sigma=4.0)
        truth.tone = sc.Tone(t0=0.05, t1=0.6, ink=25, noise=3.0)
        truth.dust = sc.Dust(count=(0, 0))
        truth.layout.jitter_in = 0.0
        clean = score_page()
        bands = ss.strips(clean, truth)
        target = ss.simulate(bands, truth)["profiles"]
        fit = sc.ScanProfile()
        fit.layout, fit.dust = truth.layout, truth.dust
        fit.tone = sc.Tone(t0=0.03, t1=0.75, ink=12, noise=3.0)
        fit.psf = sc.PSF(sigma_y=1.0, sigma_x=1.0, halo_fraction=0.0, halo_sigma=4.0)
        rms, _ = ss.fit_spread(bands, fit, target, max_trials=90, log=lambda *_: None)
        self.assertLess(rms, 3.0)
        self.assertAlmostEqual(fit.psf.sigma_y, 1.3, delta=0.2)
        self.assertAlmostEqual(fit.psf.sigma_x, 0.9, delta=0.2)
        self.assertGreater(fit.psf.sigma_y, fit.psf.sigma_x)


def two_font_pdf():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "keep this", fontname="helv")
    page.insert_text((72, 140), "drop this", fontname="cour")
    page.draw_line((72, 160), (300, 160))
    return doc


class Retext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import retext
        except FileNotFoundError as e:
            raise unittest.SkipTest(str(e))
        cls.rt = retext

    def test_strip_text_takes_only_named_font(self):
        doc = two_font_pdf()
        self.rt.strip_text(doc, doc[0], ("Courier",))
        text = doc[0].get_text()
        self.assertIn("keep this", text)
        self.assertNotIn("drop this", text)
        self.assertEqual(len(doc[0].get_drawings()), 1)

    def test_strip_text_handles_strings_and_operator_layouts(self):
        """Operators on one line or many, strings holding parentheses and
        operator-like words, and the quote operators."""
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "x", fontname="helv")
        page.insert_text((72, 140), "y", fontname="cour")
        xref = page.get_contents()[0]
        stream = (b"BT /helv 11 Tf 72 700 Td (keep \\) Tj ET) Tj ET\n"
                  b"BT\n/cour 11 Tf\n72 650 Td\n(gone \\(Tf\\)) Tj\n[(also) -20 (gone)] TJ\n"
                  b"12 TL (gone too) '\nET\n")
        doc.update_stream(xref, stream)
        self.rt.strip_text(doc, page, ("Courier",))
        text = page.get_text()
        self.assertIn("keep ) Tj ET", text)
        self.assertNotIn("gone", text)

    def test_place_keeps_free_syllables_in_place(self):
        adv = 5.0
        row = [["one", 100.0, 0, False], ["two", 200.0, 0, False]]
        left, moved = self.rt.place(row, adv)
        self.assertAlmostEqual(moved, 0.0)
        self.assertAlmostEqual(left[0], 100.0 - 1.5 * adv)

    def test_place_resolves_collisions_least_squares(self):
        adv = 5.0
        row = [["bu", 100.0, 0, True], ["gle", 104.0, 0, False], ["call", 112.0, 0, False]]
        left, moved = self.rt.place(row, adv)
        widths = [2 + self.rt.TIGHT_HYPHEN, 3 + self.rt.WORD_GAP]
        for i, w in enumerate(widths):
            self.assertGreaterEqual(left[i + 1] - left[i], w * adv - 1e-9)
        want = np.array([100 - 1.0 * adv, 104 - 1.5 * adv, 112 - 2.0 * adv])
        # all three collide, so they form one block packed at minimum
        # spacing whose mean displacement is zero: the least-squares optimum
        self.assertAlmostEqual(float(np.sum(np.array(left) - want)), 0.0, places=6)
        for i, w in enumerate(widths):
            self.assertAlmostEqual(left[i + 1] - left[i], w * adv, places=6)

    def test_core_center_ignores_trailing_punctuation(self):
        self.assertEqual(self.rt.core_center("sleigh,"), 3.0)
        self.assertEqual(self.rt.core_center("way."), 1.5)

    def test_chord_parts(self):
        parts = self.rt.chord_parts("B¨7€5")
        self.assertEqual([p[0] for p in parts], ["B", "♭", "7♭5"])
        self.assertEqual([p[0] for p in self.rt.chord_parts("Cmaj7/D")], ["C", "maj7", "/D"])


if __name__ == "__main__":
    unittest.main()


def staff_page():
    """Two systems of four measures: staff lines, barlines, noteheads with
    stems, and a beam across the second measure of the first system."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for top in (150, 260):
        for i in range(5):
            page.draw_line((60, top + i * 5), (550, top + i * 5), width=0.5)
        for bx in (180, 300, 420, 550):
            page.draw_line((bx, top), (bx, top + 20), width=0.8)
        for m in range(4):
            for j in range(3):
                x = 60 + m * 122.5 + 30 + j * 30
                page.draw_oval(pymupdf.Rect(x - 3, top + 7.5, x + 3, top + 12.5), color=None, fill=0)
                page.draw_line((x + 2.8, top + 10), (x + 2.8, top - 8), width=0.8)
    page.draw_rect(pymupdf.Rect(213.6, 140, 273.6, 142.5), color=None, fill=0)   # beam
    return doc


class Seams(unittest.TestCase):
    def setUp(self):
        import seams
        self.seams = seams
        self.doc = staff_page()
        self.syss = seams.prepare(self.doc[0])

    def lines(self):
        s = self.seams
        return [s.Line(dest=i, runs=[(i, ("page",), ("page",))]) for i in range(len(self.syss))]

    def test_finds_systems_and_barlines(self):
        self.assertEqual(len(self.syss), 2)
        for s in self.syss:
            self.assertEqual(len(s.bars), 3)

    def test_stretch_classification(self):
        kinds = {}
        for d in self.doc[0].get_drawings():
            r = d["rect"]
            kinds.setdefault((round(r.width) > 100, r.height > 15, d.get("fill") is not None), []).append(
                self.seams._is_stretch(d))
        self.assertTrue(all(kinds[(True, False, False)]))     # staff lines
        self.assertFalse(any(kinds[(False, True, False)]))    # stems, barlines
        beam = [d for d in self.doc[0].get_drawings() if d.get("fill") is not None and d["rect"].width > 50]
        self.assertTrue(self.seams._is_stretch(beam[0]))

    def test_seams_avoid_rigid_marks(self):
        for s in self.syss:
            rigid = [d["rect"] for d in self.doc[0].get_drawings()
                     if not self.seams._is_stretch(d) and s.y0 <= d["rect"].y0 <= s.y1]
            for sm in s.seams:
                for r in rigid:
                    self.assertFalse(r.x0 < sm.b and r.x1 > sm.a, (sm, r))
            # one seam between each pair of neighboring notes, none under the beam's notes split
            self.assertGreaterEqual(len(s.seams), 12)

    def test_solve_keeps_length_and_separates(self):
        lines = self.lines()
        for ln in lines:
            self.seams.build(ln, self.syss, 612)
        line = lines[0]
        a, b = 90.0, 120.0                                    # two notes in the first measure
        la, lb = self.seams.locate(lines, 0, a), self.seams.locate(lines, 0, b)
        pair = (la[1], la[2], lb[1], lb[2], 42.0)
        self.seams.solve(line, [pair])
        self.assertAlmostEqual(float(line.shifts.sum()), 0.0, places=4)
        new = (lb[2] + lb[1] @ line.shifts) - (la[2] + la[1] @ line.shifts)
        self.assertGreaterEqual(new, 42.0 - 1e-3)
        for g, d in zip(line.gaps, line.shifts):
            self.assertGreaterEqual(d, -g.removable - 1e-6)

    def test_rebuild_keeps_staff_lines_continuous(self):
        lines = self.lines()
        for ln in lines:
            self.seams.build(ln, self.syss, 612)
        la, lb = self.seams.locate(lines, 0, 90.0), self.seams.locate(lines, 0, 120.0)
        self.seams.solve(lines[0], [(la[1], la[2], lb[1], lb[2], 45.0)])
        for ln in lines[1:]:
            self.seams.solve(ln, [])
        out = self.seams.rebuild(self.doc, 0, self.syss, lines)
        pix = out[0].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
        g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        k = 300 / 72
        for y in self.syss[0].lines:
            band = g[int((y - 1) * k):int((y + 1) * k) + 1, int(61 * k):int(549 * k)]
            self.assertLess(int(band.min(0).max()), 128, f"staff line at {y} broken")
        beam = g[int(140.5 * k):int(142 * k), :]
        cols = np.where((beam < 128).any(0))[0]
        self.assertTrue(np.all(np.diff(cols) == 1), "beam broken across its seam")

    def test_reflow_moves_last_measure_and_keeps_lengths(self):
        lines = self.lines()
        self.seams.move_last_measure(lines, self.syss, 0)
        for ln in lines:
            self.seams.build(ln, self.syss, 612)
        last_note = 60 + 3 * 122.5 + 30 + 60                 # in system 0's last measure
        li, _, _ = self.seams.locate(lines, 0, last_note)
        self.assertEqual(li, 1)
        self.assertEqual(self.seams.locate(lines, 0, 100.0)[0], 0)
        self.assertGreater(lines[0].total, 100)              # line 0 must spread to its old length
        self.assertLess(lines[1].total, -100)                # line 1 must absorb the measure
        for ln in lines:
            self.seams.solve(ln, [])
            st, (_, x0, x1) = ln.starts(), ln.slices[-1]
            self.assertAlmostEqual(st[-1] + x1 - x0, ln.end_target, places=2)
        out = self.seams.rebuild(self.doc, 0, self.syss, lines)
        self.assertEqual(len(out), 1)
