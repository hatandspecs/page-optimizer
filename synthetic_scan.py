"""Synthetic scanned lead sheets with known content: make them, calibrate the
scan model to a real reference, and check the match.

Subcommands:

  retext     typeset PDF pages -> typed lyrics + hand-lettered chords (retext.py)
  degrade    clean PDF -> simulated scan, using a profile (scanmodel.py)
  examples   retext then degrade, writing <out>_clean.pdf and <out>_scan.pdf
  measure    print what scanmeasure.py reads from scanned pages
  calibrate  fit a profile to reference scan pages, simulating on clean pages
  check      measure a simulated scan against the profile's reference numbers

Typical session, matching a new reference:

  python synthetic_scan.py retext anthology.pdf -p 189,28 --pitch-px 11.5 -o clean.pdf
  python synthetic_scan.py calibrate my_scans.pdf -p 3,7,12 --clean clean.pdf \\
      -o scan_profiles/my_scans.json
  python synthetic_scan.py degrade clean.pdf --profile scan_profiles/my_scans.json -o scan.pdf
  python synthetic_scan.py check scan.pdf --profile scan_profiles/my_scans.json
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pymupdf
from scipy import optimize

import scanmeasure as sm
import scanmodel as sc

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROFILE = os.path.join(HERE, "scan_profiles", "fakebook_150ppi.json")

# Profile-vs-measurement rows printed by check: (key, label, format).
CHECK_ROWS = [
    ("staff_space_px", "staff space, px", "{:.2f}"),
    ("staff_length_in", "staff length, in", "{:.2f}"),
    ("staff_center_x_in", "staff center x, in", "{:.2f}"),
    ("ink_top_in", "ink top, in", "{:.2f}"),
    ("paper", "paper gray", "{:.0f}"),
    ("ink", "solid ink gray", "{:.0f}"),
    ("noise", "noise, gray", "{:.1f}"),
    ("line_y_min", "staff line darkest gray", "{:.0f}"),
    ("line_y_fwhm_px", "staff line FWHM, px", "{:.2f}"),
    ("line_y_eqw_px", "staff line equiv. width, px", "{:.2f}"),
    ("esf_y_10_90_px", "edge 10-90%, y, px", "{:.2f}"),
    ("esf_x_10_90_px", "edge 10-90%, x, px", "{:.2f}"),
    ("esf_y_plateau", "stroke plateau, y, gray", "{:.0f}"),
    ("esf_x_plateau", "stroke plateau, x, gray", "{:.0f}"),
    ("specks_small", "isolated marks < 10 px", "{:.1f}"),
    ("specks_10_30", "isolated marks 10-30 px", "{:.1f}"),
]
FIT_WEIGHTS = {"esf_y": 1.0, "esf_x": 1.0, "line_y": 0.5}


def parse_pages(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def jsonable(m: dict) -> dict:
    out = {k: v for k, v in m.items() if k not in ("profiles", "counts")}
    if "profiles" in m:
        out["grid_px"] = [round(float(x), 2) for x in sm.GRID]
        out["profiles"] = {k: [round(float(x), 2) for x in v] for k, v in m["profiles"].items()}
        out["counts"] = m["counts"]
    return out


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def strips(doc: pymupdf.Document, profile: sc.ScanProfile, height_in: float = 1.4) -> list[np.ndarray]:
    """Two bands of oversampled coverage per clean page (one near the top,
    one in the middle), laid out as the profile would lay them out. The fit
    simulates on these instead of whole sheets to save time and memory."""
    rng = np.random.default_rng(0)
    out = []
    dpi = profile.oversample * profile.scan_ppi
    h = int(height_in * dpi)
    for page in doc:
        cov = sc.page_coverage(page, profile, rng)
        rows = np.where(cov.max(1) > 0.5)[0]
        if not rows.size:
            continue
        for y in (rows[0], (rows[0] + rows[-1]) // 2):
            band = cov[y:y + h]
            cols = np.where(band.max(0) > 0.5)[0]
            out.append(np.array(band[:, max(0, cols[0] - 40):cols[-1] + 40], np.float32))
        del cov
    return out


def simulate(bands: list[np.ndarray], profile: sc.ScanProfile) -> dict:
    res = []
    for i, cov in enumerate(bands):
        g = sc.decode(sc.encode_jpeg(sc.scan_array(cov, profile, np.random.default_rng(i)), profile))
        res.append(sm.measure_gray(g, profile.scan_ppi))
    return sm.combine(res)


def set_params(profile: sc.ScanProfile, p) -> None:
    sy, sx, a, sh, t0, t1, ink = p
    profile.psf = sc.PSF(float(sy), float(sx), float(a), float(sh))
    profile.tone.t0, profile.tone.t1, profile.tone.ink = float(t0), float(t1), float(ink)


def misfit(m: dict, target: dict) -> float:
    """RMS gray difference over the weighted spread profiles."""
    tot = wsum = 0.0
    for k, w in FIT_WEIGHTS.items():
        if k in target and k in m.get("profiles", {}):
            tot += w * float(np.mean((np.asarray(m["profiles"][k]) - np.asarray(target[k])) ** 2))
            wsum += w
    return float(np.sqrt(tot / wsum)) if wsum else float("inf")


def fit_spread(bands, profile: sc.ScanProfile, target: dict, max_trials: int = 140,
               log=print) -> tuple[float, int]:
    def loss(p):
        sy, sx, a, sh, t0, t1, ink = p
        if (min(sy, sx) < 0.3 or sh < 1.0 or not 0 <= a < 0.5 or not 0 <= t0 < t1 <= 1
                or not 0 <= ink < 120):
            return 1e3
        set_params(profile, p)
        m = simulate(bands, profile)
        if any(m.get("counts", {}).get(k, 0) == 0 for k in FIT_WEIGHTS):
            return 1e3
        return misfit(m, target)

    psf, tone = profile.psf, profile.tone
    x0 = np.array([psf.sigma_y, psf.sigma_x, max(psf.halo_fraction, 0.05), psf.halo_sigma,
                   tone.t0, tone.t1, tone.ink])
    trials = [0]
    best = [loss(x0), x0]

    def tracked(p):
        e = loss(p)
        trials[0] += 1
        if e < best[0]:
            best[0], best[1] = e, np.array(p)
            log(f"  trial {trials[0]:3d}: rms {e:5.2f}  sigma y/x {p[0]:.2f}/{p[1]:.2f}  "
                f"halo {p[2]:.3f} x {p[3]:.2f}  t0 {p[4]:.3f} t1 {p[5]:.3f} ink {p[6]:.1f}")
        return e

    simplex = [x0] + [x0 + d for d in np.diag([0.25, 0.25, 0.05, 2.0, 0.03, 0.08, 8.0])]
    optimize.minimize(tracked, x0, method="Nelder-Mead",
                      options=dict(maxfev=max_trials, initial_simplex=np.array(simplex),
                                   xatol=0.005, fatol=0.05))
    set_params(profile, best[1])
    return best[0], trials[0]


def profile_from_measurement(m: dict, description: str) -> sc.ScanProfile:
    prof = sc.ScanProfile(description=description, scan_ppi=m["ppi"])
    lay = prof.layout
    lay.sheet_in = tuple(m["sheet_in"])
    lay.page_pt = tuple(m["page_pt"])
    lay.display_box_pt = tuple(m["display_box_pt"])
    lay.staff_length_in = m["staff_length_in"]
    lay.staff_center_x_in = m["staff_center_x_in"]
    lay.ink_top_in = m["ink_top_in"]
    prof.jpeg_qtable = m.get("qtable")
    prof.tone.noise = m["noise"]
    small = m.get("specks_small", 0.0)
    prof.dust.count = (int(round(0.5 * small)), int(round(1.5 * small)) + 2)
    return prof


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def size_args(src: pymupdf.Document, pages: list[int], a) -> dict:
    """retext keywords from --lyric-size or --pitch-px. --pitch-px is the
    reference's typewriter pitch in scan pixels; the profile scales each
    page to a fixed staff length, which respacing keeps, so the type size
    follows from the clean page's staff length."""
    if a.lyric_size:
        return dict(size=a.lyric_size)
    if not a.pitch_px:
        return {}
    import retext
    prof = sc.ScanProfile.load(a.profile)
    pitch_sheet = a.pitch_px / prof.scan_ppi * 72
    return dict(size=[round(pitch_sheet / sc.page_scale(sc.page_geometry(src[p]), prof.layout) / retext.ADV, 3)
                      for p in pages])


def retext_report(pages: list[int], stats: list[dict]) -> None:
    for p, st in zip(pages, stats):
        line = (f"page {p}: {st['syllables']} syllables at {st['size']:.2f} pt, "
                f"moved median {st['move_median']:.2f} max {st['move_max']:.2f} pt")
        if "gaps" in st:
            line += (f"; respaced {st['systems']} systems at {st['gaps']} gaps, "
                     f"{st['moved']:.1f} pt moved, {st['measures_reflowed']} measures reflowed")
            if st["deficit_last"] > 0:
                line += f", LAST SYSTEM SHORT {st['deficit_last']:.1f} pt"
            if st["shortfall_n"]:
                line += (f", {st['shortfall_n']} gaps with no seam short by up to "
                         f"{st['shortfall_max']:.1f} pt")
        if "note_offset_median" in st:
            (om, nm), (ox, nx) = st["note_offset_median"], st["note_offset_max"]
            line += (f"; {st['under_note'][0]} under a notehead, |offset| median "
                     f"{om:.2f} -> {nm:.2f}, max {ox:.2f} -> {nx:.2f} pt")
        print(line + f"; {st['chords']} chords")


def run_retext(a):
    import retext
    src = pymupdf.open(a.input)
    pages = [p - 1 for p in parse_pages(a.pages)]
    doc, stats = retext.retext_pdf(src, pages, a.seed, **size_args(src, pages, a))
    retext_report(parse_pages(a.pages), stats)
    return doc


def cmd_retext(a):
    run_retext(a).save(a.output, garbage=3, deflate=True)
    print(f"wrote {a.output}")


def cmd_degrade(a):
    prof = sc.ScanProfile.load(a.profile)
    src = pymupdf.open(a.input)
    pages = [p - 1 for p in parse_pages(a.pages)] if a.pages else None
    sc.degrade_pdf(src, prof, a.seed, pages).save(a.output, garbage=3, deflate=True)
    print(f"wrote {a.output}")


def cmd_examples(a):
    doc = run_retext(a)
    doc.save(a.output + "_clean.pdf", garbage=3, deflate=True)
    sc.degrade_pdf(doc, sc.ScanProfile.load(a.profile), a.seed).save(
        a.output + "_scan.pdf", garbage=3, deflate=True)
    print(f"wrote {a.output}_clean.pdf and {a.output}_scan.pdf")


def print_measure(m: dict, ref: dict | None = None) -> None:
    head = f"{'':30s}{'measured':>10s}" + (f"{'reference':>11s}{'diff':>8s}" if ref else "")
    print(head)
    for key, label, fmt in CHECK_ROWS:
        if key not in m:
            continue
        row = f"{label:30s}{fmt.format(m[key]):>10s}"
        if ref and key in ref:
            row += f"{fmt.format(ref[key]):>11s}{fmt.format(m[key] - ref[key]):>8s}"
        print(row)
    if ref and "profiles" in ref and "profiles" in m:
        for k in sm.PROFILES:
            if k in ref["profiles"] and k in m["profiles"]:
                d = np.asarray(m["profiles"][k]) - np.asarray(ref["profiles"][k])
                print(f"{k + ' profile, RMS diff (gray)':30s}{np.sqrt(np.mean(d ** 2)):>10.2f}")


def cmd_measure(a):
    m = sm.measure_reference(a.input, parse_pages(a.pages), a.scan_ppi)
    print(f"{a.input}: pages {a.pages}, {m['ppi']:.0f} ppi, sheet {m['sheet_in'][0]:.2f} x "
          f"{m['sheet_in'][1]:.2f} in, shown in {tuple(round(v, 1) for v in m['display_box_pt'])} pt "
          f"on a {m['page_pt'][0]:.0f} x {m['page_pt'][1]:.0f} pt page; "
          f"JPEG table {'found' if m['qtable'] else 'none'}")
    print_measure(m)


def cmd_calibrate(a):
    t = time.time()
    pages = parse_pages(a.pages)
    print(f"measuring {a.input} pages {pages}")
    m = sm.measure_reference(a.input, pages, a.scan_ppi)
    prof = profile_from_measurement(m, a.description or f"calibrated to {os.path.basename(a.input)} "
                                                         f"pages {a.pages}")
    if a.start:
        start = sc.ScanProfile.load(a.start)
        prof.psf, prof.tone.t0, prof.tone.t1, prof.tone.ink = (
            start.psf, start.tone.t0, start.tone.t1, start.tone.ink)
    print_measure(m)
    clean = pymupdf.open(a.clean)
    bands = strips(clean, prof)
    print(f"fitting spread and tone on {len(bands)} strips of {a.clean}")
    rms, n = fit_spread(bands, prof, m["profiles"], a.max_trials)
    fitted = simulate(bands, prof)
    prof.measured = jsonable(m)
    prof.measured["fit"] = dict(rms_gray=round(rms, 3), trials=n, clean_source=os.path.basename(a.clean),
                                profile_rms={k: round(float(np.sqrt(np.mean(
                                    (fitted["profiles"][k] - m["profiles"][k]) ** 2))), 2)
                                    for k in sm.PROFILES if k in fitted["profiles"] and k in m["profiles"]})
    prof.save(a.output)
    print(f"rms {rms:.2f} gray after {n} trials, {time.time() - t:.0f} s; wrote {a.output}")


def cmd_check(a):
    prof = sc.ScanProfile.load(a.profile)
    ref = dict(prof.measured)
    if "profiles" in ref:
        ref["profiles"] = {k: np.asarray(v) for k, v in ref["profiles"].items()}
    pages = parse_pages(a.pages) if a.pages else list(range(1, pymupdf.open(a.input).page_count + 1))
    m = sm.measure_reference(a.input, pages, prof.scan_ppi)
    print(f"{a.input} pages {pages} against the reference of {a.profile}")
    print_measure(m, ref)
    if a.plot:
        plot_profiles(ref, m, a.plot, a.ref_label, a.syn_label)
        print(f"wrote {a.plot}")


def plot_profiles(ref: dict, m: dict, path: str, ref_label: str, syn_label: str) -> None:
    """Reference and simulated spread profiles, one panel per profile, with
    the RMS difference in each. Needs matplotlib (not in environment.yaml)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("esf_y", "Edge across y"), ("esf_x", "Edge across x"), ("line_y", "Staff line across y")]
    panels = [(k, t) for k, t in panels if k in ref.get("profiles", {}) and k in m.get("profiles", {})]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.0), sharey=True,
                             constrained_layout=True)
    for ax, (k, title) in zip(np.atleast_1d(axes), panels):
        r, s = np.asarray(ref["profiles"][k]), np.asarray(m["profiles"][k])
        ax.plot(sm.GRID, r, color="#257de0", lw=2, label=ref_label)
        ax.plot(sm.GRID, s, color="#f47230", lw=2, ls=(0, (5, 3)), label=syn_label)
        ax.set_title(title, fontsize=10, loc="left", color="#191919")
        ax.text(0.97, 0.05, f"RMS difference {np.sqrt(np.mean((s - r) ** 2)):.1f} gray",
                transform=ax.transAxes, ha="right", fontsize=8, color="#666666")
        ax.set_xlim(-4, 4)
        ax.set_ylim(0, 260)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors="#666666")
        ax.set_xlabel("px from edge or line center", fontsize=8, color="#666666")
    np.atleast_1d(axes)[0].set_ylabel("gray (0 ink, 255 paper)", fontsize=8, color="#666666")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def add_size_args(s) -> None:
    g = s.add_mutually_exclusive_group()
    g.add_argument("--pitch-px", type=float,
                   help="lyric pitch to match, in scan pixels per character (the fake book: 11.5); "
                        "sets the type size through the profile and respaces the music to fit")
    g.add_argument("--lyric-size", type=float, help="lyric type size in points; respaces the music to fit")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("retext", help="retype lyrics and chords on typeset pages")
    s.add_argument("input"); s.add_argument("-p", "--pages", required=True)
    s.add_argument("-o", "--output", required=True); s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--profile", default=DEFAULT_PROFILE, help="layout and resolution for --pitch-px")
    add_size_args(s)
    s.set_defaults(func=cmd_retext)

    s = sub.add_parser("degrade", help="simulate a scan of clean pages")
    s.add_argument("input"); s.add_argument("-p", "--pages")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--profile", default=DEFAULT_PROFILE); s.add_argument("--seed", type=int, default=2026)
    s.set_defaults(func=cmd_degrade)

    s = sub.add_parser("examples", help="retext, then degrade")
    s.add_argument("input"); s.add_argument("-p", "--pages", required=True)
    s.add_argument("-o", "--output", required=True, help="prefix for _clean.pdf and _scan.pdf")
    s.add_argument("--profile", default=DEFAULT_PROFILE); s.add_argument("--seed", type=int, default=2026)
    add_size_args(s)
    s.set_defaults(func=cmd_examples)

    s = sub.add_parser("measure", help="measure scanned pages")
    s.add_argument("input"); s.add_argument("-p", "--pages", required=True)
    s.add_argument("--scan-ppi", type=float)
    s.set_defaults(func=cmd_measure)

    s = sub.add_parser("calibrate", help="fit a profile to reference scans")
    s.add_argument("input", help="scanned reference PDF (one scan image per page)")
    s.add_argument("-p", "--pages", required=True)
    s.add_argument("--clean", required=True, help="clean vector pages to simulate on")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--scan-ppi", type=float)
    s.add_argument("--max-trials", type=int, default=140)
    s.add_argument("--start", help="profile whose spread and tone start the fit")
    s.add_argument("--description")
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("check", help="compare a simulated scan with its profile's reference")
    s.add_argument("input"); s.add_argument("-p", "--pages")
    s.add_argument("--profile", default=DEFAULT_PROFILE)
    s.add_argument("--plot", help="also write a PNG of the profiles (needs matplotlib)")
    s.add_argument("--ref-label", default="reference scans")
    s.add_argument("--syn-label", default="simulated scans")
    s.set_defaults(func=cmd_check)

    a = ap.parse_args(argv)
    a.func(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
