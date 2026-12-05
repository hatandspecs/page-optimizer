"""Repeated-symbol consolidation: multi-sample super-resolution for glyphs.

Typewriter lyrics, title letters, noteheads, accidentals and rests repeat many
times on a page, and every copy was sampled at a different sub-pixel phase.
Aligning the copies of one symbol to sub-pixel accuracy and averaging them
recovers a cleaner, more accurate shape than any single soft copy; each copy is
then replaced by the average, shifted back to where the copy was.

Safety: this is the mechanism behind the Xerox JBIG2 digit-swapping fault, so
the match test is strict and structural:

- sizes must agree within ~6%;
- the overall XOR of the aligned binary shapes must be small; and
- nothing may survive eroding the XOR map. Scan jitter shows as thin edge
  slivers that erosion removes; a real difference (the bar of an 'e' against a
  'c', a 9's loop against a 7) is a solid blob that survives it.

A replacement may only add ink near where the copy already had ink (inside the
copy's own mask dilated by a few pixels), and the chord-symbol zone above each
staff is excluded unless asked for, because a misread chord extension changes
the music. A debug overlay marks every replaced symbol.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass
class Cand:
    label: int
    sl: tuple                 # bbox slices in the page
    mask: np.ndarray          # component mask within bbox (bool)
    dark: np.ndarray          # darkness 0..255 within padded bbox, masked to dilated component
    cy: float                 # darkness centroid in padded-patch coords
    cx: float
    pad: int


@dataclass
class Cluster:
    rep: Cand
    members: list = field(default_factory=list)
    pulled: list = field(default_factory=list)   # (mark, its label, the kept label)
    loose: list = field(default_factory=list)    # members admitted only by the looser test
    vetoed: list = field(default_factory=list)   # (mark, its label): shapes matched, labels did not


def _patch(ink_lab, up, lab, sl, pad, grow):
    H, W = up.shape
    ys, xs = sl
    y0, y1 = max(0, ys.start - pad), min(H, ys.stop + pad)
    x0, x1 = max(0, xs.start - pad), min(W, xs.stop + pad)
    own = ink_lab[y0:y1, x0:x1] == lab
    region = ndimage.binary_dilation(own, iterations=grow)
    dark = (255.0 - up[y0:y1, x0:x1]) * region
    m = dark.sum()
    if m <= 0:
        return None
    yy, xx = np.mgrid[0:dark.shape[0], 0:dark.shape[1]]
    return own, dark, float((yy * dark).sum() / m), float((xx * dark).sum() / m), (y0, x0)


def _place(arr, cy, cx, shape, center):
    """Paste arr into a zero canvas so (cy, cx) lands on integer `center`."""
    out = np.zeros(shape, arr.dtype)
    oy = int(round(center[0] - cy))
    ox = int(round(center[1] - cx))
    ys, xs = max(0, oy), max(0, ox)
    ye, xe = min(shape[0], oy + arr.shape[0]), min(shape[1], ox + arr.shape[1])
    if ye > ys and xe > xs:
        out[ys:ye, xs:xe] = arr[ys - oy:ye - oy, xs - ox:xe - ox]
    return out


def _compatible(a: Cand, b: Cand, erode: int, max_xor: float, loose: bool = False) -> bool:
    """`loose`: both marks carry the same word-list-confirmed letter (lexicon.py),
    so the shape tests relax to LOOSE_* while staying in force."""
    if loose:
        max_xor = LOOSE_MAX_XOR
    ha, wa = a.mask.shape
    hb, wb = b.mask.shape
    if abs(ha - hb) > max(3, 0.06 * max(ha, hb)) or abs(wa - wb) > max(3, 0.06 * max(wa, wb)):
        return False
    shape = (max(ha, hb) + 2 * a.pad + 6, max(wa, wb) + 2 * a.pad + 6)
    center = (shape[0] // 2, shape[1] // 2)
    # component masks re-embedded in padded coordinates
    ma = np.zeros(a.dark.shape, bool); ma[a.pad:a.pad + ha, a.pad:a.pad + wa] = a.mask
    mb = np.zeros(b.dark.shape, bool); mb[b.pad:b.pad + hb, b.pad:b.pad + wb] = b.mask
    A = _place(ma, a.cy, a.cx, shape, center)
    best = None
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            B = _place(mb, b.cy, b.cx, shape, (center[0] + dy, center[1] + dx))
            x = A ^ B
            n = int(x.sum())
            if best is None or n < best[0]:
                best = (n, x, int((A | B).sum()))
    n, xor, union = best
    if union == 0 or n / union > max_xor:
        return False
    if ndimage.binary_erosion(xor, iterations=erode).any():
        return False
    # Binary shapes are not enough: in a soft scan the counters of 'e', 's'
    # and 'a' fill in and the 1-bit blobs match. The gray patches still differ
    # inside, so compare those too, sub-pixel aligned. Calibrated 2026-12-05 on
    # page 46: wrong members scored ncc <= 0.745 with >= 19 px of solid gray
    # difference, right ones ncc >= 0.758 with <= 7 px; both cutoffs below sit
    # inside the correct side with margin.
    shape = (max(a.dark.shape[0], b.dark.shape[0]) + 8, max(a.dark.shape[1], b.dark.shape[1]) + 8)
    center = (shape[0] / 2.0, shape[1] / 2.0)
    A = _aligned_dark(a, shape, center, order=1)
    B = _aligned_dark(b, shape, center, order=1)
    m = (A > 20) | (B > 20)
    if m.sum() < 10:
        return False
    if np.corrcoef(A[m], B[m])[0, 1] < (LOOSE_MIN_NCC if loose else MIN_NCC):
        return False
    solid = ndimage.binary_erosion(np.abs(A - B) > GRAY_TOL, iterations=erode)
    return int(solid.sum()) <= (LOOSE_MAX_SOLID_PX if loose else MAX_SOLID_PX)


MIN_NCC = 0.80
GRAY_TOL = 60.0
MAX_SOLID_PX = 3
# Only for two marks with the same confirmed letter.
LOOSE_MAX_XOR = 0.28
LOOSE_MIN_NCC = 0.72
LOOSE_MAX_SOLID_PX = 8


def _aligned_dark(c: Cand, shape, center, order=3) -> np.ndarray:
    """c.dark on a zero canvas, shifted (sub-pixel) so its centroid is at `center`."""
    canvas = np.zeros(shape)
    oy, ox = int(np.floor(center[0] - c.cy)), int(np.floor(center[1] - c.cx))
    ys, xs = max(0, oy), max(0, ox)
    ye, xe = min(shape[0], oy + c.dark.shape[0]), min(shape[1], ox + c.dark.shape[1])
    canvas[ys:ye, xs:xe] = c.dark[ys - oy:ye - oy, xs - ox:xe - ox]
    return ndimage.shift(canvas, (center[0] - c.cy - oy, center[1] - c.cx - ox),
                         order=order, mode="constant")


def _chord_zone(staff_res, H, W):
    """Boolean map of the chord-symbol band above each staff.

    From 0.3 staff spaces above the top line up to 5.5 spaces above it, but no
    higher than 3.2 spaces below the previous staff's bottom line, which is
    where that staff's lyrics sit. The first test band (3.8 spaces) left
    chord symbols straddling its top edge.
    """
    zone = np.zeros((H, W), bool)
    if staff_res is None:
        return zone
    staves = sorted(staff_res.staves, key=lambda s: s.a[0])
    for k, st in enumerate(staves):
        d = st.space
        prev = staves[k - 1] if k > 0 else None
        x0, x1 = int(max(0, st.x0 - 2 * d)), int(min(W, st.x1 + 2 * d))
        for xc in range(x0, x1, 16):
            top = st.y(0, xc)
            ceiling = top - 5.5 * d
            if prev is not None:
                ceiling = max(ceiling, prev.y(4, xc) + 3.2 * prev.space)
            ya, yb = int(max(0, ceiling)), int(max(0, top - 0.3 * d))
            zone[ya:yb, xc:min(W, xc + 16)] = True
    return zone


def find_clusters(ink: np.ndarray, up: np.ndarray, dpi: int, staff_res, include_chords: bool,
                  guard=None):
    """Label symbols in `ink` and group repeated ones.

    `guard`, if given, is called as guard(lab, candidate_ids) and returns a
    lexicon.GuardResult of letter labels: marks with different letters never
    merge; marks with the same confirmed letter may match more loosely.

    Returns (clusters, n_candidates, n_excluded, labels, chord_zone, guard_stats).
    """
    H, W = ink.shape
    lab, n = ndimage.label(ink, structure=np.ones((3, 3), bool))
    zone = None if include_chords else _chord_zone(staff_res, H, W)
    if n == 0:
        return [], 0, 0, lab, zone, None
    objs = ndimage.find_objects(lab)
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    lo, hi = 0.035 * dpi, 0.35 * dpi   # shorter than 0.035 in: punctuation; a period/comma swap is not worth it
    min_area = (0.012 * dpi) ** 2
    pad = max(3, int(round(0.006 * dpi)))
    grow = max(2, int(round(0.004 * dpi)))
    erode = max(1, int(round(0.005 * dpi)))
    cands: list[Cand] = []
    excluded = 0
    for k, sl in enumerate(objs, start=1):
        if sl is None or areas[k] < min_area:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (lo <= h <= hi and lo * 0.4 <= w <= hi):
            continue
        if zone is not None:
            if zone[sl].any():   # any overlap at all, not just the center
                excluded += 1
                continue
        p = _patch(lab, up, k, sl, pad, grow)
        if p is None:
            continue
        own, dark, cy, cx, _ = p
        cands.append(Cand(k, sl, lab[sl] == k, dark, cy, cx, pad))

    gres = guard(lab, {c.label for c in cands}) if guard is not None else None
    # component -> (letter, True). Only confirmed labels are used. On the
    # sample, unconfirmed ones (OCR reads this typewriter "e" as "o", "been"
    # as "boon") made 20 vetoes and pulls, every one against a correct group.
    tags = {} if gres is None else {k: v for k, v in gres.labels.items() if v[1]}
    gstats = dict(vetoed=0, loose=0, pulled=0)

    # Greedy clustering, largest first so the representative is a full copy.
    cands.sort(key=lambda c: -int(c.mask.sum()))
    clusters: list[Cluster] = []
    by_size: dict[tuple[int, int], list[Cluster]] = {}
    for c in cands:
        h, w = c.mask.shape
        tc = tags.get(c.label)
        placed = False
        for kh in range(h // 4 - 1, h // 4 + 2):
            for kw in range(w // 4 - 1, w // 4 + 2):
                for cl in by_size.get((kh, kw), []):
                    tr = tags.get(cl.rep.label)
                    if tc and tr and tc[0] != tr[0]:
                        # read as different letters: never merge, whatever the shapes say
                        if _compatible(cl.rep, c, erode, 0.22):
                            gstats["vetoed"] += 1
                            cl.vetoed.append((c, tc[0]))
                        continue
                    loose = bool(tc and tr)
                    if _compatible(cl.rep, c, erode, 0.22):
                        pass
                    elif loose and _compatible(cl.rep, c, erode, 0.22, loose=True):
                        gstats["loose"] += 1
                        cl.loose.append(c)
                    else:
                        continue
                    cl.members.append(c)
                    placed = True
                    break
                if placed:
                    break
            if placed:
                break
        if not placed:
            cl = Cluster(c, [c])
            clusters.append(cl)
            by_size.setdefault((h // 4, w // 4), []).append(cl)

    if tags:
        # Members join by matching the representative, so a cluster can still
        # collect marks read as different letters. Keep the majority letter
        # (and unlabeled marks); the rest stay as scanned. On a tie, keep none.
        for cl in clusters:
            seen = Counter(tags[m.label][0] for m in cl.members if m.label in tags)
            if len(seen) < 2:
                continue
            (top, n1), (_, n2) = seen.most_common(2)
            keep = [m for m in cl.members
                    if n1 > n2 and (m.label not in tags or tags[m.label][0] == top)]
            gstats["pulled"] += len(cl.members) - len(keep)
            cl.pulled = [(m, tags.get(m.label, ("?",))[0], top if n1 > n2 else None)
                         for m in cl.members if m not in keep]
            cl.members = keep
            if keep and cl.rep not in keep:
                cl.rep = keep[0]

    stats = None
    if gres is not None:
        stats = (gres.summary() + f"; {gstats['vetoed']} merges vetoed, "
                 f"{gstats['pulled']} marks pulled from mixed groups, "
                 f"{gstats['loose']} confirmed-letter merges")
    return clusters, len(cands), excluded, lab, zone, stats


def consolidate(ink: np.ndarray, up: np.ndarray, dpi: int, staff_res, enhance,
                threshold: float = 0.6, ctx: dict | None = None) -> str:
    """Replace repeated symbols in `ink` (in place) with their sub-pixel average.

    `up` is the output-resolution grayscale (0 ink .. 255 paper) the bitmap was
    thresholded from; `threshold` is the same cutoff. Returns a stats string.
    """
    H, W = ink.shape
    erode = max(1, int(round(0.005 * dpi)))
    guard = None
    if getattr(enhance, "lexicon", False):
        import lexicon
        words = lexicon.ocr_words(ink, dpi, staff_res)
        guard = lambda lab_, ids: lexicon.label_marks(lab_, ids, words, staff_res=staff_res)
    clusters, ncand, excluded, lab, zone, gstats = find_clusters(
        ink, up, dpi, staff_res, enhance.symbols_chords, guard)
    if ctx is not None:   # for retype.py: the groups, labels and OCR words
        ctx.update(clusters=clusters, lab=lab, words=words if guard else None, erode=erode)
    replaced = 0
    used = 0
    overlay = np.zeros((H, W), np.uint8) if enhance.debug_dir else None
    cut = 255.0 * (1.0 - threshold)   # darkness above this is ink
    for cl in clusters:
        if len(cl.members) < 3:
            continue
        used += 1
        mh = max(m.dark.shape[0] for m in cl.members) + 8
        mw = max(m.dark.shape[1] for m in cl.members) + 8
        center = (mh / 2.0, mw / 2.0)

        def align(m, ref=None):
            # sub-pixel shift so the member's centroid sits at `center`
            canvas = np.zeros((mh, mw))
            oy, ox = int(np.floor(center[0] - m.cy)), int(np.floor(center[1] - m.cx))
            ys, xs = max(0, oy), max(0, ox)
            ye, xe = min(mh, oy + m.dark.shape[0]), min(mw, ox + m.dark.shape[1])
            canvas[ys:ye, xs:xe] = m.dark[ys - oy:ye - oy, xs - ox:xe - ox]
            fy, fx = center[0] - m.cy - oy, center[1] - m.cx - ox
            return ndimage.shift(canvas, (fy, fx), order=3, mode="constant"), (oy + fy, ox + fx)

        stack = np.stack([align(m)[0] for m in cl.members])
        proto = np.median(stack, axis=0)
        # The median has far less noise than any one copy, which buys room to
        # sharpen it: mild unsharp (k 1.5, sigma ~0.007 in) reopens part of a
        # blurred counter without the ringing the same filter gives one copy.
        sig = max(1.0, 0.007 * dpi)
        proto = proto + 1.5 * (proto - ndimage.gaussian_filter(proto, sig))

        for m in cl.members:
            # place prototype back at this member's position
            _, (ty, tx) = align(m)
            back = ndimage.shift(proto, (-(ty - np.floor(ty)), -(tx - np.floor(tx))), order=3,
                                 mode="constant")
            oy, ox = int(np.floor(ty)), int(np.floor(tx))
            # back[y, x] corresponds to patch coords (y - oy, x - ox)
            ph, pw = m.dark.shape
            ys, xs = max(0, oy), max(0, ox)
            ye, xe = min(mh, oy + ph), min(mw, ox + pw)
            new = np.zeros((ph, pw), bool)
            new[ys - oy:ye - oy, xs - ox:xe - ox] = back[ys:ye, xs:xe] > cut
            # page coords of the patch
            py0 = max(0, m.sl[0].start - m.pad)
            px0 = max(0, m.sl[1].start - m.pad)
            region_lab = lab[py0:py0 + ph, px0:px0 + pw]
            own = region_lab == m.label
            allowed = ndimage.binary_dilation(own, iterations=erode + 1)
            new &= allowed
            tile = ink[py0:py0 + ph, px0:px0 + pw]
            tile[own] = False
            tile |= new
            replaced += 1
            if overlay is not None:
                overlay[py0:py0 + ph, px0:px0 + pw][own] = 1 + (used % 6)

    if overlay is not None:
        _save_overlay(ink, overlay, zone, enhance)
    note = "" if enhance.symbols_chords else f", {excluded} in chord zone left alone"
    msg = (f"symbols: {replaced} of {ncand} candidates replaced from {used} "
           f"clusters of 3+{note}")
    return msg + ("; " + gstats if gstats else "")


def _save_overlay(ink, overlay, zone, enhance):
    os.makedirs(enhance.debug_dir, exist_ok=True)
    f = 3  # write at 1/3 scale
    rgb = np.full(ink.shape + (3,), 255, np.uint8)
    if zone is not None:
        rgb[zone] = (255, 228, 228)
    rgb[ink] = (0, 0, 0)
    colors = np.array([(0, 0, 0), (0, 150, 0), (0, 90, 220), (200, 0, 160),
                       (230, 120, 0), (0, 160, 160), (120, 60, 200)], np.uint8)
    hit = overlay > 0
    rgb[hit] = colors[overlay[hit]]
    Image.fromarray(rgb[::f, ::f]).save(
        os.path.join(enhance.debug_dir, f"symbols_{enhance.page_label}.png"))
