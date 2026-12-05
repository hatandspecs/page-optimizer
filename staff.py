"""Staff-line and barline detection, removal and redrawing for scanned music.

Staff lines are the most regular structure on a music page: five lines,
evenly spaced, one thickness. Detection works on the cleaned source-resolution
image (cheap, and darkness-weighted centroids give sub-pixel line positions);
removal and redrawing work on the output-resolution ink bitmap.

Redrawing replaces only what is unambiguous. A staff-line pixel is cleared
only where nothing touches the line from above or below, so noteheads, stems,
letters and ledger-line crossings keep their own pixels. The lines themselves
come back as straight vector strips of one uniform thickness, drawn into the
PDF on top of the bitmap. Barlines (vertical strokes spanning exactly top to
bottom line, with nothing attached beside them) are redrawn the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class Staff:
    # Each line i: y = a[i] + b[i] * x, in output pixels.
    a: np.ndarray
    b: np.ndarray
    x0: float
    x1: float
    barlines: list[tuple[float, float]] = field(default_factory=list)  # (x_left, x_right)

    def y(self, i: int, x):
        return self.a[i] + self.b[i] * x

    @property
    def space(self) -> float:
        xm = (self.x0 + self.x1) / 2
        return float((self.y(4, xm) - self.y(0, xm)) / 4)


@dataclass
class StaffResult:
    staves: list[Staff]
    thickness: float        # output px, uniform for the page
    space: float            # output px, median staff space
    barline_width: float    # output px, median thin-barline width


# --------------------------------------------------------------------------
# Detection at source resolution
# --------------------------------------------------------------------------

def _segments(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True as (start, stop)."""
    d = np.diff(np.concatenate(([0], mask_1d.astype(np.int8), [0])))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def detect_staves_src(gray: np.ndarray, ppi: float) -> tuple[list[dict], float]:
    """Find staves in a cleaned grayscale image (0 ink .. 255 paper).

    Returns a list of dicts {a, b, x0, x1} in source pixels and the staff
    space in source pixels. Empty list when the page has no staves.
    """
    H, W = gray.shape
    dark = gray < 0.75 * 255
    # Bridge small breaks, then keep only long horizontal runs.
    dark = ndimage.binary_closing(dark, structure=np.ones((1, 5), bool))
    L = max(9, int(round(0.25 * ppi)))
    longh = ndimage.binary_opening(dark, structure=np.ones((1, L), bool))
    weight = 255.0 - gray

    strip_w = max(L, int(round(0.6 * ppi)))
    strips = [(x, min(W, x + strip_w)) for x in range(0, W - strip_w // 2, strip_w)]

    # Line centers per strip.
    per_strip = []
    for xs, xe in strips:
        dens = longh[:, xs:xe].mean(axis=1)
        centers = []
        for s, e in _segments(dens > 0.5):
            lo, hi = max(0, s - 1), min(H, e + 1)
            w = weight[lo:hi, xs:xe].sum(axis=1)
            if w.sum() <= 0:
                continue
            centers.append(float((np.arange(lo, hi) * w).sum() / w.sum()))
        per_strip.append(((xs + xe) / 2, centers))

    # Staff space: most common gap between neighbouring centers, in a
    # plausible range (0.03-0.25 in).
    gaps = np.concatenate([np.diff(c) for _, c in per_strip if len(c) > 1] or [np.array([])])
    gaps = gaps[(gaps > 0.03 * ppi) & (gaps < 0.25 * ppi)]
    if gaps.size < 8:
        return [], 0.0
    hist, edges = np.histogram(gaps, bins=np.arange(gaps.min(), gaps.max() + 1.0, 0.5))
    k = int(np.argmax(hist))
    near = gaps[np.abs(gaps - (edges[k] + 0.25)) < 1.5]
    space = float(np.median(near))

    # Five evenly spaced centers make a staff fragment.
    frags = []  # (x, [5 ys])
    for xm, c in per_strip:
        c = sorted(c)
        i = 0
        while i + 4 < len(c):
            g = np.diff(c[i:i + 5])
            if np.all(np.abs(g - space) < 0.25 * space):
                frags.append((xm, c[i:i + 5]))
                i += 5
            else:
                i += 1

    # Link fragments across strips by the middle line.
    frags.sort(key=lambda f: f[1][2])
    groups: list[list] = []
    for f in frags:
        for g in groups:
            if abs(np.median([h[1][2] for h in g]) - f[1][2]) < 1.0 * space:
                g.append(f)
                break
        else:
            groups.append([f])

    staves = []
    for g in groups:
        if len(g) < 3:
            continue
        xs = np.array([f[0] for f in g])
        ys = np.array([f[1] for f in g])  # (n, 5)
        a = np.zeros(5)
        b = np.zeros(5)
        keep = np.ones(len(xs), bool)
        for _ in range(2):  # fit, drop outliers, refit
            for i in range(5):
                b[i], a[i] = np.polyfit(xs[keep], ys[keep, i], 1)
            resid = np.abs(ys - (a + np.outer(xs, b))).max(axis=1)
            keep = resid < max(1.0, space / 4)
            if keep.sum() < 3:
                break
        if keep.sum() < 3:
            continue
        # A staff's lines share a slope; average it.
        b[:] = b.mean()
        x0, x1 = _staff_extent(dark, a, b, space, W)
        if x1 - x0 < 1.0 * ppi:
            continue
        staves.append({"a": a, "b": b, "x0": x0, "x1": x1})
    staves.sort(key=lambda s: s["a"][0])
    return staves, space


def _staff_extent(dark, a, b, space, W) -> tuple[float, float]:
    """Longest run of columns where at least 3 of the 5 lines have ink."""
    H = dark.shape[0]
    x = np.arange(W)
    hits = np.zeros(W, int)
    for i in range(5):
        y = np.clip(np.round(a[i] + b[i] * x).astype(int), 1, H - 2)
        hits += dark[y, x] | dark[y - 1, x] | dark[y + 1, x]
    ok = hits >= 3
    # Close gaps shorter than one staff space.
    ok = ndimage.binary_closing(ok, structure=np.ones(max(3, int(space)), bool))
    segs = _segments(ok)
    if not segs:
        return 0.0, 0.0
    s, e = max(segs, key=lambda se: se[1] - se[0])
    return float(s), float(e)


# --------------------------------------------------------------------------
# Removal and barlines at output resolution
# --------------------------------------------------------------------------

def to_output(staves_src: list[dict], fx: float, fy: float) -> list[Staff]:
    """Scale source-pixel staves to output pixels (pixel centers aligned)."""
    # Pixel centers map as u_out = (u_src + 0.5) * f - 0.5. Substituting
    # y_src = a + b * x_src with x_src = (x_out + 0.5) / fx - 0.5 gives
    # y_out = a_out + b_out * x_out with:
    out = []
    for s in staves_src:
        b_out = s["b"] * fy / fx
        a_out = (s["a"] + s["b"] * (0.5 / fx - 0.5) + 0.5) * fy - 0.5
        out.append(Staff(a=a_out, b=b_out, x0=s["x0"] * fx, x1=s["x1"] * fx))
    return out


def _band(ink: np.ndarray, staff: Staff, i: int, xs: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows yc(x)-r .. yc(x)+r of ink along line i, shape (2r+1, len(xs))."""
    H = ink.shape[0]
    yc = np.round(staff.y(i, xs)).astype(int)
    rows = yc[None, :] + np.arange(-r, r + 1)[:, None]
    valid = (rows >= 0) & (rows < H)
    band = np.zeros(rows.shape, bool)
    band[valid] = ink[rows[valid], np.broadcast_to(xs, rows.shape)[valid]]
    return band, rows


def measure_thickness(ink: np.ndarray, staves: list[Staff]) -> float:
    """Median vertical run of staff-line ink in columns where only the line is present."""
    runs = []
    for st in staves:
        r = max(2, int(st.space * 0.45))
        xs = np.arange(int(st.x0) + 2, int(st.x1) - 2, 3)
        for i in range(5):
            band, _ = _band(ink, st, i, xs, r)
            # run through the center row
            up = np.zeros(len(xs), int)
            alive = band[r].copy()
            for k in range(r, -1, -1):
                alive &= band[k]
                up += alive
            dn = np.zeros(len(xs), int)
            alive = band[r].copy()
            for k in range(r, 2 * r + 1):
                alive &= band[k]
                dn += alive
            run = up + dn - band[r]
            # only-line columns: run well short of the band
            sel = (run > 0) & (run < 0.5 * st.space) & ~band[0] & ~band[-1]
            runs.append(run[sel])
    runs = np.concatenate(runs) if runs else np.array([])
    return float(np.median(runs)) if runs.size else 0.0


def remove_lines(ink: np.ndarray, staves: list[Staff], thickness: float) -> int:
    """Clear staff-line pixels wherever nothing touches the line. Returns pixels cleared."""
    t = max(1, int(round(thickness)))
    core = t // 2 + 2          # rows either side of center that belong to the line
    cleared = 0
    for st in staves:
        xs = np.arange(max(0, int(st.x0) - 2), min(ink.shape[1], int(np.ceil(st.x1)) + 3))
        r = core + 1
        for i in range(5):
            band, rows = _band(ink, st, i, xs, r)
            # touched from above or below just outside the core?
            touched = band[0] | band[-1]
            # widen "touched" by a couple of columns so symbol edges keep their foot
            touched = ndimage.binary_dilation(touched, iterations=2)
            clear_cols = ~touched
            sub = rows[1:-1, clear_cols]
            cols = np.broadcast_to(xs, rows.shape)[1:-1, clear_cols]
            valid = (sub >= 0) & (sub < ink.shape[0])
            cleared += int(ink[sub[valid], cols[valid]].sum())
            ink[sub[valid], cols[valid]] = False
    return cleared


def _head_at_end(ink, st, xl, xr, d) -> bool:
    H, W = ink.shape
    xm = (xl + xr) / 2
    for line in (0, 4):
        yc = st.y(line, xm)
        ya, yb = int(max(0, yc - 0.6 * d)), int(min(H, yc + 0.6 * d))
        for xa, xb in ((xl - 1.3 * d, xl - 0.25 * d), (xr + 1 + 0.25 * d, xr + 1 + 1.3 * d)):
            xa, xb = int(max(0, xa)), int(min(W, xb))
            if xb > xa and yb > ya and ink[ya:yb, xa:xb].mean() > 0.25:
                return True
    return False


def find_barlines(ink: np.ndarray, staves: list[Staff], thickness: float) -> float:
    """Detect barlines per staff, clear them from ink, store on each staff.

    A barline column is ink for >= 97% of the height between the top and
    bottom lines; consecutive such columns form a candidate. It is accepted
    when it is no wider than one staff space and the regions beside it inside
    the staff are nearly empty (a stem would have its notehead there).
    Returns the median width of thin barlines in output px (0 if none).
    """
    widths = []
    H = ink.shape[0]
    for st in staves:
        d = st.space
        xs = np.arange(max(0, int(st.x0) - 3), min(ink.shape[1], int(np.ceil(st.x1)) + 4))
        frac = np.zeros(len(xs))
        for j, x in enumerate(xs):
            y0 = int(np.ceil(st.y(0, x))); y1 = int(np.floor(st.y(4, x)))
            if y1 > y0:
                frac[j] = ink[y0:y1 + 1, x].mean()
        for s, e in _segments(frac >= 0.97):
            w = e - s
            if w > 1.0 * d:
                continue
            xl, xr = xs[s], xs[e - 1]
            side = int(round(0.6 * d))
            ytop = int(np.ceil(st.y(0, (xl + xr) / 2) + thickness))
            ybot = int(np.floor(st.y(4, (xl + xr) / 2) - thickness))
            if ybot <= ytop:
                continue
            left = ink[ytop:ybot, max(0, xl - side):max(0, xl - 1)]
            right = ink[ytop:ybot, xr + 2:min(ink.shape[1], xr + 1 + side)]
            def busy(region):
                return region.size and region.mean() > 0.12
            if busy(left) or busy(right):
                continue
            # A stem has a notehead at one end; look in boxes beside each end
            # (starting a quarter space out, past the line pixels kept where
            # the line met this stroke). A barline has nothing there once the
            # staff lines are cleared.
            if _head_at_end(ink, st, xl, xr, d):
                continue
            st.barlines.append((float(xl), float(xr + 1)))
            widths.append(w)
            # clear the barline between (and just beyond) the outer lines
            yt = max(0, int(np.floor(st.y(0, xl) - thickness)))
            yb = min(H, int(np.ceil(st.y(4, xr) + thickness)) + 1)
            ink[yt:yb, xl:xr + 1] = False
    thin = [w for w in widths if w <= np.median(widths) * 1.5] if widths else []
    return float(np.median(thin)) if thin else 0.0


def process_staves(gray_src: np.ndarray, src_ppi: float, ink: np.ndarray,
                   fx: float, fy: float, barlines: bool = True) -> StaffResult | None:
    """Detect staves on the source image, then remove lines (and barlines) from
    the output ink bitmap in place. None when the page has no staves."""
    found, space_src = detect_staves_src(gray_src, src_ppi)
    if not found:
        return None
    staves = to_output(found, fx, fy)
    thick = measure_thickness(ink, staves)
    if thick <= 0:
        return None
    remove_lines(ink, staves, thick)
    bw = find_barlines(ink, staves, thick) if barlines else 0.0
    return StaffResult(staves, thick, float(np.median([s.space for s in staves])), bw)


def rescale(res: StaffResult, kx: float, ky: float) -> StaffResult:
    """Map a StaffResult between pixel grids (pixel centers aligned)."""
    staves = []
    for st in res.staves:
        b = st.b * ky / kx
        a = (st.a + st.b * (0.5 / kx - 0.5) + 0.5) * ky - 0.5
        staves.append(Staff(a=a, b=b, x0=st.x0 * kx, x1=st.x1 * kx,
                            barlines=[(xl * kx, xr * kx) for xl, xr in st.barlines]))
    return StaffResult(staves, res.thickness * ky, res.space * ky, res.barline_width * kx)


# --------------------------------------------------------------------------
# Vector redraw
# --------------------------------------------------------------------------

def draw_on_page(page, rect, size, result: StaffResult, weight: float = 1.0) -> None:
    """Draw staff lines and barlines as filled vector shapes on a PyMuPDF page.

    `rect` is where the bitmap of pixel `size` sits on the page.
    """
    import pymupdf
    sx = rect.width / size[0]
    sy = rect.height / size[1]
    half = result.thickness * weight / 2
    shape = page.new_shape()
    for st in result.staves:
        for i in range(5):
            # Pixel centers: pixel x spans [x, x+1).
            xa, xb = st.x0, st.x1
            ya, yb = st.y(i, xa - 0.5) + 0.5, st.y(i, xb - 0.5) + 0.5
            pts = [(xa, ya - half), (xb, yb - half), (xb, yb + half), (xa, ya + half)]
            shape.draw_polyline([pymupdf.Point(rect.x0 + px * sx, rect.y0 + py * sy) for px, py in pts])
            shape.finish(color=None, fill=(0, 0, 0), closePath=True)
        for xl, xr in st.barlines:
            xm = (xl + xr) / 2
            w = (xr - xl) if result.barline_width <= 0 or (xr - xl) > 1.5 * result.barline_width \
                else result.barline_width
            yt = st.y(0, xm - 0.5) + 0.5 - half
            yb = st.y(4, xm - 0.5) + 0.5 + half
            r = pymupdf.Rect(rect.x0 + (xm - w / 2) * sx, rect.y0 + yt * sy,
                             rect.x0 + (xm + w / 2) * sx, rect.y0 + yb * sy)
            shape.draw_rect(r)
            shape.finish(color=None, fill=(0, 0, 0))
    shape.commit(overlay=True)
