"""Respace an engraved lead sheet so wider lyrics fit under their notes.

A kind of inverse seam carving, done on vector content rather than pixels.
In each system (one staff with its chord and lyric rows) a seam is a
vertical gap where nothing rigid crosses the band: only staff lines and
other long horizontal lines, and beams. Width is inserted at seams where
syllables or chord symbols would collide and taken from seams with room to
spare, so each system keeps its length. Where a system cannot fit at its
length, its last measure moves to the start of the next system, after that
system's clef and key signature, as an arranger retyping the sheet would.

The page is rebuilt from vertical slices of the original, each shifted
without being redrawn, with staff lines, extender lines and beams redrawn
across each gap's new width.

Rigid: noteheads, stems, ledger lines, accidentals, rests, clefs, ties and
slurs, barlines, every glyph that is not lyric or chord text.
Stretchable: horizontal lines longer than STRETCH_MIN (staff lines,
extenders), and filled straight-sided shapes wider than STRETCH_MIN (beams).

Vocabulary: a *system* is a staff on the source page; a *line* is a staff on
the output page, made of *runs* (ranges of one source system) separated by
*gaps*. A gap inside a run is a seam; a gap between runs is a junction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pymupdf
from scipy import optimize

STRETCH_MIN = 12.0     # pt; shorter horizontal lines (ledger lines) are rigid
PAD = 0.6              # pt kept clear around rigid marks
CLEAR = 0.4            # pt of each seam's gap left with its neighbors' slices
MAX_INSERT = 60.0      # pt at any one gap
KEEP = 0.4             # fraction of each gap's original width it keeps when squeezed
CLEFS = "&?B"          # music-font clefs (treble, bass, C)
KEY_ACCIDENTALS = "b#n"


@dataclass
class Seam:
    a: float           # gap start (end of rigid ink, padded)
    b: float           # gap end

    @property
    def mid(self) -> float:
        return (self.a + self.b) / 2


@dataclass
class System:
    y0: float
    y1: float
    x0: float          # staff extent
    x1: float
    lines: list = field(default_factory=list)       # staff line ys
    seams: list = field(default_factory=list)
    bars: list = field(default_factory=list)        # barline right edges, inside the staff
    header: float = 0.0                             # right edge of clef and key signature


# A run is (system index, start, end). start is ("page",) or ("seam", i):
# the run begins in the middle of seam i. end is ("page",); ("seam", i);
# ("bar", i), a barline followed by seam i, ending the line; or ("staff",),
# the system's own right end, followed by another run.


@dataclass
class Gap:
    left: tuple        # (system, x) where the slice before it ends
    right: tuple       # (system, x) where the slice after it starts
    natural: float     # width before respacing
    junction: bool

    @property
    def removable(self) -> float:
        return max(0.0, min(self.natural, (1 - KEEP) * (self.natural + 2 * CLEAR)))


@dataclass
class Line:
    dest: int                                   # system whose place on the page it takes
    runs: list
    slices: list = field(default_factory=list)  # (system, x0, x1)
    gaps: list = field(default_factory=list)
    end_target: float = 0.0                     # output x of the last slice's end
    shifts: np.ndarray | None = None

    def base(self) -> list[float]:
        """Output start of each slice before respacing."""
        out, x = [], self.slices[0][1]
        for i, (_, x0, x1) in enumerate(self.slices):
            out.append(x)
            x += x1 - x0
            if i < len(self.gaps):
                x += self.gaps[i].natural
        return out

    def starts(self) -> list[float]:
        d = self.shifts if self.shifts is not None else np.zeros(len(self.gaps))
        b = self.base()
        return [b[i] + float(np.sum(d[:i])) for i in range(len(b))]

    @property
    def total(self) -> float:
        """Width the gaps must gain in all to reach the end target."""
        b = self.base()
        _, x0, x1 = self.slices[-1]
        return self.end_target - (b[-1] + x1 - x0)


def _kinds(d) -> set:
    return {i[0] for i in d["items"]}


def _is_stretch(d) -> bool:
    r = d["rect"]
    kinds = _kinds(d)
    if kinds == {"l"} and r.height < 1.5 and r.width > STRETCH_MIN:
        return True                                   # staff line, extender
    # beams: filled, straight-sided, much wider than tall; drawn as paths or rectangles
    return (d.get("fill") is not None and kinds in ({"l"}, {"re"}, {"qu"})
            and r.width > STRETCH_MIN and r.height < r.width / 2)


def systems(page: pymupdf.Page) -> list[System]:
    """Staves from their five long lines; each system's band runs halfway to
    its neighbors (and 45 pt beyond the first and last)."""
    drawings = page.get_drawings()
    ys = sorted({round(d["rect"].y0, 1): d for d in drawings
                 if _kinds(d) == {"l"} and d["rect"].height < 1.0
                 and d["rect"].width > page.rect.width * 0.5}.items())
    groups, cur = [], []
    for y, d in ys:
        if cur and y - cur[-1][0] > 12:
            groups.append(cur); cur = []
        cur.append((y, d))
    if cur:
        groups.append(cur)
    groups = [g for g in groups if len(g) == 5]
    out = []
    for i, g in enumerate(groups):
        top, bot = g[0][0], g[-1][0]
        prev_bot = groups[i - 1][-1][0] if i else top - 90
        next_top = groups[i + 1][0][0] if i + 1 < len(groups) else bot + 90
        s = System(y0=(prev_bot + top) / 2, y1=(bot + next_top) / 2,
                   x0=min(d["rect"].x0 for _, d in g), x1=max(d["rect"].x1 for _, d in g),
                   lines=[y for y, _ in g])
        s.bars = sorted(d["rect"].x1 for d in drawings
                        if d["rect"].width < 2 and abs(d["rect"].y0 - top) < 1.5
                        and abs(d["rect"].y1 - bot) < 1.5 and s.x0 + 2 < d["rect"].x1 < s.x1 - 2)
        out.append(s)
    return out


def _band_chars(page, sysm: System, skip_fonts: tuple[str, ...]):
    for b in page.get_text("rawdict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if skip_fonts and s["font"].startswith(skip_fonts):
                    continue
                if not sysm.y0 <= s["origin"][1] <= sysm.y1:
                    continue
                for c in s["chars"]:
                    if c["c"].strip():
                        yield c


def header_end(page: pymupdf.Page, sysm: System, skip_fonts=()) -> float:
    """Right edge of the clef and the key signature that follows it."""
    chars = sorted((c for c in _band_chars(page, sysm, skip_fonts)
                    if sysm.lines[0] - 25 < (c["bbox"][1] + c["bbox"][3]) / 2 < sysm.lines[-1] + 25),
                   key=lambda c: c["bbox"][0])
    if not chars or chars[0]["c"] not in CLEFS:
        return sysm.x0
    end = chars[0]["bbox"][2]
    for c in chars[1:]:
        if c["c"] in KEY_ACCIDENTALS and c["bbox"][0] - end < 4:
            end = c["bbox"][2]
        else:
            break
    return end


def find_seams(page: pymupdf.Page, sysm: System, skip_fonts: tuple[str, ...] = ()) -> list[Seam]:
    """Gaps in the system band free of rigid marks."""
    spans_x = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.y1 < sysm.y0 or r.y0 > sysm.y1 or _is_stretch(d):
            continue
        spans_x.append((r.x0 - PAD, r.x1 + PAD))
    for c in _band_chars(page, sysm, skip_fonts):
        spans_x.append((c["bbox"][0] - PAD, c["bbox"][2] + PAD))
    spans_x.sort()
    seams, cursor = [], sysm.x0 + 1.0
    for a, b in spans_x + [(sysm.x1 - 1.0, sysm.x1)]:
        if b <= cursor:
            continue
        if a > cursor and a - cursor > 2 * CLEAR + 0.2 and cursor > sysm.x0 + 1.5:
            seams.append(Seam(cursor, min(a, sysm.x1 - 1.0)))
        cursor = max(cursor, b)
    return seams


def prepare(page: pymupdf.Page, skip_fonts: tuple[str, ...] = ()) -> list[System]:
    """Systems with their seams, barlines and header ends."""
    syss = systems(page)
    for s in syss:
        s.seams = find_seams(page, s, skip_fonts)
        s.header = header_end(page, s, skip_fonts)
    return syss


# ---- lines ------------------------------------------------------------------

def build(line: Line, syss: list[System], width: float) -> Line:
    """Slices, gaps and end target from a line's runs."""
    line.slices, line.gaps = [], []
    pending = None                                    # (system, x, left half) of an open junction
    for si, start, end in line.runs:
        s = syss[si]
        if start[0] == "page":
            x, lo = 0.0, -np.inf
        else:
            if pending is None:
                raise ValueError("a run starting at a seam must follow another run")
            sm = s.seams[start[1]]
            x, lo = sm.b - CLEAR, sm.mid
            line.gaps.append(Gap(pending[:2], (si, x), pending[2] + (x - sm.mid), True))
        if end[0] == "page":
            xe, hi = width, np.inf
        elif end[0] == "staff":
            xe, hi = s.x1, s.x1
        elif end[0] == "bar":
            xe = hi = s.seams[end[1]].a - PAD
        else:
            sm = s.seams[end[1]]
            xe, hi = sm.a + CLEAR, sm.mid
        for sm in s.seams:
            if lo < sm.mid < hi and sm.a + CLEAR > x and sm.b - CLEAR < xe:
                line.slices.append((si, x, sm.a + CLEAR))
                line.gaps.append(Gap((si, sm.a + CLEAR), (si, sm.b - CLEAR), sm.b - sm.a - 2 * CLEAR, False))
                x = sm.b - CLEAR
        line.slices.append((si, x, xe))
        if end[0] == "seam":
            pending = (si, xe, s.seams[end[1]].mid - xe)
        elif end[0] in ("staff", "bar"):
            pending = (si, xe, PAD + CLEAR)           # used only if another run follows
        else:
            pending = None
    last = line.runs[-1][2]
    line.end_target = width if last[0] == "page" else syss[line.dest].x1
    return line


def locate(lines: list[Line], si: int, x: float):
    """Where a source point (system si, x) lands: (line index, coefficient
    row over that line's gaps, base output x); its output x is
    base + row @ shifts. None if no line shows it."""
    for li, line in enumerate(lines):
        base = line.base()
        n = len(line.gaps)
        for k, (s, x0, x1) in enumerate(line.slices):
            row = np.zeros(n)
            row[:k] = 1
            if s == si and x0 - 1e-6 <= x <= x1 + 1e-6:
                return li, row, base[k] + (x - x0)
            if k < n:
                g = line.gaps[k]
                if s == si and not g.junction and g.right[0] == si and x1 < x < g.right[1]:
                    t = (x - x1) / (g.right[1] - x1)
                    row[k] = t
                    return li, row, base[k] + (x1 - x0) + t * g.natural
    return None


def _matrix(line: Line, pairs):
    n = len(line.gaps)
    A = np.array([pr - pl for pl, bl, pr, br, need in pairs]).reshape(len(pairs), n)
    rhs = np.array([need - (br - bl) for pl, bl, pr, br, need in pairs])
    return A, rhs


def deficit(line: Line, pairs) -> float:
    """Width the line lacks for every separable pair to fit at its length.
    pairs: (row_left, base_left, row_right, base_right, need)."""
    n = len(line.gaps)
    if n == 0:
        return 0.0
    lo = [-g.removable for g in line.gaps]
    A, rhs = _matrix(line, pairs) if pairs else (np.zeros((0, n)), np.zeros(0))
    use = A.any(1)
    r = optimize.linprog(np.ones(n), A_ub=-A[use] if use.any() else None,
                         b_ub=-rhs[use] if use.any() else None,
                         bounds=list(zip(lo, [MAX_INSERT] * n)), method="highs")
    if not r.success:
        return np.inf
    return float(r.fun) - line.total


def solve(line: Line, pairs) -> dict:
    """Least-squares gap changes that bring the line to its target length
    with every separable pair at least its needed distance apart (hard
    constraints). Pairs no gap lies between are reported as shortfalls. If
    the constraints cannot all be met, they are relaxed with penalized
    slack and the remainder is reported too."""
    n, m = len(line.gaps), len(pairs)
    total = line.total
    if n == 0:
        line.shifts = np.zeros(0)
        return dict(gaps=0, moved=0.0, short=[max(0.0, need - (br - bl)) for _, bl, _, br, need in pairs])
    A, rhs = _matrix(line, pairs) if m else (np.zeros((0, n)), np.zeros(0))
    use = A.any(1)
    lo = np.array([-g.removable for g in line.gaps])
    bounds = optimize.Bounds(lo, np.full(n, MAX_INSERT))
    length = optimize.LinearConstraint(np.ones((1, n)), total, total)
    v0 = np.clip(np.full(n, total / n), lo, MAX_INSERT)
    opts = dict(maxiter=3000, gtol=1e-10, xtol=1e-10)
    cons = [length] + ([optimize.LinearConstraint(A[use], rhs[use], np.inf)] if use.any() else [])
    r = optimize.minimize(lambda v: float(v @ v), v0, jac=lambda v: 2 * v, hess=lambda v: 2 * np.eye(n),
                          bounds=bounds, constraints=cons, method="trust-constr", options=opts)
    d = r.x
    if use.any() and (A[use] @ d - rhs[use]).min() < -1e-3:
        k = int(use.sum())
        P = np.diag(np.concatenate([np.ones(n), np.full(k, 1e3)]))
        r = optimize.minimize(lambda v: float(v @ P @ v), np.concatenate([v0, np.clip(rhs[use], 0, None)]),
                              jac=lambda v: 2 * P @ v, hess=lambda v: 2 * P,
                              bounds=optimize.Bounds(np.concatenate([lo, np.zeros(k)]),
                                                     np.concatenate([np.full(n, MAX_INSERT), np.full(k, np.inf)])),
                              constraints=[optimize.LinearConstraint(np.concatenate([np.ones(n), np.zeros(k)])[None, :], total, total),
                                           optimize.LinearConstraint(np.hstack([A[use], np.eye(k)]), rhs[use], np.inf)],
                              method="trust-constr", options=opts)
        d = r.x[:n]
    line.shifts = d
    short = list(np.clip(rhs - A @ d, 0, None)) if m else []
    return dict(gaps=n, moved=float(np.abs(d).sum()) / 2, short=short, ok=bool(r.success))


def move_last_measure(lines: list[Line], syss: list[System], k: int) -> None:
    """Move line k's last measure to the start of line k+1, after its clef
    and key signature."""
    si, start, end = lines[k].runs[-1]
    s = syss[si]
    lo = s.seams[start[1]].mid if start[0] == "seam" else -np.inf
    hi = s.seams[end[1]].a - PAD if end[0] in ("seam", "bar") else s.x1
    bars = [b for b in s.bars if lo < b < hi - 2]
    if not bars:
        raise ValueError(f"line {k + 1}: no measure left to move")
    cut = next(i for i, sm in enumerate(s.seams) if sm.a >= bars[-1])
    lines[k].runs[-1] = (si, start, ("bar", cut))
    nxt = lines[k + 1]
    di, _, first_end = nxt.runs[0]
    if len(nxt.runs) == 1 or nxt.runs[0][2][0] != "seam":
        d = syss[di]
        h = next(i for i, sm in enumerate(d.seams) if sm.a >= d.header)
        nxt.runs[0:1] = [(di, ("page",), ("seam", h)), (di, ("seam", h), first_end)]
    nxt.runs.insert(1, (si, ("seam", cut), ("staff",) if end[0] == "page" else end))


# ---- rebuild ----------------------------------------------------------------

def _poly_extent(d, x: float):
    """Vertical extent of a filled straight-sided shape at x, or None."""
    pts = []
    for it in d["items"]:
        if it[0] == "re":
            return (it[1].y0, it[1].y1) if it[1].x0 <= x <= it[1].x1 else None
        if it[0] == "qu":
            q = it[1]
            edges = [(q.ul, q.ur), (q.ur, q.lr), (q.lr, q.ll), (q.ll, q.ul)]
        else:
            edges = [(it[1], it[2])]
        for p, q in edges:
            if (p.x - x) * (q.x - x) <= 0 and p.x != q.x:
                t = (x - p.x) / (q.x - p.x)
                pts.append(p.y + t * (q.y - p.y))
    return (min(pts), max(pts)) if len(pts) >= 2 else None


def dy(syss: list[System], si: int, dest: int) -> float:
    """Vertical offset carrying system si's content onto system dest's staff."""
    return syss[dest].lines[0] - syss[si].lines[0]


def rebuild(src_doc: pymupdf.Document, pno: int, syss: list[System], lines: list[Line]) -> pymupdf.Document:
    """A new one-page document: regions outside systems as they were, each
    line as shifted slices with stretchable marks redrawn across gaps."""
    src = src_doc[pno]
    W, H = src.rect.width, src.rect.height
    out = pymupdf.open()
    page = out.new_page(width=W, height=H)
    drawings = src.get_drawings()
    edges = [0.0] + [y for s in syss for y in (s.y0, s.y1)] + [H]
    for k in range(0, len(edges), 2):
        y0, y1 = edges[k], edges[k + 1]
        if y1 > y0:
            r = pymupdf.Rect(0, y0, W, y1)
            page.show_pdf_page(r, src_doc, pno, clip=r)
    staff = {i: next(d for d in drawings if _kinds(d) == {"l"} and abs(d["rect"].y0 - s.lines[0]) < 0.6
                     and d["rect"].width > W * 0.5) for i, s in enumerate(syss)}
    for line in lines:
        starts = line.starts()
        for (si, x0, x1), ox in zip(line.slices, starts):
            if x1 <= x0:
                continue
            s, off = syss[si], dy(syss, si, line.dest)
            clip = pymupdf.Rect(x0, s.y0, x1, s.y1)
            page.show_pdf_page(pymupdf.Rect(ox, s.y0 + off, ox + x1 - x0, s.y1 + off), src_doc, pno, clip=clip)
        shape = page.new_shape()
        for k, g in enumerate(line.gaps):
            si, x0, x1 = line.slices[k]
            na, nb = starts[k] + (x1 - x0), starts[k + 1]
            if nb <= na:
                continue
            if g.junction:                                # staff lines only
                sd = staff[line.dest]
                for y in syss[line.dest].lines:
                    shape.draw_line((na, y), (nb, y))
                    shape.finish(color=sd.get("color") or (0, 0, 0), width=sd.get("width") or 0.43, lineCap=0)
                continue
            s, off = syss[si], dy(syss, si, line.dest)
            xa, xb = g.left[1], g.right[1]
            for dr in drawings:
                r = dr["rect"]
                if r.y1 < s.y0 or r.y0 > s.y1 or not (r.x0 < xa and r.x1 > xb) or not _is_stretch(dr):
                    continue
                if dr.get("fill") is not None and r.height >= 1.5:
                    ea, eb = _poly_extent(dr, xa), _poly_extent(dr, xb)
                    if ea and eb:
                        shape.draw_polyline([(na, ea[0] + off), (nb, eb[0] + off), (nb, eb[1] + off),
                                             (na, ea[1] + off), (na, ea[0] + off)])
                        shape.finish(fill=dr["fill"], color=None, closePath=True)
                else:
                    y = (r.y0 + r.y1) / 2 + off
                    shape.draw_line((na, y), (nb, y))
                    shape.finish(color=dr.get("color") or (0, 0, 0), width=dr.get("width") or 0.43, lineCap=0)
        shape.commit()
    return out
