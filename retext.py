"""Retype a typeset lead sheet as a typed and hand-lettered one.

page-optimizer is built for lead sheets with typewritten lyrics and
hand-lettered chord symbols. Public-domain books are mostly engraved in
proportional type, which breaks retype's monospace assumptions. This
module rewrites such a page into the target kind while keeping everything
else (staves, notes, title) exactly as engraved:

- Lyrics: the text-showing operators of the lyric font are deleted from
  the page's content stream (redaction would also take noteheads, whose
  glyph boxes reach into the lyric line), and each syllable is typed in a
  monospace face, one key at a time, with its letters centered where the
  engraved letters were centered (trailing punctuation excluded). Where
  monospace syllables would collide, positions are the least-squares
  closest to the engraved ones subject to a word space or a short hyphen
  between them (isotonic regression). One type size per page, as a typed
  page has one pitch: the largest that keeps every syllable within
  MAX_MOVE of its place, then SIZE_MARGIN steps smaller for room.
- Chords: each chord symbol is parsed and rewritten in a handwritten face,
  left-aligned where it stood, extensions small and raised, with a little
  tilt and size variation.

Defaults suit The Public Domain Song Anthology (Aperio Press 2020, CC0,
https://doi.org/10.32881/book2): lyrics in Plantin, chords in Opus Chords,
noteheads in Opus. retext_page() takes other font names.

Fonts: Courier 10 Pitch (Bitstream's free release; Fedora xorg-x11-fonts-Type1)
for lyrics, MuseJazz Text (SIL OFL 1.1; Fedora musejazz-text-fonts) for chords.
PAGE_OPTIMIZER_TYPE_FONT and PAGE_OPTIMIZER_HAND_FONT override the paths.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pymupdf

TYPE_FONTS = ["/usr/share/X11/fonts/Type1/c0419bt_.pfb",                 # Fedora
              "/usr/share/fonts/X11/Type1/c0419bt_.pfb"]                 # Debian
HAND_FONTS = ["/usr/share/fonts/musejazz-text-fonts/MuseJazzText.otf",
              "/usr/share/fonts/opentype/musejazz/MuseJazzText.otf"]


def _font(env: str, paths: list[str]) -> str:
    for p in [os.environ.get(env, "")] + paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"no font found; set {env} (tried {', '.join(paths)})")


TYPE_FONT = _font("PAGE_OPTIMIZER_TYPE_FONT", TYPE_FONTS)
HAND_FONT = _font("PAGE_OPTIMIZER_HAND_FONT", HAND_FONTS)
TYPE = pymupdf.Font(fontfile=TYPE_FONT)
HAND = pymupdf.Font(fontfile=HAND_FONT)
# character pitch per point of size: the face's advance plus 5%, so letters
# stay apart once the scan blurs them
ADV = TYPE.text_length("n", 1.0) * 1.05
LYRIC_SIZES = (9.5, 9.0, 8.5, 8.0, 7.5, 7.0)   # pt; Courier at 9 pt is 5.7 pt per character
SIZE_MARGIN = 1                           # steps below the largest size that fits, for spare room
MAX_MOVE = 3.0                            # pt a syllable may leave its original center
WORD_GAP = 1                              # characters between words: " "
TIGHT_HYPHEN = 1.3                        # characters a short hyphen and its air need
HYPHEN_SCALE = 0.6                        # hyphens drawn at 60% of their width
JITTER = 0.05                             # pt, per-key horizontal position error
STRIKE = -0.055                           # pt of outline stroke per key: + thicker, - thinner;
                                          # fitted to the fake book's lyric stroke widths, 2026-12-05
STRIKE_SD = 0.05                          # key-to-key variation in strike
PUNCT = ",.;:!?"
LYRIC_FONT, CHORD_FONT, NOTE_FONT = "PlantinMTStd-Regular", "OpusChords", "OpusStd"

CHORD = re.compile(r"^([A-G])([#¨]?)(.*?)(?:/([A-G][#¨]?))?$")
ACC = {"#": "♯", "¨": "♭", "": ""}


def spans(page):
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if s["text"].strip():
                    yield s


def syllables(page, lyric_font=LYRIC_FONT):
    """Lyric rows from the typeset page: per row, a list of
    [text, center x, baseline y, hyphen-follows]. A span can hold two
    syllables with the hyphen drawn separately into a space ("bu gle"), so
    spans are split at spaces using the character boxes."""
    rows, hyphens = {}, {}
    for b in page.get_text("rawdict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if not s["font"].startswith(lyric_font):
                    continue
                y = round(s["origin"][1])
                word = []
                for c in s["chars"] + [None]:
                    if c is None or c["c"] == " ":
                        if word:
                            text = "".join(ch["c"] for ch in word)
                            # align on the letters: a note sits under the
                            # syllable, not under its trailing comma
                            core = [ch for ch in word if ch["c"] not in PUNCT] or word
                            cx = (core[0]["bbox"][0] + core[-1]["bbox"][2]) / 2
                            if text == "-":
                                hyphens.setdefault(y, []).append(cx)
                            else:
                                rows.setdefault(y, []).append([text, cx, s["origin"][1], False])
                        word = []
                    else:
                        word.append(c)
    for y, row in rows.items():
        row.sort(key=lambda r: r[1])
        # hyphens can sit a tenth of a point off the syllables' baseline
        near = [h for hy, hs in hyphens.items() if abs(hy - y) <= 1 for h in hs]
        for h in near:
            for a, b in zip(row, row[1:]):
                if a[1] < h < b[1]:
                    a[3] = True
    return list(rows.values())


def core_center(text):
    """Center of the letters, in characters from the left edge."""
    t = text.replace("ﬁ", "fi")
    a = 0
    b = len(t)
    while b > a + 1 and t[b - 1] in PUNCT:
        b -= 1
    return (a + b) / 2


def place(row, adv, gaps=(WORD_GAP, TIGHT_HYPHEN)):
    """Left edges for one row, as close as possible to centering each
    syllable's letters on their original center (least squares), subject to
    a word space between words and room for a short hyphen with air between
    syllables. With z_i = left_i minus the minimum run of widths before it,
    the constraints become z nondecreasing, so this is isotonic regression,
    solved exactly by pooling adjacent violators. Returns lefts and the
    largest move in points."""
    want = np.array([r[1] - core_center(r[0]) * adv for r in row])
    width = [len(r[0].replace("ﬁ", "fi")) + (gaps[1] if r[3] else gaps[0]) for r in row]
    off = np.concatenate([[0.0], np.cumsum(width[:-1]) * adv])
    target = want - off
    blocks = []                                   # [mean, count]
    for t in target:
        blocks.append([t, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, n2 = blocks.pop()
            m1, n1 = blocks.pop()
            blocks.append([(m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2])
    z = np.concatenate([[m] * n for m, n in blocks])
    left = z + off
    return list(left), float(np.abs(left - want).max())


def _content_ops(data: bytes):
    """Tokenize a PDF content stream into operators. Yields (start, end, op,
    operands) with start..end spanning the operands and the operator.
    Handles literal strings (nesting, escapes), hex strings, arrays, dicts,
    names, numbers, comments and inline images (BI ... ID ... EI)."""
    i, n = 0, len(data)
    ws = b" \t\r\n\x0c\x00"
    delim = ws + b"()<>[]{}/%"
    start, operands = None, []
    while i < n:
        c = data[i:i + 1]
        if c in (b" ", b"\t", b"\r", b"\n", b"\x0c", b"\x00"):
            i += 1
            continue
        if start is None:
            start = i
        if c == b"%":
            while i < n and data[i:i + 1] not in (b"\r", b"\n"):
                i += 1
            continue
        if c == b"(":
            depth, j = 1, i + 1
            while j < n and depth:
                ch = data[j:j + 1]
                if ch == b"\\":
                    j += 2
                    continue
                depth += {b"(": 1, b")": -1}.get(ch, 0)
                j += 1
            operands.append(data[i:j]); i = j
            continue
        if data[i:i + 2] in (b"<<", b">>"):
            operands.append(data[i:i + 2]); i += 2
            continue
        if c == b"<":
            j = data.index(b">", i) + 1
            operands.append(data[i:j]); i = j
            continue
        if c in (b"[", b"]", b"{", b"}"):
            operands.append(c); i += 1
            continue
        j = i + 1
        while j < n and data[j:j + 1] not in delim:
            j += 1
        tok = data[i:j]
        if c == b"/" or tok[:1] in b"+-.0123456789" or tok in (b"true", b"false", b"null"):
            operands.append(tok); i = j
            continue
        if tok == b"ID":                       # inline image data runs to EI
            k = j + 1
            while True:
                k = data.index(b"EI", k)
                if data[k - 1:k] in ws and (k + 2 >= n or data[k + 2:k + 3] in ws):
                    break
                k += 2
            j = k + 2
        yield start, j, tok.decode("latin-1"), operands
        start, operands = None, []
        i = j


def strip_text(doc, page, fonts):
    """Delete the text-showing operators (Tj, TJ, ', ") that use the given
    fonts, and only those. Redaction would also take any character whose box
    touches the area, and the music font's noteheads carry boxes that reach
    into the lyric and chord lines. Fonts are matched by base-font prefix."""
    names = {f[4] for f in page.get_fonts() if f[3].split("+")[-1].startswith(fonts)}
    for xref in page.get_contents():
        data = doc.xref_stream(xref)
        out, last, cur = [], 0, None
        for start, end, op, args in _content_ops(data):
            if op == "Tf" and args:
                cur = args[0].decode("latin-1").lstrip("/")
            elif op in ("Tj", "TJ", "'", '"') and cur in names:
                out.append(data[last:start])
                if op in ("'", '"'):
                    out.append(b" T* ")        # keep the line move these imply
                last = end
        out.append(data[last:])
        doc.update_stream(xref, b"".join(out))


def type_text(page, x, y, text, size, rng, xscale=1.0):
    glyph = TYPE.text_length("n", size)
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        # a typewriter strikes each key separately: small position errors,
        # and some keys hit harder than others
        # horizontal only: a vertical error per key reads as a wavy line once
        # rasterized, because neighbors round to different pixel rows
        dx, dy = rng.normal(0, JITTER), 0.0
        # signed stroke along the outline: black thickens a letter, white
        # thins it; STRIKE is calibrated to the reference's stroke width
        w = rng.normal(STRIKE, STRIKE_SD)
        x0 = x + i * ADV * size + dx
        morph = None
        if xscale != 1.0:
            morph = (pymupdf.Point(x0 + glyph / 2, y), pymupdf.Matrix(xscale, 1))
        page.insert_text((x0, y + dy), ch, fontsize=size,
                         fontname="type", fontfile=TYPE_FONT,
                         fill=(0, 0, 0), render_mode=2 if abs(w) > 0.01 else 0,
                         color=(0, 0, 0) if w > 0 else (1, 1, 1),
                         border_width=abs(w) / size, morph=morph)


def type_lyrics(page, rows, size, rng, gaps=(WORD_GAP, TIGHT_HYPHEN)):
    """Type every row; returns the new letter centers beside the old ones."""
    adv, glyph, moves = ADV * size, TYPE.text_length("n", size), []
    for row in rows:
        left, _ = place(row, adv, gaps)
        for i, (text, cx, y, hyph) in enumerate(row):
            text = text.replace("ﬁ", "fi").replace("’", "'")
            type_text(page, left[i], y, text, size, rng)
            moves.append((cx, left[i] + core_center(text) * adv, y))
            if hyph:
                end = left[i] + (len(text) - 1) * adv + glyph
                mid = (end + left[i + 1]) / 2
                type_text(page, mid - glyph / 2, y, "-", size, rng, HYPHEN_SCALE)
    return moves


def noteheads(page, note_font=NOTE_FONT):
    """Notehead centers (x, y) from the music font: filled, half and whole."""
    out = []
    for s in spans(page):
        if s["font"].startswith(note_font):
            for c in s["text"]:
                if c in "œ˙w":
                    out.append(((s["bbox"][0] + s["bbox"][2]) / 2, s["origin"][1]))
    return out


def note_offsets(moves, heads):
    """For each syllable with a notehead above it within 6 pt horizontally:
    offset of the old and new letter center from that notehead."""
    old, new = [], []
    for cx, nx, y in moves:
        cands = [(abs(hx - cx), hx) for hx, hy in heads if 20 < y - hy < 90 and abs(hx - cx) < 6]
        if cands:
            hx = min(cands)[1]
            old.append(cx - hx)
            new.append(nx - hx)
    return np.array(old), np.array(new)


def chord_parts(text):
    m = CHORD.match(text)
    if not m:
        raise ValueError(f"unparsed chord {text!r}")
    root, acc, qual, bass = m.groups()
    qual = (qual.replace("‹", "m").replace("€", "♭").replace("º", "°"))
    parts = [(root, 1.0, 0.0), (ACC[acc], 0.8, 0.30)] if acc else [(root, 1.0, 0.0)]
    if qual:
        parts.append((qual, 0.72, 0.30))
    if bass:
        parts.append(("/" + bass[0] + ACC[bass[1:]], 0.9, 0.0))
    return parts


def hand_chord(page, s, size, rng):
    x, y = s["bbox"][0], s["origin"][1]
    k = size * rng.normal(1.0, 0.04)
    angle = rng.normal(0, 1.5)                      # pen not held level
    y += rng.normal(0, 0.3)
    pivot = pymupdf.Point(x, y)
    m = pymupdf.Matrix(1, 1).prerotate(angle)
    for text, scale, rise in chord_parts(s["text"]):
        fs = k * scale
        page.insert_text((x, y - rise * k), text, fontsize=fs, fontname="hand",
                         fontfile=HAND_FONT, morph=(pivot, m))
        x += HAND.text_length(text, fs) + 0.3


def chord_width(text: str, size: float) -> float:
    """Width of a chord as hand_chord draws it, at its nominal size."""
    return sum(HAND.text_length(t, size * k) + 0.3 for t, k, _ in chord_parts(text))


def respace(doc: pymupdf.Document, rows, chords, size: float):
    """Respace page 0 of `doc` (text already stripped) so lyrics at `size`
    fit under their notes with a full space or hyphen between syllables,
    and hand-lettered chords do not collide. Space between notes grows or
    shrinks at seams; where a system cannot fit at its length, its last
    measure moves to the next system (seams.py). Returns the new document,
    f(x, y) -> (x, y) from old to new positions, and stats."""
    import seams
    page = doc[0]
    W = page.rect.width
    syss = seams.prepare(page)
    if not syss:
        raise ValueError("no staves found to respace")
    lines = [seams.Line(dest=i, runs=[(i, ("page",), ("page",))]) for i in range(len(syss))]
    adv = ADV * size

    def system_of(y):
        return next((i for i, s in enumerate(syss) if s.y0 <= y <= s.y1), None)

    # where each system's music starts, after clef and key signature: a chord
    # or syllable that begins left of it belongs to the first note, and moves
    # with it if a measure is reflowed in ahead
    first = {}
    for i, s in enumerate(syss):
        sm = next((sm for sm in s.seams if sm.a >= s.header), None)
        first[i] = sm.b - seams.CLEAR if sm else s.x0

    def where(x, y):
        si = system_of(y)
        if si is None:
            return None
        lead = max(0.0, first[si] - x)
        loc = seams.locate(lines, si, x + lead)
        if loc is None:
            return None
        li, row, base = loc
        return li, row, base - lead, y + seams.dy(syss, si, lines[li].dest)

    def all_pairs():
        """Per line: (row_l, base_l, row_r, base_r, need) for neighbors."""
        pairs = [[] for _ in lines]
        groups = {}
        for row in rows:
            for text, cx, y, hyph in row:
                w = where(cx, y)
                if w:
                    groups.setdefault(("lyric", w[0], round(w[3])), []).append((w, text, hyph))
        for c in chords:
            w = where(c["bbox"][0], c["origin"][1])
            if w:
                groups.setdefault(("chord", w[0], round(w[3], 1)), []).append((w, c, None))
        for (kind, li, _), items in groups.items():
            items.sort(key=lambda t: t[0][2])
            for (wa, a, ha), (wb, b, _) in zip(items, items[1:]):
                if kind == "lyric":
                    ta, tb = (t.replace("ﬁ", "fi") for t in (a, b))
                    need = (len(ta) + (TIGHT_HYPHEN if ha else WORD_GAP)
                            - core_center(ta) + core_center(tb)) * adv
                else:
                    need = chord_width(a["text"], a["size"] * 1.05) + 1.5
                pairs[li].append((wa[1], wa[2], wb[1], wb[2], need))
        return pairs

    moved = 0
    for k in range(len(lines)):
        while True:
            for ln in lines:
                seams.build(ln, syss, W)
            pairs = all_pairs()
            if seams.deficit(lines[k], pairs[k]) <= 0.01 or k == len(lines) - 1:
                break
            seams.move_last_measure(lines, syss, k)
            moved += 1
    report = [seams.solve(ln, pr) for ln, pr in zip(lines, pairs)]
    out = seams.rebuild(doc, 0, syss, lines)

    def f(x, y):
        w = where(x, y)
        if w is None:
            return x, y
        li, row, base, yo = w
        return base + float(row @ lines[li].shifts), yo

    short = [v for r in report for v in r["short"]]
    stats = dict(systems=len(syss), gaps=sum(r["gaps"] for r in report),
                 moved=round(sum(r["moved"] for r in report), 1), measures_reflowed=moved,
                 deficit_last=round(max(0.0, seams.deficit(lines[-1], pairs[-1])), 2),
                 shortfall_max=round(float(max(short, default=0.0)), 2),
                 shortfall_n=int(sum(v > 0.05 for v in short)))
    return out, f, stats


def retext_page(src: pymupdf.Document, pno: int, rng: np.random.Generator,
                lyric_font: str = LYRIC_FONT, chord_font: str = CHORD_FONT,
                note_font: str = NOTE_FONT, size: float | None = None) -> tuple[pymupdf.Document, dict]:
    """One page (0-based) retyped; returns a one-page document and stats.

    With no `size`, the type size is the largest in LYRIC_SIZES that keeps
    every syllable within MAX_MOVE of its place, one step smaller. With a
    `size`, the engraving is respaced (see respace) so the lyrics fit under
    their notes."""
    doc = pymupdf.open()
    doc.insert_pdf(src, from_page=pno, to_page=pno)
    page = doc[0]
    all_spans = list(spans(page))
    lyrics = [s for s in all_spans if s["font"].startswith(lyric_font)]
    chords = [s for s in all_spans if s["font"].startswith(chord_font)]
    keep = len([s for s in all_spans if s not in lyrics and s not in chords])
    rows = syllables(page, lyric_font)
    heads = noteheads(page, note_font)
    strip_text(doc, page, (lyric_font, chord_font))
    left = list(spans(page))
    if any(s["font"].startswith((lyric_font, chord_font)) for s in left):
        raise RuntimeError(f"page {pno + 1}: lyric or chord text survived")
    if len(left) != keep:
        raise RuntimeError(f"page {pno + 1}: other text lost "
                           f"({keep} spans expected, {len(left)} left)")
    if not rows:
        raise ValueError(f"page {pno + 1}: no lyrics in {lyric_font}")
    warp = {}
    if size is None:
        fit = next((i for i, z in enumerate(LYRIC_SIZES)
                    if all(place(r, ADV * z)[1] <= MAX_MOVE for r in rows)), len(LYRIC_SIZES) - 1)
        size = LYRIC_SIZES[min(fit + SIZE_MARGIN, len(LYRIC_SIZES) - 1)]
        f = lambda x, y: (x, y)
    else:
        doc, f, warp = respace(doc, rows, chords, size)
        page = doc[0]
    # engraved offsets from the notes, before any respacing
    old, _ = note_offsets([(cx, cx, y) for row in rows for _, cx, y, _ in row], heads)
    # positions from here on are in the respaced page; a reflowed measure's
    # syllables join the row of the line they moved to
    merged = []
    for t, cx, y, h in (syl for row in rows for syl in row):
        nx, ny = f(cx, y)
        dest = next((r for r in merged if abs(r[0][2] - ny) < 1.0), None)
        (dest.append if dest is not None else lambda v: merged.append([v]))([t, nx, ny, h])
    rows = [sorted(r, key=lambda v: v[1]) for r in merged]
    moves = type_lyrics(page, rows, size, rng)
    shift = np.abs([nx - cx for cx, nx, _ in moves])     # residual, after respacing
    _, new = note_offsets(moves, [f(hx, hy) for hx, hy in heads])
    for s in chords:
        x0, y0 = f(s["bbox"][0], s["origin"][1])
        hand_chord(page, dict(s, bbox=(x0, *s["bbox"][1:]), origin=(x0, y0)), s["size"] * 1.05, rng)
    stats = dict(syllables=len(moves), size=size, move_median=float(np.median(shift)),
                 move_max=float(shift.max()), under_note=len(old), chords=len(chords), **warp)
    if len(old) and len(new):
        stats.update(under_note=(len(old), len(new)),
                     note_offset_median=(float(np.median(np.abs(old))), float(np.median(np.abs(new)))),
                     note_offset_max=(float(np.abs(old).max()), float(np.abs(new).max())))
    return doc, stats


def retext_pdf(src: pymupdf.Document, pages: list[int], seed: int = 2026,
               size=None, **fonts):
    """Retype 0-based `pages`; returns the document and per-page stats.
    A `size` (one, or one per page) respaces the music to fit (see respace)."""
    rng = np.random.default_rng(seed)
    out, stats = pymupdf.open(), []
    sizes = list(size) if isinstance(size, (list, tuple)) else [size] * len(pages)
    for p, z in zip(pages, sizes):
        one, st = retext_page(src, p, rng, size=z, **fonts)
        out.insert_pdf(one)
        stats.append(st)
    out.subset_fonts()
    return out, stats
