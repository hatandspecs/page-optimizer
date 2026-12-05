"""Retype lyric letters in clean type (--retype).

A blurred typewriter "e" and "o" differ only by the bar of the "e", which no
amount of averaging brings back. This step reads each lyric word and sets it
again in Courier Bold, as vector text, where the scanned word was.

Deciding the letters is the whole risk: OCR alone reads this face's "e" as
"o" constantly. So letters are decided per *shape group*, not per mark.
Symbol averaging has already grouped the marks by shape (every "e" of a page
in one group, and the shape tests were right in every case checked), so each
group gets the one letter that makes all of its words, together, most likely
English:

    score(letter) = sum over the group's occurrences of
                    zipf(word with that letter) - FIX_PENALTY if OCR read otherwise

The "e" group scores "the", "here", "been", "year" as "e" against "tho",
"horo", "boon", "yoar" as "o". Marks in no group are decided the same way
from their one word. Groups and marks are revisited a few times, since a
word can hold several groups.

A word is retyped only if every letter in it maps to exactly one mark, every
letter is decided by at least DECIDE_MARGIN per occurrence, and the result
is a word (wordfreq). Anything less stays as scanned, whole. Punctuation and
hyphens stay as scanned. Only words in the lyric band under a staff are
considered; titles, chord symbols and the copyright line are left alone.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy import ndimage

import lexicon

FONT = "cobo"            # PDF base-14 Courier-Bold: no font file to ship
DECIDE_MARGIN = 1.0      # best letter must beat the next by 10x per occurrence
PASSES = 3
X_LETTERS = set("acemnorsuvwxz")
DESCENDERS = set("gjpqy")
LYRIC_BAND = (0.3, 6.0)  # staff spaces below the bottom line


@dataclass
class Glyph:
    ch: str
    x: float          # left origin, output px
    baseline: float   # output px
    size: float       # font size, output px


@lru_cache(maxsize=None)
def _ink_box(ch: str) -> tuple[float, float, float, float]:
    """Ink bounds of `ch` in the font, in em: (x0, x1, top, bottom) with y up
    from the baseline. Measured by rendering, so it is exact for this font."""
    import pymupdf
    fs = 200.0
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.insert_text((100, 250), ch, fontsize=fs, fontname=FONT)
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
    ys, xs = np.nonzero(a)
    if ys.size == 0:
        return (0.0, 0.6, 0.0, 0.0)
    return ((xs.min() - 100) / fs, (xs.max() + 1 - 100) / fs,
            (250 - ys.min()) / fs, (250 - ys.max() - 1) / fs)


def _lyric_words(words, staff_res, shape):
    """OCR words in the band just under a staff, outside the chord zone."""
    if not staff_res:
        return []
    import symbols
    zone = symbols._chord_zone(staff_res, *shape)
    out = []
    for w in words:
        if zone is not None and zone[w.box[1]:w.box[3], w.box[0]:w.box[2]].any():
            continue
        xc, yc = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
        for st in staff_res.staves:
            if not (st.x0 - st.space <= xc <= st.x1 + st.space):
                continue
            bot = float(st.y(4, xc))
            if bot + LYRIC_BAND[0] * st.space <= yc <= bot + LYRIC_BAND[1] * st.space:
                out.append(w)
                break
    return out


@dataclass
class Plan:
    glyphs: list[Glyph]
    erase: set[int]                     # components of `lab` to remove from the bitmap
    nwords: int
    nretyped: int
    nchanged: int                       # letters set differently from OCR's reading
    rejected: list[tuple[str, str]] = field(default_factory=list)   # (word, reason)

    def summary(self) -> str:
        return (f"retype: {self.nretyped} of {self.nwords} lyric words set in clean type, "
                f"{self.nchanged} letters differ from OCR's reading; the rest left as scanned")


def plan(lab: np.ndarray, clusters, words, staff_res, lex=None) -> Plan:
    """Decide which lyric words to retype, and how."""
    lex = lex or lexicon.load_lexicon()
    words = lexicon.join_hyphenated(
        _lyric_words(lexicon.off_staff(words, staff_res), staff_res, lab.shape))
    objs = ndimage.find_objects(lab)
    areas = np.bincount(lab.ravel())
    group_of: dict[int, int] = {}
    for gi, cl in enumerate(clusters):
        if len(cl.members) >= 2:
            for m in cl.members:
                group_of[m.label] = gi

    # Each word: positions (key or None, ocr letter, component, x center). A
    # component covering one letter is keyed by its shape group (or itself);
    # one covering a run of touching letters gets a key per letter in the run.
    entries = []
    for w in words:
        keep = lexicon._core(w)
        owner = _map_letters(w, keep, lab, objs, areas)
        runs = defaultdict(list)
        for i in keep:
            if owner.get(i) is not None:
                runs[owner[i]].append(i)
        pos = []
        for i in keep:
            c = w.chars[i]
            comp = owner.get(i)
            if comp is None:
                key, xc = None, None
            elif len(runs[comp]) == 1:
                key = ("g", group_of[comp]) if comp in group_of else ("m", comp)
                sl = objs[comp - 1]
                xc = (sl[1].start + sl[1].stop) / 2
            else:
                key = ("r", comp, runs[comp].index(i))
                xc = (c.box[0] + c.box[2]) / 2
            pos.append((key, c.ch, comp, xc))
        entries.append((w, pos))

    occ: dict[tuple, list[tuple[int, int, str]]] = defaultdict(list)
    for wi, (_, pos) in enumerate(entries):
        for j, (key, ch, comp, _) in enumerate(pos):
            if key is not None:
                occ[key].append((wi, j, ch.lower()))
    letter = {k: Counter(ch for *_, ch in v).most_common(1)[0][0] for k, v in occ.items()}
    margin: dict[tuple, float] = {}

    def text(wi, j=None, alt=None):
        out = []
        for jj, (key, ch, comp, _) in enumerate(entries[wi][1]):
            if jj == j:
                out.append(alt)
            elif key in letter:
                out.append(letter[key])
            else:
                out.append(ch.lower())
        return "".join(out)

    for _ in range(PASSES):
        for key in sorted(occ, key=lambda k: -len(occ[k])):
            seen = {ch for *_, ch in occ[key]}
            cands = seen | {a for ch in seen for a in lexicon.CONFUSABLE.get(ch, "")}
            scores = {}
            for cand in cands:
                scores[cand] = sum(lex.freq(text(wi, j, cand)) -
                                   (lexicon.FIX_PENALTY if cand != ch else 0.0)
                                   for wi, j, ch in occ[key])
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            letter[key] = ranked[0][0]
            second = ranked[1][1] if len(ranked) > 1 else ranked[0][1] - 99
            margin[key] = (ranked[0][1] - second) / len(occ[key])

    # Retype whole words only.
    chosen = []
    rejected = []
    for wi, (w, pos) in enumerate(entries):
        why = None if pos else "empty"
        for j, (key, ch, comp, _) in enumerate(pos):
            if not ch.isalpha():
                continue
            if key is None:
                why = f"letter {j} '{ch}' maps to no single mark"
            elif margin.get(key, 0) < DECIDE_MARGIN:
                why = f"letter {j} unsettled ({letter[key]} by {margin.get(key, 0):.2f})"
            if why:
                break
        final = text(wi)
        if why is None and not (final.isascii() and _is_words(lex, final)):
            why = f"'{final}' is not a word or run of words"
        if why:
            rejected.append((w.text, why))
        else:
            chosen.append((w, pos, final))

    # Geometry: one x-height for the page (from single-letter marks), a
    # baseline per word.
    def box(comp):
        sl = objs[comp - 1]
        return sl[0].start, sl[0].stop
    xh = [box(comp)[1] - box(comp)[0] for _, pos, final in chosen
          for (key, ch, comp, _), f in zip(pos, final)
          if comp is not None and key[0] != "r" and f in X_LETTERS]
    glyphs: list[Glyph] = []
    erase: set[int] = set()
    nchanged = 0
    if chosen and xh:
        size = float(np.median(xh)) / _ink_box("x")[2]
        for w, pos, final in chosen:
            bottoms = [box(comp)[1] for (key, ch, comp, _), f in zip(pos, final)
                       if comp is not None and key[0] != "r" and f not in DESCENDERS]
            if not bottoms:
                continue
            base = float(np.median(bottoms))
            for (key, ch, comp, xc), f in zip(pos, final):
                if comp is None:
                    continue
                out = f.upper() if ch.isupper() else f
                nchanged += out != ch
                ex0, ex1, _, _ = _ink_box(out)
                glyphs.append(Glyph(out, xc - size * (ex0 + ex1) / 2, base, size))
                erase.add(comp)
    return Plan(glyphs, erase, len(entries), len({id(w) for w, *_ in chosen}), nchanged,
                rejected)


SHORT_ZIPF = 4.0         # a word of 3 letters or fewer must be this common ("ey" is not)
PIECE_ZIPF = 3.5         # each piece of a run-together pair must be this common


def _is_word(lex, s: str, floor: float = lexicon.MIN_ZIPF) -> bool:
    return lex.freq(s) >= (max(floor, SHORT_ZIPF) if len(s) <= 3 else floor)


def _is_words(lex, s: str) -> bool:
    """`s` is a word, or OCR ran two common words together ("santa'son" is
    "santa's on", "lotsof" is "lots of")."""
    if _is_word(lex, s):
        return True
    return any(_is_word(lex, s[:k], PIECE_ZIPF) and _is_word(lex, s[k:], PIECE_ZIPF)
               for k in range(2, len(s) - 1))


def _map_letters(w, keep, lab, objs, areas) -> dict[int, int | None]:
    """Char index -> the component under it, by horizontal position.

    The components considered are those overlapping the word's box, ignoring
    specks under 30% of the median component area (dots of i and j). A letter
    belongs to the one component whose horizontal extent covers the center of
    its OCR box; none or several leaves it unmapped. One component may cover
    several letters (touching letters)."""
    H, W = lab.shape
    x0, y0, x1, y1 = w.box
    h = y1 - y0
    sub = lab[max(0, y0 - h // 4):min(H, y1 + h // 4), max(0, x0):min(W, x1)]
    ids = [int(k) for k in np.unique(sub[sub > 0])]
    if not ids:
        return {}
    med = float(np.median([areas[k] for k in ids]))
    ids = [k for k in ids if areas[k] >= 0.3 * med]
    out = {}
    for i in keep:
        c = w.chars[i]
        if not c.ch.isalpha():
            continue
        cx = (c.box[0] + c.box[2]) / 2
        hits = [k for k in ids
                if objs[k - 1][1].start <= cx < objs[k - 1][1].stop
                and objs[k - 1][0].start < c.box[3] and objs[k - 1][0].stop > c.box[1]]
        out[i] = hits[0] if len(hits) == 1 else None
    return out


def erase_marks(ink: np.ndarray, lab: np.ndarray, comps: set[int], grow: int) -> None:
    """Remove retyped marks from `ink`, with the dots of i and j and whatever
    symbol averaging added within `grow` px of them."""
    if not comps:
        return
    objs = ndimage.find_objects(lab)
    areas = np.bincount(lab.ravel())
    H, W = ink.shape
    for comp in comps:
        sl = objs[comp - 1]
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        h = y1 - y0
        ya, yb = max(0, y0 - grow - h), min(H, y1 + grow)
        xa, xb = max(0, x0 - grow), min(W, x1 + grow)
        sub = lab[ya:yb, xa:xb]
        own = ndimage.binary_dilation(sub == comp, iterations=grow)
        # a dot above the letter: a small component lying wholly in the column
        for k in np.unique(sub[(sub > 0) & (sub != comp)]):
            s = objs[k - 1]
            if (areas[k] < 0.3 * areas[comp] and s[1].start >= xa and s[1].stop <= xb
                    and s[0].start >= ya and s[0].stop <= y0 + 1):
                own |= ndimage.binary_dilation(sub == k, iterations=grow)
        ink[ya:yb, xa:xb] &= ~own


def draw_on_page(page, rect, size, glyphs: list[Glyph]) -> None:
    """Write the glyphs as text on the page, mapped from bitmap pixels."""
    sx = rect.width / size[0]
    sy = rect.height / size[1]
    for g in glyphs:
        page.insert_text((rect.x0 + g.x * sx, rect.y0 + g.baseline * sy), g.ch,
                         fontsize=g.size * sy, fontname=FONT, color=(0, 0, 0))
