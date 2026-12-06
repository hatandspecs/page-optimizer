"""Retype lyric letters in clean type (step "retype").

A blurred typewriter "e" and "o" differ only by the bar of the "e", which no
amount of averaging brings back. This step reads each lyric word and sets it
again in Courier Bold (embedded Nimbus Mono PS), as vector text, where the
scanned word was.

Deciding the letters is the whole risk: OCR alone reads this face's "e" as
"o" constantly. So letters are decided per *shape group*, not per mark.
Symbol averaging has already grouped the marks by shape (every "e" of a page
in one group, and the shape tests were right in every case checked), so each
group gets the one letter that makes all of its words, together, most likely
English:

    score(letter) = sum over the group's words of zipf(word with that letter)
                    - FIX_PENALTY for each mark OCR read otherwise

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

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy import ndimage

import lexicon

# Lyric typeface, embedded in the output. The base-14 Courier-Bold ("cobo")
# is never embedded, so each viewer substitutes its own font for it: the same
# PDF printed Courier on one phone reader and an unrelated monospace in
# another app. An embedded font file reads the same everywhere. Nimbus Mono
# PS is URW's Courier (AGPL with a font-embedding exception); Liberation Mono
# is OFL with Courier's 0.6 em advance. PAGE_OPTIMIZER_LYRIC_FONT overrides.
FONT_FILES = (
    "/usr/share/fonts/urw-base35/NimbusMonoPS-Bold.otf",
    "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf",   # Debian
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",  # Debian
)
FONT_NAME = "lyric"


@lru_cache(maxsize=None)
def font_file() -> str | None:
    """The lyric font file, or None for the unembedded base-14 fallback."""
    env = os.environ.get("PAGE_OPTIMIZER_LYRIC_FONT")
    for f in ((env,) if env else ()) + FONT_FILES:
        if f and os.path.isfile(f):
            return f
    return None


def _font_args() -> dict:
    f = font_file()
    return {"fontname": FONT_NAME, "fontfile": f} if f else {"fontname": "cobo"}
DECIDE_MARGIN = 1.0      # best letter must beat the next by 10x per word
PASSES = 3
X_LETTERS = set("acemnorsuvwxz")
DESCENDERS = set("gjpqy")
ADVANCE = 0.6            # Courier advance width, em
SCALE_RANGE = (0.7, 1.3) # horizontal stretch outside this means the mapping is wrong
XH_RANGE = (0.75, 1.33)  # x-height letters, relative to the page's lyric x-height
DESCENT_RANGE = (0.15, 0.25)  # below baseline, x-heights: least for g/j/p/q/y, most for others
TALL_RANGE = (1.0, 1.9)  # capitals, ascenders, descenders, and i/j (the dot blurs onto the stem)


@dataclass
class Glyph:
    ch: str           # one segment of a word: letters between hyphens or apostrophes
    x: float          # left origin, output px
    baseline: float   # output px
    size: float       # font size, output px
    sx: float = 1.0   # horizontal scale fitting the segment to the scanned letters


@lru_cache(maxsize=None)
def _ink_box(ch: str) -> tuple[float, float, float, float]:
    """Ink bounds of `ch` in the font, in em: (x0, x1, top, bottom) with y up
    from the baseline. Measured by rendering, so it is exact for this font."""
    import pymupdf
    fs = 200.0
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.insert_text((100, 250), ch, fontsize=fs, **_font_args())
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
    ys, xs = np.nonzero(a)
    if ys.size == 0:
        return (0.0, 0.6, 0.0, 0.0)
    return ((xs.min() - 100) / fs, (xs.max() + 1 - 100) / fs,
            (250 - ys.min()) / fs, (250 - ys.max() - 1) / fs)


def _lyric_words(words, staff_res, shape, chord_zone=True):
    """OCR words in the band just under a staff, outside the chord zone."""
    if not staff_res:
        return []
    import symbols
    zone = symbols._chord_zone(staff_res, *shape) if chord_zone else None
    out = []
    for w in words:
        # Chord symbols sit inside the zone; lyric descenders only dip into
        # it, so test the word's center, not its box.
        cy, cx = (w.box[1] + w.box[3]) // 2, (w.box[0] + w.box[2]) // 2
        if zone is not None and zone[min(cy, shape[0] - 1), min(cx, shape[1] - 1)]:
            continue
        xc, yc = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
        for st in staff_res.staves:
            if not (st.x0 - st.space <= xc <= st.x1 + st.space):
                continue
            bot = float(st.y(4, xc))
            if bot + lexicon.LYRIC_BAND[0] * st.space <= yc <= bot + lexicon.LYRIC_BAND[1] * st.space:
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


def plan(lab: np.ndarray, clusters, words, staff_res, lex=None, chord_zone=True) -> Plan:
    """Decide which lyric words to retype, and how. With chord_zone False
    (the "chords" step), words above a staff are candidates too: a
    piano-vocal score has no chord symbols, and its lyrics sit in what
    would be the chord zone of the piano staff below them."""
    lex = lex or lexicon.load_lexicon()
    words = lexicon.join_hyphenated(
        _lyric_words(lexicon.off_staff(words, staff_res), staff_res, lab.shape, chord_zone))
    starts = _sentence_starts(words)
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
    mapped = []
    for w in words:
        keep = lexicon._core(w)
        owner = _map_letters(w, keep, lab, objs, areas)
        mapped.append((w, [i for i in keep if owner.get(i) != PHANTOM], owner))
    pitch = _letter_pitch(mapped, objs)

    entries = []
    for w, keep, owner in mapped:
        runs = defaultdict(list)
        for i in keep:
            if owner.get(i) is not None:
                runs[owner[i]].append(i)
        if pitch:
            # A blob of touching letters holds as many letters as its width
            # fits. An unmapped letter overlapping a blob with room joins it
            # ("mem" as one blob, OCR's last "m" box in the gap after it); one
            # lying only over marks already full is a duplicate OCR invented
            # ("fav'rite" read "v'ritea") and is dropped, left as scanned.
            def fits(comp):
                sl = objs[comp - 1]
                return max(1, round((sl[1].stop - sl[1].start) / pitch))
            for i in list(keep):
                c = w.chars[i]
                if not c.ch.isalpha() or owner.get(i) is not None:
                    continue
                under = [k for k in set(owner[j] for j in keep if owner.get(j) is not None)
                         if objs[k - 1][1].start < c.box[2] and objs[k - 1][1].stop > c.box[0]]
                room = [k for k in under if len(runs[k]) < fits(k)]
                if len(room) == 1:
                    owner[i] = room[0]
                    runs[room[0]] = sorted(runs[room[0]] + [i])
                elif under and not room:
                    keep.remove(i)
            # Extra claims (OCR inventing a letter over a hyphen: "Ev-'ry" read
            # as "Ev'xry") are dropped, least confident first.
            for comp, idx in runs.items():
                sl = objs[comp - 1]
                fits = max(1, round((sl[1].stop - sl[1].start) / pitch))
                if len(idx) > fits:
                    extra = sorted(idx, key=lambda i: w.chars[i].conf)[:len(idx) - fits]
                    keep = [i for i in keep if i not in extra]
                    runs[comp] = [i for i in idx if i not in extra]
        pos = []
        # Lyrics have no capital inside a word: OCR's "dresseQ" with the Q
        # settled as "d" is "dressed", not "dresseD". A word in capitals
        # (fewer than two lowercase letters) keeps them.
        lower = sum(w.chars[i].ch.islower() for i in keep) >= 2
        first = next((i for i in keep if w.chars[i].ch.isalpha()), None)
        for i in keep:
            c = w.chars[i]
            if lower and i != first and c.ch.isupper():
                c = lexicon.Char(c.ch.lower(), c.box, c.conf)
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

    def text(wi, key_alt=None, alt=None):
        """Word wi as currently decided; with key_alt, every position of that
        group reads `alt` (a word can hold one group twice: "here")."""
        out = []
        for key, ch, comp, _ in entries[wi][1]:
            if key is not None and key == key_alt:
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
                # each word once, at its frequency with every occurrence of
                # the group set to cand; each occurrence OCR read otherwise
                # costs FIX_PENALTY
                wis = {wi for wi, _, _ in occ[key]}
                scores[cand] = (sum(lex.freq(text(wi, key, cand)) for wi in wis)
                                - lexicon.FIX_PENALTY * sum(cand != ch for *_, ch in occ[key]))
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            letter[key] = ranked[0][0]
            second = ranked[1][1] if len(ranked) > 1 else ranked[0][1] - 99
            margin[key] = (ranked[0][1] - second) / len({wi for wi, _, _ in occ[key]})

    # Retype whole words only.
    chosen = []
    rejected = []
    for wi, (w, pos) in enumerate(entries):
        why = None if pos else "empty"
        # OCR can join words from two verse lines into one ("Christ" over
        # "Snow" read as "ChristSnow"); its letters then sit a line apart.
        alpha = [c for c in w.chars if c.ch.isalpha()]
        if alpha:
            mid = [(c.box[1] + c.box[3]) / 2 for c in alpha]
            tall = float(np.median([c.box[3] - c.box[1] for c in alpha]))
            if max(mid) - min(mid) > tall:
                why = "letters span two lines"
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
            chosen.append((w, pos, final, _split(lex, final)))

    # Geometry: one x-height for the page, from x-height letters that are
    # single marks; a baseline per word; one stretched string per segment.
    def ext(comp):
        sl = objs[comp - 1]
        return sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
    xh = [ext(comp)[1] - ext(comp)[0] for _, pos, final, _ in chosen
          for (key, ch, comp, _), f in zip(pos, final)
          if comp is not None and key[0] != "r" and f in X_LETTERS]
    glyphs: list[Glyph] = []
    erase: set[int] = set()
    nchanged = 0
    nretyped = 0
    if chosen and xh:
        xheight = float(np.median(xh))
        size = xheight / _ink_box("x")[2]
        for w, pos, final, brk in chosen:
            caps = frozenset()
            if id(w) in starts:
                first = next(((ch, comp) for _, ch, comp, _ in pos if ch.isalpha()), None)
                if first and first[0].isupper() and first[1] is not None:
                    caps = frozenset([first[1]])
            why = _size_check(pos, final, ext, xheight, caps)
            # baseline: bottoms of marks with no descender (a run counts if
            # none of its letters has one)
            desc = {comp for (key, ch, comp, _), f in zip(pos, final) if f in DESCENDERS}
            bottoms = [ext(comp)[1] for (key, ch, comp, _), f in zip(pos, final)
                       if comp is not None and comp not in desc]
            if why is None and not bottoms:
                why = "no baseline"
            if why is None:
                why = _descender_check(pos, final, ext, xheight, float(np.median(bottoms)), caps)
            segs = [] if why else _segments(w, pos, final, ext, xheight, brk, caps)
            out = []
            for seg in segs:
                txt = "".join(o for o, _ in seg)
                comps = [c for _, c in seg]
                left = min(ext(c)[2] for c in comps)
                right = max(ext(c)[3] for c in comps)
                ink_l = _ink_box(txt[0])[0] * size
                ink_r = (ADVANCE * (len(txt) - 1) + _ink_box(txt[-1])[1]) * size
                sx = (right - left) / max(1e-6, ink_r - ink_l)
                if not SCALE_RANGE[0] <= sx <= SCALE_RANGE[1]:
                    why = f"segment '{txt}' would need {sx:.2f}x stretch"
                    break
                out.append(Glyph(txt, left - ink_l * sx, float(np.median(bottoms)), size, sx))
            if why:
                rejected.append((w.text, why))
                continue
            glyphs += out
            nretyped += 1
            for (key, ch, comp, _), f in zip(pos, final):
                if comp is not None:
                    erase.add(comp)
                    nchanged += _cased(f, ch, comp, ext, xheight, caps) != ch
    return Plan(glyphs, erase, len(entries), nretyped, nchanged, rejected)


def _sentence_starts(words) -> set[int]:
    """ids of words that start a lyric line or follow ".", "!" or "?".
    Rows are grouped by vertical overlap, as in lexicon.join_hyphenated."""
    rows: list[list] = []
    for w in sorted(words, key=lambda w: (w.box[1] + w.box[3]) / 2):
        cy, h = (w.box[1] + w.box[3]) / 2, w.box[3] - w.box[1]
        for r in rows:
            top = min(v.box[1] for v in r)
            bot = max(v.box[3] for v in r)
            if top - 0.3 * h <= cy <= bot + 0.3 * h:
                r.append(w)
                break
        else:
            rows.append([w])
    out = set()
    for r in rows:
        r.sort(key=lambda w: w.box[0])
        for k, w in enumerate(r):
            if k == 0 or r[k - 1].text.rstrip("\"'\u201d\u2019)]").endswith((".", "!", "?")):
                out.add(id(w))
    return out


def _cased(f, ch, comp, ext, xheight, caps=frozenset()) -> str:
    """The letter as printed: OCR's case, except that a letter OCR read as a
    capital becomes lowercase when its mark is only x-height tall, since every
    capital is taller ("that We", "Man-y" in the scan are "that we",
    "man-y"). Height never makes a capital: a tall "x" is a misread ("flakes"
    read as "flaxes"), and the size check must reject it.

    Marks in `caps` keep OCR's capital whatever their height: the first
    letter of a word that starts a lyric line or a sentence. This face's
    blurred capital W measures under 1.15 x-heights, and "We wish you" was
    printed "we wish you"."""
    if ch.isupper() and comp is not None and comp not in caps:
        y0, y1, _, _ = ext(comp)
        if (y1 - y0) / xheight < 1.15:
            return f
    return f.upper() if ch.isupper() else f


def _size_check(pos, final, ext, xheight, caps=frozenset()) -> str | None:
    """Every mark must be the height its letter has at lyric size."""
    for (key, ch, comp, _), f in zip(pos, final):
        if comp is None:
            continue
        y0, y1, _, _ = ext(comp)
        r = (y1 - y0) / xheight
        if key[0] == "r":
            lo, hi = XH_RANGE[0], TALL_RANGE[1]
        elif f in X_LETTERS and _cased(f, ch, comp, ext, xheight, caps).islower():
            lo, hi = XH_RANGE
        else:
            lo, hi = TALL_RANGE
        if not lo <= r <= hi:
            return f"'{ch}' is {r:.2f} x-heights tall, not lyric size"
    return None


def _descender_check(pos, final, ext, xheight, baseline, caps=frozenset()) -> str | None:
    """A letter's mark reaches below the baseline exactly when the letter has
    a descender. OCR read a blurred "jin-gle" as "Sin-gle", a common word, and
    J/S is not a confusable pair, so only the mark's depth gives it away."""
    for (key, ch, comp, _), f in zip(pos, final):
        if comp is None or key[0] == "r" or not f.isalpha():
            continue
        drop = (ext(comp)[1] - baseline) / xheight
        if _cased(f, ch, comp, ext, xheight, caps).isupper():
            # capitals sit on the baseline ("Jack", "Yule"), except that a
            # typewriter J or Q may dip; only a deep mark is wrong for the rest
            if f not in "jq" and drop > DESCENT_RANGE[1]:
                return f"'{ch}' sits over a mark that drops below the baseline"
            continue
        if f in DESCENDERS and drop < DESCENT_RANGE[0]:
            return f"'{ch}' has no descender under it"
        if f not in DESCENDERS and drop > DESCENT_RANGE[1]:
            return f"'{ch}' sits over a mark that drops below the baseline"
    return None


def _segments(w, pos, final, ext, xheight, brk=0, caps=frozenset()):
    """Split a word into runs of retyped letters: a letter with no mark (an
    apostrophe), a gap wider than half an x-height (a hyphen), or the break
    between two words OCR ran together (position `brk`) ends a run. Letters
    sharing one mark stay in one run. Returns [[(letter, comp), ...]]."""
    segs, cur, last = [], [], None
    for j, ((key, ch, comp, _), f) in enumerate(zip(pos, final)):
        if brk and j == brk and cur and comp != last:
            segs.append(cur)
            cur, last = [], None
        out = _cased(f, ch, comp, ext, xheight, caps)
        if comp is None:
            if cur:
                segs.append(cur)
            cur, last = [], None
            continue
        if cur and comp != last and ext(comp)[2] - ext(last)[3] > 0.5 * xheight:
            segs.append(cur)
            cur = []
        cur.append((out, comp))
        last = comp
    if cur:
        segs.append(cur)
    return segs


SINGLE_LETTER_WORDS = {"a", "i", "o"}
SHORT_ZIPF = 4.0         # a word of 3 letters or fewer must be this common ("ey" is not)
PIECE_ZIPF = 3.0         # each piece of a run-together pair must be this common ("es" is 2.5)


def _is_word(lex, s: str, floor: float = lexicon.MIN_ZIPF) -> bool:
    if len(s) == 1:
        # wordfreq counts stray letters ("d" 4.6) as common tokens; a lyric
        # word of one letter is one of these. OCR read a lone "I" as "bd",
        # the extra "b" was trimmed, and "d" was printed for "I".
        return s in SINGLE_LETTER_WORDS
    return lex.freq(s) >= (max(floor, SHORT_ZIPF) if len(s) <= 3 else floor)


def _split(lex, s: str) -> int | None:
    """0 if `s` is a word; k if OCR ran two common words together at k
    ("santa'son" is "santa's on", "lotsof" is "lots of"); None otherwise.
    The most frequent split wins."""
    if _is_word(lex, s):
        return 0
    ks = [k for k in range(2, len(s) - 1)
          if _is_word(lex, s[:k], PIECE_ZIPF) and _is_word(lex, s[k:], PIECE_ZIPF)]
    return max(ks, key=lambda k: min(lex.freq(s[:k]), lex.freq(s[k:]))) if ks else None


def _is_words(lex, s: str) -> bool:
    return _split(lex, s) is not None


PHANTOM = -1


def _letter_pitch(mapped, objs) -> float | None:
    """Typewriter letter pitch: median distance between the centers of
    neighboring letters that are single marks."""
    gaps = []
    for w, keep, owner in mapped:
        prev = None
        for i in keep:
            comp = owner.get(i)
            if comp is None or comp == PHANTOM or sum(owner.get(j) == comp for j in keep) != 1:
                prev = None
                continue
            sl = objs[comp - 1]
            xc = (sl[1].start + sl[1].stop) / 2
            if prev is not None:
                gaps.append(xc - prev)
            prev = xc
    gaps = [g for g in gaps if g > 0]
    return float(np.median(gaps)) if len(gaps) >= 10 else None


def _map_letters(w, keep, lab, objs, areas) -> dict[int, int | None]:
    """Char index -> the component under it, by horizontal position.

    The components considered are those overlapping the word's box, ignoring
    specks under 30% of the median component area (dots of i and j). A letter
    belongs to the one component whose horizontal extent covers the center of
    its OCR box; none or several leaves it unmapped. One component may cover
    several letters (touching letters). A "letter" whose box holds only
    marks under half the word's letter height is PHANTOM: a hyphen OCR took
    for a letter ("Ev-'ry" read as "Ev'xry")."""
    H, W = lab.shape
    x0, y0, x1, y1 = w.box
    h = y1 - y0
    sub = lab[max(0, y0 - h // 4):min(H, y1 + h // 4), max(0, x0):min(W, x1)]
    ids = [int(k) for k in np.unique(sub[sub > 0])]
    if not ids:
        return {}
    med = float(np.median([areas[k] for k in ids]))
    # Letter-sized and within the word's line: a beamed note group above
    # brushing the word's box must not be taken for a letter.
    allids = ids
    ids = [k for k in ids if 0.3 * med <= areas[k] <= 8 * med   # 8x: runs of touching letters
           and objs[k - 1][0].start >= y0 - 0.35 * h and objs[k - 1][0].stop <= y1 + 0.35 * h]
    tall = float(np.median([objs[k - 1][0].stop - objs[k - 1][0].start for k in ids])) if ids else h
    out = {}
    for i in keep:
        c = w.chars[i]
        if not c.ch.isalpha():
            continue
        cx = (c.box[0] + c.box[2]) / 2
        hits = [k for k in ids
                if objs[k - 1][1].start <= cx < objs[k - 1][1].stop
                and objs[k - 1][0].start < c.box[3] and objs[k - 1][0].stop > c.box[1]]
        if not hits:
            # OCR's box can swallow a hyphen or a gap ("Chest-" read with the
            # "t" box spanning t and hyphen), leaving its center on blank
            # paper. Fall back to the one letter-tall mark lying mostly
            # inside the box.
            hits = [k for k in ids
                    if objs[k - 1][0].stop - objs[k - 1][0].start >= 0.5 * tall
                    and (min(objs[k - 1][1].stop, c.box[2]) - max(objs[k - 1][1].start, c.box[0]))
                    >= 0.5 * (objs[k - 1][1].stop - objs[k - 1][1].start)]
        if len(hits) == 1:
            out[i] = hits[0]
        elif all(objs[k - 1][0].stop - objs[k - 1][0].start < 0.5 * tall
                 for k in allids
                 if objs[k - 1][1].start < c.box[2] and objs[k - 1][1].stop > c.box[0]):
            # only short marks (or none) under it: a hyphen OCR took for a letter
            out[i] = PHANTOM
        else:
            out[i] = None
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
    import pymupdf
    for g in glyphs:
        p = pymupdf.Point(rect.x0 + g.x * sx, rect.y0 + g.baseline * sy)
        page.insert_text(p, g.ch, fontsize=g.size * sy, **_font_args(), color=(0, 0, 0),
                         morph=(p, pymupdf.Matrix(g.sx * sx / sy, 1)))
