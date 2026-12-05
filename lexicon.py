"""Word-frequency guard for repeated-symbol averaging (step "lexicon").

Symbol averaging groups marks by shape. This module reads the page with OCR
(Tesseract) and weighs each word reading against English word frequencies
(wordfreq) to decide which letter each mark is.

For every OCR word, the candidate readings are the word itself and every
string within MAX_FIXES confusable substitutions ("e" for "o" and so on).
Each reading scores its Zipf frequency (log10 occurrences per billion words)
minus FIX_PENALTY per substitution, so "whore" competes with "where" at
6.00 - 2 = 4.00 against 3.86, and "yoar" loses to "year" outright.

At each letter position, the best reading must beat every reading with a
different letter there by LABEL_MARGIN for the mark to be labeled:

A label is **confirmed** when it is OCR's own letter, read with high
confidence, winning by CONFIRM_MARGIN. Symbol averaging uses confirmed labels
only: marks with different confirmed letters are never averaged together, a
group holding different confirmed letters keeps its majority, and two marks
with the same confirmed letter may match with somewhat looser shape
tolerances (symbols.LOOSE_*). OCR words overlapping a staff are ignored,
since there OCR reads noteheads and flats as letters.

Unconfirmed labels (including corrections such as "yoar" -> "year") are
computed and counted but not used. On the sample they were wrong in every
case where they disagreed with the shape tests.

The frequencies never choose a letter for the output and never change a
mark; they only decide which marks may be averaged together.

Requirements: the `tesseract` command with English data (install_deps.sh;
or set PAGE_OPTIMIZER_TESSERACT to the binary) and the wordfreq package
(environment.yaml).
"""
from __future__ import annotations

import atexit
import io
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
from PIL import Image

# Marks a blurred typewriter face, or OCR reading one, confuses. Lowercase;
# readings are compared case-folded.
CONFUSABLE = {
    "a": "eos", "e": "aoc", "o": "aec", "s": "ae", "c": "eo",
    "n": "uhm", "u": "n", "h": "nb", "b": "h", "m": "n",
    "i": "l", "l": "it", "t": "lf", "f": "t", "r": "",
}
MAX_FIXES = 2
MIN_ZIPF = 2.0          # a reading rarer than this is not counted as a word
FIX_PENALTY = 2.0       # one substitution costs a factor of 100 in frequency
LABEL_MARGIN = 1.0      # the winning letter must be 10x more likely than any other
CONFIRM_MARGIN = 2.0    # and 100x to be confirmed
CHAR_CONF = 85.0        # Tesseract confidence, 0-100, needed to confirm
WORD_CONF = 80.0
NS = "{http://www.w3.org/1999/xhtml}"
HYPHENS = "-\u2010\u2011\u2012\u2013\u2014"
LYRIC_BAND = (0.3, 6.0)  # staff spaces below a staff's bottom line holding its lyrics
BAND_PAD = 40            # px of paper added around a band before reading it

# Lyric vocabulary missing from general word lists: one word per line, "#"
# comments. Given to Tesseract (--user-words) and counted as a word at
# LYRIC_ZIPF by the frequency checks.
USER_WORDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lyric_words.txt")
LYRIC_ZIPF = 4.0


ELISION_PENALTY = 0.5
ELIDED = ("e", "o", "i", "a", "u", "er", "en")   # what an apostrophe inside a lyric word stands for


def _expansions(word: str) -> list[str]:
    """Full forms an elided lyric word may stand for: the apostrophe inside
    replaced by each of ELIDED ("ev'ry" -> "every", "fav'rite" -> "favorite",
    "pow'r" -> "power", "heav'n" -> "heaven"), or a final "in'" given its "g"
    back ("comin'" -> "coming")."""
    out = []
    if word.endswith("in'"):
        out.append(word[:-1] + "g")
    i = word.find("'", 1)
    while 0 < i < len(word) - 1:
        out += [word[:i] + e + word[i + 1:] for e in ELIDED]
        i = word.find("'", i + 1)
    return out


class MissingDependency(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Word frequencies
# --------------------------------------------------------------------------

@dataclass
class Lexicon:
    zipf: Callable[[str], float]     # word -> Zipf frequency (0 if unknown)

    def freq(self, word: str) -> float:
        """Zipf frequency, counting lyric elisions as their full word.

        Lyrics drop letters behind an apostrophe: "ev'rybody", "fav'rite",
        "mem'ries", "list'ning", "comin'". wordfreq knows the common poetic
        forms ("o'er", "'tis", "ne'er") but not most of these. A word with an
        apostrophe also scores as its best expansion, minus ELISION_PENALTY so
        a reading without one wins a tie. Words without an apostrophe are
        unaffected.
        """
        word = word.lower()
        z = self.zipf(word)
        if "'" not in word:
            return z
        best = z
        for exp in _expansions(word):
            best = max(best, self.zipf(exp) - ELISION_PENALTY)
        return best

    def readings(self, word: str) -> dict[str, float]:
        """Every listed reading within MAX_FIXES substitutions, with its score."""
        word = word.lower()
        out: dict[str, float] = {}
        frontier, seen = {word}, {word}
        for nfix in range(MAX_FIXES + 1):
            for w in frontier:
                z = self.freq(w)
                if z >= MIN_ZIPF:
                    out[w] = z - FIX_PENALTY * nfix
            if nfix == MAX_FIXES:
                break
            nxt = set()
            for w in frontier:
                for i, ch in enumerate(w):
                    for alt in CONFUSABLE.get(ch, ""):
                        v = w[:i] + alt + w[i + 1:]
                        if v not in seen:
                            seen.add(v)
                            nxt.add(v)
            frontier = nxt
        return out

    def letters(self, word: str) -> list[tuple[str, float] | None]:
        """Per position: (most likely letter, its margin over any other), or None."""
        cands = self.readings(word)
        if not cands:
            return [None] * len(word)
        best, top = max(cands.items(), key=lambda kv: kv[1])
        out = []
        for i in range(len(word)):
            rival = max((sc for w, sc in cands.items() if w[i] != best[i]), default=None)
            out.append((best[i], top - rival if rival is not None else float("inf")))
        return out


@lru_cache(maxsize=1)
def load_lexicon() -> Lexicon:
    try:
        from wordfreq import zipf_frequency
    except ImportError as e:
        raise MissingDependency("the wordfreq package is missing; "
                                "conda env update -f environment.yaml") from e
    extra = lyric_vocabulary()
    return Lexicon(lru_cache(maxsize=None)(
        lambda w: max(zipf_frequency(w, "en"), LYRIC_ZIPF if w in extra else 0.0)))


def lyric_vocabulary(path: str = USER_WORDS, joined: bool = True) -> frozenset[str]:
    """Lowercased words of the lyric word list; with `joined`, also each with
    hyphens and spaces removed, so "sleigh-bells" matches the joined
    "sleighbells"."""
    if not os.path.isfile(path):
        return frozenset()
    out = set()
    for line in open(path, encoding="utf-8"):
        w = line.split("#", 1)[0].strip().lower().replace("\u2019", "'")
        if w:
            out.add(w)
            if joined:
                out.add(w.replace("-", "").replace(" ", ""))
    return frozenset(out)


# --------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------

def tesseract_exe() -> str:
    exe = os.environ.get("PAGE_OPTIMIZER_TESSERACT") or shutil.which("tesseract")
    if not exe:
        raise MissingDependency("tesseract not found; run ./install_deps.sh")
    return exe


@dataclass
class Char:
    ch: str
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 in image pixels
    conf: float


@dataclass
class Word:
    chars: list[Char]
    conf: float
    box: tuple[int, int, int, int]

    @property
    def text(self) -> str:
        return "".join(c.ch for c in self.chars)


def _title(el, key):
    for part in el.get("title", "").split(";"):
        part = part.strip()
        if part.startswith(key + " "):
            return part[len(key) + 1:].split()
    return None


def _hocr(img: Image.Image, ppi: float, psm: str, offset=(0, 0)) -> list[Word]:
    """Run Tesseract on `img` (mode "1" or "L"), words with per-character
    boxes shifted by `offset` into page coordinates."""
    buf = io.BytesIO()
    img.save(buf, "PNG", dpi=(round(ppi), round(ppi)))
    cmd = [tesseract_exe(), "stdin", "stdout", "-l", "eng", "--psm", psm,
           "--dpi", str(round(ppi)), "-c", "hocr_char_boxes=1"]
    uw = tesseract_user_words()
    if uw:
        cmd += ["--user-words", uw]
    cmd.append("hocr")
    res = subprocess.run(cmd, input=buf.getvalue(), capture_output=True)
    if res.returncode != 0:
        raise RuntimeError("tesseract failed: " + res.stderr.decode(errors="replace")[-400:])
    ox, oy = offset

    def box(b):
        x0, y0, x1, y1 = (int(v) for v in b[:4])
        return (x0 + ox, y0 + oy, x1 + ox, y1 + oy)
    words = []
    for w in ET.fromstring(res.stdout).iter(f"{NS}span"):
        if w.get("class") != "ocrx_word":
            continue
        wb, wc = _title(w, "bbox"), _title(w, "x_wconf")
        chars = []
        for c in w.iter(f"{NS}span"):
            b, cf = _title(c, "x_bboxes"), _title(c, "x_conf")
            if c.get("class") == "ocrx_cinfo" and (c.text or "").strip() and b:
                chars.append(Char(c.text.strip(), box(b), float(cf[0]) if cf else 0.0))
        if chars and wb:
            words.append(Word(chars, float(wc[0]) if wc else 0.0, box(wb)))
    return words


@lru_cache(maxsize=None)
def _user_words_file(path: str, mtime: float) -> str | None:
    words = lyric_vocabulary(path, joined=False)
    if not words:
        return None
    lines = sorted(words | {w[:1].upper() + w[1:] for w in words if w[:1].isalpha()})
    fd, out = tempfile.mkstemp(prefix="page_optimizer_", suffix=".user-words")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    atexit.register(lambda: os.path.exists(out) and os.remove(out))
    return out


def tesseract_user_words(path: str | None = None) -> str | None:
    """The lyric word list as Tesseract needs it, or None if there is none.

    Tesseract matches user words case-sensitively, and a lyric line starts
    with a capital ("Sleigh-bells"): the lowercase list alone changed nothing.
    So each entry goes in lowercase and capitalized, to a temporary file."""
    path = path or USER_WORDS
    if not os.path.isfile(path):
        return None
    return _user_words_file(path, os.path.getmtime(path))


def lyric_bands(staff_res, shape) -> list[tuple[int, int, int, int]]:
    """Page rectangles (x0, y0, x1, y1) holding the lyric lines under each
    staff: LYRIC_BAND staff spaces below the bottom line, staff width plus
    one space each side."""
    H, W = shape
    out = []
    for st in (staff_res.staves if staff_res else []):
        xs = np.linspace(st.x0, st.x1, 9)
        bot = float(np.max([st.y(4, x) for x in xs]))
        out.append((max(0, int(st.x0 - st.space)), max(0, int(bot + LYRIC_BAND[0] * st.space)),
                    min(W, int(st.x1 + st.space)), min(H, int(bot + LYRIC_BAND[1] * st.space))))
    return out


def ocr_words(ink: np.ndarray, ppi: float, staff_res=None) -> list[Word]:
    """OCR a 1-bit page (True = ink); words with per-character boxes.

    The whole page is read as sparse text first. With staff geometry, each
    lyric band is then read again on its own as a block of text lines, and
    its words replace the page pass's words there. On the whole page, OCR
    has to guess which marks form a line among notes, stems and chord
    symbols, and it joins words across verse lines ("Christ" over "Snow"
    read as "ChristSnow"), runs words together ("ways,rymasyou") and drops
    letters ("Es-ki-mos" read as "Eski" "OS"). Read as a block, the same
    lines come out right.
    """
    page = _hocr(Image.fromarray(~ink).convert("1"), ppi, "11")
    bands = lyric_bands(staff_res, ink.shape)
    if not bands:
        return page

    def inside(w, b):
        cx, cy = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
        return b[0] <= cx < b[2] and b[1] <= cy < b[3]
    words = [w for w in page if not any(inside(w, b) for b in bands)]
    for b in bands:
        crop = Image.fromarray(~ink[b[1]:b[3], b[0]:b[2]]).convert("L")
        # margin of paper so letters at the crop edge are read as letters
        pad = Image.new("L", (crop.width + 2 * BAND_PAD, crop.height + 2 * BAND_PAD), 255)
        pad.paste(crop, (BAND_PAD, BAND_PAD))
        words += [w for w in _hocr(pad, ppi, "6", (b[0] - BAND_PAD, b[1] - BAND_PAD))
                  if inside(w, b)]
    return words


def join_hyphenated(words: list[Word]) -> list[Word]:
    """Rejoin lyric syllables split by hyphens ("Chest - nuts" -> "Chestnuts").

    Words are grouped into rows by vertical overlap and read left to right. A
    hyphen standing alone, or ending or starting a word, joins its neighbors.
    Hyphens are dropped from the joined word; letters keep their own boxes.
    """
    rows: list[tuple[float, float, list[Word]]] = []   # (top, bottom, words)
    for w in sorted(words, key=lambda w: (w.box[1] + w.box[3]) / 2):
        cy, h = (w.box[1] + w.box[3]) / 2, w.box[3] - w.box[1]
        for k, (top, bot, r) in enumerate(rows):
            if top - 0.3 * h <= cy <= bot + 0.3 * h:
                r.append(w)
                if w.text.strip(HYPHENS):   # a hyphen is too thin to set the row's extent
                    rows[k] = (min(top, w.box[1]), max(bot, w.box[3]), r)
                break
        else:
            rows.append((w.box[1], w.box[3], [w]))
    out = []
    for _, _, r in rows:
        r.sort(key=lambda w: w.box[0])
        cur: Word | None = None
        pending = False   # the last thing seen ended in a hyphen
        for w in r:
            letters = [c for c in w.chars if c.ch not in HYPHENS]
            if not letters:          # a lone hyphen
                pending = cur is not None
                continue
            if cur is not None and (pending or w.text[:1] in HYPHENS):
                cur = Word(cur.chars + letters, min(cur.conf, w.conf),
                           (cur.box[0], min(cur.box[1], w.box[1]), w.box[2],
                            max(cur.box[3], w.box[3])))
            else:
                if cur is not None:
                    out.append(cur)
                cur = Word(letters, w.conf, w.box)
            pending = w.text[-1:] in HYPHENS
        if cur is not None:
            out.append(cur)
    return out


# --------------------------------------------------------------------------
# Labels for symbol averaging
# --------------------------------------------------------------------------

@dataclass
class GuardResult:
    labels: dict[int, tuple[str, bool]] = field(default_factory=dict)  # component -> (letter, confirmed)
    nwords: int = 0
    nread: int = 0           # words with at least one labeled letter

    def summary(self) -> str:
        nconf = sum(1 for _, c in self.labels.values() if c)
        return (f"word frequencies: {self.nwords} words read, {self.nread} used; "
                f"{len(self.labels)} letters labeled, {nconf} confirmed")


APOSTROPHES = "'\u2018\u2019\u02bc`"


def _core(word: Word) -> list[int]:
    """Indices of the word proper: letters and internal apostrophes. Curly
    apostrophes are normalized to "'" in place."""
    for c in word.chars:
        if c.ch in APOSTROPHES:
            c.ch = "'"
    idx = [i for i, c in enumerate(word.chars) if c.ch.isalpha() or c.ch == "'"]
    while idx and word.chars[idx[0]].ch == "'":
        idx.pop(0)
    while idx and word.chars[idx[-1]].ch == "'" and len(idx) > 1 \
            and not word.chars[idx[-2]].ch.isalpha():
        idx.pop()
    return idx


def off_staff(words: list[Word], staff_res) -> list[Word]:
    """Drop OCR words that overlap a staff (one staff space of margin): there
    OCR reads noteheads, flats and stems as letters. Lyrics sit below."""
    if not staff_res:
        return words
    keep = []
    for w in words:
        xc = (w.box[0] + w.box[2]) / 2
        hit = False
        for st in staff_res.staves:
            if not (st.x0 - st.space <= xc <= st.x1 + st.space):
                continue
            top, bot = float(st.y(0, xc)) - st.space, float(st.y(4, xc)) + st.space
            if w.box[1] < bot and w.box[3] > top:
                hit = True
                break
        if not hit:
            keep.append(w)
    return keep


def label_marks(lab: np.ndarray, candidates: set[int], words: list[Word],
                lex: Lexicon | None = None, staff_res=None) -> GuardResult:
    """Letter labels for the components of `lab` in `candidates`.

    A component is labeled only if exactly one OCR character maps to it and
    the frequencies settle that character's letter. Labels are lowercase.
    """
    lex = lex or load_lexicon()
    words = join_hyphenated(off_staff(words, staff_res))
    out = GuardResult(nwords=len(words))
    areas = np.bincount(lab.ravel())
    claims: dict[int, list[tuple[str, bool] | None]] = defaultdict(list)
    for w in words:
        keep = _core(w)
        if len(keep) < 2:
            continue
        text = "".join(w.chars[i].ch for i in keep)
        verdict = lex.letters(text)
        used = False
        for j, i in enumerate(keep):
            c = w.chars[i]
            if not c.ch.isalpha():
                continue
            comp = _component_for(c.box, lab, areas, candidates)
            if comp is None:
                continue
            v = verdict[j]
            if v is None or v[1] < LABEL_MARGIN:
                claims[comp].append(None)      # unsettled, but it still claims the mark
                continue
            letter = v[0]
            confirmed = (letter == c.ch.lower() and v[1] >= CONFIRM_MARGIN
                         and c.conf >= CHAR_CONF and w.conf >= WORD_CONF)
            claims[comp].append((letter, confirmed))
            used = True
        out.nread += used
    for comp, cl in claims.items():
        if len(cl) == 1 and cl[0] is not None:
            out.labels[comp] = cl[0]
    return out


def _component_for(box, lab, areas, candidates) -> int | None:
    """The one candidate component an OCR character box covers, or None.

    LSTM character boxes are approximate, so the box is grown 20% each way.
    The component must hold at least 80% of the candidate ink in the box and
    lie at least 70% inside it."""
    H, W = lab.shape
    x0, y0, x1, y1 = box
    gx, gy = 0.2 * (x1 - x0) + 1, 0.2 * (y1 - y0) + 1
    xa, ya = max(0, int(x0 - gx)), max(0, int(y0 - gy))
    xb, yb = min(W, int(x1 + gx) + 1), min(H, int(y1 + gy) + 1)
    if xb <= xa or yb <= ya:
        return None
    sub = lab[ya:yb, xa:xb]
    ids, n = np.unique(sub[sub > 0], return_counts=True)
    keep = sorted(((int(i), int(k)) for i, k in zip(ids, n) if int(i) in candidates),
                  key=lambda t: -t[1])
    if not keep:
        return None
    comp, inside = keep[0]
    if inside < 0.8 * sum(k for _, k in keep) or inside < 0.7 * areas[comp]:
        return None
    return comp
