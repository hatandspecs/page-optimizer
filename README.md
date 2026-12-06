# page-optimizer

Crops, scales and resamples selected PDF pages so their content fills a sheet
of letter, A4, half-letter, A5 (or any custom size) paper, inside small
printer-safe margins, and writes the result as a new PDF.

Built for scanned books such as lead sheets, where the content sits in a small
block surrounded by wide white margins and the scan is too soft to enlarge
cleanly.

## Setup

```bash
conda env create -f environment.yaml
conda activate page-optimizer
```

The dependencies are PyMuPDF, Pillow, numpy and scipy, plus potracer (pip)
for vector tracing. The script was validated on 2026-12-05 against Python
3.12, PyMuPDF 2.2, Pillow 13.0, numpy 2.5, scipy 1.18 and potracer 0.0.4.

Vector tracing (on by default) runs about 30x faster with the `potrace` command installed
(`sudo dnf install potrace` on Fedora; it is not on conda-forge). Without it,
the pure-Python potracer takes 15 to 25 s per letter page on four cores.

The `lyrics` and `lyrics-retype` presets, and any `--steps` list with
`lexicon`, also need Tesseract (the `wordfreq` package comes with the
environment):

```bash
./install_deps.sh              # Tesseract program + English data via dnf or apt (sudo)
```

To use a Tesseract that is not on PATH, set
`PAGE_OPTIMIZER_TESSERACT=/path/to/tesseract`.

## Usage

```bash
python page_optimizer.py BOOK.pdf -p "1-10, 15, 17, 20-33, 35" -s letter -o out.pdf
python page_optimizer.py BOOK.pdf -p 46-47 -s half-letter --preset lyrics-retype
python page_optimizer.py BOOK.pdf -p 46 --steps cleanup,thin,bw,staff --no-vectorize
```

### Choosing the processing

Scanned pages go through crop, fit and upsample, then a list of steps. Pick
the list with one preset, or give it yourself with `--steps`. Vector tracing
is a separate switch, `--vectorize` (default) or `--no-vectorize`, and works
with any choice.

| Preset | Steps | For |
|---|---|---|
| `lead-sheet` (default) | `cleanup,thin,bw,staff,symbols` | Lead sheets without lyrics. Symbol averaging runs unguarded: with no lyrics there are no letters for it to confuse. |
| `lyrics` | `lead-sheet` + `lexicon` | Lead sheets with lyrics, scanned letters kept. OCR and word frequencies stop symbol averaging from merging an "e" with an "o". |
| `lyrics-retype` | `lyrics` + `retype` | Lead sheets with lyrics, settled lyric words set again in clean type |

The steps, in the order the pipeline applies them:

| Step | Does | Needs |
|---|---|---|
| `cleanup` | Flattens paper tone, stretches levels | |
| `thin` | Thin-stroke restoration (`--stroke-boost`) | |
| `bw` | 1-bit output (threshold, despeckle). Without it the output is gray. | |
| `staff` | Redraws staff lines and barlines as vectors | `bw` |
| `symbols` | Averages repeated symbols (noteheads, accidentals, letters) | `bw` |
| `chords` | Extends symbol averaging into the chord-symbol zone (7 against 9 matters, so it is off in every preset) | `symbols` |
| `lexicon` | Word-frequency guard on symbol averaging (OCR + wordfreq) | `symbols` |
| `retype` | Retypes settled lyric words | `lexicon` |

`--steps` implies nothing. A step whose prerequisite is not listed is an
error, and steps given out of order run in pipeline order, with a note.
The order is fixed because each step works on the previous step's output:
staff redraw needs the 1-bit page, retyping needs the guard's letter
decisions.

Without the `bw` step, `--mode auto` gives gray output. Photos and color
pages ignore the steps, as before.

| Option | Default | Meaning |
|---|---|---|
| `-p, --pages` | required | 1-based PDF page numbers (physical pages, not printed folios). Ranges, singles, open ranges `-5` and `30-`. Order is kept; repeats are dropped. |
| `-s, --paper` | `letter` | `letter`, `a4`, `half-letter`, `a5`, `legal`, or `WxH` with a unit: `6x9in`, `210x297mm` |
| `-o, --output` | `<input>_<paper>.pdf` | Output file |
| `-m, --margin` | `0.25in` | Margin on every side. A quarter inch clears the unprintable edge of nearly every printer. Accepts `in`, `mm`, `cm`, `pt`. |
| `--pad` | `0.04in` | Space kept between the detected content and the crop |
| `--dpi` | `600` | Output resolution of raster content |
| `--mode` | `auto` | `auto`, `bw`, `gray` or `color`. See below. |
| `--source` | `auto` | `auto`, `image`, `vector` or `render`. See below. |
| `--orientation` | `portrait` | `portrait`, `landscape`, or `auto` (whichever gives the larger content) |
| `--valign` | `center` | `center` or `top` |
| `--threshold` | `0.6` | 1-bit mode: ink cutoff after the level stretch. Higher keeps fainter lines and makes strokes heavier. |
| `--stroke-boost` | `3.0` | Line art: restores thin strokes that blur has lightened. `0` disables it. |
| `--white` | `0.90` | Line art: the fraction of paper brightness that becomes pure white, which removes paper tone and light smudges |
| `--sharpen` | `1.0` | Unsharp-mask strength for the gray and color outputs |
| `--preset` | `lead-sheet` | `lead-sheet`, `lyrics` or `lyrics-retype`. See above. |
| `--steps` | none | Custom comma-separated steps instead of a preset. See above. |
| `--vectorize`, `--no-vectorize` | on | Traces the final 1-bit page to vector outlines |
| `--staff-weight` | `1.0` | Thickness of redrawn staff lines, relative to the measured thickness |
| `--stages` | off | Instead of the normal output, writes one PDF per page (`<output stem>_pNNNN_stages.pdf`): the original, crop and fit alone, then one sheet per cumulative step of the selected preset or `--steps`, then vector tracing if on. `--preset lyrics-retype` gives the full ladder of 9. Each sheet is labeled at the top. A 0.22 in label strip makes the content slightly smaller than in normal output. Image-source pages only. |
| `--debug-dir` | none | Writes overlays per page: the content box, and with the `symbols` step every replaced symbol colored by group, with the chord zone shaded |

Each page gets a one-line report on stdout:

```
page 46: image source, lineart; portrait 8.50x11.00 in, content 7.08x10.50 in (1.31x as printed in the source); 1060x1571 native px -> 4251x6300 @ 600 dpi, output bw, 189 KiB; 10 staves redrawn (line 0.96 pt), 33 barlines
  note: PDF displays the scan squeezed 6.5% horizontally; using the scan's native aspect (--source render keeps the displayed shape)
```

## Example

A public-domain test page before and after `--preset lyrics-retype`. The
input is a simulated scan of Jingle Bells from *The Public Domain Song
Anthology*, rewritten as a typed lead sheet and degraded to match a scanned
fake book; [Synthetic test scans](#synthetic-test-scans-a-forward-model-of-the-scanner)
describes how it is made.

![Synthetic scan of Jingle Bells and the processed page](docs/images/full_jingle_bells.png)

One region through the steps, from the stage sheets `--stages` writes:

![One system of Jingle Bells after each processing step](docs/images/stages.png)

On the two test songs the pipeline redrew all 16 staves and set 66 of 95
lyric words in clean type on Jingle Bells and 98 of 110 on Alexander's
Ragtime Band. Reading every line found one wrong word on each page, both
retyped: "fan" for "fun" and "Ban" for "man". The other words left as
scanned are the ones the retype checks rejected.

## How it works

**1. Acquire.** Each page is read from the best source available.

- **Scan pages** contain one upright image covering at least 60% of the page,
  no vector drawings, and no text outside the image (an invisible OCR layer is
  fine). The image's own pixels are used, not a render of the page, so the scan
  is resampled once instead of twice. The scan also keeps its native aspect
  ratio. Some converters display a scan stretched (calibre squeezes the scans
  in the sample book 6.5% horizontally), and a note reports when that happens.
- **Vector pages** contain no images. They are placed as vectors with
  `show_pdf_page` and never rasterized, so they stay sharp at any size.
- **Everything else** is rendered at the output resolution, cropped to the
  content.

**2. Detect the content.** The paper level is the page's 90th-percentile
brightness. The ink level comes from the pixels clearly darker than paper; a
whole-page percentile would land on paper on a sparse page and read it as
blank. Content is anything darker than 40% of the way from paper to ink, or
strongly colored. That threshold ignores light smudges and JPEG noise. Specks
smaller than 0.015 in square are dropped, as are thin or small blobs touching
the image edge, which are scanner shadows.

**3. Fit.** The content box is scaled uniformly to the largest size that fits
inside the margins, then centered.

**4. Classify.** A page is `color`, `tone` (a grayscale photo) or `lineart`.
Midtones alone don't separate a photo from line art: a soft scan of line art
has wide gray stroke edges. The test is whether midtones survive an erosion
of 0.03 in. They do in a photo and do not in line art. On the sample scans the
fraction was 0.05% of the page, against 43% for a synthetic photo. The cutoff
is 2%.

**5. Resample.**

- **Line art** (`--mode auto` gives `bw`):
  1. Divide out uneven paper tone (grayscale closing over 0.5 in).
  2. Restore thin strokes (`--stroke-boost`).
  3. Stretch levels, so ink goes to 0 and near-paper to 255.
  4. Lanczos-upsample to 600 dpi.
  5. Threshold to 1-bit and remove specks.

  Thresholding after the upsample produces smooth 600 dpi edges from a soft
  150 dpi scan. The output is also small: about 100 to 230 KiB per page.
  `--mode gray` stops after the upsample and keeps 8-bit anti-aliased edges,
  stored losslessly, at about 3 to 4 MiB per page.
- **Photos and color** are Lanczos-upsampled, lightly unsharp-masked and stored
  as quality-92 JPEG.

### Thin-stroke restoration

Blur preserves a stroke's total darkness but spreads it out. In the sample
scan, a 1 to 2 px staff line peaks at a gray level of about 150, where solid
ink is 0, and a plain threshold breaks the staves into dashes. The same blur
also grays the small counters of typewriter lyrics, the holes in "e" and "a".

The restoration step is an unsharp mask at source resolution, with sigma about
0.008 in (one source pixel at 150 dpi). It darkens valleys, such as thin
lines, and lightens peaks, such as counters, so staves become solid and the
counters stay open.

A black top-hat was tried first and rejected. It darkens any gray next to
ink, so it filled the counters and roughly doubled the ink in the lyrics.

## Content-aware enhancement for music

These steps apply to 1-bit line art. Staff redrawing is on by default;
symbol averaging and tracing are opt-in.

### Staff lines and barlines (`staff.py`, on by default)

Staves are found on the cleaned source image:

1. Keep long horizontal runs.
2. Find line centers in 0.6 in vertical strips, using darkness-weighted
   centroids for sub-pixel positions.
3. Group five evenly spaced centers into a staff fragment.
4. Link fragments across strips.
5. Fit each line as y = a + bx.

Each staff gets its own slope. The sample scan is slightly warped, so slopes
run from -0.0034 to +0.0027 down the page.

On the output bitmap, a staff-line pixel is cleared only where nothing touches
the line from above or below, so noteheads, stems and letters keep their own
pixels. The lines are then drawn back as straight vector strips of one
measured thickness, on top of the bitmap.

Barlines are vertical strokes covering at least 97% of the height between the
top and bottom lines, no wider than one staff space. They are redrawn the same
way, unless something sits beside them. A notehead beside either end means a
stem; any other symbol alongside also disqualifies it. A barline that fails
these checks stays as scanned.

On the sample pages, every staff was found: 10 on page 46 and 8 on page 47.
Of roughly 80 barlines, 58 were redrawn.

### Repeated-symbol averaging (`symbols.py`, step `symbols`)

Typewriter lyrics, title letters, noteheads and accidentals repeat many times
per page, each copy sampled at a different sub-pixel offset. Copies of one
symbol are aligned to sub-pixel accuracy and median-averaged. The average is
sharpened mildly, which its lower noise allows, and placed back at each
copy's position.

This is the mechanism behind the Xerox JBIG2 digit-swapping fault, so matching
is strict. Two symbols are grouped only if all of these hold:

- sizes within 6%;
- small XOR between the aligned 1-bit shapes, with nothing surviving an
  erosion of the XOR map;
- correlation of at least 0.80 between the aligned gray patches;
- no more than 3 px of solid gray difference after erosion.

The 1-bit tests alone failed on the sample. Blurred "e", "s" and "a" have
filled counters, and their 1-bit blobs matched, so "s" was grouped with "e"
and "a". The gray tests separate them with margin: wrong pairs scored
correlation of 0.745 or less with 19 px or more of solid difference; right
pairs scored 0.758 or more with 7 px or less.

These tolerances are in output pixels and were calibrated at 4 output px per
scan px (letter, 600 dpi, 150 ppi scan). At half-letter the ratio is about
2.8, and at that scale "s", "a" and "e" were grouped together again. Smaller
paper therefore never processes below 4 px per scan px: the 1-bit page is
built at the size letter would get and embedded at a higher dpi (about
850 dpi at half-letter), so nothing is shrunk. On larger paper, symbol
matching alone runs at 4 px per scan px, and its result is resampled up.

Further safeguards:

- Symbols shorter than 0.035 in (punctuation) are never grouped.
- A replacement can add ink only within a few pixels of the copy's own ink.
- The chord-symbol zone above each staff is excluded by default, since a
  misread chord extension changes the music.

The gain is modest on a 150 dpi source. Outlines come out cleaner and some
filled counters partly reopen, but detail the scan never captured cannot
return.

### Word-frequency guard (`lexicon.py`, step `lexicon`)

Tesseract reads the page twice:

- the whole page as sparse text;
- each lyric band again on its own, as a block of text lines. The band runs
  from 0.3 to 6 staff spaces below each staff's bottom line. Its words
  replace the whole-page words there.

On the whole page, OCR has to guess which marks form a line among notes,
stems and chord symbols. It joined words across verse lines ("Christ" over
"Snow" read as "ChristSnow"), ran words together ("ways,rymasyou") and
dropped letters ("Es-ki-mos" read as "Eski" and "OS"). Read band by band,
all three come out right.

OCR words that overlap a staff are ignored, since there OCR reads noteheads
and flats as letters. Lyric syllables split by hyphens are rejoined
("Chest - nuts" becomes "chestnuts").

**Lyric word list.** `lyric_words.txt` holds about 1,370 entries from
Christmas, Advent, Hanukkah and winter songs:

- compounds, joined and hyphenated ("sleighbells", "snow-flakes");
- names (reindeer, carol characters, places);
- refrains ("fa-la-la", "pa-rum-pum-pum-pum");
- the Twelve Days;
- Latin, German, French, Spanish and Hawaiian carol phrases;
- archaic hymn vocabulary;
- lyric elisions ("ev'rywhere", "mem'ries", "singin'").

Common English words need no entry, because wordfreq already rates them
higher than the list would. Each entry is also matched without its hyphens,
so "sleigh-bells" covers "sleighbells". The list is used twice:

- passed to Tesseract (`--user-words`), through a temporary copy holding
  each entry in lowercase and capitalized. Tesseract matches case-sensitively
  and lyric lines start with a capital, so the lowercase list alone changed
  nothing. On page 47 the list turns "Yulo-tide", "Sleigh-belis" and
  "Snow-" "flakes" into "Yule-tide", "Sleigh-bells" and "Snow-flakes";
- counted as a word at Zipf 4 or its wordfreq frequency, whichever is
  higher.

The list cannot fix an e/o confusion between two real words: "where" read
as "whore" survives it, because "whore" is in Tesseract's own dictionary.
The group vote below handles those.

**Auditing the list.** Raising an entry's score matters only against a word
one confusable letter away. `python check_lyric_words.py` lists every entry
the list raises that has a common neighbor. It marks a flip wherever the
list would change a decision: the neighbor wins without the list and loses
with it. "nigh" against "high", "parson" against "person" and "apace"
against "space" were flips and are not in the list. The script exits
nonzero on any flip or duplicate, and a unit test runs it. Run it after
adding words.

Each word is weighed against English word frequencies from `wordfreq`, on
its Zipf scale (log10 occurrences per billion words). The candidate readings
are the word as read plus every string within two confusable substitutions
("e" for "o", "l" for "i", and so on). Each reading scores its frequency
minus 2 per substitution, so "yoar" settles as "year" (6.0 − 2 against 0),
and "whore" no longer stands against "where" (6.0 − 2 against 3.9, too close
to call).

A mark's letter is **confirmed** when all of these hold:

- the winning reading keeps OCR's own letter there;
- it beats every reading with a different letter there by 2 (100× in
  frequency);
- OCR read the letter with confidence of at least 85, and the word at
  least 80.

Only confirmed letters are used. Marks with different confirmed letters
never merge. A group holding two confirmed letters keeps the majority (or
nothing, on a tie), and the rest stay as scanned. Marks with the same
confirmed letter are matched with looser shape tolerances. The frequencies
never pick a letter for the output and never change a mark.

Results on pages 46 and 47, every decision checked against the page:

- 31 looser merges, all correct;
- one group of four "v"s dropped, because OCR confidently read one of them
  as "y". Those marks stay as scanned.

Unconfirmed labels, including corrections such as "yoar" to "year", made 20
vetoes and pulls in an earlier version. Every one was against a correct
group. On this typewriter face OCR reads "e" as "o" ("been" as "boon", a
real word) more often than the gray shape tests confuse the two, so those
labels are not used.

The guard changes little on this book: about 5 more marks replaced on page
46 and 5 fewer on page 47, out of about 1,100 candidates. It is insurance
for scans where shapes alone are less reliable. Tesseract adds 5 to 10 s
per page.

### Retyped lyrics (`retype.py`, step `retype`)

A blurred typewriter "e" and "o" differ only by the bar of the "e", and no
averaging brings it back. This step sets lyric words again as vector text in
Nimbus Mono PS Bold, URW's free Courier, in place of the scanned marks. The
font file is embedded in the output. The PDF's built-in Courier is never
embedded, and viewers substitute their own font for it: the same file showed
Courier in a phone's PDF reader and an unrelated monospace in another app.
The font is looked up in the Fedora and Debian font directories (Liberation
Mono Bold as a fallback); `PAGE_OPTIMIZER_LYRIC_FONT=/path/to/font` overrides
it. With no font file found, the built-in Courier is used. The retyped words are real text, so they can also be
searched and copied.

The letter decision is the whole risk, so it is made per shape group, not
per mark. Symbol averaging has already grouped the marks by shape, and on
the sample the shape tests were right in every disputed case. Each group
takes the one letter that makes all of its words, together, most likely
English. A word's score is its wordfreq frequency, minus 2 for each mark
OCR read differently. OCR read "the / here / been" as "the / horo / boon";
the "e" group settles "e", and all three print correctly. Marks in no group
are decided the same way from their one word.

A word is retyped only if all of these hold:

- it sits in the lyric band under a staff, with its center outside the
  chord-symbol zone;
- every letter maps to exactly one mark (touching letters may share one);
- every letter wins by a factor of 10 per word;
- the result is a word, or two common words OCR ran together ("lots of").
  Words of three letters or fewer must be common ("ey" is not);
- every mark has the height its letter has at lyric size. A tall "x" is a
  misread "k" ("flaxes" for "flakes"), and the copyright line is too small;
- each segment between hyphens needs a horizontal stretch of 0.7 to 1.3 to
  span its scanned letters. Outside that, the mapping is wrong.

A word whose letters sit more than a letter height apart vertically spans
two lines (OCR joining two verse lines) and is not retyped.

Anything else stays as scanned, whole. Punctuation and hyphens stay as
scanned. A capital inside a word is printed lowercase unless the word is in capitals
("dresseQ" with the Q settled as "d" prints "dressed"). A letter OCR reports
as a capital is also printed lowercase when its
mark is only x-height tall, since every capital is taller ("that We",
"Sleigh", "Man-y" in the scan are "that we", "sleigh", "man-y"). Height never
turns a letter into a capital. Two words OCR ran together are set as two
strings, so the space between them survives.

Lyric contractions are supported. A word with an apostrophe inside it also
scores as its full form, with the apostrophe replaced by each of e, o, i, a,
u, er or en, or a final "in'" given its "g" back. "ev'rybody" scores as
"everybody", "fav'rite" as "favorite", "mem'ries" as "memories", "pow'r" as
"power", "comin'" as "coming", minus 0.5 so a reading without an apostrophe
wins a tie. wordfreq already knows the common poetic forms ("o'er", "'tis",
"ne'er"). Words without an apostrophe are unaffected.

Two more OCR slips are repaired before decoding, using the typewriter's
letter pitch (the median spacing of neighboring letters):

- a blob of touching letters holds as many letters as its width fits. An
  unmapped letter overlapping a blob with room joins it ("mem" as one blob);
  extra claims are dropped, least confident first ("Ev-'ry" read as
  "Ev'xry");
- an OCR letter with only hyphen-height marks under it, or lying only over
  marks already full, is dropped as an invented letter;
- an OCR letter box whose center falls on blank paper (the box swallowed a
  hyphen or a gap, as the "t" of "Chest-") takes the one letter-height mark
  lying mostly inside it.

A dropped letter's mark is not erased, so it stays as scanned.

On the sample, 99 of 119 lyric words were retyped on page 46 and 65 of 73
on page 47. Every retyped word was checked against the scan, and all were
correct. On page 46 most of the words left as scanned are the copyright
line, which is meant to stay scanned. The lyric words left as scanned are
OCR misreads the checks catch:

- "Ev-'ry-bod-y" (an invented "x");
- "toys and good-ies on", read run together;
- "Al-tho'";
- "air", "year" and "beau-ty" on page 47.

### Vector tracing (`vectorize.py`, `--vectorize`, on by default)

The final 1-bit page is traced to filled outlines with potrace, which gives
smooth curves at any print resolution. The page is cut only at fully blank
rows and the strips are traced in parallel. File size grows from about
160 KiB to about 630 KiB per page.

## Tests

```bash
python -m unittest -v test_page_optimizer test_synthetic_scan
```

The suite builds synthetic PDFs that cover each source path: a scan placed
with a stretch, a vector page, a vector page with `/Rotate 90`, a rotated
mixed page, and multi-page selection. It renders each output independently
and checks four things:

- the content lands inside the margins and fills the sheet;
- it keeps the source's displayed orientation and shape;
- vector pages stay vector;
- line art comes out 1-bit.

Further tests cover the page-spec parser, units, layout, the classifier, a
faint thin line surviving 1-bit output, and a blurred counter staying open.

The enhancement tests use a synthetic score: three sloped staves, barlines,
notes, and one stem running the full staff height with its notehead at the
bottom. They check:

- staff positions and slope;
- noteheads surviving line removal;
- barlines found, with the tall stem not taken for one;
- "e", "c", "7", "9" and "o" never grouped with each other;
- identical noisy copies grouped together;
- symbol replacements never adding ink far from the original;
- traced output matching the bitmap, with holes intact;
- tracing strips cut only at blank rows;
- an end-to-end run with every option turned on.

`test_synthetic_scan.py` covers the scan model (point spread moments, halo
conserving ink, tone curve, profile round trip, layout and display box),
measurement (edge width recovering a known blur, isolated marks),
`retext` (text deleted by font only, placement), and `seams.py` on a
two-staff test page: barlines found, staff lines and beams classed as
stretchable and stems as rigid, no seam crossing a rigid mark, a pair
separated with staff length kept, staff lines and beams unbroken after
rebuilding, and a moved measure landing on the next staff with both staves
at their length. The suite is 70 tests, one of them slow and skipped by
default.

## Validation on a real book

On 2026-12-05 the script was validated on PDF pages 46 and 47 of a scanned
lead-sheet book, a calibre-made PDF with one 1275x1651 JPEG per page, at all
four target sizes. The content filled the printable height on letter (1.31x
enlargement) and A4 (1.40x). On half-letter and A5 the content was reduced
slightly (0.92 to 0.98x) to fill the sheet width. Staves were continuous,
lyrics stayed legible, and the light smudges on page 47 were removed.

## Synthetic test scans: a forward model of the scanner

A second pipeline makes test input with a known answer: clean public-domain
lead sheets rewritten as typed ones and degraded into simulated scans by a
model of the scanner, with the model's parameters fitted to real scans. It
does not import or change the reconstruction pipeline.

Two reasons for it:

- **Experiments without copyright limits.** The only scans worth testing on
  are of copyrighted books, which cannot be shown or shared. A synthetic page
  from a public-domain source can be published at every stage, compared word
  for word with the page it came from, and degraded in new ways on purpose:
  more blur, a different tone curve, skew, bleed-through, a curved page.
- **The degradation side is the more interesting problem.** Fitting a
  forward model to a scanner uses image science (edge, line and point spread
  functions read from incidental features of the music), computer vision
  (finding where an engraving can be respaced without cutting a symbol), and
  optimization (isotonic regression, a quadratic and a linear program per
  staff, and a simulation fit by Nelder-Mead). The enhancement pipeline uses
  less of each.

| Module | Does |
|---|---|
| `retext.py` | Rewrites a typeset lead sheet as a typed and hand-lettered one |
| `seams.py` | Respaces the engraving so typed lyrics fit under their notes, moving a measure to the next staff where needed |
| `scanmodel.py` | The scan model: layout, point spread, sampling, noise, tone curve, dust, JPEG, display box |
| `scanmeasure.py` | Measures a scan: spread profiles, tone, noise, dust, layout, JPEG table |
| `synthetic_scan.py` | Command line: `retext`, `degrade`, `examples`, `measure`, `calibrate`, `check` |
| `scan_profiles/*.json` | Calibrated parameters, with the reference's measurements kept for `check` |
| `docs/make_figures.py` | Rebuilds every figure in this README from the anthology alone |

### Source pages

The test songs come from *The Public Domain Song Anthology* (David Berger
and Chuck Israels, Aperio Press 2020, https://doi.org/10.32881/book2). The
book states that its original songs are free of copyright in the United
States and dedicates its new material to the public domain under CC0 1.0. It
is a free download at the DOI and on IMSLP, and it is not in this
repository. The examples use Jingle Bells (1857) and Alexander's Ragtime
Band (1911), anthology PDF pages 189 and 28.

### Rewriting the pages as a typed lead sheet (`retext.py`)

The anthology is engraved, with lyrics in a proportional serif.
page-optimizer is built for typed lyrics and hand-lettered chords, and
`retype` assumes a monospace face. On the engraved pages it set 1 of 55
words in type on Jingle Bells and 24 of 110 on Alexander's Ragtime Band, and
printed "plea" for "play". `retext` rewrites the input into the kind of page
the pipeline is for, rather than widening the pipeline:

- **Lyric and chord text is deleted from the content stream**, by font. Only
  the text-showing operators of the lyric and chord fonts go. Redaction would
  also remove noteheads, because the music font's glyph boxes reach down into
  the lyric line.
- **Lyrics are typed in Courier 10 Pitch** at the reference's typewriter
  pitch, one key at a time, each syllable centered where the engraved
  syllable was (trailing punctuation excluded). `--pitch-px 11.5` is the
  fake book's measured pitch in scan pixels; the profile's layout scale turns
  it into a type size on the clean page, 9.22 pt for both songs.
- **Every letter in a row shares one baseline.** Each key gets a small
  horizontal position error (0.05 pt) but no vertical one: a per-key vertical
  error, rasterized, puts neighboring letters on different pixel rows and
  reads as a wavy line.
- **Letter weight is fitted to the reference.** Each key is drawn with a
  signed outline stroke, black to thicken and white to thin, of
  `STRIKE` = -0.055 pt with 0.05 pt of key-to-key variation. Courier's
  horizontal strokes are heavier relative to its verticals than the
  typewriter's, so no uniform stroke matches both; this value splits the
  difference (table under [The included profile](#the-included-profile)).
- **Chord symbols are rewritten in MuseJazz Text**, left-aligned where they
  stood, with extensions small and raised, and a little tilt and size
  variation.

### Respacing the engraving (`seams.py`)

Typed lyrics at the fake book's pitch are wider than the engraved ones.
Placed on the engraved spacing, the least-squares placement moves syllables
up to 34 pt from their notes on Alexander's Ragtime Band. `seams.py` makes room the way an arranger retyping the
sheet would, by spreading the notes, using a kind of inverse seam carving on
the vector page.

![Alexander's Ragtime Band, engraved and respaced](docs/images/respace.png)

1. **Seams.** In each staff's band (from halfway to the staff above to
   halfway to the one below), a seam is a vertical gap that no rigid mark
   crosses. Rigid marks are noteheads, stems, ledger lines, accidentals,
   rests, clefs, ties, slurs, barlines and all remaining text, each padded
   0.6 pt. Staff lines, extender lines and beams are stretchable. Beams in
   the anthology are filled rectangles, and treating them as rigid blocked
   nearly every seam.
2. **Constraints.** Each pair of neighboring syllables needs its letters
   plus a word space (or a short hyphen) between their centers, at the type
   pitch; each pair of chord symbols on a row needs its width plus 1.5 pt.
   A point's new position is linear in the seam widths, so each pair is one
   linear inequality.
3. **Solve.** Per staff, a quadratic program minimizes the sum of squared
   width changes subject to every pair constraint and a fixed staff length.
   A seam can grow by up to 60 pt and can shrink to 40% of its width, so
   spacing compresses in proportion rather than closing up.
4. **Reflow.** A linear program gives the least total width a staff needs.
   When that exceeds its length, its last measure moves to the start of the
   next staff, after that staff's clef and key signature, and the check
   repeats down the page. Alexander's Ragtime Band moves one measure;
   Jingle Bells moves none. Chords and syllables that start left of a
   staff's first note move with that note.
5. **Rebuild.** The page is redrawn from vertical slices of the original,
   each shifted (and for a moved measure, lowered by one staff) without
   being redrawn. Staff lines, extender lines and beams are drawn across each
   seam's new width; between measures from different staves only the staff
   lines are.

Growing the staves instead of reflowing does not work with a pitch target:
the scan model scales every page to the reference's staff length, so a
longer staff gets smaller type, which needs more room again.

| | Jingle Bells | Alexander's Ragtime Band |
|---|---|---|
| Type size | 9.22 pt | 9.22 pt |
| Seams | 132 | 168 |
| Measures moved to the next staff | 0 | 1 |
| Syllables under a notehead | 82 | 113 |
| Median offset from the notehead, engraved and typed | 0.79 and 0.79 pt | 0.81 and 0.81 pt |
| Largest offset, engraved and typed | 0.99 and 0.99 pt | 2.26 and 3.81 pt |

The one large offset is "Al-ex", whose syllables have a sharp between them
and so no seam; ordinary placement moves them up to 3.0 pt.

### The scan model

The stages run in this order, and each is a field in the profile:

1. **Layout.** The page is scaled so its staves are as long as the
   reference's (or its staff space matches), then placed so the staves are
   centered where the reference's are and the ink starts the same distance
   from the top.
2. **Rendering.** The page is rendered as ink coverage at 4x the scan
   resolution.
3. **Dust.** A few dark spots are added before the blur.
4. **Point spread.** An elliptical Gaussian core (sigma_y, sigma_x) plus a
   fraction of a wide round Gaussian halo for scanner flare.
5. **Sampling.** Box reduction to the scan resolution.
6. **Sensor noise.** Added before the tone curve, so it clips on paper as in
   a real scan.
7. **Tone curve.** Coverage below t0 is paper and coverage above t1 is full
   ink, with a linear ramp between.
8. **JPEG.** The reference's own luminance quantization table is used when
   it has one.
9. **Display.** The JPEG is placed in the reference's display box on a PDF
   page. A scan shown inside margins, or at a different aspect, is part of
   the input the pipeline sees.

![A clean page laid out on the sheet, and its simulated scan](docs/images/scan_model.png)

### Measuring a scan

`scanmeasure.py` reads the blur from the music, which every lead sheet
supplies. Edge spread functions come from the edges of solid strokes 4 to
8 px thick, measured separately along y (beams, horizontal strokes) and x
(vertical strokes). Each edge must be straight and square to the axis, with
paper 3 to 6 px beyond it. Each profile is aligned on its own 50% crossing
and averaged on a 0.1 px grid, which recovers sub-pixel shape from
differently phased samples. The edge transition does not depend on how thick
the stroke was, so it measures the scanner; the plateau inside the stroke
does depend on thickness.

Staff lines give a line spread profile along y, from columns where only the
line crosses a window of half a staff space. That profile also depends on the
engraved line width. Stems and barlines give one along x, which is reported
but not fitted, because their width is the engraver's.

It also reports solid ink and paper gray, noise, isolated marks by size, and
staff geometry. From the PDF it reads the display box and the JPEG table. The
scan resolution comes from `--scan-ppi`, or else from assuming the scan
covers a sheet the size of the PDF page. The image's own density tag is not
used: the reference book's says 100 ppi, which would make its pages 12.75 in
wide.

### Calibrating to a new reference

```bash
python synthetic_scan.py retext anthology.pdf -p 189,28 --pitch-px 11.5 -o clean.pdf
python synthetic_scan.py measure my_scans.pdf -p 3,7,12
python synthetic_scan.py calibrate my_scans.pdf -p 3,7,12 --clean clean.pdf \
    -o scan_profiles/my_scans.json
python synthetic_scan.py degrade clean.pdf --profile scan_profiles/my_scans.json -o scan.pdf
python synthetic_scan.py check scan.pdf --profile scan_profiles/my_scans.json --plot check.png
```

`calibrate` takes layout, resolution, display box, JPEG table and noise
directly from the measurement. It sets the dust count from isolated marks
under 10 px; larger isolated marks are mostly punctuation and dots, so they
are not counted as dust. It then fits the point spread and the tone curve
(sigma_y, sigma_x, halo fraction and width, t0, t1, ink gray) by simulation.

Each trial degrades two strips of every clean page and measures them with
the same code. Nelder-Mead minimizes the RMS gray difference from the
reference's profiles: x and y edge spread at full weight, staff-line spread
at half weight. The reference pages should be music, with staves, beams and
lettering, for these measurements to find enough edges. On four reference
pages, 120 trials took 11 minutes.

`check` measures a simulated scan and prints it beside the reference's
numbers, which the profile stores, along with the RMS difference of each
profile. `--plot` also draws the profiles; it needs matplotlib, which is not
in `environment.yaml` (`pip install matplotlib`).

`retext --pitch-px` takes the reference's lyric pitch, which `measure` does
not read; the fake book's 11.5 px is the median spacing of neighboring
typed letters (interquartile range 11.5 to 12.0 px, 481 pairs). `STRIKE` in
`retext.py` is set by comparing dark-run lengths inside lyric words, read
the same way from OCR word boxes in both scans.

`test_synthetic_scan.py` checks that measurement recovers a known blur along
x and y separately. With `PAGE_OPTIMIZER_SLOW=1` it also runs a round trip:
a reference made with sigma_y 1.3 and sigma_x 0.9, fitted from a start of
1.0 and 1.0, comes back within 0.2 px.

### The included profile

`scan_profiles/fakebook_150ppi.json` is calibrated to four pages (PDF pages
46, 47, 128 and 218) of a scanned commercial Christmas fake book. The book
is not distributed, and the file holds only measurements. The fit used 6,772
edges across y, 5,630 across x, and 117,124 staff-line columns.

Fitted: core sigma 1.39 px along y and 1.56 px along x, a halo of 4.1% of
the ink with sigma 2.49 px, t0 0.015, t1 0.480, solid ink gray 22.9, noise
5.7 gray, 0 to 3 dust spots per page.

![Edge and line spread profiles, reference and synthetic](docs/images/calibration.png)

| | Fake book, 4 pages | Synthetic, 2 pages |
|---|---|---|
| Staff length | 6.94 in | 6.94 in |
| Staff space | 10.22 px | 9.07 px |
| Edge, 10 to 90%, across y | 2.53 px | 2.60 px |
| Edge, 10 to 90%, across x | 2.68 px | 2.70 px |
| Staff line, darkest gray | 158 | 155 |
| Staff line, full width at half depth | 3.03 px | 3.25 px |
| Solid ink gray | 13 | 24 |
| Noise on paper, gray | 5.7 | 4.1 |
| Isolated marks under 10 px, per page | 0.5 | 2.0 |
| Isolated marks of 10 to 30 px, per page | 11.2 | 11.0 |
| Lyric pitch | 11.5 px | 11.48 px (by construction) |
| Lyric dark run, mean, across x | 4.21 px | 4.14 px |
| Lyric dark run, mean, across y | 4.25 px | 4.56 px |
| Lyric ink per row per letter | 3.70 px | 3.70 px |

The edge transitions agree to within 0.08 px. The profiles part more than
1.5 px inside a stroke (RMS difference 8.3 gray across y and 9.1 across x),
where the result depends on how thick the strokes were drawn, which is
content rather than blur. The staff space differs because the layout
matches staff length, and the anthology's staff space is smaller relative
to its staff length than the fake book's.

### Figures

`docs/make_figures.py anthology.pdf --work DIR` rebuilds every figure in
this README: it runs `synthetic_scan.py examples`, the `lyrics-retype`
pipeline (and `--stages`) on both scans, and `check --plot`, then crops and
labels. It reads no other book. Both pipelines are deterministic for a given
seed, so the counts above repeat.

## License

Copyright (C) 2026 Donald Natale.

page-optimizer is free software under the GNU Affero General Public License,
version 3 or (at your option) any later version. The full text is in
[`LICENSE`](LICENSE). It comes with no warranty.

AGPL-3.0 is the license the dependencies leave room for. PyMuPDF is
available under AGPL-3.0 (or Artifex's commercial license), and potracer
under GPL-2.0-or-later. A program built on both and distributed is covered
by the AGPL in any case, so the project states it directly.

Not covered by this license, and not part of the repository:

- **The wordfreq word-frequency data** is CC-BY-SA 4.0 (the package's code is
  Apache-2.0). It is installed from PyPI and read locally.
- **Tesseract** (Apache-2.0) and the **Nimbus Mono PS** font (AGPL with a
  font-embedding exception) are system packages. The font is embedded in
  output PDFs under that exception.
- **Courier 10 Pitch** (Bitstream's free release, in Fedora's
  `xorg-x11-fonts-Type1`) and **MuseJazz Text** (SIL OFL 1.1, Fedora's
  `musejazz-text-fonts`) are system fonts used by `retext` and embedded in
  its output. `./install_deps.sh --synthetic` installs them on Fedora.
- **The Public Domain Song Anthology** is CC0 and is downloaded separately.
- **Scanned books, and every PDF made from one.** `.gitignore` excludes
  `*.pdf`. The validation book is a copyrighted publication, and its pages
  remain copyrighted after processing.
