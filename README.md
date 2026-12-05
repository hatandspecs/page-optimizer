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
python -m unittest -v test_page_optimizer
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

## Validation on a real book

On 2026-12-05 the script was validated on PDF pages 46 and 47 of a scanned
lead-sheet book, a calibre-made PDF with one 1275x1651 JPEG per page, at all
four target sizes. The content filled the printable height on letter (1.31x
enlargement) and A4 (1.40x). On half-letter and A5 the content was reduced
slightly (0.92 to 0.98x) to fill the sheet width. Staves were continuous,
lyrics stayed legible, and the light smudges on page 47 were removed.
