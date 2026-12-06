# AGENTS.md — page-optimizer

`page_optimizer.py` crops, scales and resamples selected PDF pages to fill a
target sheet (letter, A4, half-letter, A5, custom) inside printer-safe
margins, and writes a new PDF. Music-aware modules beside it: `staff.py`
(staff/barline redraw), `symbols.py` (repeated-symbol averaging),
`lexicon.py` (OCR and word-frequency guard), `retype.py` (lyrics in clean
type), `vectorize.py` (potrace outlines). Processing is chosen with
`--preset lead-sheet|lyrics|lyrics-retype` (default `lead-sheet`) or a custom
`--steps` list; `--vectorize` is on by default (`--no-vectorize`). Tests in
`test_page_optimizer.py`. Intended use: the user's own purchased or scanned
Real Books and similar lead sheets.

A separate pipeline, `synthetic_scan.py`, makes test input with known
content: `retext.py` retypes public-domain engraved lead sheets as typed and
hand-lettered ones, `scanmodel.py` degrades them into simulated scans, and
`scanmeasure.py` plus `calibrate` fit the model to real scans
(`scan_profiles/*.json`). It does not touch the reconstruction pipeline.
Tests in `test_synthetic_scan.py`.

## Start here

| Read | For |
|---|---|
| `README.md` | Usage, every option, how each pipeline stage works |
| `page_optimizer.py` module docstring | The pipeline in five steps, plus the music modules |
| `staff.py`, `symbols.py`, `vectorize.py` docstrings | Each method and its safeguards |
| `test_page_optimizer.py` | What is verified, on synthetic PDFs |
| README "Synthetic test scans" | The scan model, measurement, calibration, the included profile |
| `scanmodel.py`, `scanmeasure.py`, `retext.py` docstrings | Each stage of the synthetic pipeline |

## Environment

`conda env create -f environment.yaml` gives the `page-optimizer` env
(PyMuPDF, Pillow, numpy, scipy, and potracer from pip). Run the tests with
`python -m unittest -v test_page_optimizer` — stdlib unittest, no pytest in
the env on purpose.

**The `lexicon` step (presets `lyrics` and `lyrics-retype`) needs
Tesseract**, installed by `./install_deps.sh` (`dnf`, needs sudo, so it is
the user's to run), and `wordfreq` (pip, in environment.yaml; data CC-BY-SA
4.0, used locally). On 2026-12-05 only `tesseract-langpack-eng` and
`tesseract-libs` were installed, without the `tesseract` program package;
the language pack does not pull the program in, which is why the script
names both. Development used a scratch conda prefix with conda-forge
`tesseract` 5.5.5, through `PAGE_OPTIMIZER_TESSERACT=/path/to/tesseract`. SCOWL was tried first and
replaced by wordfreq: frequencies settle the readings that a yes/no word
list cannot ("whore" against "where").

**The `potrace` command is not on conda-forge** and is not installed on this
machine (2026-12-05). `vectorize.py` uses it if on PATH (`sudo dnf install
potrace` — the user's call), else pure-Python potracer: ~56 s per letter page
single-process, 15-25 s with the blank-row strip parallelism on 4 cores. The
CLI code path (`_trace_cli`) has never been run.

## Things that cost a lot to rediscover

- **Validation sample:** PDF pages 46-47 of
  `~/Downloads/the-real-christmas-book-2nd-edition-bb-edition.pdf` (a
  copyrighted book; never commit it or outputs from it). Calibre-made, one
  1275x1651 JPEG per page, displayed in a 468x648 pt box, so the PDF shows
  every scan **squeezed 6.5% horizontally**. Image mode uses native pixels
  and undoes that; `--source render` reproduces the squeeze.
- **Ink level must come from the dark pixels only** (`paper_and_ink`). A
  whole-page percentile lands on paper for sparse pages and detection then
  falls back to the full page. The dense scans hid this; a synthetic vector
  page exposed it.
- **Midtones do not mean "photo".** These scans have wide soft stroke edges
  (7% of pixels midtone, not adjacent to solid ink). The classifier tests for
  midtones inside thick regions (erosion by 0.03 in): 0.05% of page on the
  scans vs 43% for a photo, cutoff 2%.
- **Thin-stroke restoration is required, and must be an unsharp mask, not a
  top-hat.** Without it, 1-bit output dashes the staff lines on both pages
  (staff peaks ~136-182 gray). A black top-hat fixed the staves but filled
  typewriter-lyric counters ('e', 'a') and doubled lyric ink. Unsharp at
  sigma 0.008 in darkens valleys and lightens counters. Defaults tuned on the
  sample: `--threshold 0.6 --stroke-boost 3.0`; 0.65/2.0 was visibly too heavy.
- **`show_pdf_page` ignores the source page's `/Rotate`.** Pass the clip in
  unrotated coordinates (`clip * page.derotation_matrix`) **and**
  `rotate=-page.rotation`. Verified 100% pixel agreement against the
  displayed page; the test `test_rotated_vector_page` guards it.
- **`pymupdf.Rect + Point` raises** "bad seq len"; add a 4-tuple.
- **PyMuPDF `insert_image` keeps a 1-bit PNG at 1 bpc** (Flate), so 1-bit
  pages are 100-230 KiB at 600 dpi. Pillow's own PDF writer would encode `L`
  as JPEG, which rings on line art; don't route gray line art through it.
- `--mode gray` output is lossless PNG, ~3-4 MiB per page at 600 dpi.

Music modules (all found on 2026-12-05):

- **Staff detection runs on the cleaned source image, removal on the output
  bitmap.** Per-staff slope, not per-page: the sample scan is warped, slopes
  -0.0034 to +0.0027. Redrawn lines are vector strips drawn *on top of* the
  bitmap (a 1-bit image paints its white pixels, so lines underneath would
  vanish).
- **A stem spanning the whole staff looks like a barline.** The 12% "busy
  beside it" test missed a notehead on the bottom line; `_head_at_end` looks
  in boxes beside each end. Cost: real barlines with a note close beside
  them stay as scanned (58 of ~80 redrawn on the sample).
- **Symbol averaging reproduced the Xerox fault before the gray test.** Blurred
  typewriter 'e', 's', 'a' have filled counters and their 1-bit shapes match;
  's' landed in 'e' and 'a' clusters. The gray patches separate them (wrong:
  ncc <= 0.745, >= 19 px solid diff; right: >= 0.758, <= 7 px); cutoffs 0.80
  and 3 px. Inspect purity with a contact sheet of cluster members, one row
  per cluster, *gray* patches; 1-bit thumbnails hide exactly this error.
- **Symbol tolerances are in output pixels, so they depend on scale.** At
  half-letter (2.83 output px per scan px, against 4 at letter) "s", "a" and
  "e" mixed again. For 1-bit output on smaller paper, `process_raster` builds
  the bitmap at `SYMBOL_SCALE` = 4 px per scan px and embeds it at a higher
  dpi (~850 at half-letter), so there is no shrinking step. Larger paper
  matches symbols at 4 and resamples up (`staff.rescale` maps the staff
  geometry). `draw_on_page` must get `ro.size`, not the requested size.
  Barlines on p46 at half-letter: 31, against 33 at the native scale; the two
  dropped stay as scanned.
- **Copyright lines are below the 0.035 in symbol minimum** and come out rough
  at 1-bit. Lyrics and copyright text matter most to the user; chord symbols
  already read fine.
- **Only confirmed OCR labels are used** (`lexicon.py`). OCR reads this
  book's typewriter "e" as "o" ("boon" for "been", "yoar", "thoir"), and as
  noteheads inside staves. Unconfirmed labels, corrections and trigram
  plausibility were all tried. Every veto or pull they made on p46-47 (more
  than 20) was against a correct group, so they are computed but not used.
  OCR words that overlap a staff are dropped (`off_staff`).
- **Even confirmed labels are occasionally wrong**: on p47 one "v" was
  confirmed as "y", and the tie dropped a group of four "v"s. The 31 looser
  merges on p46-47 were all checked correct. The shape matcher was right in
  every disputed case (about 30). Do not present the guard as an improvement
  on this book; it is insurance.
- **Review guard decisions with context crops, not tallies.** `Cluster.loose`,
  `.pulled` and `.vetoed` record every decision. Crop each mark with five
  letter widths of page around it to read the word.
- **Retype decides letters per shape group** (`retype.py`), scored by
  wordfreq over all of the group's words. Single OCR reads are not good
  enough (e/o). Its safety checks each caught a real failure on p46-47:
  - the size check caught a "k" read as "x";
  - the stretch check caught bad mappings;
  - letter mapping is restricted to the word's line height, after an OCR box
    brushing a beamed note group got the whole group erased, along with
    chord fragments.
  The chord zone is tested at the word's center, because lyric descenders
  dip into it. Height may only lower OCR's case, never raise it. Letting
  height raise it turned a misread "x" into "X" and let "flaxes" through.
- **Lyric contractions score as their full word** (`Lexicon.freq`,
  `_expansions`). "Phantom" letters are judged by mark *height*, not area. An
  area cap once made a three-letter blob ("bod") look inkless, and real
  letters were dropped. Blob capacity comes from `_letter_pitch`.
- **Lyric bands are read twice** (`lexicon.ocr_words`). A whole-page
  `--psm 11` read made every lyric miss on p46-47: "ChristSnow" across two
  verse lines, "ways,rymasyou", "Eski" + "OS". Each band under a staff
  (`lyric_bands`) is then read again with `--psm 6` and replaces the page
  words there. `--psm 7` returns nothing on a two-verse band. This took
  retype from 93/113 to 99/119 (p46) and 57/71 to 65/73 (p47).
- **`lyric_words.txt` fixes vocabulary, not e/o.** Through `--user-words`
  it turned "Sleigh-boellis" into "Sleigh-bells", but "where" in the list
  still read "whore", because Tesseract's own dictionary has "whore". The
  group vote fixes e/o. The list also floors wordfreq at Zipf 4.
- **Tesseract user words are case-sensitive.** The lowercase list had no
  effect at all: a with/without comparison of every word on p46-47 matched
  exactly. `tesseract_user_words` writes a temporary copy with each entry
  capitalized too, and p47 then gained "Yule-tide", "Sleigh-bells" and
  "Snow-flakes". Compare with and without, word for word, after any change
  to how the list reaches Tesseract.
- **`check_lyric_words.py` must stay clean** (a unit test runs it). It
  flags flips: entries the Zipf-4 floor lets beat a common word one
  confusable letter away ("nigh" against "high"). Fourteen were removed from
  the first draft of 1,400.
- **Retyped lyrics embed Nimbus Mono PS Bold** (`retype.font_file`). The
  base-14 Courier ("cobo") is never embedded, and viewers substitute for
  it: the Claude app drew an unrelated monospace where the phone's reader
  drew Courier. Only the "stage i of n" labels still use base-14 Helvetica.
  `PAGE_OPTIMIZER_LYRIC_FONT` overrides the font.
- **A capital inside a lowercase word is lowercased before decoding**
  ("dresseQ" settled to "dresseD" otherwise). A word whose letters sit
  more than a letter height apart is rejected as spanning two lines.
- **Check retype results by eye, not by the summary.** Every one of these
  failures passed the counts: wrong case, collapsed spaces, an erased beam
  group. Render the lyric lines at about 250 dpi and read them.
- **The symbol chord zone also excludes lyric letters with descenders**
  (any-overlap test in `symbols.find_clusters`). Those marks are never
  averaged and reach retype as singletons. Not yet changed.
- **Running the full test suite and a pipeline run back to back on this 7 GB
  machine got killed (exit 137).** Run them separately.
- **Punctuation is excluded from averaging** (height < 0.035 in): periods,
  commas and apostrophes mixed in clusters.
- **The chord zone must reach 5.5 staff spaces above the top line** and use
  any-overlap, not center-in-zone; at 3.8 spaces chord symbols straddled its
  edge. It is capped 3.2 spaces under the previous staff so lyrics are not in it.
- **Averaging gains are modest on a 150 dpi source**: cleaner outlines, some
  counters partly reopen. Median of blurry copies is still blurry; the win is
  lower noise, spent on a mild unsharp (k 1.5) of the prototype.
- **potracer traces `False` pixels as the shape** — pass `~ink`. Coordinates
  are image (y down). Outlines and holes alternate: fill even-odd.
- **Pillow rounds line endpoints to whole pixels**, so a synthetic staff with
  a 1.96 px rise draws flat. The test fixture uses a whole-pixel rise.

### Synthetic scans

- **Source: The Public Domain Song Anthology** (Berger and Israels, Aperio
  2020, CC0 1.0, https://doi.org/10.32881/book2), at
  `~/Downloads/IMSLP726114_-_The_Public_Domain_Song_Anthology_Berger_David_-_Complete_Book.pdf`.
  PDF page = song page + 20. The examples are PDF 189 (Jingle Bells) and
  28 (Alexander's Ragtime Band). Lyrics are `PlantinMTStd-Regular`, chords
  `OpusChordsStd` (two rows, 10.2 pt jazz and 11.9 pt simple, both kept),
  noteheads `OpusStd` (glyphs œ ˙ w). Chord glyph codes: `¨` flat after the
  root, `€` flat in an extension, `‹` minor, `º` diminished.
- **Redaction removes noteheads.** The music font's glyph boxes reach
  into the lyric and chord lines, so any redaction rectangle there takes
  19 to 27 noteheads per page. `retext.strip_text` deletes only the
  text-showing operators of the named fonts, through a content-stream
  tokenizer (`_content_ops`); `retext_page` raises if any other span is
  lost. An earlier line-based filter worked on the anthology only because
  it puts one operator per line.
- **Retype failed on the anthology's proportional lyrics** ("now" for
  "snow", "te" for "the"), which is why `retext` exists: the pipeline is
  built for monospace typed lyrics, and the test input is made to match
  rather than the pipeline made to handle more varied input. That was the
  user's call (2026-12-05).
- **The reference book's JPEG density tag says 100 ppi**, which would make
  its pages 12.75 in wide. `scanmeasure.reference_page` ignores it and
  assumes the scan covers a sheet the size of the PDF page (150 ppi there).
- **The reference PDF shows each scan inside a 72-540 x 72-720 pt box**
  on a letter page, which gives the wide margins and the 6.5% squeeze. The
  synthetic pages copy it (`Layout.display_box_pt`), so page-optimizer
  meets them exactly as it meets the book. Staves span 103 to 487 pt on
  both.
- **Edge spread needs paper 3 to 6 px beyond the crossing**, not 1 to 4:
  at sigma 1.4 px the nearer window is still at 233 gray and every edge is
  rejected (caught by `test_edge_width_recovers_blur`).
- **Dust: the reference has essentially no isolated marks under 10 px**
  (0 to 2 per page); its 6 to 18 marks of 10 to 30 px are punctuation and
  dots. The first synthetic pages had about 15 tiny specks each and read as
  overdone to the user.
- **Calibration takes 30 to 60 minutes** (Nelder-Mead, about 120 trials,
  each degrading and measuring four strips). The round-trip test takes
  about 4 minutes and runs only with `PAGE_OPTIMIZER_SLOW=1`.
- **Profiles hold measurements only**, never image content from the
  reference, so they can be committed. `fakebook_150ppi.json` does not
  name the publisher; the user does not want it named in the article.

## Where it stands (2026-12-05)

Working and validated on the sample at letter, A4, half-letter and A5; 48
tests pass. `--stages` writes one sheet per cumulative step of the selected
preset or `--steps`; `--preset lyrics-retype --stages` gives the full ladder
of 9 for print comparison. `install_deps.sh` has not been run successfully
here; it needs sudo in a terminal. Default is `--preset lead-sheet` with
vectorizing; the user chose that default. All options on: ~35 s per letter page with potracer. Not yet tried on: color or photo scans from a real book, JBIG2 or
CCITT-encoded scans (handled through `pymupdf.Pixmap`, untested on real
files), pages with visible text over a scan, or very large page ranges
(about 3-6 s per page at 600 dpi, ~700 MB peak for letter).

## How I work — standing preferences

These are the same in every repository of mine. They are restated in each one
so that any assistant reads them, not only the one configured on my machine.

**Git is mine.** Never run `git commit` or `git push`, in any repository, for
any reason. Reading history is encouraged — `log`, `diff`, `status`, `show` —
and so is telling me when a good commit point has been reached, or drafting a
commit message for me to use. Finish the work, leave it uncommitted, and say
what changed and where.

**Hardware is mine.** Do not build SD-card images, `rsync` to a device, open an
`ssh` session to one, or run anything on a Raspberry Pi or the cyberdeck unless
I ask in that message. Hand me the exact commands to copy and paste — one block
per step, in order — say what each should print, and stop. I will run them and
paste the output back. Local work in the repository needs no such restraint.

**Writing.** No British spellings; US throughout. Design documents are
declarative: no hero's-journey narrative, no second-person "you", and never
state something as fact and then refute it a few lines later. For an article
already published, ask whether I want a dated update section or an in-place
rewrite. A dated update is the better default, because the wrong turns are part
of why a piece is worth reading, but it is my call rather than a rule. Do not repeat
a warning I have already acknowledged.

**Images.** Look at any photograph or screenshot before adding it to an
article, a slide deck, or a repository. Phone numbers show up in radio screens
and log captures, coordinates show up in beacon lines and station pages, and
backgrounds show rooms. Say what you found and redact it rather than guess.

**Destructive commands.** `/dev/sdX` stays a placeholder in any flashing or
disk-writing instructions. Never substitute a real device node.

**Amateur radio.** Test traffic uses my own callsign and its SSIDs — never
another operator's call, unless I explicitly ask for one.

**Working style.** I start fresh sessions often rather than carrying one for
weeks, so assume no memory of previous conversations. Everything you need
should be in this file or in the documents it points at.

**Keeping this file true is part of the work.** Anything dated here records
what was true on that date, not what is true now — check it against the
repository before relying on it, and correct it when it is wrong. When a
session has changed how the project works, turned up a gotcha worth the next
session not rediscovering, or outdated something in a "where it stands"
section, propose the edit to this file before the session ends. Do not wait to
be asked, and do not save it for a tidy-up later: the next session starts cold,
and this file is most of what it gets.
