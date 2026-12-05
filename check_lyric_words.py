"""Audit lyric_words.txt: entries the list makes riskier, and duplicates.

An entry is counted at lexicon.LYRIC_ZIPF even when wordfreq rates it rarer.
That only matters against a reading one confusable substitution away
(lexicon.CONFUSABLE): if such a neighbor is a common word, raising the
entry moves odds away from it. This lists every entry whose own frequency
the list raises and that has a neighbor at least NEIGHBOR_ZIPF common, so
each can be kept or removed by judgment. FLIP marks the ones to remove: a
neighbor that would win against the entry without the list (its frequency
minus lexicon.FIX_PENALTY is above the entry's own) loses with it (below
LYRIC_ZIPF), so the list changes a decision ("apace" against "space").
Entries of three letters or fewer are flagged too, since the list alone lets them pass retype's short-word
check (retype.SHORT_ZIPF).

Run: python check_lyric_words.py [path]
"""
from __future__ import annotations

import sys
from collections import Counter

import lexicon

NEIGHBOR_ZIPF = 3.5


def entries(path: str) -> list[str]:
    out = []
    for line in open(path, encoding="utf-8"):
        w = line.split("#", 1)[0].strip().lower().replace("’", "'")
        if w:
            out.append(w)
    return out


def neighbors(word: str) -> set[str]:
    out = set()
    for i, ch in enumerate(word):
        for alt in lexicon.CONFUSABLE.get(ch, ""):
            out.add(word[:i] + alt + word[i + 1:])
    return out


def main(argv: list[str]) -> int:
    from wordfreq import zipf_frequency
    path = argv[1] if len(argv) > 1 else lexicon.USER_WORDS
    words = entries(path)
    dups = [w for w, n in Counter(words).items() if n > 1]
    risky = []
    for w in sorted(set(words)):
        joined = w.replace("-", "").replace(" ", "")
        own = zipf_frequency(joined, "en")
        if own >= lexicon.LYRIC_ZIPF:
            continue
        rivals = sorted(((zipf_frequency(n, "en"), n) for n in neighbors(joined)), reverse=True)
        rivals = [(z, n) for z, n in rivals if z >= NEIGHBOR_ZIPF]
        short = len(joined.replace("'", "")) <= 3
        flip = any(own < z - lexicon.FIX_PENALTY < lexicon.LYRIC_ZIPF for z, _ in rivals)
        if rivals or short:
            risky.append((w, own, rivals, short, flip))
    print(f"{len(words)} entries, {len(set(words))} distinct")
    if dups:
        print("duplicates: " + ", ".join(sorted(dups)))
    for w, own, rivals, short, flip in risky:
        why = ", ".join(f"{n} {z:.1f}" for z, n in rivals[:4])
        print(f"{'FLIP ' if flip else '     '}{w:24s} zipf {own:.1f}  "
              f"{'short; ' if short else ''}{why}")
    nflip = sum(r[4] for r in risky)
    print(f"{nflip} flip(s)")
    return 1 if dups or nflip else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
