# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Build the vs_bench Conan Doyle corpus, c.doyle.clean, from Project Gutenberg.

Usage (from tools/, LITNICELM_WORK_ROOT set):

    python3 -m vs_bench.corpus.doyle

Writes ${LITNICELM_WORK_ROOT}/doyle/c.doyle.clean/<book>.txt, five files:
three novels and two stories cut from collections. The downloaded texts are
kept in ${LITNICELM_WORK_ROOT}/doyle/sources/. Every output file is checked
against the SHA-256 of the corpus the published benchmark numbers were
measured on; a mismatch (Project Gutenberg revised a text) stops the script
and names the file.

Cleanup, in order, for each book:

1. Keep the text between the Gutenberg "*** START" and "*** END" lines;
   line endings to LF.
2. Apply the book's edition fixes: Gutenberg revisions made after the corpus
   was built (2026-06), reverted so the corpus stays the measured one.
3. Characters to ASCII: curly quotes to ' and ", em dash to --, ae/oe
   ligatures to two letters, pound sign to "pounds", accents dropped.
4. Remove [Illustration: ...] blocks, which may span several lines.
5. Strip leading and trailing whitespace from every line.
6. Cut the book from its first kept line (front matter, title and contents
   dropped) to its last kept line.
7. Runs of three or more blank lines become two; the file ends with one
   newline.

No dependencies beyond the Python standard library.
"""

from dataclasses import dataclass, field
import hashlib
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

from common.work_root import work_root

# Project Gutenberg's own site refuses automated downloads at times; its
# mirror serves the same files.
MIRROR = "https://gutenberg.pglaf.org"
USER_AGENT = "litnicelm-vs-bench-corpus"


@dataclass(frozen=True)
class Book:
    """One output file: its Gutenberg source and where its text starts and ends."""

    name: str
    ebook: int
    # First and last kept line (after cleanup steps 1-5). first_occurrence
    # skips earlier matches, such as a chapter heading in the contents.
    first_line: str
    last_line: str
    sha256: str
    first_occurrence: int = 1
    edition_fixes: tuple[tuple[str, str], ...] = field(default=())


BOOKS = (
    Book(
        name="the_adventure_of_charles_augustus_milverton",
        ebook=108,  # The Return of Sherlock Holmes
        first_line="It is years since the incidents of which I speak took place, and",
        last_line="his finger to his lips as we turned away from the window.",
        sha256="379a745f878d845b5c041ae0b0806979e4ef69997443e3834d0180891b52033d",
    ),
    Book(
        name="the_adventure_of_the_engineers_thumb",
        ebook=1661,  # The Adventures of Sherlock Holmes
        first_line="Of all the problems which have been submitted to my friend, Mr.",
        last_line="being excellent company for the remainder of your existence.\"",
        sha256="fb8dcc9b71c49a1b51d10c00fd4819cf08b7756e416cd2fe594f6283463f6d26",
    ),
    Book(
        name="the_hound_of_the_baskervilles",
        ebook=2852,
        first_line="Chapter 1.",
        last_line="Marcini's for a little dinner on the way?\"",
        sha256="976a33029ab7e15c30882fd0fab0e120c214c384e6a614bac57c2aae9616f6c1",
        # The 2026-06 text lacked "sound of" here.
        edition_fixes=(
            ("for there came a sound of\n", "for there came a\n"),
        ),
    ),
    Book(
        name="the_sign_of_the_four",
        ebook=2097,
        first_line="Chapter I",
        last_line="cocaine-bottle.\" And he stretched his long white hand up for it.",
        sha256="3447c4a6dfb10d02240e6d48f88d924cf4be14975594d1600cfdec956ad05f0b",
    ),
    Book(
        name="the_valley_of_fear",
        ebook=3289,
        first_line="PART I",
        last_line="strained to pierce the veil.",
        sha256="7533de780e11b7eb037b5536f2769b88cfde38cffdce80db4cfa58994cc608af",
    ),
)

ASCII = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "—": "--",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "£": "pounds",
}


def source_url(ebook: int) -> str:
    """The mirror path of an ebook's UTF-8 text: digits but the last as folders."""
    digits = str(ebook)
    folders = "/".join(digits[:-1]) if len(digits) > 1 else "0"
    return f"{MIRROR}/{folders}/{ebook}/{ebook}-0.txt"


def fetch(ebook: int, cache: Path) -> str:
    """The ebook's text, downloaded once into cache."""
    path = cache / f"pg{ebook}.txt"
    if not path.is_file():
        request = urllib.request.Request(source_url(ebook), headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path.read_bytes().decode("utf-8-sig")


def gutenberg_body(text: str) -> str:
    """The text between the START and END lines, with LF line endings."""
    text = text.replace("\r\n", "\n")
    start = re.search(r"^\*\*\* START OF TH(E|IS) PROJECT GUTENBERG EBOOK.*$", text, re.M)
    end = re.search(r"^\*\*\* END OF TH(E|IS) PROJECT GUTENBERG EBOOK.*$", text, re.M)
    if start is None or end is None:
        raise ValueError("no Project Gutenberg START/END lines")
    return text[start.end() + 1 : end.start()]


def to_ascii(text: str) -> str:
    text = "".join(ASCII.get(c, c) for c in text)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def clean(book: Book, text: str) -> str:
    """Steps 1-7 of the module docstring."""
    text = gutenberg_body(text)
    for old, new in book.edition_fixes:
        if text.count(old) != 1:
            raise ValueError(f"edition fix {old!r} matches {text.count(old)} times")
        text = text.replace(old, new)
    text = to_ascii(text)
    text = re.sub(r"\[Illustration:[^\]]*\]", "", text)
    lines = [line.strip() for line in text.split("\n")]
    starts = [i for i, line in enumerate(lines) if line == book.first_line]
    if len(starts) < book.first_occurrence:
        raise ValueError(f"first line {book.first_line!r} not found")
    first = starts[book.first_occurrence - 1]
    last = lines.index(book.last_line, first)
    text = "\n".join(lines[first : last + 1])
    rest = sorted({c for c in text if ord(c) > 127})
    if rest:
        raise ValueError(f"characters without an ASCII rule: {rest}")
    return re.sub(r"\n{4,}", "\n\n\n", text) + "\n"


def main() -> int:
    root = work_root() / "doyle"
    out_dir = root / "c.doyle.clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for book in BOOKS:
        text = clean(book, fetch(book.ebook, root / "sources"))
        data = text.encode("ascii")
        path = out_dir / f"{book.name}.txt"
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        status = "ok" if digest == book.sha256 else "MISMATCH"
        print(f"{status:8} {path} ({len(data)} bytes, ebook {book.ebook})")
        if digest != book.sha256:
            failed.append(book.name)
    if failed:
        print(
            "The cleaned text differs from the measured corpus for: "
            + ", ".join(failed)
            + ". Project Gutenberg may have revised the source; compare it "
            "with the cached copy in " + str(root / "sources"),
            file=sys.stderr,
        )
        return 1
    print(f"c.doyle.clean matches the measured corpus: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
