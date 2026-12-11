"""Text cleaning and section detection for (OCR'd) policy wordings."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .parsing import Page

_PAGE_NUMBER = re.compile(r"^\s*(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?\s*$", re.IGNORECASE)
_HEADING_KEYWORDS = re.compile(
    r"^(section|part|chapter|schedule|article|clause|appendix|annexure)\b"
    r"|^(general\s+)?(exceptions?|exclusions?|conditions?|definitions?|interpretation)\b"
    r"|^(claims?|claim\s+procedure|benefits?|coverage|scope\s+of\s+cover|operative\s+clause|"
    r"limits?\s+of\s+liability|memoranda|endorsements?|special\s+conditions?|warranties)\b",
    re.IGNORECASE,
)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"[‘’]", "'", text)
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # word split across lines
    # OCR often reads a standalone capital I (e.g. "SECTION I") as a pipe
    text = re.sub(r"(?<![|\w])\|(?![|\w])", "I", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()]


def repeated_lines(pages: list[Page], min_share: float = 0.5) -> set[str]:
    """Lines that appear on at least half of the pages: running headers/footers."""
    if len(pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({line for line in _lines(normalise(page.text)) if 3 <= len(line) <= 120})
    return {line for line, n in counts.items() if n / len(pages) >= min_share}


def is_heading(line: str) -> bool:
    stripped = line.strip(" :.-")
    if len(stripped) < 4 or len(stripped) > 90:
        return False
    if _HEADING_KEYWORDS.match(stripped):
        return len(stripped.split()) <= 12
    letters = [c for c in stripped if c.isalpha()]
    if len(letters) < 4:
        return False
    upper_share = sum(c.isupper() for c in letters) / len(letters)
    return upper_share > 0.85 and len(stripped.split()) <= 8


def clean_pages(pages: list[Page]) -> list[tuple[int, str, str | None]]:
    """Return (page_number, paragraph_text, section) tuples in reading order."""
    boilerplate = repeated_lines(pages)
    section: str | None = None
    paragraphs: list[tuple[int, str, str | None]] = []
    for page in pages:
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                paragraph = " ".join(buffer).strip()
                if len(paragraph) >= 3:
                    paragraphs.append((page.number, paragraph, section))
                buffer.clear()

        for line in _lines(normalise(page.text)):
            if not line:
                flush()
                continue
            if line in boilerplate or _PAGE_NUMBER.match(line):
                continue
            # OCR noise: lines with almost no letters (scan specks, rules)
            if sum(c.isalnum() for c in line) < max(2, len(line) * 0.3):
                continue
            if is_heading(line):
                flush()
                section = line.strip(" :.-")[:80]
                paragraphs.append((page.number, line.strip(), section))
                continue
            buffer.append(line)
        flush()
    return paragraphs
