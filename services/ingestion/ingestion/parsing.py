"""PDF parsing with OCR fallback.

Three of the UBL policy wordings (Home, Motor, Personal Accident) are scanned
documents whose pages have no text layer. Each page is first read with
pypdf; when a page yields (almost) no text it is rendered to an image and run
through Tesseract OCR (retrying per colour channel for coloured print). The method used per page is recorded and exported as a
metric, because OCR is the slowest part of ingestion.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ragcommon.config import env_int, env_str
from ragcommon.metrics import INGEST_PAGES

log = logging.getLogger("ingestion.parsing")
# pypdf logs a warning per malformed string in some producer PDFs; it is noise here
logging.getLogger("pypdf").setLevel(logging.ERROR)

OCR_MIN_CHARS = env_int("OCR_MIN_CHARS", 40)
OCR_DPI = env_int("OCR_DPI", 300)
OCR_LANG = env_str("OCR_LANG", "eng")


class InvalidDocument(Exception):
    """The file cannot be parsed (corrupt, encrypted, empty or unsupported)."""


@dataclass
class Page:
    number: int  # 1-based
    text: str
    method: str  # text | ocr


def _ocr_page(path: Path, number: int) -> str:
    from pdf2image import convert_from_path
    from PIL import ImageOps
    import pytesseract

    images = convert_from_path(str(path), dpi=OCR_DPI, first_page=number, last_page=number)
    if not images:
        return ""
    image = images[0].convert("RGB")
    # psm 4 = single column of variable-size text: fits policy wordings well
    text = pytesseract.image_to_string(image.convert("L"), lang=OCR_LANG, config="--psm 4")
    if len(text.strip()) >= OCR_MIN_CHARS:
        return text
    # Coloured print (e.g. red clauses on tinted paper) vanishes in plain grayscale.
    # Each colour channel turns some ink dark against the paper: keep the best result.
    best = text
    for channel in image.split():
        candidate = pytesseract.image_to_string(ImageOps.autocontrast(channel), lang=OCR_LANG, config="--psm 4")
        if len(candidate.strip()) > len(best.strip()):
            best = candidate
    return best


def parse_pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise InvalidDocument("encrypted PDF") from exc
        page_count = len(reader.pages)
    except InvalidDocument:
        raise
    except (PdfReadError, OSError, ValueError, KeyError) as exc:
        raise InvalidDocument(f"unreadable PDF: {exc}") from exc
    except Exception as exc:  # pypdf raises many types on corrupt input
        raise InvalidDocument(f"unreadable PDF: {exc!r}") from exc
    if page_count == 0:
        raise InvalidDocument("PDF has no pages")

    pages: list[Page] = []
    for index in range(page_count):
        number = index + 1
        try:
            text = reader.pages[index].extract_text() or ""
        except Exception:
            text = ""
        method = "text"
        if len(text.strip()) < OCR_MIN_CHARS:
            try:
                text = _ocr_page(path, number)
                method = "ocr"
            except Exception as exc:
                log.warning("OCR failed for page", extra={"page": number, "error": repr(exc)[:200]})
                text = ""
        INGEST_PAGES.labels(method).inc()
        pages.append(Page(number=number, text=text, method=method))

    if not any(p.text.strip() for p in pages):
        raise InvalidDocument("no text could be extracted (even with OCR)")
    return pages


def parse_text_file(path: Path) -> list[Page]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidDocument("text file is not UTF-8") from exc
    if not text.strip():
        raise InvalidDocument("empty text file")
    # form feed separates pages when present
    return [Page(number=i + 1, text=t, method="text") for i, t in enumerate(text.split("\f"))]


def parse_document(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in (".txt", ".md"):
        return parse_text_file(path)
    raise InvalidDocument(f"unsupported file type: {suffix or 'none'}")
