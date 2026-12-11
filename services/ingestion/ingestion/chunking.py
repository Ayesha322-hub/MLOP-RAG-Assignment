"""Token-based chunking with overlap that keeps page and section metadata.

Paragraphs are flattened into one token stream while remembering which page
and section every token came from; fixed-size windows (chunk_size tokens,
overlap = chunk_size * overlap_pct) are then cut from the stream. Each chunk
records the first/last page it spans and the section active at its start.
Token counts use tiktoken's cl100k_base encoding (offline fallback: a regex tokenizer).
"""
from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass

log = logging.getLogger("ingestion.chunking")


class _RegexTokenizer:
    """Offline fallback (word pieces + punctuation + whitespace runs).

    Only used when tiktoken's encoding file cannot be loaded (no network and no
    cache). The Docker image bakes the real cl100k_base file in, so production
    chunk sizes are always real tiktoken tokens.
    """

    _pattern = re.compile(r"\w{1,6}|[^\w\s]|\s+")

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._pieces: list[str] = []

    def encode(self, text: str) -> list[int]:
        ids = []
        for piece in self._pattern.findall(text):
            if piece not in self._vocab:
                self._vocab[piece] = len(self._pieces)
                self._pieces.append(piece)
            ids.append(self._vocab[piece])
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._pieces[i] for i in ids)


def _load_encoding():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # no network / no cached encoding file
        log.warning("tiktoken unavailable, using fallback tokenizer", extra={"error": repr(exc)[:200]})
        return _RegexTokenizer()


_ENCODING = _load_encoding()
POINT_NAMESPACE = uuid.UUID("6f1c2b0e-6a51-4b54-9a3c-2f5f1b0c7d11")


@dataclass
class Chunk:
    index: int
    text: str
    page_start: int
    page_end: int
    section: str | None
    token_count: int


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def chunk_paragraphs(
    paragraphs: list[tuple[int, str, str | None]],
    chunk_size: int = 512,
    overlap_pct: float = 10.0,
) -> list[Chunk]:
    if chunk_size < 32:
        raise ValueError("chunk_size must be at least 32 tokens")
    if not 0 <= overlap_pct < 50:
        raise ValueError("overlap_pct must be in [0, 50)")
    overlap = int(round(chunk_size * overlap_pct / 100))
    step = chunk_size - overlap

    tokens: list[int] = []
    pages: list[int] = []
    sections: list[str | None] = []
    for page, text, section in paragraphs:
        ids = _ENCODING.encode(text + "\n")
        tokens.extend(ids)
        pages.extend([page] * len(ids))
        sections.extend([section] * len(ids))

    n = len(tokens)

    def word_char(ch: str) -> bool:
        return bool(ch) and (ch.isalnum() or ch in "_'’-")

    def at_word_boundary(i: int) -> bool:
        if i <= 0 or i >= n:
            return True
        current = _ENCODING.decode([tokens[i]])
        previous = _ENCODING.decode([tokens[i - 1]])
        return not (word_char(current[:1]) and word_char(previous[-1:]))

    def snap(i: int) -> int:
        # move forward to the next word boundary (at most a few tokens) so no chunk
        # starts or ends in the middle of a word
        for _ in range(8):
            if at_word_boundary(i):
                return i
            i += 1
        return i

    chunks: list[Chunk] = []
    position = 0
    while position < n:
        start = snap(position) if position > 0 else 0
        end = snap(min(position + chunk_size, n))
        if start >= end:
            start = position
        text = _ENCODING.decode(tokens[start:end]).strip()
        if text:
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=text,
                    page_start=pages[start],
                    page_end=pages[end - 1],
                    section=sections[start] or sections[end - 1],
                    token_count=end - start,
                )
            )
        if end >= n:
            break
        position += step
    return chunks


def point_id(doc_id: str, collection: str, chunk_index: int) -> str:
    """Deterministic ID: re-indexing the same document overwrites, never duplicates."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{collection}:{doc_id}:{chunk_index}"))


def embedding_text(doc_name: str, section: str | None, text: str) -> str:
    """Text actually embedded: a short header gives each chunk its document context."""
    header = doc_name if not section else f"{doc_name} - {section}"
    return f"{header}\n{text}"
