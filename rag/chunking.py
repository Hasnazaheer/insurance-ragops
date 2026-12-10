"""Token-based chunking that keeps page and section metadata."""
import os
import re
from functools import lru_cache

HEADING = re.compile(
    r"^(?:SECTION\s+[IVX0-9]+\b.*"
    r"|(?:Exclusions?|Benefits|Definitions?|General Exclusions?|General Conditions|Conditions"
    r"|Specific Exclusions|What It (?:Covers|Does Not Cover)|Claim[- ]Type|CLAIM DOCUMENTATION)\b.{0,70}"
    r"|[A-Z][A-Z0-9 &/\-'(),.]{7,70}:?"
    r"|\d{1,2}\)\s+[A-Z][^.]{3,60}:?)$"
)
SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizers import Tokenizer

    # One fixed tokenizer for sizing chunks, so "256 tokens" means the same for every embedding model.
    path = os.getenv("TOKENIZER_FILE")
    if path and os.path.exists(path):
        return Tokenizer.from_file(path)
    return Tokenizer.from_pretrained(os.getenv("TOKENIZER_NAME", "bert-base-uncased"))


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def is_heading(line: str) -> bool:
    if len(line) > 80 or re.search(r"\b(and subject|shall|will|following)\b", line):
        return False
    if HEADING.match(line):
        return True
    # Short title-case lines ending in a colon, e.g. "Loss of Checked in Baggage (Airline only):"
    if not line.endswith(":") or not line[0].isupper():
        return False
    words = [w for w in re.findall(r"[A-Za-z]+", line) if len(w) > 3]
    return 0 < len(line.split()) <= 9 and bool(words) and sum(w[0].isupper() for w in words) / len(words) >= 0.6


def _split_long(line: str, limit: int, counter) -> list[str]:
    if counter(line) <= limit:
        return [line]
    pieces = []
    for sentence in SENTENCE_END.split(line):
        if counter(sentence) <= limit:
            pieces.append(sentence)
            continue
        words, buffer = sentence.split(), []
        for word in words:
            if buffer and counter(" ".join(buffer + [word])) > limit:
                pieces.append(" ".join(buffer))
                buffer = []
            buffer.append(word)
        if buffer:
            pieces.append(" ".join(buffer))
    return pieces


def chunk_pages(pages: list[tuple[int, str]], size: int, overlap: float, counter=count_tokens) -> list[dict]:
    """Pack lines into chunks of at most `size` tokens; repeat about `overlap` (a fraction) of each
    chunk at the start of the next one."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    units, section = [], ""
    for page, text in pages:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if is_heading(line):
                section = line.rstrip(":").strip()[:80]
            for piece in _split_long(line, size, counter):
                units.append((piece, page, section, counter(piece)))

    chunks, start = [], 0
    overlap_tokens = int(size * overlap)
    while start < len(units):
        end, total = start, 0
        while end < len(units) and (end == start or total + units[end][3] <= size):
            total += units[end][3]
            end += 1
        window = units[start:end]
        chunks.append({
            "text": "\n".join(u[0] for u in window),
            "page": window[0][1],
            "page_end": window[-1][1],
            "section": window[0][2],
            "tokens": total,
        })
        if end >= len(units):
            break
        back, carried = end, 0
        while back - 1 > start and carried + units[back - 1][3] <= overlap_tokens:
            back -= 1
            carried += units[back][3]
        start = back
    return chunks
