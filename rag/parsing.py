"""PDF / text parsing with OCR fallback for scanned pages, plus cleaning."""
import hashlib
import os
import re
import threading
from pathlib import Path

import pymupdf

MIN_TEXT_CHARS = 50
OCR_DPI = int(os.getenv("OCR_DPI", "150"))
OCR_THREADS = int(os.getenv("OCR_THREADS", "4"))
SUPPORTED = {".pdf", ".txt", ".md"}

_ocr = None
_ocr_lock = threading.Lock()


class InvalidDocument(Exception):
    """The file cannot be indexed. Retrying will not help."""


def rec_model_path() -> str:
    """English text-recognition model. RapidOCR's bundled default is Chinese-first and drops
    the spaces between English words, which ruins both keyword and semantic search."""
    if os.getenv("OCR_REC_MODEL"):
        return os.environ["OCR_REC_MODEL"]
    from huggingface_hub import hf_hub_download

    return hf_hub_download("SWHL/RapidOCR", "PP-OCRv3/en_PP-OCRv3_rec_infer.onnx")


def _recognise(image: bytes) -> list:
    global _ocr
    with _ocr_lock:
        if _ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            _ocr = RapidOCR(rec_model_path=rec_model_path(), intra_op_num_threads=OCR_THREADS,
                            inter_op_num_threads=1)
        result, _ = _ocr(image, use_cls=False)  # scans are upright
    return result or []


def _ocr_page(page) -> str:
    image = page.get_pixmap(dpi=OCR_DPI).tobytes("png")
    cache_dir = os.getenv("OCR_CACHE_DIR")  # optional: speeds up repeated experiment runs
    cached = Path(cache_dir) / f"{hashlib.sha256(image).hexdigest()}.txt" if cache_dir else None
    if cached and cached.exists():
        return cached.read_text(encoding="utf-8")
    text = _layout(_recognise(image))
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
    return text


def _layout(result: list) -> str:
    if not result:
        return ""
    # result rows are [box, text, confidence]; group boxes into visual lines, then read left to right.
    boxes = []
    for box, text, _confidence in result:
        ys = [p[1] for p in box]
        boxes.append((sum(ys) / len(ys), min(p[0] for p in box), max(ys) - min(ys), text))
    boxes.sort()
    lines, current, current_y = [], [], None
    for y, x, height, text in boxes:
        if current and y - current_y > max(height * 0.6, 8):
            lines.append(" ".join(t for _, t in sorted(current)))
            current = []
        if not current:
            current_y = y
        current.append((x, text))
    if current:
        lines.append(" ".join(t for _, t in sorted(current)))
    return "\n".join(lines)


def _is_noise(line: str) -> bool:
    if "Icecream PDF Editor" in line:
        return True
    arabic = sum(1 for ch in line if "؀" <= ch <= "ۿ" or "ﭐ" <= ch <= "﻿")
    # The corpus appends an Urdu translation of the complaints page; the models are English-only.
    return arabic > len(line) * 0.3


def clean_text(text: str) -> str:
    text = text.replace(" ", " ").replace("ﬁ", "fi").replace("ﬂ", "fl")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line and not _is_noise(line) and re.search(r"[A-Za-z0-9]", line):
            lines.append(line)
    return "\n".join(lines)


def parse(path: str | Path) -> list[tuple[int, str]]:
    """Return [(page_number, cleaned_text)] for a document."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED:
        raise InvalidDocument(f"unsupported file type {path.suffix!r}")
    if path.stat().st_size == 0:
        raise InvalidDocument("file is empty")
    if path.suffix.lower() != ".pdf":
        try:
            text = clean_text(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise InvalidDocument("text file is not valid UTF-8") from exc
        if not text:
            raise InvalidDocument("no extractable text")
        return [(1, text)]
    try:
        document = pymupdf.open(path, filetype="pdf")
    except Exception as exc:
        raise InvalidDocument(f"not a readable PDF ({type(exc).__name__})") from exc
    with document:
        if document.needs_pass:
            raise InvalidDocument("PDF is password protected")
        pages = []
        for number, page in enumerate(document, start=1):
            text = page.get_text()
            if len(text.strip()) < MIN_TEXT_CHARS:
                text = _ocr_page(page)
            text = clean_text(text)
            if text:
                pages.append((number, text))
    if not pages:
        raise InvalidDocument("no extractable text, even with OCR")
    return pages
