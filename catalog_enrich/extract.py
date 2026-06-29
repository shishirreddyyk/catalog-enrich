"""Pull text out of a PDF, page by page, with an OCR fallback for scanned pages.

Real manuals are a mix: some pages have a proper text layer, some are scans of
a printed page with no text at all. pdfplumber handles the first kind. When a
page comes back (nearly) empty, we rasterize it and run Tesseract on the image.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import pdfplumber

# OCR deps are optional at import time so the text-only path and the tests
# don't force a Tesseract install. We import them lazily inside ocr_page().
_MIN_CHARS_FOR_TEXT_LAYER = 40


@dataclass
class Page:
    number: int          # 1-indexed
    text: str
    used_ocr: bool


def _looks_empty(text: str) -> bool:
    return len(text.strip()) < _MIN_CHARS_FOR_TEXT_LAYER


def ocr_page(pdf_path: str, page_number: int, dpi: int = 300) -> str:
    """Rasterize one page and OCR it. Raises if OCR deps aren't installed."""
    import pytesseract            # noqa: WPS433 (lazy import on purpose)
    from pdf2image import convert_from_path

    images = convert_from_path(
        pdf_path, dpi=dpi, first_page=page_number, last_page=page_number
    )
    if not images:
        return ""
    return pytesseract.image_to_string(images[0])


def extract_pages(pdf_path: str, ocr: bool = True, dpi: int = 300) -> list[Page]:
    """Return one Page per PDF page. Falls back to OCR on text-poor pages."""
    pages: list[Page] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            used_ocr = False
            if ocr and _looks_empty(text):
                try:
                    ocr_text = ocr_page(pdf_path, i, dpi=dpi)
                except Exception:  # noqa: BLE001 - OCR is best-effort
                    ocr_text = ""
                if len(ocr_text.strip()) > len(text.strip()):
                    text, used_ocr = ocr_text, True
            pages.append(Page(number=i, text=text, used_ocr=used_ocr))
    return pages


def extract_text(pdf_path: str, ocr: bool = True) -> str:
    """Whole-document text, pages joined with form-feeds."""
    return "\f".join(p.text for p in extract_pages(pdf_path, ocr=ocr))
