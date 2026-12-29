"""Optional OCR for scanned/image PDFs (OFF by default).

Enable with OCR_ENABLED=true and install the optional dependencies:
    pip install -r requirements-ocr.txt
plus the Tesseract binary (https://github.com/tesseract-ocr/tesseract;
Windows installer / `apt install tesseract-ocr` / `brew install tesseract`).

How it works: PyMuPDF renders the scanned page to an image, pytesseract
(Tesseract) reads the text. If PyMuPDF is missing, embedded page images
from pypdf are tried instead. Every failure is graceful: the page is
reported with the reason, other pages/documents still load, and when
OCR is disabled scanned PDFs get the clear 'needs OCR' message.

OCR text is noisier than embedded text (misread characters, broken
tables). Page numbers/citations still apply, but verify OCR answers
against the original scan.
"""
from __future__ import annotations

import io

from .logging_config import get_logger

log = get_logger(__name__)


def ocr_status() -> tuple[bool, str]:
    """(available, reason). Checked without importing heavy modules twice."""
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False, ("pytesseract is not installed "
                       "(pip install -r requirements-ocr.txt)")
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return False, ("Pillow is not installed "
                       "(pip install -r requirements-ocr.txt)")
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
    except Exception:
        return False, ("Tesseract binary not found; install it and ensure "
                       "'tesseract' is on PATH")
    return True, "ready"


def _ocr_image(image, language: str) -> str:
    import pytesseract

    return (pytesseract.image_to_string(image, lang=language) or "").strip()


def ocr_pdf_page(data: bytes, page_number: int, language: str = "eng",
                 dpi: int = 300) -> str:
    """OCR one 1-based page of a PDF. Returns '' when nothing readable.

    Raises RuntimeError with a clear reason when OCR cannot run at all
    (missing optional dependency/binary), so the loader can report it.
    """
    available, reason = ocr_status()
    if not available:
        raise RuntimeError(f"OCR unavailable: {reason}.")

    # Preferred: render the page with PyMuPDF (works for true scans).
    try:
        import fitz  # PyMuPDF

        from PIL import Image

        with fitz.open(stream=data, filetype="pdf") as doc:
            page = doc[page_number - 1]
            pixmap = page.get_pixmap(dpi=dpi)
            image = Image.open(io.BytesIO(pixmap.tobytes("png")))
            return _ocr_image(image, language)
    except ImportError:
        pass  # fall through to embedded images
    except Exception as exc:
        log.warning("OCR render failed page %s: %s", page_number, exc)

    # Fallback: OCR images embedded in the page (pypdf + Pillow).
    try:
        from PIL import Image
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        page = reader.pages[page_number - 1]
        texts = []
        for image_file in page.images:
            try:
                image = Image.open(io.BytesIO(image_file.data))
                text = _ocr_image(image, language)
                if text:
                    texts.append(text)
            except Exception as exc:
                log.warning("OCR embedded image failed: %s", exc)
        return "\n".join(texts).strip()
    except Exception as exc:
        raise RuntimeError(f"OCR failed on page {page_number}: {exc}") from exc
