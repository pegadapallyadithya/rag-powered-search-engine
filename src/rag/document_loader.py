"""STEP 1 - Document Ingestion: PDF Loader.

Input : one or many PDF files (uploads or paths on disk).
Output: one PageText per page -> document name, page number, extracted text.
        Plus a per-file report (pages found, empty pages, error if any),
        so one bad PDF never stops the other PDFs from loading.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path


class DocumentLoadError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class PageText:
    """One extracted page. This is the output unit of Step 1."""

    source: str          # document name, e.g. "company_policy_2.pdf"
    page: int            # 1-based page number inside that document
    text: str            # extracted text of this page
    extraction: str = "text"  # "text" (embedded) or "ocr" (scanned page)

    @property
    def char_count(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict:
        return {"document": self.source, "page": self.page,
                "text": self.text, "extraction": self.extraction}


@dataclass
class DocumentReport:
    """Per-file ingestion report: what happened to each uploaded PDF."""

    source: str
    total_pages: int = 0        # pages present in the PDF
    extracted_pages: int = 0    # pages that had readable text
    empty_pages: list[int] = field(default_factory=list)  # page numbers, no text
    ocr_pages: list[int] = field(default_factory=list)    # pages read via OCR
    error: str | None = None    # set when the file failed completely

    @property
    def ok(self) -> bool:
        return self.error is None and self.extracted_pages > 0


@dataclass
class IngestionResult:
    """Result of loading many PDFs at once."""

    pages: list[PageText] = field(default_factory=list)
    reports: list[DocumentReport] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return [r.error for r in self.reports if r.error]

    @property
    def loaded_files(self) -> list[str]:
        return [r.source for r in self.reports if r.ok]


def _clean(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def load_pdf_pages(data: bytes, source_name: str, ocr_enabled: bool = False,
                   ocr_fn=None, max_pages: int = 0) -> list[PageText]:
    """Extract text page by page from ONE PDF (raw bytes, e.g. an upload).

    Raises DocumentLoadError for: empty file, corrupted/not-a-PDF,
    password-protected, or no readable text (scanned/image PDF).
    """
    pages, report = _load_one(data, source_name, ocr_enabled, ocr_fn,
                              max_pages)
    if report.error:
        raise DocumentLoadError(report.error)
    return pages


def _load_one(data: bytes, source_name: str, ocr_enabled: bool = False,
              ocr_fn=None, max_pages: int = 0
              ) -> tuple[list[PageText], DocumentReport]:
    """ocr_fn(data, page_number) -> text is injectable for tests; the
    real one is rag.ocr.ocr_pdf_page (optional deps, graceful)."""
    report = DocumentReport(source=source_name)
    if not data:
        report.error = f"{source_name}: file is empty."
        return [], report
    try:
        from pypdf import PdfReader
    except ImportError:
        report.error = "pypdf is not installed. Run: pip install -r requirements.txt"
        return [], report

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and reader.decrypt("") == 0:
            report.error = f"{source_name}: PDF is password-protected."
            return [], report
        report.total_pages = len(reader.pages)
        if max_pages and report.total_pages > max_pages:
            report.error = (
                f"{source_name}: {report.total_pages} pages exceeds the "
                f"{max_pages}-page limit.")
            return [], report
        pages: list[PageText] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = _clean(page.extract_text() or "")
            except Exception:
                text = ""  # one broken page must not kill the document
            extraction = "text"
            if not text and ocr_enabled:
                # Scanned/image page: optional OCR (off by default).
                try:
                    if ocr_fn is None:
                        from .ocr import ocr_pdf_page as ocr_fn  # type: ignore
                    text = _clean(ocr_fn(data, index) or "")
                    if text:
                        extraction = "ocr"
                        report.ocr_pages.append(index)
                except Exception as exc:
                    report.empty_pages.append(index)
                    if not report.error:
                        report.error = f"{source_name}: {exc}"
                    continue
            if text:
                pages.append(PageText(source=source_name, page=index,
                                      text=text, extraction=extraction))
            else:
                report.empty_pages.append(index)
    except Exception as exc:  # corrupted file, not a PDF, broken xref, ...
        report.error = f"{source_name}: could not read PDF ({exc})."
        return [], report

    report.extracted_pages = len(pages)
    if pages and report.error and "OCR" in report.error:
        report.error = None  # some pages read; OCR gap is in empty_pages
    if not pages and not report.error:
        report.error = (
            f"{source_name}: no readable text found. "
            + ("OCR is enabled but found no text (check scan quality / "
               "OCR_LANGUAGE)." if ocr_enabled else
               "Scanned/image PDFs need OCR: set OCR_ENABLED=true and "
               "install requirements-ocr.txt + Tesseract."))
    return pages, report


def load_multiple_pdfs(files: list[tuple[str, bytes]],
                       ocr_enabled: bool = False, ocr_fn=None,
                       max_pages: int = 0) -> IngestionResult:
    """Load MANY PDFs: [(file_name, file_bytes), ...].

    Good files load fully; bad files land in result.errors with the reason.
    Duplicate file names are kept separate by suffixing (name (2).pdf).
    """
    result = IngestionResult()
    seen: dict[str, int] = {}
    for name, data in files:
        seen[name] = seen.get(name, 0) + 1
        unique = name if seen[name] == 1 else f"{Path(name).stem} ({seen[name]}){Path(name).suffix}"
        pages, report = _load_one(data, unique, ocr_enabled, ocr_fn,
                                  max_pages)
        result.pages.extend(pages)
        result.reports.append(report)
    return result


def load_pdf_file(path: str | Path) -> list[PageText]:
    """Load ONE PDF from disk."""
    path = Path(path)
    if not path.exists():
        raise DocumentLoadError(f"File not found: {path}")
    return load_pdf_pages(path.read_bytes(), path.name)


def load_pdf_files(paths: list[str | Path], ocr_enabled: bool = False,
                   ocr_fn=None, max_pages: int = 0) -> IngestionResult:
    """Load MANY PDFs from disk; missing files become errors, not crashes."""
    files, missing = [], []
    for path in paths:
        path = Path(path)
        if path.exists():
            files.append((path.name, path.read_bytes()))
        else:
            missing.append(DocumentReport(source=path.name, error=f"File not found: {path}"))
    result = load_multiple_pdfs(files, ocr_enabled, ocr_fn, max_pages)
    result.reports.extend(missing)
    return result
