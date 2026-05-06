from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PageText:
    doc_id: str
    source_file: str
    page_number: int
    text: str
    extraction_method: str
    char_count: int
    is_empty: bool

    def to_json(self) -> dict:
        return asdict(self)


def _extract_with_pymupdf(pdf_path: Path) -> list[PageText]:
    import fitz

    pages: list[PageText] = []
    doc = fitz.open(pdf_path)
    try:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append(_record(pdf_path, idx, text, "pymupdf"))
    finally:
        doc.close()
    return pages


def _extract_with_pypdf(pdf_path: Path) -> list[PageText]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(_record(pdf_path, idx, text, "pypdf"))
    return pages


def _record(pdf_path: Path, page_number: int, text: str, method: str) -> PageText:
    normalized = text.strip()
    return PageText(
        doc_id=pdf_path.stem,
        source_file=pdf_path.name,
        page_number=page_number,
        text=normalized,
        extraction_method=method,
        char_count=len(normalized),
        is_empty=len(normalized) < 20,
    )


def extract_pdf_to_pages(pdf_path: Path) -> list[PageText]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    errors: list[str] = []
    for extractor in (_extract_with_pymupdf, _extract_with_pypdf):
        try:
            pages = extractor(pdf_path)
            if pages:
                return pages
        except Exception as exc:
            errors.append(f"{extractor.__name__}: {exc}")
    raise RuntimeError(f"Could not extract PDF {pdf_path}. Errors: {'; '.join(errors)}")
