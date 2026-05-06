from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.ingest.pdf_loader import PageText, extract_pdf_to_pages
from src.ingest.text_cleaner import clean_legal_text


def discover_pdfs(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.glob("*.pdf"))


def build_corpus(raw_dir: Path, output_dir: Path) -> dict:
    pdfs = discover_pdfs(raw_dir)
    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {raw_dir}. Place indian_patent_law.pdf there first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    all_pages: list[PageText] = []
    for pdf_path in pdfs:
        all_pages.extend(extract_pdf_to_pages(pdf_path))

    if not any(page.text for page in all_pages):
        raise ValueError("PDF extraction produced empty text for every page.")

    pages_path = output_dir / "patent_law_pages.jsonl"
    raw_text_path = output_dir / "patent_law_raw_extracted.txt"
    cleaned_path = output_dir / "patent_law_cleaned.txt"
    metadata_path = output_dir / "corpus_metadata.json"

    with pages_path.open("w", encoding="utf-8") as f:
        for page in all_pages:
            f.write(json.dumps(page.to_json(), ensure_ascii=False) + "\n")

    raw_text = "\n\n".join(
        f"[{page.source_file} page {page.page_number}]\n{page.text}" for page in all_pages
    )
    raw_text_path.write_text(raw_text, encoding="utf-8")
    cleaned_text = clean_legal_text(raw_text)
    if not cleaned_text:
        raise ValueError("Cleaned corpus is empty after text cleaning.")
    cleaned_path.write_text(cleaned_text, encoding="utf-8")

    metadata = {
        "num_pdfs": len(pdfs),
        "num_pages": len(all_pages),
        "empty_pages": sum(1 for page in all_pages if page.is_empty),
        "raw_characters": sum(page.char_count for page in all_pages),
        "cleaned_characters": len(cleaned_text),
        "pdfs": [path.name for path in pdfs],
        "outputs": {
            "pages_jsonl": str(pages_path),
            "raw_text": str(raw_text_path),
            "cleaned_text": str(cleaned_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    metadata = build_corpus(config.paths.raw_data_dir, config.paths.processed_data_dir)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
