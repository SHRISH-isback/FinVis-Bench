"""
Table and Financial Context Extraction Script for FinVis-Bench.
Parses PDF filings and caches target keyword sections into extracted markdown tables.
"""

import os
import re
import sys
from pathlib import Path
from pypdf import PdfReader

root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import RAW_DOCUMENTS_DIR, EXTRACTED_TABLES_DIR

TARGET_KEYWORDS = [
    r"segment\s+revenue", 
    r"operating\s+income", 
    r"operating\s+margin", 
    r"cloud\s+revenue", 
    r"balance\s+sheets", 
    r"statements\s+of\s+income", 
    r"financial\s+statements",
    r"research\s+and\s+development"
]


def extract_financial_context(pdf_path: Path, output_dir: Path):
    print(f"Parsing: {pdf_path.name}")
    try:
        reader = PdfReader(pdf_path)
        extracted_pages = []

        keyword_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in TARGET_KEYWORDS]

        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""

            matched_keywords = []
            for pattern in keyword_patterns:
                if pattern.search(text):
                    matched_keywords.append(pattern.pattern)

            if matched_keywords:
                page_num = idx + 1
                extracted_pages.append(
                    f"## Page {page_num} (Matches: {', '.join(matched_keywords)})\n"
                    f"```text\n{text.strip()}\n```\n"
                )

        if extracted_pages:
            output_file = output_dir / f"{pdf_path.stem}_extracted.md"
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(f"# Extracted Financial Context: {pdf_path.name}\n\n")
                f.write("\n\n".join(extracted_pages))
            print(f"  -> Extracted {len(extracted_pages)} pages to {output_file.name}")
            return len(extracted_pages)
        else:
            print(f"  -> No pages matched target keywords in {pdf_path.name}")
            return 0

    except Exception as e:
        print(f"  -> Error parsing {pdf_path.name}: {str(e)}")
        return 0


def main():
    os.makedirs(EXTRACTED_TABLES_DIR, exist_ok=True)

    pdf_paths = list(RAW_DOCUMENTS_DIR.glob("**/*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {RAW_DOCUMENTS_DIR}")
        return

    print(f"Found {len(pdf_paths)} PDF filings for processing.")
    total_pages_extracted = 0

    for pdf_path in pdf_paths:
        pages = extract_financial_context(pdf_path, EXTRACTED_TABLES_DIR)
        total_pages_extracted += pages

    print("=" * 60)
    print(f"Table Extraction Complete! Total pages cached: {total_pages_extracted}")
    print(f"Extracted contexts stored in: {EXTRACTED_TABLES_DIR}")


if __name__ == "__main__":
    main()
