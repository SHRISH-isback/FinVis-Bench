"""
Shared Utility Functions for FinVis-Bench.
Consolidates document loading, code sanitization, and text truncation.
"""

import re
from pathlib import Path
from typing import List, Optional
try:
    from pypdf import PdfReader
except Exception:
    try:
        from PyPDF2 import PdfReader
    except Exception:
        PdfReader = None
from src.config import EXTRACTED_TABLES_DIR, RAW_DOCUMENTS_DIR


def sanitize_matplotlib_script(code: str) -> str:
    """
    Sanitizes Python code before sandbox execution or exec():
    1. Replaces all variations of plt.show(...) and matplotlib.pyplot.show(...) with commented lines.
    2. Ensures matplotlib.use('Agg') is injected BEFORE any matplotlib imports.
    """
    # Comment out all variations of plt.show() / matplotlib.pyplot.show()
    clean_code = re.sub(
        r'(\b(?:plt|matplotlib\.pyplot)\s*\.\s*show\s*\([^)]*\))',
        r'# \1',
        code
    )

    # If matplotlib.use('Agg') is not present at all, inject it at the top
    if "matplotlib.use" not in clean_code:
        header = (
            "import warnings\n"
            "import matplotlib\n"
            "warnings.filterwarnings('ignore')\n"
            "matplotlib.use('Agg')\n"
        )
        # Check if matplotlib is imported
        match = re.search(r'^\s*(?:import\s+matplotlib|from\s+matplotlib)', clean_code, re.MULTILINE)
        if match:
            # Insert before the first matplotlib import
            idx = match.start()
            clean_code = clean_code[:idx] + header + clean_code[idx:]
        else:
            # Prepend to top of script
            clean_code = header + clean_code

    return clean_code


def clean_code_block(text: str) -> str:
    """
    Extracts executable Python code from markdown code fences or raw LLM output.
    """
    match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    match_fallback = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if match_fallback:
        return match_fallback.group(1).strip()

    lines = text.strip().split('\n')
    cleaned_lines = []
    chatter_indicators = ["wait,", "i must save", "the prompt says", "let's stick to", "here is the code"]
    for line in lines:
        if any(indicator in line.lower() for indicator in chatter_indicators):
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def truncate_context(text: str, max_chars: int = 6000) -> str:
    """Truncates document context strings to fit within model token limits."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [document truncated for context window]"


def load_document_contexts(source_documents: List[str], extracted_dir: Optional[Path] = None) -> str:
    """Finds and loads extracted markdown contexts for a list of target PDFs/filings."""
    if extracted_dir is None:
        extracted_dir = EXTRACTED_TABLES_DIR

    contexts = []
    for doc in source_documents:
        stem = Path(doc).stem
        candidate_paths = [
            extracted_dir / f"{stem}_extracted.md",
            extracted_dir / f"{stem.upper()}_extracted.md",
            extracted_dir / f"{stem.lower()}_extracted.md",
        ]

        found = False
        for path in candidate_paths:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    contexts.append(f"--- DOCUMENT SOURCE: {doc} ---\n{f.read()}")
                found = True
                break

        if not found and extracted_dir.exists():
            # Fuzzy fallback search
            for file in extracted_dir.glob("*.md"):
                if stem.lower() in file.name.lower():
                    with open(file, "r", encoding="utf-8") as f:
                        contexts.append(f"--- DOCUMENT SOURCE: {doc} ---\n{f.read()}")
                    found = True
                    break

        if not found:
            print(f"Warning: Could not find extracted context file for {doc}")

    return "\n\n".join(contexts)


def load_raw_document_contexts(source_documents: List[str], raw_doc_dir: Optional[Path] = None) -> str:
    """Loads raw unstructured source text from raw_documents directory for target documents."""
    if raw_doc_dir is None:
        raw_doc_dir = RAW_DOCUMENTS_DIR

    contexts = []
    for doc in source_documents:
        stem = Path(doc).stem
        candidate_paths = [
            raw_doc_dir / "10K" / f"{stem}.pdf",
            raw_doc_dir / "10Q" / f"{stem}.pdf",
            raw_doc_dir / "10K" / f"{stem.upper()}.pdf",
            raw_doc_dir / "10Q" / f"{stem.upper()}.pdf",
            raw_doc_dir / "10K" / f"{stem.lower()}.pdf",
            raw_doc_dir / "10Q" / f"{stem.lower()}.pdf",
            raw_doc_dir / "10K" / f"{stem}.txt",
            raw_doc_dir / "10Q" / f"{stem}.txt",
        ]

        found = False
        for path in candidate_paths:
            if path.exists():
                context_str = _read_file_content(path, doc)
                if context_str:
                    contexts.append(context_str)
                    found = True
                    break

        if not found and raw_doc_dir.exists():
            for file in raw_doc_dir.glob("**/*"):
                if file.is_file() and stem.lower() in file.name.lower() and file.suffix.lower() in {".pdf", ".txt", ".md"}:
                    context_str = _read_file_content(file, doc)
                    if context_str:
                        contexts.append(context_str)
                        found = True
                        break

        if not found:
            print(f"Warning: Could not find raw context file for {doc}")

    return "\n\n".join(contexts)


def _read_file_content(file_path: Path, doc_name: str) -> str:
    """Helper to extract text from PDF or text/markdown files."""
    if file_path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(str(file_path))
            pages = []
            for page in reader.pages:
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append(text)
            return f"--- RAW DOCUMENT SOURCE: {doc_name} ---\n" + "\n".join(pages)
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
            return ""
    else:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f"--- RAW DOCUMENT SOURCE: {doc_name} ---\n{f.read()}"
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            return ""
