"""
06_document_loading - load text from many file formats.

Before we can embed and search documents, we must EXTRACT their text.
Different file formats need different tools:

    TXT, MD   -> just read the file
    PDF       -> pypdf extracts the text
    DOCX      -> python-docx extracts the text
    CSV       -> pandas reads rows, we join them into text
    JSON      -> json reads the structure, we pick the text fields
    HTML      -> beautifulsoup4 strips the tags, keeps the text

The pipeline (Lesson 09):

    Document
       ↓
    Load
       ↓
    Extract text
       ↓
    Clean text
       ↓
    Chunk
       ↓
    Embed
       ↓
    Store

This example focuses on the first three steps: load, extract, clean.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# A simple container for a loaded document
# ---------------------------------------------------------------------
class LoadedDocument:
    """Holds the text and metadata of one loaded file."""

    def __init__(self, text: str, source: str, metadata: dict | None = None):
        self.text = text
        self.source = source
        self.metadata = metadata or {}

    def __repr__(self):
        return f"LoadedDocument(source={self.source!r}, chars={len(self.text)})"


# ---------------------------------------------------------------------
# Loaders for each format
# ---------------------------------------------------------------------
def load_txt(path: Path) -> str:
    """Plain text and Markdown: just read the file."""
    return path.read_text(encoding="utf-8")


def load_pdf(path: Path) -> str:
    """PDF: use pypdf to extract text from every page."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(pages)


def load_docx(path: Path) -> str:
    """DOCX: use python-docx to extract text from paragraphs."""
    import docx

    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def load_csv(path: Path) -> str:
    """CSV: read rows and turn each row into a line of text."""
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            # Join all column values into one line.
            rows.append(" | ".join(f"{k}: {v}" for k, v in row.items()))
    return "\n".join(rows)


def load_json(path: Path) -> str:
    """JSON: read the structure and extract text from common fields."""
    data = json.loads(path.read_text(encoding="utf-8"))

    # If it's a list of objects, join their text fields.
    if isinstance(data, list):
        lines = []
        for item in data:
            if isinstance(item, dict):
                # Common text fields: text, content, body, description
                for key in ("text", "content", "body", "description"):
                    if key in item:
                        lines.append(str(item[key]))
                        break
            else:
                lines.append(str(item))
        return "\n".join(lines)

    # If it's a single object, join its string values.
    if isinstance(data, dict):
        return "\n".join(str(v) for v in data.values() if isinstance(v, str))

    return str(data)


def load_html(path: Path) -> str:
    """HTML: use beautifulsoup4 to strip tags and keep the text."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    return soup.get_text(separator="\n")


# ---------------------------------------------------------------------
# The main loader: pick the right function by file extension
# ---------------------------------------------------------------------
def load_document(path: str | Path) -> LoadedDocument:
    """
    Load any supported file and return its text + metadata.

    Supported: .txt, .md, .pdf, .docx, .csv, .json, .html
    """
    path = Path(path)
    suffix = path.suffix.lower()

    loaders = {
        ".txt": load_txt,
        ".md": load_txt,
        ".markdown": load_txt,
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".csv": load_csv,
        ".json": load_json,
        ".html": load_html,
        ".htm": load_html,
    }

    if suffix not in loaders:
        raise ValueError(f"Unsupported file type: {suffix}")

    text = loaders[suffix](path)
    # Basic cleaning: collapse multiple blank lines.
    import re

    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return LoadedDocument(
        text=text,
        source=path.name,
        metadata={"source": path.name, "type": suffix.lstrip(".")},
    )


# ---------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------
def main():
    # Load the sample documents that ship with the repo.
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
    files = sorted(sample_dir.glob("*"))

    print("Loading sample documents:\n")
    for file in files:
        doc = load_document(file)
        print(f"  {doc.source:<28} type={doc.metadata['type']:<4} chars={len(doc.text)}")
        print(f"    Preview: {doc.text[:90]!r}...")
        print()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Create a small .csv and .json file in data/sample/ and load them.
# 2. Add a loader for .xlsx (Excel) using pandas.read_excel.
# 3. For the PDF loader, also record the page number of each page in the
#    metadata. (Hint: you'll need to return a list of pages, not one string.)