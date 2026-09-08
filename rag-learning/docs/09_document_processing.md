# Lesson 09 — Document Processing

> **What you will learn:** how to load text from many file formats, clean it,
> and prepare it for chunking and embedding.

---

## 1. The ingestion pipeline

Before a document can be searched, it must go through this pipeline:

```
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
```

This lesson covers the first four steps. Chunking is Lesson 10, embedding
is Lesson 02, storing is Lessons 05-08.

---

## 2. Loading different formats

Different file formats need different tools:

| Format | Tool | How |
|--------|------|-----|
| `.txt`, `.md` | built-in | `path.read_text()` |
| `.pdf` | `pypdf` | `PdfReader(path)` → `page.extract_text()` |
| `.docx` | `python-docx` | `docx.Document(path)` → paragraph texts |
| `.csv` | `csv` / `pandas` | read rows, join into lines |
| `.json` | `json` | read structure, pick text fields |
| `.html` | `beautifulsoup4` | strip tags, keep text |

### Example: loading a PDF

```python
from pypdf import PdfReader

reader = PdfReader("handbook.pdf")
text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
```

### Example: loading HTML

```python
from bs4 import BeautifulSoup

soup = BeautifulSoup(html_text, "html.parser")
text = soup.get_text(separator="\n")
```

---

## 3. Cleaning text

Raw extracted text often has problems:

- Multiple blank lines
- Extra whitespace
- Page headers/footers repeated on every page
- Broken words from PDF extraction

Basic cleaning:

```python
import re

text = re.sub(r"\n{3,}", "\n\n", text)   # collapse blank lines
text = text.strip()
```

---

## 4. The `load_document` helper

The repo provides a `load_document(path)` function that picks the right
loader by file extension:

```python
from examples_06_document_loading.document_loading import load_document

doc = load_document("data/documents/employee_handbook.md")
print(doc.text)      # the extracted text
print(doc.metadata)  # {"source": ..., "type": ...}
```

---

## 5. Run the example

```bash
python examples/06_document_loading/document_loading.py
```

---

## Exercises

### Beginner
1. Create a small `.csv` and `.json` file in `data/sample/` and load them.

### Intermediate
2. Add a loader for `.xlsx` (Excel) using `pandas.read_excel`.

### Challenge
3. For the PDF loader, record the page number of each page in the metadata.
   (Hint: return a list of pages, not one string.)