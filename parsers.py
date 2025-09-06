from pathlib import Path
from pypdf import PdfReader
from docx import Document
import markdown2
import pandas as pd

def read_pdf(path: Path) -> str:
    text_parts = []
    reader = PdfReader(str(path))
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)

def read_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)

def read_md(path: Path) -> str:
    # Keep plain text (strip HTML)
    html = markdown2.markdown(path.read_text(encoding="utf-8", errors="ignore"))
    # crude strip of tags:
    import re
    return re.sub(r"<[^>]+>", "", html)

def read_xlsx(path: Path) -> str:
    """Read Excel file and extract text from all sheets"""
    try:
        # Read all sheets
        xlsx_file = pd.ExcelFile(str(path))
        text_parts = []
        
        for sheet_name in xlsx_file.sheet_names:
            try:
                df = pd.read_excel(str(path), sheet_name=sheet_name, header=None)
                # Convert to string, drop NaN values, and join
                sheet_text = df.astype(str).replace('nan', '').apply(lambda x: ' '.join(x.dropna()), axis=1).str.strip()
                sheet_text = sheet_text[sheet_text != ''].tolist()
                if sheet_text:
                    text_parts.append(f"Sheet: {sheet_name}")
                    text_parts.extend(sheet_text)
                    text_parts.append("")  # Empty line between sheets
            except Exception:
                continue
        
        return "\n".join(text_parts)
    except Exception:
        return ""

def read_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            return read_pdf(path)
        if suffix in (".docx",):
            return read_docx(path)
        if suffix in (".md", ".markdown"):
            return read_md(path)
        if suffix in (".txt",):
            return path.read_text(encoding="utf-8", errors="ignore")
        if suffix in (".xlsx",):
            return read_xlsx(path)
    except Exception:
        return ""
    return ""