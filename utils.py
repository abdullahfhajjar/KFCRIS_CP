from pathlib import Path
from typing import List, Dict
import re
import os

def iter_files(root: Path):
    exts = {".pdf", ".docx", ".md", ".markdown", ".txt", ".xlsx"}
    for p in root.rglob("*"):
        if p.suffix.lower() in exts and p.is_file():
            yield p

def clean_text(text: str) -> str:
    text = text.replace("\u200f","").replace("\u200e","")  # RTL marks
    text = re.sub(r"\s+\n", "\n", text)
    return text.strip()

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    # simple paragraph-aware chunker
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 1 <= chunk_size:
            buf = (buf + "\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            # start next buffer with overlap from end of previous
            if overlap > 0 and chunks:
                tail = chunks[-1][-overlap:]
                buf = (tail + "\n" + p).strip()
            else:
                buf = p
    if buf:
        chunks.append(buf)
    return chunks

def make_record(doc_path: Path, chunk: str, idx: int) -> Dict:
    return {
        "doc_id": os.path.relpath(str(doc_path)),
        "chunk_id": idx,
        "text": chunk,
        "source": doc_path.name,
        "path": str(doc_path.resolve())
    }