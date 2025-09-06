import os, json
from pathlib import Path
from dotenv import load_dotenv
from parsers import read_text_from_file
from utils import iter_files, clean_text, chunk_text, make_record
from rag import VectorStore, get_embedder, embed_texts
from folder_mapping import get_folder_context
import numpy as np

def main():
    load_dotenv()
    docs_dir = Path(os.getenv("DOCS_DIR"))
    index_dir = Path(os.getenv("INDEX_DIR"))
    chunk_size = int(os.getenv("CHUNK_SIZE", "1200"))
    overlap = int(os.getenv("CHUNK_OVERLAP", "200"))

    print(f"Indexing from: {docs_dir}")
    records = []
    for f in iter_files(docs_dir):
        text = clean_text(read_text_from_file(f))
        if not text: 
            continue
        chunks = chunk_text(text, chunk_size, overlap)
        folder_context = get_folder_context(str(f))
        for i, ch in enumerate(chunks):
            record = make_record(f, ch, i)
            record["folder_context"] = folder_context
            records.append(record)

    texts = [r["text"] for r in records]
    embedder = get_embedder()
    embeddings = embed_texts(embedder, texts)

    vs = VectorStore(index_dir)
    vs.build(embeddings, records)
    print(f"Indexed {len(records)} chunks into {index_dir}")

if __name__ == "__main__":
    main()