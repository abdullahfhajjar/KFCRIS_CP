from pathlib import Path
import os, json
import numpy as np
from fastembed import TextEmbedding
import faiss
import requests
from typing import List, Dict

class VectorStore:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = index_dir / "faiss.index"
        self.meta_path = index_dir / "meta.jsonl"
        self.d = None
        self.index = None
        self.meta = []

    def load(self):
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
        if self.meta_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as f:
                self.meta = [json.loads(line) for line in f]
        if self.index:
            self.d = self.index.d

    def save(self):
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def build(self, embeddings: np.ndarray, metas: List[Dict]):
        self.d = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.d)  # cosine via normalized vectors
        self.index.add(embeddings.astype(np.float32))
        self.meta = metas
        self.save()

    def search(self, query_emb: np.ndarray, top_k: int = 6):
        D, I = self.index.search(query_emb.astype(np.float32), top_k)
        return [(int(i), float(d)) for i, d in zip(I[0], D[0])]

def get_embedder():
    # multilingual; good Arabic/English
    return TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

def embed_texts(embedder, texts: List[str]) -> np.ndarray:
    vecs = list(embedder.embed(texts))
    # L2-normalise for cosine
    arr = np.vstack(vecs).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr / norms

def call_ollama(system_prompt: str, user_prompt: str, model: str, base_url: str) -> str:
    url = f"{base_url}/api/generate"
    payload = {"model": model, "prompt": f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}",
               "stream": False}
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    return r.json().get("response", "")

def format_citations(hits: List[Dict]) -> str:
    lines = []
    for h in hits:
        lines.append(f"- {h['source']} — chunk {h['chunk_id']} ({h['path']})")
    return "\n".join(lines)