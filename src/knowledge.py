from __future__ import annotations

from pathlib import Path
import os
import joblib
from typing import List, Dict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
from docx import Document
import markdown

from text_utils import chunk_text

SUPPORTED_EXTS = {".pdf", ".md", ".txt", ".docx"}


def list_knowledge_files(knowledge_dir: str):
    base = Path(knowledge_dir)
    if not base.exists():
        return []
    return sorted([str(p.relative_to(base)) for p in base.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS])


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts)


def _read_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join([p.text for p in doc.paragraphs])


def read_document(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".md", ".txt"}:
        return _read_text_file(path)
    if ext == ".pdf":
        return _read_pdf(path)
    if ext == ".docx":
        return _read_docx(path)
    return ""


def build_index(config) -> Dict:
    base = Path(config.knowledge_dir)
    base.mkdir(parents=True, exist_ok=True)
    documents = []
    metadata = []
    for path in base.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
            raw = read_document(path)
            for i, chunk in enumerate(chunk_text(raw, config.chunk_size, config.chunk_overlap)):
                documents.append(chunk)
                metadata.append({"source": str(path.relative_to(base)), "chunk_id": i})

    if not documents:
        index = {"documents": [], "metadata": [], "vectorizer": None, "matrix": None}
        joblib.dump(index, config.index_path)
        return index

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
    matrix = vectorizer.fit_transform(documents)
    index = {"documents": documents, "metadata": metadata, "vectorizer": vectorizer, "matrix": matrix}
    joblib.dump(index, config.index_path)
    return index


def load_or_build_index(config, force_rebuild: bool = False) -> Dict:
    index_path = Path(config.index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    if force_rebuild or not index_path.exists():
        return build_index(config)
    return joblib.load(index_path)


def retrieve_context(query: str, index: Dict, top_k: int = 5) -> List[Dict]:
    if not isinstance(index, dict) or not index or not index.get("documents") or index.get("vectorizer") is None:
        return []
    qv = index["vectorizer"].transform([query])
    sims = cosine_similarity(qv, index["matrix"]).flatten()
    ranked = sims.argsort()[::-1][:top_k]
    results = []
    for idx in ranked:
        results.append(
            {
                "text": index["documents"][idx],
                "score": float(sims[idx]),
                "source": index["metadata"][idx]["source"],
                "chunk_id": index["metadata"][idx]["chunk_id"],
            }
        )
    return results
