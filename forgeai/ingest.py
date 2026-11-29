from __future__ import annotations
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocumentRecord:
    filename: str
    file_type: str
    content: str
    csv_columns: List[str] | None = None
    row_count: int = 0


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    index: int


def load_documents(folder: str | Path) -> List[DocumentRecord]:
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Document folder not found: {folder_path}")

    docs: List[DocumentRecord] = []
    for path in sorted(folder_path.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append(f"[Page {idx}]\n{txt}")
            docs.append(DocumentRecord(filename=path.name, file_type="pdf", content="\n\n".join(pages)))
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8", errors="replace") as f:
                rows = list(csv.DictReader(f))
            cols = list(rows[0].keys()) if rows else []
            lines = [f"CSV Table: {path.name} | Columns: {', '.join(cols)} | Rows: {len(rows)}"]
            for i, r in enumerate(rows, start=1):
                row_str = " | ".join(f"{k}: {v}" for k, v in r.items())
                lines.append(f"Row {i}: {row_str}")
            docs.append(
                DocumentRecord(
                    filename=path.name,
                    file_type="csv",
                    content="\n".join(lines),
                    csv_columns=cols,
                    row_count=len(rows),
                )
            )
        elif suffix in {".txt", ".md"}:
            docs.append(
                DocumentRecord(
                    filename=path.name,
                    file_type=suffix.lstrip("."),
                    content=path.read_text(encoding="utf-8", errors="replace"),
                )
            )
    return docs


def chunk_documents(
    docs: List[DocumentRecord], chunk_size: int = 450, chunk_overlap: int = 80
) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc in docs:
        text = re.sub(r"\n{3,}", "\n\n", doc.content).strip()
        if not text:
            continue
        if doc.file_type == "csv":
            lines = text.splitlines()
            header = lines[0] if lines else ""
            body = lines[1:]
            buf: List[str] = []
            cur_len = len(header)
            idx = 0
            for line in body:
                if cur_len + len(line) > chunk_size and buf:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc.filename}#c{idx}",
                            source=doc.filename,
                            text=header + "\n" + "\n".join(buf),
                            index=idx,
                        )
                    )
                    idx += 1
                    buf = buf[-2:] if len(buf) > 2 else []
                    cur_len = len(header) + sum(len(x) for x in buf)
                buf.append(line)
                cur_len += len(line)
            if buf:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.filename}#c{idx}",
                        source=doc.filename,
                        text=header + "\n" + "\n".join(buf),
                        index=idx,
                    )
                )
        else:
            start = 0
            idx = 0
            while start < len(text):
                end = min(len(text), start + chunk_size)
                if end < len(text):
                    split_at = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
                    if split_at > start + int(chunk_size * 0.55):
                        end = split_at + 1
                piece = text[start:end].strip()
                if piece:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc.filename}#c{idx}",
                            source=doc.filename,
                            text=piece,
                            index=idx,
                        )
                    )
                    idx += 1
                if end >= len(text):
                    break
                start = max(start + 1, end - chunk_overlap)
    return chunks


class HybridRetriever:
    """Zero-daemon hybrid retriever combining TF-IDF cosine similarity and lexical overlap."""

    def __init__(
        self,
        docs: List[DocumentRecord],
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        hybrid_alpha: float = 0.65,
    ):
        self.docs = docs
        self.chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.hybrid_alpha = hybrid_alpha
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        corpus = [c.text for c in self.chunks] or ["empty"]
        self.matrix = self.vectorizer.fit_transform(corpus)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9_\.]+", text.lower()))

    def retrieve(self, query: str, top_k: int = 4, min_score: float = 0.10) -> List[Tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_vec, self.matrix).flatten()
        q_tokens = self._tokenize(query)

        scored: List[Tuple[Chunk, float]] = []
        for idx, chunk in enumerate(self.chunks):
            c_tokens = self._tokenize(chunk.text)
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            score = float(self.hybrid_alpha * tfidf_scores[idx] + (1.0 - self.hybrid_alpha) * overlap)
            if score >= min_score:
                scored.append((chunk, round(score, 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
