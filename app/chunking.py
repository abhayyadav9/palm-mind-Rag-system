from io import BytesIO
from pathlib import Path
import re
from typing import Literal
from pypdf import PdfReader

ChunkStrategy = Literal["fixed", "sentence"]


def extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        return content.decode("utf-8", errors="ignore").strip()
    if ext == ".pdf":
        reader = PdfReader(BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    raise ValueError("Only .pdf and .txt files are supported.")


def chunk_fixed(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    step = max(1, size - overlap)
    return [cleaned[i : i + size].strip() for i in range(0, len(cleaned), step)]


def chunk_sentence(text: str, max_chars: int = 500) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(chunk_fixed(sentence, size=max_chars, overlap=0))
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def chunk_text(
    text: str, strategy: ChunkStrategy, chunk_size: int = 500, overlap: int = 50
) -> list[str]:
    if strategy == "fixed":
        return chunk_fixed(text, size=chunk_size, overlap=overlap)
    if strategy == "sentence":
        return chunk_sentence(text, max_chars=chunk_size)
    raise ValueError(f"Unsupported chunking strategy: {strategy}")
