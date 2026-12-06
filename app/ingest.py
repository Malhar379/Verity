from pathlib import Path
from pypdf import PdfReader

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def load_document(file_path: str | Path) -> str:

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if file_path.suffix.lower() == ".txt":
        return file_path.read_text(encoding="utf-8")

    elif file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))

        pages = [
            page.extract_text() or ""
            for page in reader.pages
        ]

        return "\n".join(pages)

    else:
        raise ValueError(
            f"Unsupported file format: {file_path.suffix}"
        )


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def process_document(
    file_path: str | Path,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    source_name: str | None = None
) -> list[dict]:
    """Load a document and split it into chunks with metadata.

    source_name lets the caller supply the real filename (for example the
    name of an uploaded file), because the file on disk may be a temp file.
    """

    file_path = Path(file_path)

    text = load_document(file_path)

    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap
    )

    source = source_name or file_path.name

    processed_chunks = []

    for index, chunk in enumerate(chunks):
        processed_chunks.append({
            "text": chunk,
            "source": source,
            "chunk_id": index
        })

    return processed_chunks