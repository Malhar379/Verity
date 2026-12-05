from pathlib import Path
from pypdf import PdfReader


def load_document(file_path: str | Path) -> str:
    """
    Load a TXT or PDF document and return its extracted text.
    """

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
    chunk_size: int = 500,
    overlap: int = 100
) -> list[str]:
    """
    Split text into overlapping chunks using word boundaries.
    """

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
    chunk_size: int = 500,
    overlap: int = 100
) -> list[dict]:
    """
    Load a document, split it into chunks,
    and attach source metadata.
    """

    file_path = Path(file_path)

    text = load_document(file_path)

    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap
    )

    processed_chunks = []

    for index, chunk in enumerate(chunks):
        processed_chunks.append({
            "text": chunk,
            "source": file_path.name,
            "chunk_id": index
        })

    return processed_chunks
