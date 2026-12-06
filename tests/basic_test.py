import pytest
from pathlib import Path

from app.ingest import (
    load_document,
    chunk_text,
    process_document
)

def test_load_txt_document(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Hello Verity!", encoding="utf-8")

    result = load_document(file)

    assert result == "Hello Verity!"


def test_load_missing_document():
    with pytest.raises(FileNotFoundError):
        load_document("missing.txt")


def test_load_unsupported_file(tmp_path):
    file = tmp_path / "sample.docx"
    file.write_text("Some content")

    with pytest.raises(ValueError):
        load_document(file)


def test_chunk_text():
    text = " ".join(["word"] * 1000)

    chunks = chunk_text(
        text,
        chunk_size=500,
        overlap=100
    )

    assert len(chunks) == 3


def test_chunk_overlap():
    text = "one two three four five six"

    chunks = chunk_text(
        text,
        chunk_size=4,
        overlap=2
    )

    assert chunks[0] == "one two three four"
    assert chunks[1] == "three four five six"


def test_empty_text():
    result = chunk_text("")

    assert result == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Hello world", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text(
            "Hello world",
            chunk_size=10,
            overlap=10
        )


def test_process_document(tmp_path):
    file = tmp_path / "python_basics.txt"

    file.write_text(
        "Python is a programming language. "
        "It is widely used in data science.",
        encoding="utf-8"
    )

    chunks = process_document(
        file,
        chunk_size=5,
        overlap=1
    )

    assert len(chunks) > 0
    assert chunks[0]["source"] == "python_basics.txt"
    assert chunks[0]["chunk_id"] == 0
    assert "text" in chunks[0]


def test_process_document_uses_source_name(tmp_path):
    # Uploaded files are saved under a temp name, so the real
    # filename has to be passed in for citations to be correct.
    file = tmp_path / "tmpab12cd.txt"
    file.write_text("Some policy text for testing.", encoding="utf-8")

    chunks = process_document(file, source_name="hr_policy.txt")

    assert chunks[0]["source"] == "hr_policy.txt"


def test_process_empty_document(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    result = process_document(file)

    assert result == []