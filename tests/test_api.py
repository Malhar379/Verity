from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200


def test_ask_before_ingest():
    # Runs before any document is ingested, so the index is still empty.
    response = client.post("/ask", json={"question": "hi"})

    assert response.status_code == 400


def test_ingest_rejects_docx():
    response = client.post(
        "/ingest",
        files={"file": ("a.docx", b"x")}
    )

    assert response.status_code == 400