from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import shutil
import tempfile

from app.ingest import process_document
from app.retrieve import VectorRetriever
from app.generate import AnswerGenerator


app = FastAPI(
    title="Verity API",
    description="A document-based question answering system",
    version="1.0.0"
)


retriever = VectorRetriever()
generator = AnswerGenerator()



class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Welcome to Verity!",
        "status": "running"
    }


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing."
        )

    suffix = Path(file.filename).suffix.lower()

    if suffix not in [".pdf", ".txt"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            shutil.copyfileobj(file.file, temp_file)
            temp_path = Path(temp_file.name)

        chunks = process_document(temp_path)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="The uploaded document contains no extractable text."
            )

        retriever.build_index(chunks)

        return {
            "message": "Document ingested successfully!",
            "filename": file.filename,
            "total_chunks": len(chunks)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        await file.close()

        if temp_path and temp_path.exists():
            temp_path.unlink()


@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if retriever.index is None:
        raise HTTPException(
            status_code=400,
            detail="Please ingest a document before asking questions."
        )

    try:

        retrieved_chunks = retriever.retrieve(
            query=question,
            top_k=3,
            threshold=0.0
        )

        answer = generator.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"],
                    "similarity": chunk["similarity"]
                }
                for chunk in retrieved_chunks
            ]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
