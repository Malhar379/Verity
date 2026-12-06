# Verity: Evidence-Grounded Document Q&A

Ask questions about your documents and get answers with the sources they came from. If the retrieved evidence is weak, Verity says it couldn't find an answer instead of guessing.

Built with FastAPI, sentence-transformers, FAISS and a local LLM (Ollama).

![Verity answering a question with sources](images/answer.png)

## How it works

```
upload (PDF/TXT) -> split into chunks -> embed (MiniLM) -> FAISS index
question -> embed -> top-k similar chunks -> similarity threshold check
   -> enough evidence: local LLM answers from the chunks only, with sources
   -> weak evidence:  "I couldn't find relevant information in the provided documents."
```

## Features

- Upload PDF and TXT files; multiple documents can be loaded at once (re-uploading a file replaces its old chunks)
- Semantic search using cosine similarity (FAISS)
- Answers come with their sources: filename, chunk ID and similarity score
- Two layers of refusal: a similarity threshold on retrieval, plus a prompt that tells the model to answer only from the context
- Prompt-injection guard: the prompt treats retrieved documents as untrusted data
- Evaluation script with answerable, near-miss and off-topic questions, and a threshold sweep
- Tests for ingestion, retrieval and the API

## Tech stack

Python, FastAPI, sentence-transformers (`all-MiniLM-L6-v2`), FAISS, Ollama (`llama3.2:1b`), pypdf, pytest

## Run it

1. Install [Ollama](https://ollama.com), then pull the model:
   ```
   ollama pull llama3.2:1b
   ```
2. Set up the project (Windows shown; on Mac/Linux use `source venv/bin/activate`):
   ```
   python -m venv venv
   venv\Scripts\activate
   python -m pip install -r requirements.txt
   copy .env.example .env
   ```
3. Start the API:
   ```
   python -m uvicorn app.main:app --reload
   ```
4. Open http://localhost:8000/docs, use `POST /ingest` to upload a file from `sample_docs/`, then `POST /ask` with `{"question": "What is supervised learning?"}`.

Run the tests with `python -m pytest`, and the evaluation with `python -m eval.run_eval`.

## Example behavior

**Answered, with sources**

![Answered question](images/answer.png)

**Refused when there is no evidence**

![Refusal](images/refusal.png)

## Evaluation

The evaluation uses 21 hand-written questions over 3 short documents (11 chunks in total):

- 13 answerable questions (factual, conceptual, multi-part, cross-document)
- 8 unanswerable questions: 4 near-misses (on-topic but not in the documents) and 4 off-topic

Settings: chunks of 60 words with 15 overlap, top-3 retrieval, similarity threshold 0.25, `llama3.2:1b`.

Metrics:

- **Retrieval hit**: the evidence keywords appear in the retrieved chunks
- **False refusal**: an answerable question the system refused
- **Correct refusal**: an unanswerable question the system refused
- **Hand-graded accuracy**: I read each answer and marked it right or wrong. Short but correct answers count. Automatic token-overlap (F1) is only a rough signal, so it isn't the headline.

### Threshold sweep (retrieval only, no LLM)

Refusal here means no chunk scored above the threshold.

| Threshold | False refusals (of 13) | Correct refusals (of 8) | Near-misses refused (of 4) |
|-----------|------------------------|--------------------------|----------------------------|
| 0.15 | 0 | 3 | 0 |
| 0.20 | 0 | 4 | 0 |
| 0.25 | 3 | 5 | 1 |
| 0.30 | 4 | 7 | 3 |
| 0.35 | 4 | 8 | 4 |
| 0.40 | 4 | 8 | 4 |
| 0.45 | 4 | 8 | 4 |
| 0.50 | 6 | 8 | 4 |

### Full results (threshold 0.25)

The full evaluation was run twice. Results differ slightly because the LLM is not fully deterministic (temperature 0.2).

| Metric | Run 1 | Run 2 |
|--------|-------|-------|
| Retrieval hit | 6 / 13 | 6 / 13 |
| False refusals | 6 / 13 | 6 / 13 |
| Correct refusals | 6 / 8 | 7 / 8 |
| Near-misses refused | 2 / 4 | 3 / 4 |
| Hand-graded correct answers | 6 / 13 (+1 partial) | 5 / 13 (+1 partial) |
| Token F1 (rough) | 30.1% | 29.9% |

### What the evaluation showed

- **Smaller chunks helped, but not everywhere.** Going from 150-word chunks (5 chunks) to 60-word chunks (11 chunks) raised the Matplotlib questions (0.28 to 0.50 and 0.26 to 0.56) and the cross-document question (0.37 to 0.48). The four NumPy questions still score only 0.22 to 0.27, the same range as the near-miss unanswerable questions (0.21 to 0.32).
- **A score above the threshold doesn't mean the right chunk.** Half of the 6 false refusals (Q4, Q5, Q6) passed the threshold, but the retrieved chunks came from the wrong document, so the model correctly said it found no mention. The threshold can detect off-topic questions, but not wrong chunks.
- **The small model sometimes answers from its own knowledge.** On near-miss questions whose retrieved chunks passed the threshold, `llama3.2:1b` ignored the "use only the context" instruction: it gave a time complexity for decision trees in both runs (Q18) and named Python's creator in one run (Q14). The sweep suggests a fix: at thresholds of 0.35 and above, all 8 unanswerable questions are refused at retrieval, before the model can improvise, while the weakest properly retrieved answerable question scores 0.48. A threshold near 0.40 would sit in that gap. I have not re-run the full evaluation at that value, and it is tuned on the same 21 questions, so I treat it as indicative.
- **My first refusal detector missed phrasings** like "no mention of" and "not explicitly stated", which made early numbers misleading. I fixed it and re-ran.
- **My hypothesis for the NumPy misses** is that the embedding model is weak on code names like `np.zeros`. I have not tested this.

## Design decisions

- **Chunks of 60 words with 15 overlap.** `all-MiniLM-L6-v2` only reads about 256 tokens, so long chunks would be partly ignored. I started with 150 words and shrank them after the first evaluation showed factual questions scoring low.
- **Cosine similarity via normalized vectors and an inner-product index.** Scores are easy to interpret and compare against a threshold.
- **Two refusal layers.** The threshold stops weak retrieval early, and the prompt asks the model to admit when the context doesn't answer the question. The evaluation shows the second layer is unreliable with a 1B model, so the threshold matters more than I first expected.
- **Local LLM through Ollama.** It is free and private. The model call lives in one class (`generate.py`), so swapping to a hosted API is a small change.
- **Config in one place.** Chunk size, top-k and threshold live in `app/config.py`, so the API and the evaluation always use identical values.

## Limitations

- The index is in memory and resets when the server restarts
- Sources are filename and chunk ID, without page numbers, and show the retrieved chunks rather than the exact ones the model used
- The evaluation is small (21 questions, 3 short documents) and any threshold was tuned on the same questions
- Retrieval is weak on short, code-heavy documents, and a high similarity score does not guarantee the right chunk
- The 1B model can ignore the "use only the context" instruction and answer from its own knowledge
- Model output varies slightly between runs
- Only PDFs with selectable text are supported (no OCR)

## What I'd improve next

- Raise the threshold to about 0.40 and re-run the evaluation end to end
- A stronger embedding model, and sentence-aware chunking
- Hybrid search (BM25 plus embeddings) and reranking
- Page-level citations and a persistent vector store
- A larger evaluation set with held-out questions for tuning
- A larger or hosted LLM that follows the context-only instruction more reliably

## Project structure

```
verity/
├── app/
│   ├── config.py      # chunk size, top-k, threshold
│   ├── ingest.py      # load + chunk documents
│   ├── retrieve.py    # embeddings, FAISS index, threshold filtering
│   ├── generate.py    # prompt + local LLM call
│   └── main.py        # FastAPI: /ingest, /ask
├── eval/
│   ├── questions.json
│   └── run_eval.py    # threshold sweep + full evaluation
├── tests/
├── sample_docs/
├── images/
├── requirements.txt
└── .env.example
```
