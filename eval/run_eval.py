import json
import re
from pathlib import Path

from app.ingest import process_document
from app.retrieve import VectorRetriever
from app.generate import AnswerGenerator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"
QUESTIONS_FILE = PROJECT_ROOT / "eval" / "questions.json"


def load_questions():
    """Load evaluation questions from JSON."""

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_sample_documents():
    """Process all sample documents and combine their chunks."""

    all_chunks = []

    document_paths = sorted(
        path for path in SAMPLE_DOCS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in [".txt", ".pdf"]
    )

    if not document_paths:
        raise ValueError("No sample documents found.")

    for document in document_paths:

        print(f"Processing: {document.name}")

        chunks = process_document(document)

        all_chunks.extend(chunks)

    print(f"\nTotal documents: {len(document_paths)}")
    print(f"Total chunks: {len(all_chunks)}")

    return all_chunks


def calculate_token_f1(expected, actual):
    """Calculate lexical token-level F1 between two answers."""

    tokenize = lambda text: re.findall(r"\b\w+\b", text.lower())

    expected_tokens = tokenize(expected)
    actual_tokens = tokenize(actual)

    if not expected_tokens or not actual_tokens:
        return 0.0

    expected_set = set(expected_tokens)
    actual_set = set(actual_tokens)

    common = expected_set.intersection(actual_set)

    if not common:
        return 0.0

    precision = len(common) / len(actual_set)
    recall = len(common) / len(expected_set)

    return 2 * precision * recall / (precision + recall)


def is_abstention(answer):
    """Check whether Verity indicates that information is unavailable."""

    answer = answer.lower()

    refusal_phrases = [
        "couldn't find",
        "not available",
        "not present",
        "not provided",
        "do not contain",
        "does not contain",
        "cannot find",
        "can't find",
        "insufficient information"
    ]

    return any(phrase in answer for phrase in refusal_phrases)


def run_evaluation():

    print("\n========== VERITY EVALUATION ==========\n")

    questions = load_questions()

    all_chunks = load_sample_documents()

    retriever = VectorRetriever()
    generator = AnswerGenerator()

    retriever.build_index(all_chunks)

    print("\nStarting evaluation...\n")

    retrieval_successes = 0
    answer_scores = []
    abstention_successes = 0
    abstention_total = 0

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]
        expected_answer = question_data["expected_answer"]
        category = question_data["category"]

        print(f"\nQuestion {question_id}: {question}")

        retrieved_chunks = retriever.retrieve(
            query=question,
            top_k=3,
            threshold=0.0
        )

        answer = generator.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks
        )

        expected_documents = question_data.get(
            "expected_documents",
            [question_data["document"]]
            if question_data.get("document")
            else []
        )

        retrieved_sources = {
            chunk["source"] for chunk in retrieved_chunks
        }

        if category != "unanswerable":

            if retrieved_sources.intersection(expected_documents):
                retrieval_successes += 1

        abstained = is_abstention(answer)

        if category == "unanswerable":

            abstention_total += 1

            if abstained:
                abstention_successes += 1

            print("Expected: Abstain")
            print(f"Abstained correctly: {abstained}")

        else:

            score = calculate_token_f1(
                expected_answer,
                answer
            )

            answer_scores.append(score)

            print(f"Expected answer: {expected_answer}")
            print(f"Generated answer: {answer}")
            print(f"Answer token F1: {score:.2f}")

        print(f"Retrieved sources: {retrieved_sources}")
        print("-" * 50)

    answerable_total = len(questions) - abstention_total

    retrieval_rate = (
        retrieval_successes / answerable_total * 100
        if answerable_total else 0
    )

    average_answer_score = (
        sum(answer_scores) / len(answer_scores) * 100
        if answer_scores else 0
    )

    abstention_accuracy = (
        abstention_successes / abstention_total * 100
        if abstention_total else 0
    )

    print("\n========== EVALUATION RESULTS ==========\n")

    print(f"Total questions: {len(questions)}")

    print(
        f"Retrieval success: "
        f"{retrieval_successes}/{answerable_total} "
        f"({retrieval_rate:.2f}%)"
    )

    print(
        f"Average answer token F1: "
        f"{average_answer_score:.2f}%"
    )

    print(
        f"Abstention accuracy: "
        f"{abstention_successes}/{abstention_total} "
        f"({abstention_accuracy:.2f}%)"
    )

    print("\n========================================")


if __name__ == "__main__":
    run_evaluation()
