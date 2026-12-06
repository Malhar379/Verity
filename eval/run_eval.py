import argparse
import json
import re
from pathlib import Path

from app.config import SIMILARITY_THRESHOLD, TOP_K
from app.ingest import process_document
from app.retrieve import VectorRetriever
from app.generate import AnswerGenerator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"
QUESTIONS_FILE = PROJECT_ROOT / "eval" / "questions.json"

SWEEP_THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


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


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def calculate_token_f1(expected, actual):
    """Lexical token-level F1 between two answers (rough, secondary metric)."""

    expected_set = set(tokenize(expected))
    actual_set = set(tokenize(actual))

    if not expected_set or not actual_set:
        return 0.0

    common = expected_set.intersection(actual_set)

    if not common:
        return 0.0

    precision = len(common) / len(actual_set)
    recall = len(common) / len(expected_set)

    return 2 * precision * recall / (precision + recall)


def keyword_fraction(text, keywords):
    """Fraction of the expected keywords that appear in the text."""

    if not keywords:
        return 1.0

    text = text.lower()

    found = sum(1 for keyword in keywords if keyword.lower() in text)

    return found / len(keywords)


def is_abstention(answer):
    """Check whether Verity indicates that information is unavailable."""

    answer = answer.lower()

    refusal_phrases = [
    "couldn't find", "cannot find", "can't find",
    "not available", "not present", "not provided",
    "do not contain", "does not contain",
    "insufficient information",
    "no mention", "not mentioned", "does not mention", "doesn't mention",
    "no information", "not explicitly", "not stated", "not specified",

    ]


    return any(phrase in answer for phrase in refusal_phrases)


def retrieval_hit(question_data, retrieved_chunks):
    """Did the retrieved chunks actually contain the needed evidence?

    Uses the question's `keywords` (all must appear in the retrieved text).
    If `expected_documents` is given, every listed document must be retrieved.
    Falls back to a document-level check when neither is provided.
    """

    if not retrieved_chunks:
        return False

    sources = {chunk["source"] for chunk in retrieved_chunks}
    retrieved_text = " ".join(
        chunk["text"] for chunk in retrieved_chunks
    ).lower()

    keywords = question_data.get("keywords", [])
    required_documents = question_data.get("expected_documents", [])

    if keywords and not all(k.lower() in retrieved_text for k in keywords):
        return False

    if required_documents and not set(required_documents) <= sources:
        return False

    if not keywords and not required_documents:
        return question_data.get("document") in sources

    return True


def top_score(retriever, question):
    """Best similarity score for a question, with no threshold applied."""

    results = retriever.retrieve(
        query=question,
        top_k=TOP_K,
        threshold=-1.0
    )

    return results[0]["similarity"] if results else 0.0


def run_threshold_sweep(retriever, questions):
    """Show how different thresholds behave, without calling the LLM."""

    answerable = []
    unanswerable = []

    for question_data in questions:
        score = top_score(retriever, question_data["question"])

        if question_data["category"] == "unanswerable":
            unanswerable.append((question_data, score))
        else:
            answerable.append((question_data, score))

    print("\n========== THRESHOLD SWEEP (no LLM calls) ==========\n")

    print("Top similarity per question:")

    for question_data, score in answerable:
        print(
            f"  [answerable]   Q{question_data['id']:>2}  "
            f"{score:.3f}  {question_data['question']}"
        )

    for question_data, score in unanswerable:
        subtype = question_data.get("subtype", "")
        print(
            f"  [unanswerable] Q{question_data['id']:>2}  "
            f"{score:.3f}  {question_data['question']}  ({subtype})"
        )

    near_miss_total = sum(
        1 for q, _ in unanswerable if q.get("subtype") == "near_miss"
    )

    print("\nthreshold | false refusals | correct refusals | near-miss refused")
    print("----------+----------------+------------------+------------------")

    for threshold in SWEEP_THRESHOLDS:

        false_refusals = sum(
            1 for _, score in answerable if score < threshold
        )

        correct_refusals = sum(
            1 for _, score in unanswerable if score < threshold
        )

        near_miss_refused = sum(
            1 for q, score in unanswerable
            if q.get("subtype") == "near_miss" and score < threshold
        )

        print(
            f"{threshold:>9.2f} | "
            f"{false_refusals:>6}/{len(answerable):<7} | "
            f"{correct_refusals:>8}/{len(unanswerable):<8} | "
            f"{near_miss_refused:>8}/{near_miss_total:<8}"
        )

    print(
        "\nPick the threshold with few false refusals and many correct "
        "refusals, then set it in app/config.py."
    )


def run_evaluation(sweep_only=False):

    print("\n========== VERITY EVALUATION ==========\n")

    questions = load_questions()

    all_chunks = load_sample_documents()

    retriever = VectorRetriever()
    retriever.build_index(all_chunks)

    run_threshold_sweep(retriever, questions)

    if sweep_only:
        return

    generator = AnswerGenerator()

    print(f"\nRunning full evaluation with threshold = {SIMILARITY_THRESHOLD}\n")

    retrieval_hits = 0
    false_refusals = 0
    f1_scores = []
    keyword_scores = []
    correct_refusals = 0
    near_miss_correct = 0
    near_miss_total = 0
    answerable_total = 0
    unanswerable_total = 0

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]
        expected_answer = question_data["expected_answer"]
        category = question_data["category"]

        print(f"\nQuestion {question_id}: {question}")

        retrieved_chunks = retriever.retrieve(
            query=question,
            top_k=TOP_K,
            threshold=SIMILARITY_THRESHOLD
        )

        answer = generator.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks
        )

        abstained = is_abstention(answer)

        retrieved_sources = {
            chunk["source"] for chunk in retrieved_chunks
        }

        if category == "unanswerable":

            unanswerable_total += 1

            is_near_miss = question_data.get("subtype") == "near_miss"

            if is_near_miss:
                near_miss_total += 1

            if abstained:
                correct_refusals += 1

                if is_near_miss:
                    near_miss_correct += 1

            print("Expected: Abstain")
            print(f"Generated answer: {answer}")
            print(f"Abstained correctly: {abstained}")

        else:

            answerable_total += 1

            hit = retrieval_hit(question_data, retrieved_chunks)

            if hit:
                retrieval_hits += 1

            if abstained:
                false_refusals += 1

            f1 = calculate_token_f1(expected_answer, answer)
            f1_scores.append(f1)

            keyword_score = 0.0 if abstained else keyword_fraction(
                
                answer, question_data.get("keywords", [])
                
                )
            keyword_scores.append(keyword_score)

            print(f"Expected answer: {expected_answer}")
            print(f"Generated answer: {answer}")
            print(f"Retrieval hit: {hit}")
            print(f"Wrongly refused: {abstained}")
            print(f"Answer keyword match: {keyword_score * 100:.0f}%")
            print(f"Answer token F1: {f1:.2f}")

        print(f"Retrieved sources: {retrieved_sources}")
        print("-" * 50)

    def percent(part, whole):
        return part / whole * 100 if whole else 0.0

    average_f1 = (
        sum(f1_scores) / len(f1_scores) * 100 if f1_scores else 0.0
    )

    average_keywords = (
        sum(keyword_scores) / len(keyword_scores) * 100
        if keyword_scores else 0.0
    )

    print("\n========== EVALUATION RESULTS ==========\n")

    print(f"Threshold: {SIMILARITY_THRESHOLD}   Top-k: {TOP_K}")
    print(
        f"Questions: {len(questions)} "
        f"({answerable_total} answerable, {unanswerable_total} unanswerable)"
    )

    print(
        f"\nRetrieval hit (evidence in retrieved text): "
        f"{retrieval_hits}/{answerable_total} "
        f"({percent(retrieval_hits, answerable_total):.1f}%)"
    )

    print(
        f"False refusals (answerable but refused): "
        f"{false_refusals}/{answerable_total} "
        f"({percent(false_refusals, answerable_total):.1f}%)"
    )

    print(
        f"Correct refusals (unanswerable): "
        f"{correct_refusals}/{unanswerable_total} "
        f"({percent(correct_refusals, unanswerable_total):.1f}%)"
    )

    print(
        f"  of which near-miss: "
        f"{near_miss_correct}/{near_miss_total} "
        f"({percent(near_miss_correct, near_miss_total):.1f}%)"
    )

    print(f"\nAnswer keyword match (avg): {average_keywords:.1f}%")
    print(f"Answer token F1 (avg, rough): {average_f1:.1f}%")

    print("\n========================================")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sweep-only",
        action="store_true",
        help="Only run the threshold sweep (fast, no LLM calls)."
    )

    args = parser.parse_args()

    run_evaluation(sweep_only=args.sweep_only)