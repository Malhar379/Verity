from app.retrieve import VectorRetriever


def make_chunks():
    return [
        {
            "text": "np.zeros creates an array filled with zeros.",
            "source": "a.txt",
            "chunk_id": 0
        },
        {
            "text": "Supervised learning uses labeled data.",
            "source": "b.txt",
            "chunk_id": 0
        }
    ]


def test_retrieves_relevant_chunk():
    retriever = VectorRetriever()
    retriever.build_index(make_chunks())

    top = retriever.retrieve(
        "What is supervised learning?",
        top_k=1,
        threshold=0.0
    )

    assert top[0]["source"] == "b.txt"


def test_threshold_filters_unrelated():
    retriever = VectorRetriever()
    retriever.build_index(make_chunks())

    results = retriever.retrieve(
        "What is the population of India?",
        top_k=3,
        threshold=0.5
    )

    assert results == []