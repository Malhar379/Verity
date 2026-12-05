import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class VectorRetriever:
    """
    Creates embeddings, stores them in FAISS,
    and retrieves relevant document chunks.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def build_index(self, chunks: list[dict]) -> None:
        """
        Convert document chunks into embeddings
        and store them in a FAISS index.
        """

        if not chunks:
            raise ValueError("No document chunks provided.")

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        dimension = embeddings.shape[1]

        # Inner product on normalized vectors = cosine similarity
        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        # Keep original chunks for retrieving metadata
        self.chunks = chunks

        print(f"FAISS index created with {len(chunks)} chunks.")

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.35
    ) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.
        Results below the similarity threshold are discarded.
        """

        if self.index is None:
            raise RuntimeError(
                "FAISS index has not been built yet."
            )

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not -1 <= threshold <= 1:
            raise ValueError("Threshold must be between -1 and 1.")

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, len(self.chunks))
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            if float(score) < threshold:
                continue

            result = self.chunks[int(index)].copy()

            result["similarity"] = float(score)

            results.append(result)

        return results
