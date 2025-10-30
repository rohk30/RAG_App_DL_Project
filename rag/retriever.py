import pickle
from typing import List, Dict, Tuple
import numpy as np


class Retriever:
    """
    Simple TF-IDF retriever with cosine similarity and a relevance threshold.
    If the best matches are below `min_score`, topk() returns an empty list.
    """

    def __init__(self, index_path: str = "rag/index.pkl"):
        with open(index_path, "rb") as f:
            idx = pickle.load(f)
        self.docs: List[Dict] = idx["docs"]
        self.vectorizer = idx["vectorizer"]
        self.X = idx["X"]  # sparse matrix (n_docs x n_terms)

        # precompute document norms for cosine similarity (sparse-safe)
        # ||doc|| = sqrt(sum_j X_ij^2)
        self._doc_norms = np.sqrt((self.X.multiply(self.X)).sum(axis=1)).A1 + 1e-12

    def _cosine_scores(self, query: str) -> np.ndarray:
        """Return cosine similarity scores between query and all docs."""
        qv = self.vectorizer.transform([query])  # (1 x n_terms), sparse
        if qv.nnz == 0:
            # Query had no known terms; return all zeros
            return np.zeros(self.X.shape[0], dtype=float)

        # numerators = X · q^T  (dense 1d array)
        numer = self.X.dot(qv.T).toarray().ravel()

        # ||q||
        q_norm = np.linalg.norm(qv.toarray()) + 1e-12

        # cosine = (X·q) / (||X_i|| * ||q||)
        sims = numer / (self._doc_norms * q_norm)
        # numeric safety (clip to [-1,1], then non-negative due to TF-IDF)
        sims = np.clip(sims, 0.0, 1.0)
        return sims

    def topk(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.15,
        return_scores: bool = True,
    ) -> List[Tuple[float, Dict]]:
        """
        Retrieve top-k docs by cosine similarity. Results with score < min_score
        are filtered out. If nothing passes the threshold, returns [].

        Args:
            query:      user query text
            k:          max number of docs to return
            min_score:  minimum cosine similarity to consider 'relevant'
            return_scores: include (score, doc) tuples (always True here for API symmetry)

        Returns:
            List of (score, doc_dict) sorted by score desc, filtered by min_score.
        """
        sims = self._cosine_scores(query)
        if sims.size == 0:
            return []

        # argsort descending
        idx = np.argpartition(-sims, kth=min(k, len(sims)-1))[:k]
        # sort that slice
        idx = idx[np.argsort(-sims[idx])]

        results = [(float(sims[i]), self.docs[i]) for i in idx]
        # filter by threshold
        results = [r for r in results if r[0] >= min_score]
        return results
