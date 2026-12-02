from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class TransformerRetriever:

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.documents = None
        self.doc_ids = None
        self.doc_embeddings = None

    def build_index(self, documents, doc_ids):
        """
        documents: list[str]
        doc_ids: list[str]
        """

        self.documents = documents
        self.doc_ids = doc_ids

        self.doc_embeddings = self.model.encode(
            documents,
            convert_to_numpy=True,
            show_progress_bar=True
        )
    
    def retrieve(self, queries, top_k=5):

        query_embeddings = self.model.encode(
            queries,
            convert_to_numpy=True
        )

        similarity_matrix = cosine_similarity(
            query_embeddings,
            self.doc_embeddings
        )

        results = {}

        for q_idx, scores in enumerate(similarity_matrix):

            top_indices = np.argsort(scores)[::-1][:top_k]

            results[q_idx] = [
                self.doc_ids[idx]
                for idx in top_indices
            ]

        return results