from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class Word2VecRetriever:

    def __init__(
        self,
        vector_size=100,
        window=5,
        min_count=1
    ):

        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count

        self.model = None

    def preprocess(self, text):
        return text.lower().split()
    
    def build_index(self, documents, doc_ids):

        self.documents = documents
        self.doc_ids = doc_ids

        corpus = [
            self.preprocess(doc)
            for doc in documents
        ]

        self.model = Word2Vec(
            sentences=corpus,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=4
        )

        self.doc_vectors = np.array([
            self.text_to_vector(doc)
            for doc in documents
        ])

    def text_to_vector(self, text):

        words = self.preprocess(text)

        vectors = [
            self.model.wv[word]
            for word in words
            if word in self.model.wv
        ]

        if len(vectors) == 0:
            return np.zeros(self.vector_size)

        return np.mean(vectors, axis=0)
    
    def retrieve(self, queries, top_k=5):

        results = {}

        query_vectors = np.array([
            self.text_to_vector(q)
            for q in queries
        ])

        similarity_matrix = cosine_similarity(
            query_vectors,
            self.doc_vectors
        )

        for q_idx, scores in enumerate(similarity_matrix):

            top_indices = np.argsort(scores)[::-1][:top_k]

            results[q_idx] = [
                self.doc_ids[idx]
                for idx in top_indices
            ]

        return results

param_grid = [
    {"vector_size": 50, "window": 3},
    {"vector_size": 100, "window": 5},
    {"vector_size": 200, "window": 7},
]

best_score = -1
best_params = None

for params in param_grid:

    retriever = Word2VecRetriever(**params)

    retriever.build_index(documents, doc_ids)

    retrieved = retriever.retrieve(queries, top_k=5)

    score = mrr(retrieved, ground_truth)

    if score > best_score:
        best_score = score
        best_params = params

print(best_params)