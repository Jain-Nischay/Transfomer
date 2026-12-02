from rank_bm25 import BM25Okapi
import numpy as np

class BM25Retriever:

    def __init__(self):
        self.bm25 = None
        self.doc_ids = None

    def preprocess(self, text):
        return text.lower().split()

    def build_index(self, documents, doc_ids):

        tokenized_docs = [
            self.preprocess(doc)
            for doc in documents
        ]

        self.bm25 = BM25Okapi(tokenized_docs)
        self.doc_ids = doc_ids 
    
    def retrieve(self, queries, top_k=5):

        results = {}

        for q_idx, query in enumerate(queries):

            tokens = self.preprocess(query)

            scores = self.bm25.get_scores(tokens)

            top_indices = np.argsort(scores)[::-1][:top_k]

            results[q_idx] = [
                self.doc_ids[idx]
                for idx in top_indices
            ]

        return results