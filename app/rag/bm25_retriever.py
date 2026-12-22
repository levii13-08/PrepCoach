from typing import List, Dict
from rank_bm25 import BM25Okapi
from app.config import COLLECTION_TECH_DOCS
from app.rag.vectordb import load_collection


class BM25Retriever:
    def __init__(self):
        self.corpus = []
        self.metadata_list = []
        self.bm25 = None
        self.collection = COLLECTION_TECH_DOCS

    def build_index(self, documents: List[Dict]):
        self.corpus = [d["content"] for d in documents]
        self.metadata_list = [d["metadata"] for d in documents]
        if not self.corpus:
            self.bm25 = None
            return
        tokenized = [doc.lower().split() for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, k: int = 10) -> List[Dict]:
        if self.bm25 is None:
            self._load_from_vectorstore()
        if self.bm25 is None or not self.corpus:
            return []

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "content": self.corpus[idx],
                    "metadata": self.metadata_list[idx],
                    "score": float(scores[idx]),
                    "source": "bm25",
                    "collection": self.collection,
                })
        return results

    def _load_from_vectorstore(self):
        vectorstore = load_collection(self.collection)
        all_docs = vectorstore.get()
        documents = []
        for i, text in enumerate(all_docs["documents"]):
            documents.append({
                "content": text,
                "metadata": all_docs["metadatas"][i] if all_docs["metadatas"] else {},
            })
        self.build_index(documents)

    def set_collection(self, collection: str) -> None:
        if collection != self.collection:
            self.collection = collection
            self.bm25 = None


bm25_retriever = BM25Retriever()
