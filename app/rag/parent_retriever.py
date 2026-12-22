from typing import List, Dict
from app.config import COLLECTION_TECH_DOCS
from app.rag.vectordb import load_collection


class ParentDocumentRetriever:
    def __init__(self, parent_chunk_size: int = 2000):
        self.parent_chunk_size = parent_chunk_size
        self.collection = COLLECTION_TECH_DOCS

    def get_parent(self, child_doc: Dict) -> Dict:
        vectorstore = load_collection(self.collection)
        metadata = child_doc.get("metadata", {})
        parent_id = metadata.get("parent_id")

        if parent_id:
            results = vectorstore.get(where={"chunk_index": int(parent_id)})
            if results and results["documents"]:
                return {
                    "content": results["documents"][0],
                    "metadata": results["metadatas"][0] if results["metadatas"] else {},
                    "source": "parent",
                    "collection": self.collection,
                }

        return {
            "content": child_doc["content"],
            "metadata": child_doc.get("metadata", {}),
            "source": "child_passthrough",
            "collection": child_doc.get("collection", self.collection),
        }

    def retrieve_with_parents(self, query: str, child_docs: List[Dict]) -> List[Dict]:
        results = []
        seen_parents = set()
        for doc in child_docs:
            parent = self.get_parent(doc)
            parent_content = parent["content"]
            if parent_content not in seen_parents:
                seen_parents.add(parent_content)
                results.append({
                    **parent,
                    "child_content": doc["content"],
                    "child_score": doc.get("score", 0),
                })
        return results


parent_retriever = ParentDocumentRetriever()
