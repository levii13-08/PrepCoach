from typing import List, Dict, Optional

from app.config import (
    COLLECTION_JOBS,
    COLLECTION_QUESTIONS,
    COLLECTION_TECH_DOCS,
)


def retrieve(
    query: str,
    collection: str = COLLECTION_TECH_DOCS,
    k: int = 5,
    retrieve_k: int = 20,
    use_multi_query: bool = True,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    use_parent: bool = False,
    use_compression: bool = False,
    type_filter: Optional[str] = None,
    topic_filter: Optional[str] = None,
    difficulty_filter: Optional[str] = None,
    role_filter: Optional[str] = None,
    alpha: float = 0.5,
) -> List[Dict]:
    if use_multi_query:
        from app.rag.multi_query import multi_query_retrieve

        def _retriever_fn(q: str, k: int = retrieve_k):
            if use_hybrid:
                return _hybrid_retrieve(q, collection=collection, k=k, alpha=alpha)
            return _vector_retrieve(q, collection=collection, k=k)

        results = multi_query_retrieve(query, _retriever_fn, k=retrieve_k)
    elif use_hybrid:
        results = _hybrid_retrieve(query, collection=collection, k=retrieve_k, alpha=alpha)
    else:
        results = _vector_retrieve(query, collection=collection, k=retrieve_k)

    if topic_filter or difficulty_filter or type_filter or role_filter:
        from app.rag.metadata_filter import filter_by_metadata
        results = filter_by_metadata(
            results,
            type_filter=type_filter,
            topic_filter=topic_filter,
            difficulty_filter=difficulty_filter,
            role_filter=role_filter,
        )

    if use_rerank and results:
        from app.rag.reranker import rerank
        results = rerank(query, results, top_k=k)

    if use_parent and results:
        from app.rag.parent_retriever import parent_retriever
        results = parent_retriever.retrieve_with_parents(query, results)

    if use_compression and results:
        from app.rag.compression import compress_context
        results = compress_context(query, results)

    return results[:k]


def _vector_retrieve(query: str, *, collection: str, k: int = 20) -> List[Dict]:
    from app.rag.vectordb import load_collection

    vectorstore = load_collection(collection)
    docs = vectorstore.similarity_search_with_score(query, k=k)
    return [
        {
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": float(score),
            "source": "vector",
            "collection": collection,
        }
        for doc, score in docs
    ]


def _hybrid_retrieve(query: str, *, collection: str, k: int = 20, alpha: float = 0.5) -> List[Dict]:
    from app.rag.hybrid_retriever import hybrid_retrieve

    return hybrid_retrieve(query, k=k, alpha=alpha, collection=collection)


def format_context(results: List[Dict], use_compressed: bool = False) -> str:
    parts = []
    for r in results:
        content = r.get("compressed", r["content"]) if use_compressed else r["content"]
        source = r.get("source_query") or r.get("metadata", {}).get("filename", "unknown")
        parts.append(f"[Source: {source}] {content}")
    return "\n\n---\n\n".join(parts)
