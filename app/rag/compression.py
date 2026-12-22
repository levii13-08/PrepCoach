from typing import List, Dict
from app.rag.embeddings import embedding_model


def compress_context(query: str, documents: List[Dict], target_length: int = 500) -> List[Dict]:
    compressed = []
    for doc in documents:
        content = doc["content"]
        if len(content) <= target_length:
            compressed.append({**doc, "compressed": content})
            continue

        sentences = content.replace("\n", " ").split(". ")
        query_embedding = embedding_model.embed_query(query)
        scored_sentences = []

        for sent in sentences:
            if not sent.strip():
                continue
            sent_embedding = embedding_model.embed_query(sent)
            similarity = _cosine_similarity(query_embedding, sent_embedding)
            scored_sentences.append((similarity, sent))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)

        compressed_text = ""
        for _, sent in scored_sentences:
            if len(compressed_text) + len(sent) + 2 <= target_length:
                compressed_text += sent + ". "
            else:
                break

        compressed.append({**doc, "compressed": compressed_text.strip() or content[:target_length]})
    return compressed


def _cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
