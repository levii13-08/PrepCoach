from langchain_huggingface import HuggingFaceEmbeddings

from app.config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL, HF_TOKEN

_embedding_model = None


def _embedding_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        model_kwargs = {"device": _embedding_device()}
        if HF_TOKEN:
            model_kwargs["token"] = HF_TOKEN
        _embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs=model_kwargs,
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": EMBEDDING_BATCH_SIZE,
            },
        )
    return _embedding_model


class _EmbeddingProxy:
    def __getattr__(self, name):
        return getattr(_get_embedding_model(), name)

    def embed_query(self, text: str):
        return _get_embedding_model().embed_query(text)

    def embed_documents(self, texts: list[str]):
        return _get_embedding_model().embed_documents(texts)


embedding_model = _EmbeddingProxy()


def get_embedding(text: str):
    return embedding_model.embed_query(text)


def get_embeddings(texts: list[str]):
    return embedding_model.embed_documents(texts)
