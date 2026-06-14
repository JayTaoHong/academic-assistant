from sentence_transformers import CrossEncoder
from config.settings import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """交叉编码器重排器（懒加载：首次调用时才下载模型）"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _ensure_model(self):
        if self._model is None:
            logger.info(f"加载重排模型: {settings.RERANKER_MODEL_NAME}")
            self._model = CrossEncoder(settings.RERANKER_MODEL_NAME)

    def rerank(
        self, query: str, documents: list[str], top_k: int = 5
    ) -> list[tuple[str, float]]:
        """对检索结果进行重排"""
        if not documents:
            return []

        self._ensure_model()

        pairs = [(query, doc) for doc in documents]
        scores = self._model.predict(pairs)

        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]