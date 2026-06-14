from sentence_transformers import SentenceTransformer
from config.settings import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)

class EmbeddingModel:
    """嵌入模型封装类"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        logger.info(f"加载嵌入模型: {settings.EMBEDDING_MODEL_NAME}")
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
    
    def embed_query(self, query: str) -> list[float]:
        """生成查询的嵌入向量"""
        return self.model.encode(query, normalize_embeddings=True).tolist()
    
    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """生成文档的嵌入向量"""
        return self.model.encode(documents, normalize_embeddings=True).tolist()