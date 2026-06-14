import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# 加载.env文件
load_dotenv()

class Settings(BaseSettings):
    """应用全局配置类"""
    
    # 应用基本配置
    APP_NAME: str = os.getenv("APP_NAME", "智能学术文献助手")
    APP_VERSION: str = os.getenv("APP_VERSION", "1.0.0")
    DEBUG: bool = os.getenv("DEBUG", "True").lower() == "true"
    
    # 大模型配置
    LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek-chat")
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

    @property
    def LLM_MODEL_DISPLAY_NAME(self) -> str:
        """将API模型ID映射为用户可读的详细版本名称"""
        mapping = {
            "deepseek-chat": "DeepSeek-V3",
            "deepseek-v4-pro": "DeepSeek-V4-Pro",
            "deepseek-reasoner": "DeepSeek-R1",
        }
        return mapping.get(self.LLM_MODEL, self.LLM_MODEL)
    QWEN_API_KEY: str = os.getenv("QWEN_API_KEY", "")
    
    # 学术API配置
    SEMANTIC_SCHOLAR_API_KEY: str = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
    ARXIV_API_URL: str = os.getenv("ARXIV_API_URL", "http://export.arxiv.org/api/query")
    
    # 数据库配置
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./data/db/academic.db")
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    
    # 向量数据库配置
    CHROMA_PERSIST_DIRECTORY: str = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/vector_store")
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    RERANKER_MODEL_NAME: str = os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-v2-m3")
    MEMORY_EXTRACTION_INTERVAL_SECONDS: int = int(os.getenv("MEMORY_EXTRACTION_INTERVAL_SECONDS", "86400"))
    MEMORY_EXTRACTION_BATCH_SIZE: int = int(os.getenv("MEMORY_EXTRACTION_BATCH_SIZE", "20"))
    
    # 文件上传配置
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "./data/pdfs")
    MAX_UPLOAD_SIZE: int = int(os.getenv("MAX_UPLOAD_SIZE", "52428800"))  # 50MB
    
    # 日志配置
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "./logs/app.log")

    # 安全配置
    API_KEY: str = os.getenv("API_KEY", "")  # 生产环境设置强密钥

# 全局配置实例
settings = Settings()
