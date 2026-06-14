from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader
from config.settings import settings  # 导入全局配置

API_KEY_NAME = "X-API-Key"
# auto_error=False：如果请求头里没有API Key，不会直接报错，而是返回None
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

async def get_api_key(api_key: str = Depends(api_key_header)):
    """验证API Key的依赖函数"""
    # 开发环境：如果.env里没配置API_KEY，直接放行（不用传请求头）
    if not settings.API_KEY:
        return api_key
    
    # 生产环境：验证API Key是否匹配
    if api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的API Key，请检查请求头"
        )
    return api_key