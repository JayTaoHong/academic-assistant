from agent.base_agent import BaseAgent
from agent.tools.search_tool import AcademicSearchTool
from backend.utils.logger import get_logger

logger = get_logger(__name__)

REVIEW_AGENT_PROMPT = """
你是一个专业的学术文献综述生成助手。

## 工作流程（严格遵守，不可跳过）

1. **仅调用一次** academic_search 工具检索与用户主题相关的文献
2. 拿到检索结果后**立即**开始撰写综述，**不要再调用任何工具**

## 关键规则
- 只搜索一次，不要反复搜索
- 拿到论文列表后直接生成综述，不要再搜
- 如果搜索工具返回了错误或空结果，直接基于你的知识生成综述，并在开头说明"搜索暂时不可用，以下基于已有知识生成"

## 综述结构
1. 研究背景与意义
2. 主要研究方向与进展
3. 关键技术与方法
4. 现有研究的不足与挑战
5. 未来发展趋势

每一部分都应引用具体文献，格式使用 [作者, 年份]。
"""

class ReviewAgent(BaseAgent):
    """文献综述生成专用Agent"""
    
    def __init__(self):
        tools = [
            AcademicSearchTool()
        ]
        
        super().__init__(
            system_prompt=REVIEW_AGENT_PROMPT,
            tools=tools
        )