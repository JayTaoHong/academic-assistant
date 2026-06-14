from collections import deque
from backend.utils.logger import get_logger

logger = get_logger(__name__)


class BufferMemory:
    """短期记忆缓冲区 —— 基于滑动窗口的对话历史管理"""

    def __init__(self, max_length: int = 10):
        self.max_length = max_length
        self._messages: deque[dict] = deque(maxlen=max_length)

    def add(self, role: str, content: str):
        """添加一条消息到缓冲区"""
        self._messages.append({"role": role, "content": content})

    def add_user_message(self, content: str):
        """添加用户消息"""
        self.add("user", content)

    def add_assistant_message(self, content: str):
        """添加助手消息"""
        self.add("assistant", content)

    def get_messages(self) -> list[dict]:
        """获取所有消息（用于发送给 LLM）"""
        return list(self._messages)

    def get_last_n(self, n: int) -> list[dict]:
        """获取最近的 n 条消息"""
        messages = list(self._messages)
        return messages[-n:] if n < len(messages) else messages

    def load_messages(self, messages: list[dict]):
        """从数据库批量加载历史消息，预填充缓冲区"""
        self._messages.clear()
        for msg in messages:
            self._messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", ""),
            })

    def clear(self):
        """清空缓冲区"""
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)

    def __str__(self) -> str:
        return "\n".join(
            f"{msg['role']}: {msg['content'][:100]}..."
            for msg in self._messages
        )
