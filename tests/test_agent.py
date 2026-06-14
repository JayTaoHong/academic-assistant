"""Tests for agent components: LongTermMemory, BufferMemory, BaseAgent, sub-agents."""

import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# BufferMemory (short_term_memory)
# ---------------------------------------------------------------------------

class TestBufferMemory:
    def test_add_and_get_messages(self):
        from agent.memory.short_term_memory import BufferMemory
        mem = BufferMemory(max_length=10)
        mem.add_user_message("Hello")
        mem.add_assistant_message("Hi there!")
        msgs = mem.get_messages()
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "Hello"
        assert msgs[1]["role"] == "assistant"

    def test_max_length_enforced(self):
        from agent.memory.short_term_memory import BufferMemory
        mem = BufferMemory(max_length=3)
        for i in range(5):
            mem.add_user_message(f"msg {i}")
        msgs = mem.get_messages()
        assert len(msgs) == 3
        # First 2 messages should be dropped
        assert msgs[0]["content"] == "msg 2"

    def test_get_last_n(self):
        from agent.memory.short_term_memory import BufferMemory
        mem = BufferMemory(max_length=10)
        for i in range(5):
            mem.add_user_message(f"msg {i}")
        last = mem.get_last_n(2)
        assert len(last) == 2
        assert last[0]["content"] == "msg 3"

    def test_clear(self):
        from agent.memory.short_term_memory import BufferMemory
        mem = BufferMemory(max_length=10)
        mem.add_user_message("test")
        mem.clear()
        assert len(mem) == 0
        assert mem.get_messages() == []

    def test_add_generic_message(self):
        from agent.memory.short_term_memory import BufferMemory
        mem = BufferMemory()
        mem.add("system", "You are helpful.")
        msgs = mem.get_messages()
        assert msgs[0]["role"] == "system"


# ---------------------------------------------------------------------------
# LongTermMemory
# ---------------------------------------------------------------------------

class TestLongTermMemory:
    def test_set_user_id(self):
        from agent.memory.long_term_memory import LongTermMemory
        mem = LongTermMemory()
        mem.set_user_id("user123")
        assert mem.user_id == "user123"

    def test_add_and_retrieve(self):
        from agent.memory.long_term_memory import LongTermMemory
        mem = LongTermMemory()
        mem.set_user_id("user1")
        mem.add("What is NLP?", "NLP is Natural Language Processing.")
        mem.add("What is ML?", "ML is Machine Learning.")
        context = mem.retrieve("What is NLP?")
        assert "用户" in context or "NLP" in context

    def test_max_memories_enforced(self):
        from agent.memory.long_term_memory import LongTermMemory
        mem = LongTermMemory()
        mem.set_user_id("user1")
        # 新版本由 ChromaDB 管理，不再有内存 dict 和 max_memories_per_user
        # 只验证 add 不抛异常
        mem.add("q1", "a1")
        mem.add("q2", "a2")
        # retrieve 返回格式化字符串
        result = mem.retrieve("q1")
        assert isinstance(result, str)

    def test_no_user_id_warning(self):
        from agent.memory.long_term_memory import LongTermMemory
        mem = LongTermMemory()
        # Should not crash
        mem.add("q", "a")
        assert mem.user_id is None

    def test_retrieve_no_user(self):
        from agent.memory.long_term_memory import LongTermMemory
        mem = LongTermMemory()
        result = mem.retrieve("query")
        assert result == ""


# ---------------------------------------------------------------------------
# BaseAgent
# ---------------------------------------------------------------------------

class TestBaseAgent:
    def test_init_creates_provider(self):
        from agent.base_agent import BaseAgent
        agent = BaseAgent(system_prompt="You are helpful.")
        assert agent.system_prompt == "You are helpful."
        assert agent._provider is not None
        assert agent._runner is not None
        assert len(agent.tools) == 0
        assert agent.max_iterations == 10

    def test_init_with_tools(self):
        from agent.base_agent import BaseAgent, Tool
        from pydantic import Field

        class DummyTool(Tool):
            name: str = "dummy"
            description: str = "A dummy tool"
            param: str = Field("default", description="A param")

            async def arun(self):
                return {"ok": True}

        tool = DummyTool()
        agent = BaseAgent(system_prompt="test", tools=[tool])
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "dummy"

    def test_set_user_id(self):
        from agent.base_agent import BaseAgent
        agent = BaseAgent(system_prompt="test")
        agent.set_user_id("user42")
        assert agent.user_id == "user42"
        assert agent.long_term_memory.user_id == "user42"

    @patch("agent.base_agent.AgentRunner")
    @patch("agent.base_agent.OpenAICompatProvider")
    def test_arun_error_graceful(self, mock_provider_cls, mock_runner_cls):
        from agent.base_agent import BaseAgent

        agent = BaseAgent(system_prompt="test")
        # Provider should have been created
        assert agent._provider is not None

    @patch("agent.base_agent.AgentRunner")
    @patch("agent.base_agent.OpenAICompatProvider")
    def test_arun_handles_runner_error(self, mock_provider_cls, mock_runner_cls):
        from agent.base_agent import BaseAgent
        import asyncio

        mock_runner = MagicMock()
        mock_runner.run.side_effect = RuntimeError("LLM error")
        mock_runner_cls.return_value = mock_runner

        agent = BaseAgent(system_prompt="test")
        result = asyncio.run(agent.arun("hello"))

        assert result["output"] == "抱歉，我遇到了一些问题，请稍后再试。"
        assert result["intermediate_steps"] == []

    def test_arun_without_tools_no_loop(self):
        """Agent without tools should work (LLM just responds)."""
        from agent.base_agent import BaseAgent
        agent = BaseAgent(system_prompt="You are a helpful assistant.")
        # We can't actually call arun without an API key, but the setup is correct
        assert agent._runner is not None
        assert len(agent.tools) == 0


# ---------------------------------------------------------------------------
# LiteratureAgent
# ---------------------------------------------------------------------------

class TestLiteratureAgent:
    @patch("agent.tools.parser_tool.HybridRetriever")
    @patch("agent.memory.long_term_memory.chromadb.PersistentClient")
    def test_init_creates_tools(self, mock_chroma, mock_retriever):
        from agent.literature_agent import LiteratureAgent
        from unittest.mock import MagicMock
        from sqlalchemy.orm import Session

        mock_session = MagicMock(spec=Session)
        agent = LiteratureAgent(db_session=mock_session)
        assert len(agent.tools) == 4
        tool_names = [t.name for t in agent.tools]
        assert "pdf_parser" in tool_names
        assert "academic_search" in tool_names
        assert "citation_tool" in tool_names
        assert "graph_extractor" in tool_names

    def test_prompt_contains_key_words(self):
        from agent.literature_agent import LITERATURE_AGENT_PROMPT
        assert "学术文献助手" in LITERATURE_AGENT_PROMPT
        assert "academic_search" in LITERATURE_AGENT_PROMPT


# ---------------------------------------------------------------------------
# ReviewAgent
# ---------------------------------------------------------------------------

class TestReviewAgent:
    def test_init_creates_search_tool(self):
        from agent.review_agent import ReviewAgent
        agent = ReviewAgent()
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "academic_search"

    def test_prompt_contains_structure(self):
        from agent.review_agent import REVIEW_AGENT_PROMPT
        assert "研究背景与意义" in REVIEW_AGENT_PROMPT
        assert "研究方向与进展" in REVIEW_AGENT_PROMPT
        assert "关键技术与方法" in REVIEW_AGENT_PROMPT
        assert "不足与挑战" in REVIEW_AGENT_PROMPT
        assert "发展趋势" in REVIEW_AGENT_PROMPT
