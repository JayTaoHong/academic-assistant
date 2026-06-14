"""
Agent 基类 —— 基于 nanobot 0.2.0 的 AgentRunner + OpenAICompatProvider。

提供适配层 Tool（Pydantic Field 风格）和 BaseAgent，使下游代码无需改动。
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic.fields import FieldInfo

from nanobot.agent.runner import AgentRunner, AgentRunSpec
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.providers.openai_compat_provider import OpenAICompatProvider

from config.settings import settings
from agent.memory.short_term_memory import BufferMemory
from agent.memory.long_term_memory import LongTermMemory
from backend.utils.logger import get_logger
from backend.utils.monitoring import duration_ms, increment, log_event, now_ms, observe_latency

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# JSON type mapping for Pydantic Field → OpenAI function schema
# ---------------------------------------------------------------------------

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


# ---------------------------------------------------------------------------
# Tool 适配器 —— 兼容 nanobot ToolRegistry + Pydantic Field 风格
# ---------------------------------------------------------------------------

class Tool:
    """工具基类（非 Pydantic BaseModel，避免实例化验证冲突）。

    子类用 ``pydantic.Field`` 声明参数，实现 ``async arun() -> dict``。
    适配器自动从 FieldInfo 提取元数据生成 JSON Schema / OpenAI function schema，
    并桥接 ``execute(**kwargs)`` → ``arun()``。
    """

    name: str = ""
    description: str = ""

    # —— 由 __init_subclass__ 自动填充 ——
    _param_specs: dict[str, FieldInfo] = {}
    _param_defaults: dict[str, Any] = {}

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        specs: dict[str, FieldInfo] = {}
        defaults: dict[str, Any] = {}
        annotations = cls.__dict__.get("__annotations__", {})

        for attr_name in list(vars(cls).keys()):
            if attr_name.startswith("_"):
                continue
            attr_value = vars(cls)[attr_name]
            if isinstance(attr_value, FieldInfo):
                # 从 __annotations__ 获取类型，注回 FieldInfo
                if attr_name in annotations:
                    attr_value.annotation = annotations[attr_name]
                specs[attr_name] = attr_value
                if not attr_value.is_required():
                    defaults[attr_name] = attr_value.default
                elif attr_value.default_factory is not None:
                    defaults[attr_name] = attr_value.default_factory()

        cls._param_specs = specs
        cls._param_defaults = defaults

    def __init__(self, **data: Any):
        specs = type(self)._param_specs
        defaults = type(self)._param_defaults

        # Set name / description
        for attr in ("name", "description"):
            val = data.get(attr, getattr(type(self), attr, ""))
            object.__setattr__(self, attr, val)

        # Set parameter fields: kwargs > default > None
        for param_name in specs:
            if param_name in data:
                val = data[param_name]
            elif param_name in defaults:
                val = defaults[param_name]
            else:
                val = None
            object.__setattr__(self, param_name, val)

    # ---- nanobot 兼容接口 ------------------------------------------------

    @property
    def parameters(self) -> dict[str, Any]:
        """由 FieldInfo 自动生成 JSON Schema"""
        properties: dict[str, Any] = {}
        required: list[str] = []

        for param_name, spec in type(self)._param_specs.items():
            if param_name in ("name", "description"):
                continue
            json_type = _TYPE_MAP.get(spec.annotation)
            if json_type is None:
                # 跳过非 JSON 兼容类型（如 sqlalchemy Session）
                continue
            properties[param_name] = {
                "type": json_type,
                "description": (spec.description or "").strip(),
            }
            if spec.is_required():
                required.append(param_name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }

    def to_schema(self) -> dict[str, Any]:
        """生成 OpenAI function-calling schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @property
    def read_only(self) -> bool:
        return False

    @property
    def concurrency_safe(self) -> bool:
        return False

    # ---- 参数注入 --------------------------------------------------------

    def set_params(self, params: dict[str, Any]):
        """将 LLM 返回的参数写入对应的字段"""
        for key, value in params.items():
            if key in type(self)._param_specs:
                object.__setattr__(self, key, value)

    # ---- 执行桥接 --------------------------------------------------------

    async def execute(self, **kwargs: Any) -> str:
        """nanobot 调用入口 → 委托给子类的 arun()"""
        import json

        self.set_params(kwargs)
        result = await self.arun()
        object.__setattr__(self, "_last_result", result)
        return json.dumps(result, ensure_ascii=False)

    async def arun(self) -> dict[str, Any]:
        """子类必须实现此方法"""
        raise NotImplementedError("Subclasses must implement arun()")

    def get_last_result(self) -> Optional[dict[str, Any]]:
        """获取最近一次执行的结构化结果"""
        return getattr(self, "_last_result", None)


# ---------------------------------------------------------------------------
# BaseAgent —— 封装 nanobot AgentRunner
# ---------------------------------------------------------------------------

class BaseAgent:
    """Agent 基类，内部使用 nanobot 的 AgentRunner 执行 ReAct 循环。

    下游子类（LiteratureAgent、ReviewAgent）只需：
    1. 传入 ``system_prompt`` 和 ``tools``
    2. 调用 ``await agent.arun(user_input)``
    """

    def __init__(
        self,
        system_prompt: str,
        tools: Optional[list[Tool]] = None,
        db_session=None,
    ):
        self.system_prompt = system_prompt
        self.tools: list[Tool] = tools or []

        # nanobot 组件
        self._provider = OpenAICompatProvider(
            api_key=settings.DEEPSEEK_API_KEY,
            api_base=settings.DEEPSEEK_BASE_URL,
            default_model=settings.LLM_MODEL,
        )
        self._runner = AgentRunner(self._provider)

        # 记忆系统
        self.short_term_memory = BufferMemory(max_length=10)
        self.long_term_memory = LongTermMemory(db_session=db_session)

        # 配置
        self.max_iterations = 10
        self.user_id: Optional[str] = None

    # ---- 用户标识 --------------------------------------------------------

    def set_user_id(self, user_id: str):
        """设置当前用户 ID，用于长期记忆"""
        self.user_id = user_id
        self.long_term_memory.set_user_id(user_id)

    # ---- 历史加载 --------------------------------------------------------

    def load_history(self, messages: list[dict]):
        """从数据库加载历史消息到短期记忆"""
        self.short_term_memory.load_messages(messages)

    # ---- 主入口 ----------------------------------------------------------

    async def arun(
        self, user_input: str,
        context: str = "",  # RAG/LTM 上下文，一次性注入不存记忆
        **_kwargs: Any,
    ) -> dict:
        """运行 Agent，返回 {"output": ..., "intermediate_steps": [...]}"""
        try:
            run_start = now_ms()
            logger.info(f"Agent 收到用户输入: {user_input[:200]}")

            # 1. 长期记忆增强（注入到 context，不污染 user_input）
            if self.user_id:
                ltm = self.long_term_memory.retrieve(user_input)
                if ltm:
                    context = f"{ltm}\n\n{context}" if context else ltm

            # 2. 构建消息列表
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self.system_prompt}
            ]
            messages.extend(self.short_term_memory.get_messages())

            # 一次性上下文（RAG + LTM），不进入记忆
            if context:
                messages.append({"role": "system", "content": context})

            messages.append({"role": "user", "content": user_input})

            # 3. 注册工具
            registry = ToolRegistry()
            for tool in self.tools:
                registry.register(tool)

            # 4. 构建运行配置
            spec = AgentRunSpec(
                initial_messages=messages,
                tools=registry,
                model=settings.LLM_MODEL,
                max_iterations=self.max_iterations,
                max_tool_result_chars=10_000,
                temperature=0.1,
                max_tokens=4096,
                context_window_tokens=128_000,
            )

            # 5. 执行
            llm_start = now_ms()
            result = await self._runner.run(spec)
            llm_duration = duration_ms(llm_start)

            output = result.final_content or ""
            increment("llm_calls_total", model=settings.LLM_MODEL)
            observe_latency("llm_call_duration_ms", llm_duration, model=settings.LLM_MODEL)
            log_event(
                "llm_call",
                model=settings.LLM_MODEL,
                duration_ms=llm_duration,
                input_messages=len(messages),
                tools_available=len(self.tools),
                tools_used=list(result.tools_used),
                output_chars=len(output),
            )

            # 6. 从工具实例中提取结构化中间结果
            intermediate_steps: list[tuple[str, dict]] = []
            for tool_name in result.tools_used:
                for tool in self.tools:
                    if tool.name == tool_name:
                        r = tool.get_last_result()
                        if r:
                            intermediate_steps.append((tool_name, r))
                        break

            # 7. 更新记忆（只存原始消息，不存 context）
            self.short_term_memory.add_user_message(user_input)
            self.short_term_memory.add_assistant_message(output)
            if self.user_id:
                self.long_term_memory.add(user_input, output)

            total_duration = duration_ms(run_start)
            observe_latency("agent_run_duration_ms", total_duration, model=settings.LLM_MODEL)
            logger.info(f"Agent 处理完成: {output[:100]}...")
            log_event(
                "agent_run",
                model=settings.LLM_MODEL,
                duration_ms=total_duration,
                output_chars=len(output),
                intermediate_steps=len(intermediate_steps),
            )
            return {
                "output": output,
                "intermediate_steps": intermediate_steps,
            }

        except Exception as e:
            increment("llm_errors_total", model=settings.LLM_MODEL)
            logger.error(f"Agent 运行出错: {str(e)}", exc_info=True)
            log_event("agent_run_error", level="error", model=settings.LLM_MODEL, error=str(e))
            return {
                "output": "抱歉，我遇到了一些问题，请稍后再试。",
                "intermediate_steps": [],
            }
