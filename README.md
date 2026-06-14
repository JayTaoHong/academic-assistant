# 智能科研辅助系统 (Academic Assistant)

一个面向科研论文阅读、问答和综述生成的本地 RAG 应用。系统支持 PDF 上传解析、文献元数据抽取、混合检索、带来源引用的问答、本地/外部文献综述、RAG 质量检查和基础记忆能力。

## 功能概览

| 功能 | 状态 | 说明 |
|------|------|------|
| PDF 上传与解析 | 已支持 | 异步解析 PDF，抽取标题、作者、年份、会议/期刊，写入 `data/pdfs` |
| 重复论文检测 | 已支持 | 同一论文重复上传时提示已存在，避免重复入库 |
| 文件命名规范 | 已支持 | `{年份}_{会议期刊或arXiv}_{标题}.pdf`，标题含冒号时取冒号前内容 |
| 文献管理 | 已支持 | 文献列表、搜索、编辑元数据、结构化笔记、PDF 预览和高亮来源 |
| RAG 问答 | 已支持 | BGE-M3 向量检索 + BM25 + CrossEncoder 重排 + 来源编号引用 |
| 无证据保护 | 已支持 | 检索证据不足时拒绝编造，并提示当前文献中没有依据 |
| 多轮会话 | 已支持 | 会话列表、自动标题、历史消息加载 |
| 记忆能力 | 已支持 | 短期滑动窗口 + ChromaDB 用户长期记忆 + Celery 定时摘要抽取 |
| 文献综述 | 已支持 | 外部学术检索或本地文献库生成综述，支持证据覆盖、清空和 Markdown 导出 |
| RAG 质量检查 | 已支持 | 基于 `evals/datasets/qa_cases.jsonl` 的手工回归评测面板 |
| 前端 UI | 已支持 | React + Material UI，默认运行在 `http://localhost:3000` |

## 项目结构

```text
academic-assistant/
├── agent/                       # Agent、工具和记忆系统
│   ├── base_agent.py            # BaseAgent，封装 LLM 调用、工具和记忆
│   ├── literature_agent.py      # 文献问答 Agent
│   ├── review_agent.py          # 文献综述 Agent
│   ├── memory/                  # 短期/长期记忆
│   └── tools/                   # PDF 解析、学术检索、引用、图表提取
├── backend/                     # FastAPI 后端
│   ├── main.py                  # 应用入口、上传接口、健康检查、指标
│   ├── worker.py                # Celery 任务：PDF 解析、记忆抽取
│   ├── api/                     # chat / literature / review / evals / sessions
│   ├── models/                  # SQLAlchemy 模型
│   ├── schemas/                 # Pydantic Schema
│   └── utils/                   # 日志、异常、监控
├── rag/                         # RAG 切分、嵌入、检索和重排
├── evals/                       # RAG 回归评测脚本和用例
├── frontend/                    # React 前端
├── config/settings.py           # 环境变量配置
├── tests/                       # 自动化测试
├── docker-compose.yml           # 后端、Redis、Worker、Beat 编排
└── requirements.txt             # Python 依赖
```

## 环境要求

- Python 3.11+
- Node.js 18+
- Redis，供 Celery Worker/Beat 使用
- DeepSeek 兼容 OpenAI API 的 Key

推荐使用你本机已有的 `agent` 虚拟环境，或自行创建虚拟环境。

## 环境变量

复制示例文件：

```bash
cp .env.example .env
```

至少需要配置：

```ini
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1

DATABASE_URL=sqlite:///./data/db/academic.db
REDIS_URL=redis://localhost:6379/0
CHROMA_PERSIST_DIRECTORY=./data/vector_store
UPLOAD_DIR=./data/pdfs
```

可选配置：

```ini
SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key
MEMORY_EXTRACTION_INTERVAL_SECONDS=86400
MEMORY_EXTRACTION_BATCH_SIZE=20
```

`.env` 不应提交到 GitHub，已经在 `.gitignore` 中忽略。

## 本地启动

### 1. 安装 Python 依赖

```bash
cd academic-assistant
source /Users/jaytaohong/miniforge3/envs/agent/bin/activate
pip install -r requirements.txt
```

也可以使用自己的虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 启动 Redis

```bash
brew services start redis
redis-cli ping
```

返回 `PONG` 即可。

### 3. 启动后端 API

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

常用地址：

- API 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health
- 运行指标：http://localhost:8000/metrics

### 4. 启动 Celery Worker

PDF 解析、切分、向量化和重命名都依赖 Worker：

```bash
celery -A backend.worker worker --loglevel=info --pool=solo
```

macOS 本地开发建议使用 `--pool=solo`。

### 5. 启动 Celery Beat

Beat 用于定时触发长期记忆摘要抽取：

```bash
celery -A backend.worker.celery beat --loglevel=info
```

只调试 PDF 上传时，可以先不启动 Beat；完整体验建议启动。

### 6. 启动前端

```bash
cd frontend
npm install
npm start
```

默认访问：http://localhost:3000

如果 3000 端口被占用：

```bash
PORT=3001 npm start
```

## 最小启动组合

| 场景 | 需要启动 |
|------|----------|
| 只看 API 文档 | 后端 API |
| 使用前端问答 | 后端 API + 前端 |
| 上传并解析 PDF | 后端 API + Redis + Celery Worker + 前端 |
| 自动整理长期记忆 | Redis + Celery Worker + Celery Beat |
| 完整本地体验 | 后端 API + Redis + Celery Worker + Celery Beat + 前端 |

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | 服务信息 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/metrics` | 运行指标 |
| `POST` | `/api/v1/upload` | 上传 PDF |
| `POST` | `/api/v1/chat` | RAG 问答 |
| `POST` | `/api/v1/review` | 文献综述 |
| `POST` | `/api/v1/evals/rag` | RAG 质量检查 |
| `GET` | `/api/v1/literature` | 文献列表 |
| `GET` | `/api/v1/literature/{id}` | 文献详情 |
| `PATCH` | `/api/v1/literature/{id}` | 更新文献元数据 |
| `DELETE` | `/api/v1/literature/{id}` | 删除文献并清理向量块 |
| `POST` | `/api/v1/literature/{id}/reparse` | 重新解析文献 |
| `GET` | `/api/v1/literature/{id}/pdf` | 预览 PDF |
| `GET` | `/api/v1/literature/{id}/pdf/pages/{page_num}` | 单页预览 |
| `GET` | `/api/v1/literature/{id}/pdf/highlight` | 高亮来源位置预览 |
| `POST` | `/api/v1/sessions` | 创建会话 |
| `GET` | `/api/v1/sessions` | 会话列表 |
| `GET` | `/api/v1/sessions/{id}` | 会话详情与历史消息 |
| `PATCH` | `/api/v1/sessions/{id}` | 更新会话标题 |
| `DELETE` | `/api/v1/sessions/{id}` | 删除会话 |

## 示例请求

### 上传 PDF

```bash
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@/path/to/paper.pdf"
```

上传后后台会自动解析并移动到 `data/pdfs`。命名规则为：

```text
年份_会议期刊名或者arXiv_标题.pdf
```

如果原论文标题包含冒号，只取冒号前的主标题；如果检测到同一篇论文已存在，会提示无需重复上传。

### RAG 问答

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "LDM 为什么要在潜空间中训练扩散模型？", "user_id": "default_user"}'
```

指定某篇文献：

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "这篇论文的核心贡献是什么？", "user_id": "default_user", "literature_id": 1}'
```

### 文献综述

外部检索：

```bash
curl -X POST http://localhost:8000/api/v1/review \
  -H "Content-Type: application/json" \
  -d '{"topic": "diffusion nowcasting", "source": "external", "max_papers": 5}'
```

本地文献库：

```bash
curl -X POST http://localhost:8000/api/v1/review \
  -H "Content-Type: application/json" \
  -d '{"topic": "PreDiff", "source": "local", "max_papers": 5}'
```

### RAG 质量检查

```bash
curl -X POST http://localhost:8000/api/v1/evals/rag \
  -H "Content-Type: application/json" \
  -d '{"max_cases": 5}'
```

评测用例来自 `evals/datasets/qa_cases.jsonl`。这是项目内置的手工回归测试集，不是公开排行榜，主要用于检查回答、来源引用和检索命中是否退化。

## RAG 流程

```text
用户问题
  -> 用户长期记忆检索
  -> 文献混合检索：向量相似度 + BM25
  -> CrossEncoder 重排
  -> 邻近 chunk 扩展，补充上下文
  -> 证据充足性检查
  -> LLM 生成带引用回答
  -> 解析引用编号，只返回实际引用的 sources
```

如果证据不足，系统会返回无依据提示，不会强行生成论文内容。

## 记忆实现

- 短期记忆：`BufferMemory(max_length=10)`，保留当前 Agent 实例最近 10 条消息。
- 长期记忆：ChromaDB 按 `user_id` 存储历史问答向量，SQLite `memory_items` 做备份。
- 定时摘要：Celery Beat 周期性触发 `extract_memories_task`，将未提取的记忆整理为关键事实。

当前长期记忆是用户级记忆，不是严格的会话级记忆；不同会话但同一 `user_id` 的历史可能被召回。

## 运行测试

收集测试：

```bash
pytest --collect-only -q
```

当前项目收集到 107 个测试用例。

运行全部测试：

```bash
pytest tests/ -q
```

常用分组：

```bash
pytest tests/test_api.py tests/test_eval.py -q
pytest tests/test_rag.py -q
pytest tests/test_tools.py::TestPDFParserTool tests/test_worker.py -q
```

## Docker

项目保留 Docker 配置，但本地开发可以不用 Docker。

```bash
docker compose up -d
```

当前 `docker-compose.yml` 主要用于启动：

- Redis
- FastAPI API
- Celery Worker
- Celery Beat

前端仍建议本地用 `npm start` 开发；生产环境建议 `npm run build` 后用 Nginx 或静态托管服务部署。

## 不应提交的本地文件

以下内容是运行时生成物或包含本地敏感信息，不应提交到 GitHub：

- `.env`
- `data/`，包括数据库、PDF、Chroma 向量库
- `logs/`
- `frontend/node_modules/`
- `frontend/build/`
- `.pytest_cache/`
- `__pycache__/`
- `celerybeat-schedule*`
- `.vscode/`、`.idea/`

这些规则已经写入 `.gitignore`。
