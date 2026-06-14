from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.utils.logger import get_logger
from evals.run_rag_eval import (
    DEFAULT_API_BASE_URL,
    DEFAULT_DATASET,
    load_cases,
    run_case,
    summarize_results,
)

logger = get_logger(__name__)
router = APIRouter()


class RagEvalRequest(BaseModel):
    dataset: str = DEFAULT_DATASET
    api_base_url: str = DEFAULT_API_BASE_URL
    case_ids: list[str] | None = None
    max_cases: int = Field(5, ge=1, le=30)


class RagEvalResponse(BaseModel):
    dataset: str
    api_base_url: str
    passed: int
    total: int
    pass_rate: float
    avg_latency_ms: float
    check_summary: dict[str, Any]
    failed_cases: list[dict[str, Any]]
    results: list[dict[str, Any]]


def _resolve_dataset_path(dataset: str) -> str:
    path = Path(dataset)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        path.relative_to(Path.cwd())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="dataset 必须位于项目目录内") from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"评测数据集不存在: {dataset}")
    return str(path)


def _select_cases(cases: list[dict[str, Any]], request: RagEvalRequest) -> list[dict[str, Any]]:
    selected = cases
    if request.case_ids:
        wanted = set(request.case_ids)
        selected = [case for case in cases if case.get("id") in wanted]
    return selected[:request.max_cases]


def _attach_case_metadata(results: list, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    case_map = {case.get("id"): case for case in cases}
    enriched = []
    for result in results:
        item = result.__dict__.copy()
        case = case_map.get(result.case_id, {})
        item["question"] = case.get("question", "")
        item["description"] = case.get("description", "")
        enriched.append(item)
    return enriched


def _attach_failed_case_metadata(failed_cases: list[dict[str, Any]], cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    case_map = {case.get("id"): case for case in cases}
    enriched = []
    for failed_case in failed_cases:
        item = failed_case.copy()
        case = case_map.get(item.get("case_id"), {})
        item["question"] = case.get("question", "")
        item["description"] = case.get("description", "")
        enriched.append(item)
    return enriched


@router.post("/rag", response_model=RagEvalResponse)
def run_rag_eval(request: RagEvalRequest):
    """Run the configured API-level RAG regression eval cases."""
    dataset_path = _resolve_dataset_path(request.dataset)
    cases = _select_cases(load_cases(dataset_path), request)
    if not cases:
        raise HTTPException(status_code=400, detail="没有可运行的评测用例")

    logger.info(
        f"开始运行 RAG 评测: dataset={request.dataset}, cases={len(cases)}, "
        f"api_base_url={request.api_base_url}"
    )
    results = [run_case(request.api_base_url, case) for case in cases]
    summary = summarize_results(results)
    summary["failed_cases"] = _attach_failed_case_metadata(summary["failed_cases"], cases)
    logger.info(
        f"RAG 评测完成: passed={summary['passed']}/{summary['total']}, "
        f"pass_rate={summary['pass_rate']}"
    )

    enriched_results = _attach_case_metadata(results, cases)

    return RagEvalResponse(
        dataset=request.dataset,
        api_base_url=request.api_base_url,
        results=enriched_results,
        **summary,
    )
