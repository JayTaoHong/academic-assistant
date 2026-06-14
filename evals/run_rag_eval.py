#!/usr/bin/env python3
"""Simple API-level regression eval for chat + RAG citation behavior.

Usage:
    python evals/run_rag_eval.py
    API_BASE_URL=http://localhost:8000/api/v1 python evals/run_rag_eval.py
    python evals/run_rag_eval.py --dataset evals/datasets/qa_cases.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")
DEFAULT_DATASET = "evals/datasets/qa_cases.jsonl"


@dataclass
class EvalResult:
    case_id: str
    passed: bool
    latency_ms: float
    checks: dict[str, bool]
    failed_checks: list[str]
    source_count: int = 0
    answer_refs: list[str] | None = None
    invalid_refs: list[str] | None = None
    error: str = ""


def contains_all(text: str, keywords: list[str], case_sensitive: bool = False) -> bool:
    if not keywords:
        return True
    if not case_sensitive:
        text = text.lower()
        keywords = [keyword.lower() for keyword in keywords]
    return all(keyword in text for keyword in keywords)


def contains_any(text: str, phrases: list[str], case_sensitive: bool = False) -> bool:
    if not phrases:
        return False
    if not case_sensitive:
        text = text.lower()
        phrases = [phrase.lower() for phrase in phrases]
    return any(phrase in text for phrase in phrases)


def load_cases(path: str) -> list[dict[str, Any]]:
    cases = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def resolve_literature_id(api_base_url: str, case: dict[str, Any]) -> int | None:
    if case.get("literature_id") is not None:
        return case["literature_id"]

    title_contains = case.get("literature_title_contains")
    if not title_contains:
        return None

    response = requests.get(
        f"{api_base_url}/literature",
        params={"q": title_contains},
        timeout=30,
    )
    response.raise_for_status()
    candidates = response.json()
    if not candidates:
        raise ValueError(f"未找到标题包含 {title_contains!r} 的文献")

    lowered = title_contains.lower()
    for item in candidates:
        if lowered in str(item.get("title", "")).lower():
            return item["id"]
    return candidates[0]["id"]


def run_case(api_base_url: str, case: dict[str, Any]) -> EvalResult:
    started = time.perf_counter()
    checks: dict[str, bool] = {}
    try:
        payload = {
            "message": case["question"],
            "user_id": f"eval_{case['id']}",
        }
        literature_id = resolve_literature_id(api_base_url, case)
        if literature_id is not None:
            payload["literature_id"] = literature_id
        response = requests.post(f"{api_base_url}/chat", json=payload, timeout=120)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        response.raise_for_status()
        data = response.json()
        answer = data.get("response", "")
        sources = data.get("sources", [])
        source_refs = {
            str(source.get("ref"))
            for source in sources
            if source.get("ref") is not None
        }
        answer_refs = set(re.findall(r"\[(\d+)\]", answer))
        invalid_refs = sorted(answer_refs - source_refs)

        expected_keywords = case.get("expected_keywords", [])
        forbidden_phrases = case.get("forbidden_phrases", [])
        case_sensitive = bool(case.get("case_sensitive", False))
        expected_source_literature_ids = {
            str(item) for item in case.get("expected_source_literature_ids", [])
        }
        if case.get("expect_resolved_literature_source", False) and literature_id is not None:
            expected_source_literature_ids.add(str(literature_id))
        expected_source_keywords = case.get("expected_source_keywords", [])
        expected_source_title_keywords = case.get("expected_source_title_keywords", [])
        source_text = "\n".join(
            " ".join(
                str(source.get(field, ""))
                for field in ("title", "authors", "year", "venue", "content")
            )
            for source in sources
        )

        checks["non_empty_answer"] = bool(answer.strip())
        checks["keywords"] = contains_all(answer, expected_keywords, case_sensitive)
        checks["forbidden_phrases"] = not contains_any(answer, forbidden_phrases, case_sensitive)
        checks["citation_marker"] = (not case.get("must_cite")) or bool(
            sources and answer_refs and answer_refs.intersection(source_refs)
        )
        checks["sources_returned"] = (not case.get("must_cite")) or bool(sources)
        checks["valid_citation_markers"] = not invalid_refs
        checks["min_sources"] = len(sources) >= int(case.get("min_sources", 0))
        checks["expected_source_literature_ids"] = (
            not expected_source_literature_ids
            or expected_source_literature_ids.issubset({
                str(source.get("literature_id")) for source in sources
            })
        )
        checks["expected_source_keywords"] = contains_all(
            source_text,
            expected_source_keywords,
            case_sensitive,
        )
        checks["expected_source_title_keywords"] = contains_all(
            "\n".join(str(source.get("title", "")) for source in sources),
            expected_source_title_keywords,
            case_sensitive,
        )

        failed_checks = [name for name, ok in checks.items() if not ok]

        return EvalResult(
            case_id=case["id"],
            passed=all(checks.values()),
            latency_ms=latency_ms,
            checks=checks,
            failed_checks=failed_checks,
            source_count=len(sources),
            answer_refs=sorted(answer_refs, key=int),
            invalid_refs=invalid_refs,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return EvalResult(
            case_id=case.get("id", "unknown"),
            passed=False,
            latency_ms=latency_ms,
            checks=checks,
            failed_checks=list(checks) or ["request_error"],
            error=str(exc),
        )


def summarize_results(results: list[EvalResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    avg_latency = round(sum(r.latency_ms for r in results) / total, 2) if total else 0

    check_names = sorted({name for result in results for name in result.checks})
    check_summary = {}
    for name in check_names:
        applicable = [result for result in results if name in result.checks]
        ok_count = sum(1 for result in applicable if result.checks[name])
        check_summary[name] = {
            "passed": ok_count,
            "total": len(applicable),
            "pass_rate": round(ok_count / len(applicable), 4) if applicable else 0,
        }

    failed_cases = [
        {
            "case_id": result.case_id,
            "failed_checks": result.failed_checks,
            "error": result.error,
            "latency_ms": result.latency_ms,
            "source_count": result.source_count,
            "invalid_refs": result.invalid_refs or [],
        }
        for result in results
        if not result.passed
    ]

    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 0,
        "avg_latency_ms": avg_latency,
        "check_summary": check_summary,
        "failed_cases": failed_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base-url", default=DEFAULT_API_BASE_URL)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    args = parser.parse_args()

    cases = load_cases(args.dataset)
    results = [run_case(args.api_base_url, case) for case in cases]

    summary = summarize_results(results)
    print(json.dumps({
        **summary,
        "results": [result.__dict__ for result in results],
    }, ensure_ascii=False, indent=2))

    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
