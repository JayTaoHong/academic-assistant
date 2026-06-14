from unittest.mock import patch


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


def test_resolve_literature_id_by_title():
    from evals.run_rag_eval import resolve_literature_id

    with patch("evals.run_rag_eval.requests.get") as mock_get:
        mock_get.return_value = FakeResponse([
            {"id": 7, "title": "High-Resolution Image Synthesis with Latent Diffusion Models"},
        ])

        literature_id = resolve_literature_id(
            "http://localhost:8000/api/v1",
            {"literature_title_contains": "Latent Diffusion Models"},
        )

    assert literature_id == 7


def test_run_case_checks_sources_and_invalid_refs():
    from evals.run_rag_eval import run_case

    with patch("evals.run_rag_eval.requests.get") as mock_get, patch("evals.run_rag_eval.requests.post") as mock_post:
        mock_get.return_value = FakeResponse([
            {"id": 2, "title": "High-Resolution Image Synthesis with Latent Diffusion Models"},
        ])
        mock_post.return_value = FakeResponse({
            "response": "LDM 在潜空间训练扩散模型 [1][99]",
            "sources": [
                {
                    "ref": "1",
                    "literature_id": 2,
                    "title": "High-Resolution Image Synthesis with Latent Diffusion Models",
                    "content": "latent space pretrained autoencoders",
                }
            ],
        })

        result = run_case("http://localhost:8000/api/v1", {
            "id": "ldm",
            "question": "为什么在潜空间训练？",
            "literature_title_contains": "Latent Diffusion Models",
            "expect_resolved_literature_source": True,
            "must_cite": True,
            "min_sources": 1,
            "expected_keywords": ["潜空间"],
            "expected_source_keywords": ["latent space"],
            "expected_source_title_keywords": ["Latent Diffusion Models"],
        })

    assert not result.passed
    assert result.checks["citation_marker"]
    assert result.checks["expected_source_literature_ids"]
    assert result.checks["expected_source_keywords"]
    assert not result.checks["valid_citation_markers"]
    assert result.invalid_refs == ["99"]


def test_summarize_results_reports_check_pass_rates():
    from evals.run_rag_eval import EvalResult, summarize_results

    results = [
        EvalResult(
            case_id="ok",
            passed=True,
            latency_ms=100,
            checks={"non_empty_answer": True, "citation_marker": True},
            failed_checks=[],
            source_count=1,
        ),
        EvalResult(
            case_id="bad",
            passed=False,
            latency_ms=300,
            checks={"non_empty_answer": True, "citation_marker": False},
            failed_checks=["citation_marker"],
            source_count=0,
            invalid_refs=[],
        ),
    ]

    summary = summarize_results(results)

    assert summary["passed"] == 1
    assert summary["total"] == 2
    assert summary["avg_latency_ms"] == 200
    assert summary["check_summary"]["citation_marker"]["pass_rate"] == 0.5
    assert summary["failed_cases"][0]["case_id"] == "bad"
