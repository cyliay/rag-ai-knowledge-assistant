"""Read-only loading and presentation helpers for saved retrieval evaluations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


RESULTS_PATH = Path(__file__).parent / "results"


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    if type(value) is not int or value < 0:
        return None
    return value


def _display(value: Any) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else "N/A"


def load_results(results_dir: Path = RESULTS_PATH) -> tuple[list[dict[str, Any]], list[str]]:
    """Load valid result objects and return non-fatal warnings for unusable files."""
    runs: list[dict[str, Any]] = []
    warnings: list[str] = []
    try:
        paths = sorted(results_dir.glob("*.json"))
    except OSError as exc:
        return [], [f"Could not read results directory: {exc}"]

    for path in paths:
        try:
            with path.open(encoding="utf-8") as result_file:
                result = json.load(result_file)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            warnings.append(f"{path.name}: could not load JSON ({exc}).")
            continue
        if not isinstance(result, dict):
            warnings.append(f"{path.name}: result root must be a JSON object; skipped.")
            continue

        run = dict(result)
        run["_source_file"] = path.name
        if not isinstance(run.get("summary"), dict):
            warnings.append(f"{path.name}: summary is missing or malformed; metrics show N/A.")
            run["summary"] = {}
        if not isinstance(run.get("questions"), list):
            warnings.append(f"{path.name}: questions are missing or malformed; question detail unavailable.")
            run["questions"] = []
        runs.append(run)

    runs.sort(key=lambda run: (_display(run.get("evaluated_at")), run["_source_file"]))
    return runs, warnings


def source_coordinate(source: Any) -> tuple[int, int, int] | None:
    if not isinstance(source, dict):
        return None
    document_id = _count(source.get("document_id"))
    page_number = _count(source.get("page_number"))
    chunk_index = _count(source.get("chunk_index"))
    if (
        document_id is None
        or document_id < 1
        or page_number is None
        or page_number < 1
        or chunk_index is None
    ):
        return None
    return document_id, page_number, chunk_index


def missed_expected_sources(question: Any) -> list[dict[str, int]] | None:
    """Return expected sources absent from saved results, or None if unknowable."""
    if not isinstance(question, dict):
        return None
    if "status" in question and question["status"] != "success":
        return None
    if question.get("expected_answerability") == "unanswerable":
        return []
    expected = question.get("expected_sources")
    retrieved = question.get("retrieved")
    if not isinstance(expected, list) or not isinstance(retrieved, list):
        return None

    retrieved_coordinates = {
        coordinate for coordinate in (source_coordinate(item) for item in retrieved)
        if coordinate is not None
    }
    if any(source_coordinate(item) is None for item in retrieved):
        return None
    missed: list[dict[str, int]] = []
    for source in expected:
        coordinate = source_coordinate(source)
        if coordinate is None:
            return None
        if coordinate not in retrieved_coordinates:
            missed.append(
                {
                    "document_id": coordinate[0],
                    "page_number": coordinate[1],
                    "chunk_index": coordinate[2],
                }
            )
    return missed


def _metric_value(summary: dict[str, Any], section: str, metric: str) -> float | None:
    group = summary.get(section)
    if not isinstance(group, dict):
        return None
    return _number(group.get(metric))


def present_run_metrics(run: dict[str, Any]) -> dict[str, Any]:
    """Return display-ready metadata and only metrics present in the result."""
    summary = run.get("summary")
    if not isinstance(summary, dict):
        summary = {}
    latency = summary.get("latency_ms")
    if not isinstance(latency, dict):
        latency = {}
    retrieval = summary.get("answerable_retrieval_metrics")
    if not isinstance(retrieval, dict):
        retrieval = {}
    recall = retrieval.get("recall_at_k")
    if not isinstance(recall, dict):
        recall = {}

    questions = run.get("questions")
    total = _count(summary.get("questions_total"))
    if total is None and isinstance(questions, list):
        total = len(questions)
    evaluated = _count(retrieval.get("questions_evaluated"))
    top_k = _count(run.get("top_k"))
    metric_k = _count(recall.get("k"))

    failure_fields = (
        _count(summary.get("http_failures")),
        _count(summary.get("connection_failures")),
        _count(summary.get("evaluation_errors")),
    )
    failures = sum(failure_fields) if all(value is not None for value in failure_fields) else None

    return {
        "run_id": _display(run.get("run_id")),
        "dataset_version": _display(run.get("dataset_version")),
        "top_k": f"{top_k}" if top_k is not None else "N/A",
        "evaluated_at": _display(run.get("evaluated_at")),
        "evaluated_questions": f"{total}" if total is not None else "N/A",
        "answerable_questions": f"{evaluated}" if evaluated is not None else "N/A",
        "recall_label": f"Recall@{metric_k if metric_k is not None else top_k}" if (metric_k is not None or top_k is not None) else "Recall@K",
        "recall": _number(recall.get("value")),
        "mrr": _metric_value(summary, "answerable_retrieval_metrics", "mrr"),
        "latency_mean_ms": _number(latency.get("mean")),
        "latency_median_ms": _number(latency.get("median")),
        "latency_max_ms": _number(latency.get("max")),
        "http_failures": _count(summary.get("http_failures")),
        "connection_failures": _count(summary.get("connection_failures")),
        "evaluation_errors": _count(summary.get("evaluation_errors")),
        "failures": failures,
        "unanswerable_coverage": _metric_value(summary, "unanswerable_retrieval_coverage", "coverage"),
    }


def format_metric(value: Any, *, percent: bool = False, decimals: int = 3) -> str:
    number = _number(value)
    if number is None:
        return "N/A"
    if percent:
        return f"{number:.1%}"
    return f"{number:.{decimals}f}"


def comparison_warnings(runs: list[dict[str, Any]]) -> list[str]:
    versions = {present_run_metrics(run)["dataset_version"] for run in runs}
    question_counts = {present_run_metrics(run)["evaluated_questions"] for run in runs}
    warnings: list[str] = []
    if len(versions) > 1:
        warnings.append("Selected runs use different dataset versions; compare metrics with care.")
    if len(question_counts) > 1:
        warnings.append("Selected runs have different evaluated question counts; comparisons may not be like-for-like.")
    return warnings