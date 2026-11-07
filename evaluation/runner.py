"""Run retrieval-only evaluation against the FastAPI /search endpoint."""

from __future__ import annotations

import argparse
import json
import math
import re
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable


DATASET_PATH = Path(__file__).parent / "datasets" / "rag_eval_v1.json"
RESULTS_PATH = Path(__file__).parent / "results"
SEARCH_PATH = "/search"
CATEGORIES = {
    "straightforward_factual",
    "paraphrased",
    "difficult_multi_concept",
    "unsupported",
}


class DatasetValidationError(ValueError):
    """Raised when an evaluation dataset does not match its schema contract."""


class SearchResponseError(ValueError):
    """Raised when the /search endpoint returns an invalid response."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetValidationError(message)


def validate_dataset(dataset: Any) -> dict[str, Any]:
    """Validate the dataset structure and evaluation-specific constraints."""
    _require(isinstance(dataset, dict), "Dataset root must be an object.")
    _require(
        {
            "dataset_version",
            "document",
            "source_coordinate",
            "default_top_k",
            "questions",
        }
        == dataset.keys(),
        "Dataset must contain exactly the schema's required top-level fields.",
    )
    _require(
        isinstance(dataset["dataset_version"], str)
        and bool(dataset["dataset_version"].strip()),
        "dataset_version must be a non-empty string.",
    )
    _require(
        isinstance(dataset["source_coordinate"], str),
        "source_coordinate must be a string.",
    )
    _require(
        type(dataset["default_top_k"]) is int
        and 1 <= dataset["default_top_k"] <= 10,
        "default_top_k must be an integer from 1 through 10.",
    )

    document = dataset["document"]
    _require(isinstance(document, dict), "document must be an object.")
    _require(
        document.keys() == {"document_id", "title", "filename"},
        "document must contain document_id, title, and filename only.",
    )
    _require(
        type(document["document_id"]) is int and document["document_id"] > 0,
        "document.document_id must be a positive integer.",
    )
    for field in ("title", "filename"):
        _require(
            isinstance(document[field], str) and bool(document[field].strip()),
            f"document.{field} must be a non-empty string.",
        )

    questions = dataset["questions"]
    _require(
        isinstance(questions, list) and len(questions) == 20,
        "questions must contain exactly 20 entries.",
    )
    ids: set[str] = set()
    category_counts: Counter[str] = Counter()
    for index, question in enumerate(questions):
        prefix = f"questions[{index}]"
        _require(isinstance(question, dict), f"{prefix} must be an object.")
        allowed_fields = {
            "id",
            "category",
            "question",
            "expected_answerability",
            "expected_facts",
            "relevant_sources",
            "abstention_reason",
        }
        required_fields = allowed_fields - {"abstention_reason"}
        _require(
            required_fields <= question.keys()
            and question.keys() <= allowed_fields,
            f"{prefix} has missing or unsupported fields.",
        )

        question_id = question["id"]
        _require(
            isinstance(question_id, str)
            and re.fullmatch(r"(fact|para|multi|unsupported)-[0-9]{2}", question_id)
            and question_id not in ids,
            f"{prefix}.id must match the schema pattern and be unique.",
        )
        ids.add(question_id)
        category = question["category"]
        _require(
            isinstance(category, str) and category in CATEGORIES,
            f"{prefix}.category is invalid.",
        )
        category_counts[category] += 1
        _require(
            isinstance(question["question"], str)
            and bool(question["question"].strip()),
            f"{prefix}.question must be a non-empty string.",
        )
        answerability = question["expected_answerability"]
        _require(
            isinstance(answerability, str)
            and answerability in {"answerable", "unanswerable"},
            f"{prefix}.expected_answerability is invalid.",
        )
        facts = question["expected_facts"]
        _require(
            isinstance(facts, list)
            and all(isinstance(fact, str) for fact in facts),
            f"{prefix}.expected_facts must be an array of strings.",
        )

        sources = question["relevant_sources"]
        _require(isinstance(sources, list), f"{prefix}.relevant_sources must be an array.")
        for source_index, source in enumerate(sources):
            source_prefix = f"{prefix}.relevant_sources[{source_index}]"
            _require(isinstance(source, dict), f"{source_prefix} must be an object.")
            _require(
                source.keys() == {"document_id", "page_number", "chunk_index"},
                f"{source_prefix} must contain the stable source coordinates only.",
            )
            _require(
                type(source["document_id"]) is int and source["document_id"] > 0,
                f"{source_prefix}.document_id must be a positive integer.",
            )
            _require(
                source["document_id"] == document["document_id"],
                f"{source_prefix}.document_id must match the dataset document.",
            )
            _require(
                type(source["page_number"]) is int and source["page_number"] > 0,
                f"{source_prefix}.page_number must be a positive integer.",
            )
            _require(
                type(source["chunk_index"]) is int and source["chunk_index"] >= 0,
                f"{source_prefix}.chunk_index must be a non-negative integer.",
            )

        if answerability == "answerable":
            _require(bool(facts), f"{prefix} needs expected facts.")
            _require(bool(sources), f"{prefix} needs at least one relevant source.")
        else:
            _require(not facts, f"{prefix} must not label expected facts as answerable.")
            _require(
                isinstance(question.get("abstention_reason"), str)
                and bool(question["abstention_reason"].strip()),
                f"{prefix} needs an abstention_reason.",
            )
        if category == "unsupported":
            _require(
                answerability == "unanswerable",
                f"{prefix} in the unsupported category must be unanswerable.",
            )

    _require(
        category_counts == Counter({category: 5 for category in CATEGORIES}),
        "The dataset must contain exactly five questions in each category.",
    )
    return dataset


def load_dataset(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as dataset_file:
            dataset = json.load(dataset_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"Could not load dataset: {exc}") from exc
    return validate_dataset(dataset)


def _source_key(source: dict[str, Any]) -> tuple[int, int, int]:
    return (
        source["document_id"],
        source["page_number"],
        source["chunk_index"],
    )


def _validate_search_response(payload: Any, top_k: int) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise SearchResponseError("Response must contain a results array.")
    results = payload["results"]
    if len(results) > top_k:
        raise SearchResponseError("Response contains more results than requested.")

    validated: list[dict[str, Any]] = []
    for rank, result in enumerate(results, start=1):
        if not isinstance(result, dict):
            raise SearchResponseError(f"Result {rank} must be an object.")
        required_fields = {
            "text",
            "document_id",
            "document_title",
            "page_number",
            "chunk_index",
            "cosine_similarity",
        }
        if not required_fields <= result.keys():
            raise SearchResponseError(f"Result {rank} is missing required fields.")
        if (
            not isinstance(result["text"], str)
            or not isinstance(result["document_title"], str)
            or type(result["document_id"]) is not int
            or result["document_id"] < 1
            or type(result["page_number"]) is not int
            or result["page_number"] < 1
            or type(result["chunk_index"]) is not int
            or result["chunk_index"] < 0
            or isinstance(result["cosine_similarity"], bool)
            or not isinstance(result["cosine_similarity"], (int, float))
            or not math.isfinite(result["cosine_similarity"])
        ):
            raise SearchResponseError(f"Result {rank} contains invalid field values.")
        validated.append(
            {
                "rank": rank,
                "document_id": result["document_id"],
                "document_title": result["document_title"],
                "page_number": result["page_number"],
                "chunk_index": result["chunk_index"],
                "text": result["text"],
                "cosine_similarity": float(result["cosine_similarity"]),
            }
        )
    return validated


class SearchClient:
    def __init__(
        self,
        base_url: str,
        timeout: float,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.url = f"{base_url.rstrip('/')}{SEARCH_PATH}"
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def search(self, question: str, document_id: int, top_k: int) -> dict[str, Any]:
        request_body = json.dumps(
            {
                "question": question,
                "document_id": document_id,
                "top_k": top_k,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with self._opener(request, timeout=self.timeout) as response:
                status_code = response.status
                raw_body = response.read()
        except urllib.error.HTTPError as exc:
            return {
                "status": "http_failure",
                "status_code": exc.code,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "error": f"HTTP {exc.code}",
            }
        except (TimeoutError, socket.timeout):
            return {
                "status": "connection_failure",
                "status_code": None,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "error": "Request timed out.",
            }
        except urllib.error.URLError as exc:
            is_timeout = isinstance(exc.reason, (TimeoutError, socket.timeout))
            return {
                "status": "connection_failure",
                "status_code": None,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "error": "Request timed out." if is_timeout else "Could not connect to the API.",
            }
        except OSError:
            return {
                "status": "connection_failure",
                "status_code": None,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "error": "Could not connect to the API.",
            }

        latency_ms = (time.perf_counter() - started) * 1000
        if status_code < 200 or status_code >= 300:
            return {
                "status": "http_failure",
                "status_code": status_code,
                "latency_ms": latency_ms,
                "error": f"HTTP {status_code}",
            }
        try:
            payload = json.loads(raw_body)
            results = _validate_search_response(payload, top_k)
        except (json.JSONDecodeError, SearchResponseError) as exc:
            return {
                "status": "evaluation_error",
                "status_code": status_code,
                "latency_ms": latency_ms,
                "error": str(exc),
            }
        return {
            "status": "success",
            "status_code": status_code,
            "latency_ms": latency_ms,
            "results": results,
        }


def _question_metrics(
    question: dict[str, Any],
    retrieved: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    if question["expected_answerability"] == "unanswerable":
        return {"retrieval_coverage": bool(retrieved)}

    expected_sources = {_source_key(source) for source in question["relevant_sources"]}
    retrieved_sources = [_source_key(source) for source in retrieved[:top_k]]
    found_sources = set(retrieved_sources) & expected_sources
    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, source in enumerate(retrieved_sources, start=1)
            if source in expected_sources
        ),
        0.0,
    )
    return {
        "recall_at_k": len(found_sources) / len(expected_sources),
        "reciprocal_rank": reciprocal_rank,
    }


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def run_evaluation(
    dataset: dict[str, Any],
    client: SearchClient,
    *,
    top_k: int,
    run_id: str,
    evaluated_at: str,
) -> dict[str, Any]:
    dataset = validate_dataset(dataset)
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("top_k must be an integer from 1 through 10.")

    per_question: list[dict[str, Any]] = []
    answerable_recalls: list[float] = []
    answerable_reciprocal_ranks: list[float] = []
    unanswerable_count = 0
    unanswerable_with_results = 0
    latencies: list[float] = []
    http_failures = 0
    connection_failures = 0
    evaluation_errors = 0

    for question in dataset["questions"]:
        outcome = client.search(
            question["question"],
            dataset["document"]["document_id"],
            top_k,
        )
        latencies.append(outcome["latency_ms"])
        entry: dict[str, Any] = {
            "question_id": question["id"],
            "category": question["category"],
            "question": question["question"],
            "expected_answerability": question["expected_answerability"],
            "expected_sources": question["relevant_sources"],
            "status": outcome["status"],
            "http_status": outcome["status_code"],
            "latency_ms": round(outcome["latency_ms"], 3),
            "retrieved": [],
            "metrics": None,
        }
        if outcome["status"] != "success":
            entry["error"] = outcome["error"]
            if outcome["status"] == "http_failure":
                http_failures += 1
            elif outcome["status"] == "connection_failure":
                connection_failures += 1
            else:
                evaluation_errors += 1
            per_question.append(entry)
            continue

        entry["retrieved"] = outcome["results"]
        metrics = _question_metrics(question, outcome["results"], top_k)
        entry["metrics"] = metrics
        if question["expected_answerability"] == "unanswerable":
            unanswerable_count += 1
            unanswerable_with_results += int(metrics["retrieval_coverage"])
        else:
            answerable_recalls.append(metrics["recall_at_k"])
            answerable_reciprocal_ranks.append(metrics["reciprocal_rank"])
        per_question.append(entry)

    successful = len(per_question) - http_failures - connection_failures - evaluation_errors
    return {
        "result_schema_version": "1.0.0",
        "run_id": run_id,
        "evaluated_at": evaluated_at,
        "dataset_version": dataset["dataset_version"],
        "dataset_document": dataset["document"],
        "top_k": top_k,
        "endpoint": client.url,
        "summary": {
            "questions_total": len(per_question),
            "successful_requests": successful,
            "http_failures": http_failures,
            "connection_failures": connection_failures,
            "evaluation_errors": evaluation_errors,
            "latency_ms": {
                "mean": round(_mean(latencies), 3) if latencies else None,
                "median": round(statistics.median(latencies), 3) if latencies else None,
                "max": round(max(latencies), 3) if latencies else None,
            },
            "answerable_retrieval_metrics": {
                "questions_evaluated": len(answerable_recalls),
                "recall_at_k": {
                    "k": top_k,
                    "value": _mean(answerable_recalls),
                },
                "mrr": _mean(answerable_reciprocal_ranks),
            },
            "unanswerable_retrieval_coverage": {
                "questions_evaluated": unanswerable_count,
                "questions_with_any_retrieval": unanswerable_with_results,
                "coverage": (
                    unanswerable_with_results / unanswerable_count
                    if unanswerable_count
                    else None
                ),
                "interpretation": (
                    "Measures whether search returned any chunks; it is not an abstention "
                    "or answer-correctness metric."
                ),
            },
            "metric_scope": (
                "Recall@K and MRR measure retrieval of labeled source chunks for "
                "answerable questions only; they do not measure generated-answer "
                "correctness or faithfulness."
            ),
        },
        "questions": per_question,
    }


def save_results(results: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.strptime(results["evaluated_at"], "%Y-%m-%dT%H:%M:%SZ")
    version = results["dataset_version"].replace(".", "_")
    filename = (
        f"rag_eval_v{version}_{timestamp.strftime('%Y%m%dT%H%M%SZ')}_"
        f"{results['run_id']}.json"
    )
    output_path = output_dir / filename
    temporary_path = output_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    return output_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval using the existing AI Knowledge Assistant /search API. "
        "This does not call the LLM or assess answer correctness."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help=f"Evaluation dataset JSON (default: {DATASET_PATH})",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="FastAPI base URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of search results per question, 1-10 (default: dataset value, normally 3)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-request timeout in seconds (default: 15)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_PATH,
        help=f"Directory for timestamped results (default: {RESULTS_PATH})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero.")
    try:
        dataset = load_dataset(args.dataset)
        top_k = dataset["default_top_k"] if args.top_k is None else args.top_k
        if not 1 <= top_k <= 10:
            parser.error("--top-k must be between 1 and 10.")
    except DatasetValidationError as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        return 2

    run_id = uuid.uuid4().hex
    evaluated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    client = SearchClient(args.base_url, args.timeout)
    results = run_evaluation(
        dataset,
        client,
        top_k=top_k,
        run_id=run_id,
        evaluated_at=evaluated_at,
    )
    try:
        output_path = save_results(results, args.output_dir)
    except OSError as exc:
        print(f"Could not save evaluation results: {exc}", file=sys.stderr)
        return 2

    summary = results["summary"]
    print(f"Results: {output_path}")
    print(
        "Requests: "
        f"{summary['successful_requests']}/{summary['questions_total']} succeeded; "
        f"{summary['http_failures']} HTTP failures, "
        f"{summary['connection_failures']} connection failures, "
        f"{summary['evaluation_errors']} evaluation errors."
    )
    answerable = summary["answerable_retrieval_metrics"]
    print(
        f"Recall@{top_k}: {answerable['recall_at_k']['value']}; "
        f"MRR: {answerable['mrr']} "
        f"(answerable questions only)."
    )
    coverage = summary["unanswerable_retrieval_coverage"]
    print(
        "Unanswerable retrieval coverage: "
        f"{coverage['questions_with_any_retrieval']}/"
        f"{coverage['questions_evaluated']}."
    )
    return 1 if (
        summary["http_failures"]
        or summary["connection_failures"]
        or summary["evaluation_errors"]
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())
