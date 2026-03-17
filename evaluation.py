"""
Model Evaluation Framework
Measures response quality, hallucination rate, task completion, and latency.
Simulates Scale AI's data-driven model iteration approach.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def token_overlap(reference: str, candidate: str) -> float:
    """Precision-recall F1 based on token overlap (simplified ROUGE-1)."""
    ref_tokens = set(re.findall(r'\b\w+\b', reference.lower()))
    cand_tokens = set(re.findall(r'\b\w+\b', candidate.lower()))
    if not ref_tokens or not cand_tokens:
        return 0.0
    precision = len(ref_tokens & cand_tokens) / len(cand_tokens)
    recall = len(ref_tokens & cand_tokens) / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def faithfulness_score(response: str, source_context: str) -> float:
    """
    Measures how faithfully the response sticks to the provided context.
    Proxy for hallucination detection — higher = more faithful.
    """
    resp_tokens = set(re.findall(r'\b\w{4,}\b', response.lower()))
    ctx_tokens = set(re.findall(r'\b\w{4,}\b', source_context.lower()))
    if not resp_tokens:
        return 1.0
    grounded = resp_tokens & ctx_tokens
    return len(grounded) / len(resp_tokens)


def task_completion_score(response: str, required_elements: List[str]) -> float:
    """Check if required elements are present in the response."""
    if not required_elements:
        return 1.0
    response_lower = response.lower()
    found = sum(1 for elem in required_elements if elem.lower() in response_lower)
    return found / len(required_elements)


# ---------------------------------------------------------------------------
# Evaluation Case
# ---------------------------------------------------------------------------

@dataclass
class EvaluationCase:
    case_id: str
    query: str
    reference_response: str
    source_context: str = ""
    required_elements: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class EvaluationResult:
    case_id: str
    query: str
    generated_response: str
    rouge1_f1: float
    faithfulness: float
    task_completion: float
    latency_ms: float
    passed: bool

    @property
    def composite_score(self) -> float:
        return (self.rouge1_f1 + self.faithfulness + self.task_completion) / 3


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

@dataclass
class EvaluationThresholds:
    min_rouge1: float = 0.10
    min_faithfulness: float = 0.20
    min_task_completion: float = 0.50
    max_latency_ms: float = 5000.0


class ModelEvaluator:
    """
    Runs evaluation cases against a model function and tracks quality metrics.
    Supports regression detection against baseline results.
    """

    def __init__(
        self,
        model_fn: Callable[[str], str],
        thresholds: Optional[EvaluationThresholds] = None,
    ):
        self.model_fn = model_fn
        self.thresholds = thresholds or EvaluationThresholds()
        self._results: List[EvaluationResult] = []
        self._baseline: Optional[Dict[str, float]] = None

    def evaluate(self, case: EvaluationCase) -> EvaluationResult:
        start = time.monotonic()
        response = self.model_fn(case.query)
        latency_ms = (time.monotonic() - start) * 1000

        rouge = token_overlap(case.reference_response, response)
        faith = faithfulness_score(response, case.source_context or case.reference_response)
        completion = task_completion_score(response, case.required_elements)

        t = self.thresholds
        passed = (
            rouge >= t.min_rouge1
            and faith >= t.min_faithfulness
            and completion >= t.min_task_completion
            and latency_ms <= t.max_latency_ms
        )

        result = EvaluationResult(
            case_id=case.case_id,
            query=case.query,
            generated_response=response,
            rouge1_f1=round(rouge, 4),
            faithfulness=round(faith, 4),
            task_completion=round(completion, 4),
            latency_ms=round(latency_ms, 2),
            passed=passed,
        )
        self._results.append(result)
        return result

    def run_suite(self, cases: List[EvaluationCase]) -> List[EvaluationResult]:
        return [self.evaluate(case) for case in cases]

    def set_baseline(self, results: List[EvaluationResult]) -> None:
        self._baseline = {r.case_id: r.composite_score for r in results}

    def detect_regression(
        self, results: List[EvaluationResult], threshold: float = 0.05
    ) -> List[str]:
        """Return case_ids where score dropped more than `threshold` from baseline."""
        if not self._baseline:
            return []
        regressions = []
        for result in results:
            baseline_score = self._baseline.get(result.case_id)
            if baseline_score is not None:
                drop = baseline_score - result.composite_score
                if drop > threshold:
                    regressions.append(result.case_id)
        return regressions

    def summary(self, results: Optional[List[EvaluationResult]] = None) -> Dict[str, Any]:
        results = results or self._results
        if not results:
            return {}
        passed = sum(1 for r in results if r.passed)
        return {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": round(passed / len(results), 3),
            "avg_rouge1": round(sum(r.rouge1_f1 for r in results) / len(results), 4),
            "avg_faithfulness": round(sum(r.faithfulness for r in results) / len(results), 4),
            "avg_task_completion": round(sum(r.task_completion for r in results) / len(results), 4),
            "avg_latency_ms": round(sum(r.latency_ms for r in results) / len(results), 2),
            "p95_latency_ms": round(sorted(r.latency_ms for r in results)[int(len(results) * 0.95)], 2),
        }

    @property
    def results(self) -> List[EvaluationResult]:
        return self._results
