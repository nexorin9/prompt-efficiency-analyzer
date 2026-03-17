#!/usr/bin/env python3
"""
Evaluation Metrics Module

Provides quality assessment metrics using LLM-as-judge pattern:
- relevance_score: Measures if output is relevant to the task
- completeness_score: Assesses if all requirements are covered
- coherence_score: Evaluates logical flow and consistency
- factuality_score: Detects hallucinations and factual errors
- conciseness_score: Measures output verbosity and efficiency
- creativity_score: Assesses originality and creativity of phrasing
- error_score: Detects syntax and structural issues
"""

from evaluation.metrics.relevance import relevance_score
from evaluation.metrics.completeness import completeness_score
from evaluation.metrics.coherence import coherence_score
from evaluation.metrics.factuality import factuality_score
from evaluation.metrics.conciseness import conciseness_score
from evaluation.metrics.creativity import creativity_score
from evaluation.metrics.error_metrics import error_score
from evaluation.metrics.metric_containers import (
    QualityMetrics,
    MetricResult,
    EvaluationResult,
)

__all__ = [
    "relevance_score",
    "completeness_score",
    "coherence_score",
    "factuality_score",
    "conciseness_score",
    "creativity_score",
    "error_score",
    "QualityMetrics",
    "MetricResult",
    "EvaluationResult",
]
