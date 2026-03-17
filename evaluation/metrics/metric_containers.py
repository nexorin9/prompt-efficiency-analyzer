#!/usr/bin/env python3
"""
Metric Containers - Standardized output formats for quality evaluation results.

Dataclasses and containers for consistent metric result representation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime


@dataclass
class MetricResult:
    """
    Result of a single quality metric evaluation.

    Attributes:
        name: Name of the metric (e.g., 'relevance', 'completeness')
        score: Numeric score (0.0 to 1.0)
        threshold: Minimum acceptable score
        passed: Whether the score meets the threshold
        explanation: Human-readable explanation of the score
        metadata: Additional information about the evaluation
    """
    name: str
    score: float
    threshold: float = 0.5
    passed: bool = False
    explanation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Post-initialization to set passed status."""
        self.passed = self.score >= self.threshold

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "name": self.name,
            "score": self.score,
            "threshold": self.threshold,
            "passed": self.passed,
            "explanation": self.explanation,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetricResult":
        """Create instance from dictionary."""
        return cls(
            name=data["name"],
            score=data["score"],
            threshold=data.get("threshold", 0.5),
            explanation=data.get("explanation", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class QualityMetrics:
    """
    Container for all quality metrics of a single output.

    Attributes:
        output_id: Unique identifier for the evaluated output
        task_description: Description of the task the output should fulfill
        metrics: Dictionary of metric name to MetricResult
        timestamp: When evaluation occurred
        model: Model that generated the output (if known)
    """
    output_id: str
    task_description: str
    metrics: Dict[str, MetricResult] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    model: Optional[str] = None

    def add_metric(self, metric: MetricResult) -> None:
        """Add or update a metric result."""
        self.metrics[metric.name] = metric

    def get_metric(self, name: str) -> Optional[MetricResult]:
        """Get a specific metric result."""
        return self.metrics.get(name)

    def all_passed(self) -> bool:
        """Check if all metrics passed their thresholds."""
        return all(m.passed for m in self.metrics.values())

    def average_score(self) -> float:
        """Calculate average score across all metrics."""
        if not self.metrics:
            return 0.0
        return sum(m.score for m in self.metrics.values()) / len(self.metrics)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "output_id": self.output_id,
            "task_description": self.task_description,
            "metrics": {name: m.to_dict() for name, m in self.metrics.items()},
            "timestamp": self.timestamp,
            "model": self.model,
            "all_passed": self.all_passed(),
            "average_score": self.average_score(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QualityMetrics":
        """Create instance from dictionary."""
        metrics = {}
        for name, m_data in data.get("metrics", {}).items():
            metrics[name] = MetricResult.from_dict(m_data)

        instance = cls(
            output_id=data["output_id"],
            task_description=data["task_description"],
            metrics=metrics,
            timestamp=data.get("timestamp", ""),
            model=data.get("model"),
        )
        return instance


@dataclass
class EvaluationResult:
    """
    Complete evaluation result for an output.

    Attributes:
        output_text: The actual output that was evaluated
        quality_metrics: Quality assessment results
        is_valid: Whether the output is acceptable
        confidence: Confidence level in the evaluation (0.0 to 1.0)
        error: Any error that occurred during evaluation
    """
    output_text: str
    quality_metrics: QualityMetrics
    is_valid: bool = True
    confidence: float = 1.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "output_text": self.output_text,
            "quality_metrics": self.quality_metrics.to_dict(),
            "is_valid": self.is_valid,
            "confidence": self.confidence,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationResult":
        """Create instance from dictionary."""
        quality_data = data.get("quality_metrics", {})
        metrics = QualityMetrics.from_dict(quality_data)

        return cls(
            output_text=data.get("output_text", ""),
            quality_metrics=metrics,
            is_valid=data.get("is_valid", True),
            confidence=data.get("confidence", 1.0),
            error=data.get("error"),
        )


class MetricResultBuilder:
    """
    Builder pattern for creating MetricResult instances.

    Provides a fluent interface for constructing metric results.
    """

    def __init__(self, name: str, score: float):
        """
        Initialize the builder.

        Args:
            name: Name of the metric
            score: Numeric score (0.0 to 1.0)
        """
        self._name = name
        self._score = score
        self._threshold = 0.5
        self._explanation = ""
        self._metadata: Dict[str, Any] = {}

    def with_threshold(self, threshold: float) -> "MetricResultBuilder":
        """Set the minimum acceptable score."""
        self._threshold = threshold
        return self

    def with_explanation(self, explanation: str) -> "MetricResultBuilder":
        """Set explanation for the score."""
        self._explanation = explanation
        return self

    def with_metadata(self, metadata: Dict[str, Any]) -> "MetricResultBuilder":
        """Set additional metadata."""
        self._metadata = metadata
        return self

    def build(self) -> MetricResult:
        """Create the final MetricResult instance."""
        return MetricResult(
            name=self._name,
            score=self._score,
            threshold=self._threshold,
            explanation=self._explanation,
            metadata=self._metadata,
        )


def create_evaluation_result(
    output_text: str,
    task_description: str,
    output_id: str,
    metrics: Dict[str, MetricResult],
) -> EvaluationResult:
    """
    Convenience function to create a complete evaluation result.

    Args:
        output_text: The evaluated output
        task_description: Task the output should fulfill
        output_id: Unique identifier
        metrics: Dictionary of metric results

    Returns:
        Complete EvaluationResult instance
    """
    quality_metrics = QualityMetrics(
        output_id=output_id,
        task_description=task_description,
        metrics=metrics,
    )

    return EvaluationResult(
        output_text=output_text,
        quality_metrics=quality_metrics,
        is_valid=quality_metrics.all_passed(),
    )
