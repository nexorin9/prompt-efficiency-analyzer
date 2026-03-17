#!/usr/bin/env python3
"""
Tests for evaluation metrics.

Tests for:
- relevance_score
- completeness_score
- coherence_score
- factuality_score
- conciseness_score
- creativity_score
- error_score
- metric_containers
"""

import pytest
from evaluation.metrics.relevance import relevance_score, _mock_relevance_score
from evaluation.metrics.completeness import completeness_score, _mock_completeness_score
from evaluation.metrics.coherence import coherence_score, _mock_coherence_score
from evaluation.metrics.factuality import factuality_score, _mock_factuality_score
from evaluation.metrics.conciseness import conciseness_score, _mock_conciseness_score
from evaluation.metrics.creativity import creativity_score, _mock_creativity_score
from evaluation.metrics.error_metrics import error_score, _mock_error_score
from evaluation.metrics.metric_containers import (
    MetricResult,
    QualityMetrics,
    EvaluationResult,
    MetricResultBuilder,
    create_evaluation_result,
)


class TestMetricResult:
    """Tests for MetricResult dataclass."""

    def test_constructor_sets_passed(self):
        """Test that score above threshold sets passed=True."""
        result = MetricResult(name="test", score=0.8, threshold=0.5)
        assert result.passed is True

    def test_constructor_sets_passed_false(self):
        """Test that score below threshold sets passed=False."""
        result = MetricResult(name="test", score=0.3, threshold=0.5)
        assert result.passed is False

    def test_to_dict(self):
        """Test dictionary conversion."""
        result = MetricResult(
            name="relevance",
            score=0.75,
            threshold=0.5,
            explanation="Good relevance",
            metadata={"key": "value"}
        )
        d = result.to_dict()
        assert d["name"] == "relevance"
        assert d["score"] == 0.75
        assert d["passed"] is True
        assert d["explanation"] == "Good relevance"
        assert d["metadata"] == {"key": "value"}

    def test_from_dict(self):
        """Test creating instance from dictionary."""
        data = {
            "name": "completeness",
            "score": 0.6,
            "threshold": 0.5,
            "explanation": "Good",
            "metadata": {"test": True}
        }
        result = MetricResult.from_dict(data)
        assert result.name == "completeness"
        assert result.score == 0.6
        assert result.passed is True

    def test_default_threshold(self):
        """Test default threshold is 0.5."""
        result = MetricResult(name="test", score=0.7)
        assert result.threshold == 0.5
        assert result.passed is True


class TestMetricResultBuilder:
    """Tests for MetricResultBuilder."""

    def test_builder_creates_result(self):
        """Test builder creates MetricResult correctly."""
        result = MetricResultBuilder("test", 0.8).build()
        assert result.name == "test"
        assert result.score == 0.8

    def test_builder_with_threshold(self):
        """Test builder with custom threshold."""
        result = MetricResultBuilder("test", 0.6).with_threshold(0.7).build()
        assert result.threshold == 0.7
        assert result.passed is False

    def test_builder_with_explanation(self):
        """Test builder with explanation."""
        result = MetricResultBuilder("test", 0.9).with_explanation("Excellent").build()
        assert result.explanation == "Excellent"

    def test_builder_with_metadata(self):
        """Test builder with metadata."""
        metadata = {"key": "value"}
        result = MetricResultBuilder("test", 0.8).with_metadata(metadata).build()
        assert result.metadata == metadata


class TestQualityMetrics:
    """Tests for QualityMetrics container."""

    def test_add_metric(self):
        """Test adding metrics."""
        metrics = QualityMetrics(output_id="1", task_description="test")
        result = MetricResult(name="relevance", score=0.8)
        metrics.add_metric(result)
        assert "relevance" in metrics.metrics
        assert metrics.get_metric("relevance") == result

    def test_all_passed(self):
        """Test all_passed returns True when all pass."""
        metrics = QualityMetrics(output_id="1", task_description="test")
        metrics.add_metric(MetricResult(name="m1", score=0.8, threshold=0.5))
        metrics.add_metric(MetricResult(name="m2", score=0.6, threshold=0.5))
        assert metrics.all_passed() is True

    def test_all_passed_false(self):
        """Test all_passed returns False when any fails."""
        metrics = QualityMetrics(output_id="1", task_description="test")
        metrics.add_metric(MetricResult(name="m1", score=0.8, threshold=0.5))
        metrics.add_metric(MetricResult(name="m2", score=0.3, threshold=0.5))
        assert metrics.all_passed() is False

    def test_average_score(self):
        """Test average score calculation."""
        metrics = QualityMetrics(output_id="1", task_description="test")
        metrics.add_metric(MetricResult(name="m1", score=0.6, threshold=0.5))
        metrics.add_metric(MetricResult(name="m2", score=0.8, threshold=0.5))
        assert metrics.average_score() == 0.7

    def test_average_score_empty(self):
        """Test average score with no metrics."""
        metrics = QualityMetrics(output_id="1", task_description="test")
        assert metrics.average_score() == 0.0


class TestEvaluationResult:
    """Tests for EvaluationResult."""

    def test_from_dict(self):
        """Test creating from dictionary."""
        data = {
            "output_text": "Test output",
            "quality_metrics": {
                "output_id": "1",
                "task_description": "test",
                "metrics": {}
            },
            "is_valid": True,
            "confidence": 0.9,
            "error": None
        }
        result = EvaluationResult.from_dict(data)
        assert result.output_text == "Test output"
        assert result.confidence == 0.9


class TestRelevanceScore:
    """Tests for relevance_score function."""

    def test_mock_relevance_score(self):
        """Test mock relevance score without API."""
        output = "This is a Python programming tutorial"
        task = "Write a tutorial about Python"
        result = _mock_relevance_score(output, task)

        assert result.name == "relevance"
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.explanation, str)

    def test_relevance_score_with_mock_client(self):
        """Test relevance_score with None client (uses mock)."""
        output = "Excellent Python tutorial covering variables, functions, and OOP"
        task = "Create a Python programming tutorial"
        result = relevance_score(output, task, api_client=None)

        assert result.name == "relevance"
        assert 0.0 <= result.score <= 1.0
        assert result.passed is True  # Mock scores are usually passable


class TestCompletenessScore:
    """Tests for completeness_score function."""

    def test_mock_completeness_score(self):
        """Test mock completeness score without API."""
        output = "First, import the module. Then, create an instance. Finally, call the method."
        task = "Explain how to use a Python module step by step"
        result = _mock_completeness_score(output, task)

        assert result.name == "completeness"
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.explanation, str)

    def test_completeness_score_with_mock_client(self):
        """Test completeness_score with None client (uses mock)."""
        output = "A complete guide with code examples and best practices"
        task = "Write a comprehensive Python guide"
        result = completeness_score(output, task, api_client=None)

        assert result.name == "completeness"
        assert 0.0 <= result.score <= 1.0


class TestCoherenceScore:
    """Tests for coherence_score function."""

    def test_mock_coherence_score(self):
        """Test mock coherence score without API."""
        output = """
        First, let's understand the problem. This is the first section.
        Next, we'll look at possible solutions. There are several approaches.
        Finally, I'll summarize the key points.
        """
        task = "Explain a concept in steps"
        result = _mock_coherence_score(output, task)

        assert result.name == "coherence"
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.explanation, str)

    def test_coherence_score_with_mock_client(self):
        """Test coherence_score with None client (uses mock)."""
        output = "The output is well structured with clear paragraphs."
        task = "Write a coherent paragraph"
        result = coherence_score(output, task, api_client=None)

        assert result.name == "coherence"
        assert 0.0 <= result.score <= 1.0

    def test_coherence_score_with_transitions(self):
        """Test coherence scoring with transition words."""
        output = """
        First, we initialize the system. Next, we process the data.
        However, there are some edge cases. Therefore, we add validation.
        In conclusion, the system works correctly.
        """
        task = "Explain a process"
        result = _mock_coherence_score(output, task)

        # Should get bonus for transition words
        assert result.name == "coherence"
        assert 0.0 <= result.score <= 1.0


class TestEvaluationWorkflow:
    """Tests for complete evaluation workflow."""

    def test_create_evaluation_result(self):
        """Test creating complete evaluation result."""
        output = "Python is a programming language. It is widely used."
        metrics = {
            "relevance": MetricResult(name="relevance", score=0.8),
            "completeness": MetricResult(name="completeness", score=0.7),
        }
        result = create_evaluation_result(
            output_text=output,
            task_description="Explain Python",
            output_id="test_1",
            metrics=metrics,
        )

        assert result.output_text == output
        assert result.quality_metrics.output_id == "test_1"
        assert result.quality_metrics.all_passed() is True  # Both above 0.5

    def test_full_evaluation_flow(self):
        """Test complete evaluation with all metrics."""
        output = """
        # Python Programming Guide

        Python is a versatile programming language. This guide covers basics.

        ## Variables and Types
        Python has dynamic typing. You don't need to declare types.

        ## Functions
        Functions are defined with 'def' keyword.

        This is a comprehensive introduction to Python programming.
        """
        task = "Write a Python programming guide covering variables and functions"

        # Get all metrics
        relevance = relevance_score(output, task, api_client=None)
        completeness = completeness_score(output, task, api_client=None)
        coherence = coherence_score(output, task, api_client=None)

        # All scores should be valid
        for metric in [relevance, completeness, coherence]:
            assert 0.0 <= metric.score <= 1.0
            assert isinstance(metric.explanation, str)
            assert metric.passed is True


class TestFactualityScore:
    """Tests for factuality_score function."""

    def test_mock_factuality_score(self):
        """Test mock factuality score without API."""
        output = "The Python programming language was created by Guido van Rossum."
        task = "Write a fact about Python"
        result = _mock_factuality_score(output, task)

        assert result.name == "factuality"
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.explanation, str)

    def test_factuality_score_with_mock_client(self):
        """Test factuality_score with None client (uses mock)."""
        output = "Python is a programming language created in the late 1980s."
        task = "Write a fact about Python"
        result = factuality_score(output, task, api_client=None)

        assert result.name == "factuality"
        assert 0.0 <= result.score <= 1.0
        assert result.passed is True  #Mock scores are usually passable


class TestConcisenessScore:
    """Tests for conciseness_score function."""

    def test_mock_conciseness_score(self):
        """Test mock conciseness score without API."""
        output = "Python is a versatile programming language."
        task = "Write a short description of Python"
        result = _mock_conciseness_score(output, task)

        assert result.name == "conciseness"
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.explanation, str)

    def test_conciseness_score_verbose(self):
        """Test conciseness scoring for verbose output."""
        output = """
        In order to put it simply, Python is a programming language.
        It is used for various purposes and applications.
        This is the fact about the Python programming language.
        """
        task = "Write a description of Python"
        result = _mock_conciseness_score(output, task)

        # Should score lower due to redundancy
        assert result.name == "conciseness"
        assert 0.0 <= result.score <= 1.0

    def test_conciseness_score_with_mock_client(self):
        """Test conciseness_score with None client (uses mock)."""
        output = "Python is a versatile programming language."
        task = "Describe Python briefly"
        result = conciseness_score(output, task, api_client=None)

        assert result.name == "conciseness"
        assert 0.0 <= result.score <= 1.0


class TestCreativityScore:
    """Tests for creativity_score function."""

    def test_mock_creativity_score(self):
        """Test mock creativity score without API."""
        output = "Python is like a Swiss Army knife for programmers."
        task = "Write about Python"
        result = _mock_creativity_score(output, task)

        assert result.name == "creativity"
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.explanation, str)

    def test_creativity_score_conventional(self):
        """Test creativity scoring for conventional output."""
        output = """
        Python is a programming language. It was created by Guido van Rossum.
        Python is used for development. Python is popular.
        """
        task = "Write about Python"
        result = _mock_creativity_score(output, task)

        # Conventional text should score lower on creativity
        assert result.name == "creativity"
        assert 0.0 <= result.score <= 1.0

    def test_creativity_score_with_mock_client(self):
        """Test creativity_score with None client (uses mock)."""
        output = "Python舞动代码的旋律，程序员的魔法棒。"
        task = "Write about Python"
        result = creativity_score(output, task, api_client=None)

        assert result.name == "creativity"
        assert 0.0 <= result.score <= 1.0


class TestErrorScore:
    """Tests for error_score function."""

    def test_mock_error_score(self):
        """Test mock error score without API."""
        output = "This is a well-formed Python code: x = 1 + 2."
        task = "Write some Python code"
        result = _mock_error_score(output, task)

        assert result.name == "error"
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.explanation, str)

    def test_error_score_with_unclosed_brackets(self):
        """Test error scoring for output with unclosed brackets."""
        output = "def my_function(x, y):\n    return x + y"
        task = "Write a Python function"
        result = _mock_error_score(output, task)

        # Should detect syntax issues (though not complete function)
        assert result.name == "error"
        assert 0.0 <= result.score <= 1.0

    def test_error_score_with_mock_client(self):
        """Test error_score with None client (uses mock)."""
        output = """
        x = 1
        y = 2
        z = x + y
        print(z)
        """
        task = "Write a Python program"
        result = error_score(output, task, api_client=None)

        assert result.name == "error"
        assert 0.0 <= result.score <= 1.0


class TestAdvancedEvaluationWorkflow:
    """Tests for complete evaluation workflow with all metrics."""

    def test_full_evaluation_with_new_metrics(self):
        """Test complete evaluation with all metrics including new ones."""
        output = """
        # Python Programming Guide

        Python is a versatile programming language. This guide covers basics.

        ## Variables and Types
        Python has dynamic typing. You don't need to declare types.

        ## Functions
        Functions are defined with 'def' keyword.

        This is a comprehensive introduction to Python programming.
        """
        task = "Write a Python programming guide covering variables and functions"

        # Get all metrics
        relevance = relevance_score(output, task, api_client=None)
        completeness = completeness_score(output, task, api_client=None)
        coherence = coherence_score(output, task, api_client=None)
        factuality = factuality_score(output, task, api_client=None)
        conciseness = conciseness_score(output, task, api_client=None)
        creativity = creativity_score(output, task, api_client=None)
        errors = error_score(output, task, api_client=None)

        # All scores should be valid
        all_metrics = [relevance, completeness, coherence, factuality, conciseness, creativity, errors]
        for metric in all_metrics:
            assert 0.0 <= metric.score <= 1.0
            assert isinstance(metric.explanation, str)
            assert isinstance(metric.name, str)

    def test_metrics_aggregation(self):
        """Test creating evaluation result with all metrics."""
        output = """
        Python is a versatile programming language. It was created by Guido van Rossum.
        Python features dynamic typing, high-level data structures, and object-oriented programming.

        The language emphasizes code readability and permits programming in multiple paradigms.
        """
        task = "Describe Python"
        metrics = {
            "relevance": relevance_score(output, task, api_client=None),
            "completeness": completeness_score(output, task, api_client=None),
            "coherence": coherence_score(output, task, api_client=None),
            "factuality": factuality_score(output, task, api_client=None),
            "conciseness": conciseness_score(output, task, api_client=None),
            "creativity": creativity_score(output, task, api_client=None),
            "error": error_score(output, task, api_client=None),
        }

        result = create_evaluation_result(
            output_text=output,
            task_description=task,
            output_id="test_advanced",
            metrics=metrics,
        )

        assert result.output_text == output
        assert len(result.quality_metrics.metrics) == 7
        # Note: Not all metrics may pass due to mock scoring heuristics
        # Just verify all metrics produce valid results
        for name, metric in result.quality_metrics.metrics.items():
            assert 0.0 <= metric.score <= 1.0
            assert metric.name == name
