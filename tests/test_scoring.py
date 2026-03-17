#!/usr/bin/env python3
"""
Tests for efficiency scoring system.

Tests for:
- EfficiencyScorer class
- EfficiencyScore dataclass
- EfficiencyRanking class
- Weight configurations
- Pattern extraction
"""

import pytest
import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt.scoring import (
    EfficiencyScorer,
    EfficiencyScore,
    EfficiencyRanking,
    WeightConfig,
    calculate_prompt_efficiency,
)
from evaluation.metrics.metric_containers import (
    MetricResult,
    QualityMetrics,
)
from utils.api_client import LLMResponse, TokenUsage


class TestEfficiencyScore:
    """Tests for EfficiencyScore dataclass."""

    def test_constructor(self):
        """Test EfficiencyScore constructor."""
        score = EfficiencyScore(
            variant_id="test_1",
            quality_score=0.85,
            total_tokens=150,
            total_costUSD=0.003,
            efficiency_score=0.75,
            prompt_length=80,
        )
        assert score.variant_id == "test_1"
        assert score.quality_score == 0.85
        assert score.total_tokens == 150
        assert score.total_costUSD == 0.003
        assert score.efficiency_score == 0.75
        assert score.prompt_length == 80

    def test_default_values(self):
        """Test default values."""
        score = EfficiencyScore(
            variant_id="test_1",
            quality_score=0.8,
            total_tokens=100,
            total_costUSD=0.001,
            efficiency_score=0.6,
        )
        assert score.quality_breakdown == {}
        assert score.token_efficiency == 0.0
        assert score.cost_efficiency == 0.0
        assert score.weight_config == "balanced"
        assert score.explanation == ""

    def test_to_dict(self):
        """Test dictionary conversion."""
        score = EfficiencyScore(
            variant_id="test_1",
            quality_score=0.8,
            total_tokens=100,
            total_costUSD=0.001,
            efficiency_score=0.6,
            quality_breakdown={"relevance": 0.85, "completeness": 0.75},
            prompt_length=80,
        )
        d = score.to_dict()
        assert d["variant_id"] == "test_1"
        assert d["quality_score"] == 0.8
        assert d["total_tokens"] == 100
        assert d["efficiency_score"] == 0.6
        assert d["quality_breakdown"] == {"relevance": 0.85, "completeness": 0.75}

    def test_from_dict(self):
        """Test creating instance from dictionary."""
        data = {
            "variant_id": "test_1",
            "quality_score": 0.8,
            "total_tokens": 100,
            "total_costUSD": 0.001,
            "efficiency_score": 0.6,
            "quality_breakdown": {"relevance": 0.85},
            "token_efficiency": 0.9,
            "cost_efficiency": 0.95,
            "weight_config": "balanced",
            "explanation": "Good score",
            "prompt_length": 80,
        }
        score = EfficiencyScore.from_dict(data)
        assert score.variant_id == "test_1"
        assert score.quality_score == 0.8
        assert score.token_efficiency == 0.9
        assert score.explanation == "Good score"


class TestEfficiencyScorer:
    """Tests for EfficiencyScorer class."""

    def test_constructor_default_weights(self):
        """Test constructor with default weights."""
        scorer = EfficiencyScorer()
        assert scorer.weight_config == "balanced"
        assert scorer.quality_weight == 0.6
        assert scorer.token_weight == 0.2
        assert scorer.cost_weight == 0.2

    def test_constructor_custom_weights(self):
        """Test constructor with custom weights."""
        scorer = EfficiencyScorer(
            quality_weight=0.8,
            token_weight=0.1,
            cost_weight=0.1,
        )
        assert scorer.quality_weight == 0.8
        assert scorer.token_weight == 0.1
        assert scorer.cost_weight == 0.1

    def test_constructor_invalid_weights(self):
        """Test constructor with invalid weights (should raise ValueError)."""
        with pytest.raises(ValueError):
            EfficiencyScorer(quality_weight=0.5, token_weight=0.3, cost_weight=0.1)

    def test_calculate_efficiency_with_response(self):
        """Test efficiency calculation with LLM response."""
        scorer = EfficiencyScorer()

        # Create mock metrics
        metrics = QualityMetrics(output_id="test_1", task_description="Test")
        metrics.add_metric(MetricResult(name="relevance", score=0.8))
        metrics.add_metric(MetricResult(name="completeness", score=0.7))

        # Create mock response
        response = LLMResponse(
            text="Test output",
            usage=TokenUsage(input_tokens=50, output_tokens=100, total_tokens=150),
            model="gpt-4",
            input_costUSD=0.00075,
            output_costUSD=0.00225,
            total_costUSD=0.003,
            latency_ms=200.0,
        )

        score = scorer.calculate_efficiency(
            quality_metrics=metrics,
            response=response,
            variant_id="test_variant",
            prompt_length=80,
        )

        assert score.variant_id == "test_variant"
        assert score.quality_score == 0.75  # Average of 0.8 and 0.7
        assert score.total_tokens == 150
        assert score.total_costUSD == 0.003
        assert score.efficiency_score > 0
        assert score.efficiency_score <= 1.0
        assert "test_variant" in score.explanation

    def test_calculate_efficiency_without_response(self):
        """Test efficiency calculation without response (estimation)."""
        scorer = EfficiencyScorer()

        metrics = QualityMetrics(output_id="test_1", task_description="Test")
        metrics.add_metric(MetricResult(name="relevance", score=0.8))

        score = scorer.calculate_efficiency(
            quality_metrics=metrics,
            response=None,
            variant_id="test_variant",
            prompt_length=300,  # 300 chars ≈ 100 tokens
        )

        assert score.total_tokens >= 50  # Minimum estimate
        assert score.efficiency_score > 0

    def test_calculate_efficiency_weight_configurations(self):
        """Test efficiency calculation with different weight configurations."""
        metrics = QualityMetrics(output_id="test_1", task_description="Test")
        metrics.add_metric(MetricResult(name="relevance", score=0.8))
        metrics.add_metric(MetricResult(name="completeness", score=0.7))

        response = LLMResponse(
            text="Test",
            usage=TokenUsage(total_tokens=200),
            model="gpt-4",
            total_costUSD=0.005,
        )

        # Test balanced
        scorer = EfficiencyScorer(weight_config="balanced")
        score_balanced = scorer.calculate_efficiency(metrics, response, "v1", 100)

        # Test quality_first (weights must sum to 1.0)
        scorer = EfficiencyScorer(weight_config="quality_first", quality_weight=0.8, token_weight=0.1, cost_weight=0.1)
        score_quality = scorer.calculate_efficiency(metrics, response, "v1", 100)

        # Test cost_first (weights must sum to 1.0)
        scorer = EfficiencyScorer(weight_config="cost_first", quality_weight=0.2, token_weight=0.3, cost_weight=0.5)
        score_cost = scorer.calculate_efficiency(metrics, response, "v1", 100)

        # Scores should be valid
        assert 0 <= score_balanced.efficiency_score <= 1.0
        assert 0 <= score_quality.efficiency_score <= 1.0
        assert 0 <= score_cost.efficiency_score <= 1.0

    def test_calculate_efficiency_provides_explanation(self):
        """Test that explanation is provided."""
        scorer = EfficiencyScorer()

        metrics = QualityMetrics(output_id="test_1", task_description="Test")
        metrics.add_metric(MetricResult(name="relevance", score=0.8))

        score = scorer.calculate_efficiency(metrics, None, "test_v", 100)

        assert "test_v" in score.explanation
        assert "Efficiency Score" in score.explanation
        assert "Quality Score" in score.explanation


class TestEfficiencyRanking:
    """Tests for EfficiencyRanking class."""

    def test_constructor_sorts_variants(self):
        """Test that variants are sorted by efficiency (descending)."""
        scores = [
            EfficiencyScore(
                variant_id="v3",
                quality_score=0.7,
                total_tokens=100,
                total_costUSD=0.001,
                efficiency_score=0.5,
            ),
            EfficiencyScore(
                variant_id="v1",
                quality_score=0.8,
                total_tokens=50,
                total_costUSD=0.0005,
                efficiency_score=0.9,
            ),
            EfficiencyScore(
                variant_id="v2",
                quality_score=0.6,
                total_tokens=200,
                total_costUSD=0.002,
                efficiency_score=0.7,
            ),
        ]

        ranking = EfficiencyRanking(variants=scores)

        # Check sorted order
        assert ranking.variants[0].variant_id == "v1"  # Highest efficiency
        assert ranking.variants[1].variant_id == "v2"
        assert ranking.variants[2].variant_id == "v3"

    def test_constructor_sets_best_worst(self):
        """Test best and worst variant detection."""
        scores = [
            EfficiencyScore(
                variant_id="v1",
                quality_score=0.8,
                total_tokens=50,
                total_costUSD=0.0005,
                efficiency_score=0.9,
            ),
            EfficiencyScore(
                variant_id="v2",
                quality_score=0.6,
                total_tokens=200,
                total_costUSD=0.002,
                efficiency_score=0.5,
            ),
        ]

        ranking = EfficiencyRanking(variants=scores)

        assert ranking.best_variant.variant_id == "v1"
        assert ranking.worst_variant.variant_id == "v2"

    def test_constructor_calculates_statistics(self):
        """Test average efficiency and range calculation."""
        scores = [
            EfficiencyScore(
                variant_id="v1",
                quality_score=0.8,
                total_tokens=50,
                total_costUSD=0.0005,
                efficiency_score=1.0,
            ),
            EfficiencyScore(
                variant_id="v2",
                quality_score=0.6,
                total_tokens=200,
                total_costUSD=0.002,
                efficiency_score=0.6,
            ),
            EfficiencyScore(
                variant_id="v3",
                quality_score=0.7,
                total_tokens=100,
                total_costUSD=0.001,
                efficiency_score=0.8,
            ),
        ]

        ranking = EfficiencyRanking(variants=scores)

        assert abs(ranking.average_efficiency - 0.8) < 0.0001  # (1.0 + 0.6 + 0.8) / 3
        assert ranking.efficiency_range == 0.4  # 1.0 - 0.6

    def test_get_rank(self):
        """Test rank lookup by variant ID."""
        scores = [
            EfficiencyScore(
                variant_id="v2",
                quality_score=0.6,
                total_tokens=200,
                total_costUSD=0.002,
                efficiency_score=0.6,
            ),
            EfficiencyScore(
                variant_id="v1",
                quality_score=0.8,
                total_tokens=50,
                total_costUSD=0.0005,
                efficiency_score=1.0,
            ),
        ]

        ranking = EfficiencyRanking(variants=scores)

        assert ranking.get_rank("v1") == 1  # Best is rank 1
        assert ranking.get_rank("v2") == 2
        assert ranking.get_rank("nonexistent") == -1

    def test_to_dict(self):
        """Test dictionary conversion."""
        scores = [
            EfficiencyScore(
                variant_id="v1",
                quality_score=0.8,
                total_tokens=50,
                total_costUSD=0.0005,
                efficiency_score=1.0,
            ),
        ]

        ranking = EfficiencyRanking(variants=scores)
        d = ranking.to_dict()

        assert len(d["variants"]) == 1
        assert d["variants"][0]["variant_id"] == "v1"
        assert d["best_variant"]["variant_id"] == "v1"


class TestPatternExtraction:
    """Tests for pattern extraction."""

    def test_extract_patterns_not_enough_samples(self):
        """Test pattern extraction with insufficient samples."""
        scorer = EfficiencyScorer()

        scores = [
            EfficiencyScore(
                variant_id="v1",
                quality_score=0.8,
                total_tokens=50,
                total_costUSD=0.0005,
                efficiency_score=1.0,
            ),
        ]

        ranking = EfficiencyRanking(variants=scores)
        patterns = scorer.extract_patterns(ranking, min_samples=3)

        assert "error" in patterns

    def test_extract_patterns_with_sufficient_samples(self):
        """Test pattern extraction with sufficient samples."""
        scorer = EfficiencyScorer()

        scores = []
        for i in range(5):
            scores.append(
                EfficiencyScore(
                    variant_id=f"v{i+1}",
                    quality_score=0.7 + (i * 0.05),
                    total_tokens=50 + (i * 20),
                    total_costUSD=0.0005 + (i * 0.0002),
                    efficiency_score=0.7 + (i * 0.05),
                    prompt_length=80 + (i * 10),
                )
            )

        ranking = EfficiencyRanking(variants=scores)
        patterns = scorer.extract_patterns(ranking, min_samples=3)

        assert "high_efficiency_prompts" in patterns
        assert "common_characteristics" in patterns
        assert "recommendations" in patterns

    def test_extract_patterns_provides_recommendations(self):
        """Test that recommendations are provided."""
        scorer = EfficiencyScorer()

        scores = [
            EfficiencyScore(
                variant_id=f"v{i+1}",
                quality_score=0.7,
                total_tokens=50 + (i * 20),
                total_costUSD=0.0005,
                efficiency_score=0.8,
                prompt_length=80,
            )
            for i in range(5)
        ]

        ranking = EfficiencyRanking(variants=scores)
        patterns = scorer.extract_patterns(ranking)

        recommendations = patterns.get("recommendations", [])
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0


class TestBatchProcessing:
    """Tests for batch efficiency calculation."""

    def test_calculate_efficiency_batch(self):
        """Test calculating efficiency for multiple variants."""
        scorer = EfficiencyScorer()

        results = [
            {
                "quality_metrics": QualityMetrics(
                    output_id=f"t{i}", task_description="Test"
                ),
                "variant_id": f"v{i}",
                "prompt_length": 100,
            }
            for i in range(3)
        ]

        # Add metrics to each
        for r in results:
            r["quality_metrics"].add_metric(
                MetricResult(name="relevance", score=0.8)
            )

        ranking = scorer.calculate_efficiency_batch(results)

        assert len(ranking.variants) == 3
        assert ranking.average_efficiency > 0


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_calculate_prompt_efficiency(self):
        """Test the calculate_prompt_efficiency convenience function."""
        metrics = QualityMetrics(output_id="test_1", task_description="Test")
        metrics.add_metric(MetricResult(name="relevance", score=0.8))

        score = calculate_prompt_efficiency(
            quality_metrics=metrics,
            variant_id="test_v",
            prompt_length=100,
            weight_config="balanced",
        )

        assert score.variant_id == "test_v"
        assert score.quality_score == 0.8
        assert score.efficiency_score > 0


class TestIntegration:
    """Integration tests for the scoring system."""

    def test_full_workflow(self):
        """Test complete workflow from metrics to ranking."""
        # 1. Create metrics for multiple variants
        scorer = EfficiencyScorer(weight_config="balanced")

        variants_data = []
        for i in range(3):
            metrics = QualityMetrics(
                output_id=f"v{i}", task_description="Test task"
            )
            metrics.add_metric(MetricResult(name="relevance", score=0.7 + i * 0.1))
            metrics.add_metric(MetricResult(name="completeness", score=0.6 + i * 0.1))

            response = LLMResponse(
                text=f"Output {i}",
                usage=TokenUsage(total_tokens=100 + i * 50),
                model="gpt-4",
                total_costUSD=0.001 + i * 0.0005,
            )

            variants_data.append({
                "quality_metrics": metrics,
                "response": response,
                "variant_id": f"variant_{i}",
                "prompt_length": 100,
            })

        # 2. Calculate efficiency for each
        scores = []
        for data in variants_data:
            score = scorer.calculate_efficiency(
                quality_metrics=data["quality_metrics"],
                response=data["response"],
                variant_id=data["variant_id"],
                prompt_length=data["prompt_length"],
            )
            scores.append(score)

        # 3. Rank variants
        ranking = scorer.rank_variants(scores)

        # 4. Verify ranking
        assert ranking.best_variant is not None
        assert ranking.average_efficiency > 0
        assert ranking.efficiency_range >= 0

        # 5. Extract patterns
        patterns = scorer.extract_patterns(ranking)

        assert "high_efficiency_prompts" in patterns
        assert "recommendations" in patterns

    def test_efficiency_calculation_formula(self):
        """Test that efficiency is calculated correctly."""
        scorer = EfficiencyScorer(
            quality_weight=0.6,
            token_weight=0.2,
            cost_weight=0.2,
        )

        metrics = QualityMetrics(output_id="test", task_description="Test")
        # Use score of 1.0 for all metrics to get quality_component = 0.6
        metrics.add_metric(MetricResult(name="m1", score=1.0))
        metrics.add_metric(MetricResult(name="m2", score=1.0))

        response = LLMResponse(
            text="Test",
            usage=TokenUsage(total_tokens=0),  # Zero tokens = max token efficiency
            model="test",
            total_costUSD=0.0,  # Zero cost = max cost efficiency
        )

        score = scorer.calculate_efficiency(
            quality_metrics=metrics,
            response=response,
            variant_id="perfect",
            prompt_length=100,
        )

        # With perfect metrics and zero cost/tokens, should get high efficiency
        # Quality component: 1.0 * 0.6 = 0.6
        # Token component: 1.0 * 0.2 = 0.2
        # Cost component: 1.0 * 0.2 = 0.2
        # Total: (0.6 + 0.2 + 0.2) / 3 = 0.333... but with budget scaling
        assert score.efficiency_score > 0.25  # Should be reasonably high


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
