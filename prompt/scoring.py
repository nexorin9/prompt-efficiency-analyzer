#!/usr/bin/env python3
"""
Efficiency Scoring System

Calculates prompt efficiency by combining quality scores with token/cost metrics.
Formula: efficiency = weighted_quality / (tokens * price_factor)

The goal is to identify prompts that produce high-quality outputs with minimal
token usage and cost.
"""

import math
import sys
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics.metric_containers import MetricResult, QualityMetrics
from utils.api_client import LLMResponse, TokenUsage


class WeightConfig(Enum):
    """Default weight configurations for efficiency scoring."""

    BALANCED = "balanced"  # Equal weight to quality and cost
    QUALITY_FIRST = "quality_first"  # Prefer higher quality, ignore cost
    COST_FIRST = "cost_first"  # Prefer lower cost, ignore some quality


@dataclass
class EfficiencyScore:
    """
    Complete efficiency score for a prompt variant.

    Attributes:
        variant_id: Unique identifier for the prompt variant
        quality_score: Combined quality metric (0.0 to 1.0)
        total_tokens: Total token usage
        total_costUSD: Total cost in USD
        efficiency_score: Combined efficiency score (0.0 to 1.0, higher is better)
        quality_breakdown: Individual quality metric scores
        token_efficiency: How efficiently tokens were used (0.0 to 1.0)
        cost_efficiency: How cost-effectively the prompt was used (0.0 to 1.0)
        weight_config: Weight configuration used
        explanation: Human-readable explanation of the score
    """

    variant_id: str
    quality_score: float
    total_tokens: int
    total_costUSD: float
    efficiency_score: float
    quality_breakdown: Dict[str, float] = field(default_factory=dict)
    token_efficiency: float = 0.0
    cost_efficiency: float = 0.0
    weight_config: str = "balanced"
    explanation: str = ""
    prompt_length: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "variant_id": self.variant_id,
            "quality_score": self.quality_score,
            "total_tokens": self.total_tokens,
            "total_costUSD": self.total_costUSD,
            "efficiency_score": self.efficiency_score,
            "quality_breakdown": self.quality_breakdown,
            "token_efficiency": self.token_efficiency,
            "cost_efficiency": self.cost_efficiency,
            "weight_config": self.weight_config,
            "explanation": self.explanation,
            "prompt_length": self.prompt_length,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EfficiencyScore":
        """Create instance from dictionary."""
        return cls(
            variant_id=data["variant_id"],
            quality_score=data["quality_score"],
            total_tokens=data["total_tokens"],
            total_costUSD=data["total_costUSD"],
            efficiency_score=data["efficiency_score"],
            quality_breakdown=data.get("quality_breakdown", {}),
            token_efficiency=data.get("token_efficiency", 0.0),
            cost_efficiency=data.get("cost_efficiency", 0.0),
            weight_config=data.get("weight_config", "balanced"),
            explanation=data.get("explanation", ""),
            prompt_length=data.get("prompt_length", 0),
        )


@dataclass
class EfficiencyRanking:
    """
    Ranking of variants by efficiency.

    Attributes:
        variants: List of EfficiencyScore objects, sorted by efficiency
        best_variant: The most efficient variant
        worst_variant: The least efficient variant
        average_efficiency: Mean efficiency across all variants
        efficiency_range: Difference between best and worst
    """

    variants: List[EfficiencyScore]
    best_variant: Optional[EfficiencyScore] = None
    worst_variant: Optional[EfficiencyScore] = None
    average_efficiency: float = 0.0
    efficiency_range: float = 0.0

    def __post_init__(self):
        """Post-initialization to compute rankings."""
        if not self.variants:
            return

        # Sort by efficiency (descending)
        sorted_variants = sorted(
            self.variants, key=lambda v: v.efficiency_score, reverse=True
        )
        self.variants = sorted_variants
        self.best_variant = sorted_variants[0]
        self.worst_variant = sorted_variants[-1]
        self.average_efficiency = sum(v.efficiency_score for v in sorted_variants) / len(sorted_variants)
        self.efficiency_range = sorted_variants[0].efficiency_score - sorted_variants[-1].efficiency_score

    def get_rank(self, variant_id: str) -> int:
        """Get the rank (1-indexed) of a variant by ID."""
        for i, v in enumerate(self.variants):
            if v.variant_id == variant_id:
                return i + 1
        return -1

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "variants": [v.to_dict() for v in self.variants],
            "best_variant": self.best_variant.to_dict() if self.best_variant else None,
            "worst_variant": self.worst_variant.to_dict() if self.worst_variant else None,
            "average_efficiency": self.average_efficiency,
            "efficiency_range": self.efficiency_range,
        }


class EfficiencyScorer:
    """
    Calculates efficiency scores for prompt variants.

    Combines quality metrics with token usage and cost to determine
    which prompts produce the best results with minimal resource usage.
    """

    # Default efficiency thresholds
    DEFAULT_TOKEN_BUDGET = 500  # Target token count
    DEFAULT_COST_BUDGET = 0.01  # Target cost in USD

    def __init__(
        self,
        weight_config: str = "balanced",
        quality_weight: float = 0.6,
        token_weight: float = 0.2,
        cost_weight: float = 0.2,
        token_budget: int = None,
        cost_budget: float = None,
    ):
        """
        Initialize the efficiency scorer.

        Args:
            weight_config: Weight configuration ('balanced', 'quality_first', 'cost_first')
            quality_weight: Weight for quality score (0.0 to 1.0)
            token_weight: Weight for token efficiency (0.0 to 1.0)
            cost_weight: Weight for cost efficiency (0.0 to 1.0)
            token_budget: Target token count for normalization
            cost_budget: Target cost in USD for normalization
        """
        self.weight_config = weight_config
        self.quality_weight = quality_weight
        self.token_weight = token_weight
        self.cost_weight = cost_weight
        self.token_budget = token_budget or self.DEFAULT_TOKEN_BUDGET
        self.cost_budget = cost_budget or self.DEFAULT_COST_BUDGET

        # Validate weights
        total_weight = quality_weight + token_weight + cost_weight
        if abs(total_weight - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")

    def _normalize_token_efficiency(self, tokens: int) -> float:
        """
        Normalize token usage to efficiency score (0.0 to 1.0).

        Lower token usage = higher efficiency.

        Args:
            tokens: Total token count

        Returns:
            Efficiency score (1.0 = within budget, < 1.0 = over budget)
        """
        if tokens <= 0:
            return 1.0
        if tokens <= self.token_budget:
            # Within budget: scale from 0.5 to 1.0
            return 0.5 + 0.5 * (1 - (tokens / self.token_budget) * 0.5)
        # Over budget: exponential penalty
        ratio = tokens / self.token_budget
        return 1.0 / (1 + math.log2(ratio))

    def _normalize_cost_efficiency(self, cost: float) -> float:
        """
        Normalize cost to efficiency score (0.0 to 1.0).

        Lower cost = higher efficiency.

        Args:
            cost: Cost in USD

        Returns:
            Efficiency score (1.0 = within budget, < 1.0 = over budget)
        """
        if cost <= 0:
            return 1.0
        if cost <= self.cost_budget:
            # Within budget: scale from 0.5 to 1.0
            return 0.5 + 0.5 * (1 - (cost / self.cost_budget) * 0.5)
        # Over budget: exponential penalty
        ratio = cost / self.cost_budget
        return 1.0 / (1 + math.log2(ratio))

    def calculate_efficiency(
        self,
        quality_metrics: QualityMetrics,
        response: Optional[LLMResponse] = None,
        variant_id: str = "unknown",
        prompt_length: int = 0,
        weights: Dict[str, float] = None,
    ) -> EfficiencyScore:
        """
        Calculate efficiency score for a prompt variant.

        Args:
            quality_metrics: QualityMetrics containing all quality metric results
            response: Optional LLMResponse with token usage and cost
            variant_id: Unique identifier for the variant
            prompt_length: Length of the prompt in characters
            weights: Optional custom weights override

        Returns:
            EfficiencyScore with complete efficiency analysis
        """
        # Get quality breakdown
        quality_breakdown = {name: m.score for name, m in quality_metrics.metrics.items()}
        average_quality = quality_metrics.average_score()

        # Calculate token and cost efficiency
        if response:
            tokens = response.usage.total_tokens
            cost = response.total_costUSD
        else:
            # Estimate based on prompt length if no response
            # Rough estimate: 3 chars ≈ 1 token
            tokens = max(prompt_length // 3, 50)
            cost = 0.001  # Default estimate

        token_efficiency = self._normalize_token_efficiency(tokens)
        cost_efficiency = self._normalize_cost_efficiency(cost)

        # Use provided weights or defaults
        w = weights or {
            "quality": self.quality_weight,
            "token": self.token_weight,
            "cost": self.cost_weight,
        }

        # Calculate combined efficiency score
        # Formula: efficiency = weighted_quality / (tokens * price_factor)
        # Where price_factor accounts for both token and cost efficiency

        # Quality component
        quality_component = average_quality * w["quality"]

        # Efficiency components (0.0 to 1.0)
        token_component = token_efficiency * w["token"]
        cost_component = cost_efficiency * w["cost"]

        # Combined efficiency (normalized to 0.0 to 1.0)
        efficiency_score = (quality_component + token_component + cost_component) / 3

        # Build explanation
        explanation = self._build_explanation(
            variant_id=variant_id,
            quality_score=average_quality,
            tokens=tokens,
            cost=cost,
            efficiency=efficiency_score,
            quality_breakdown=quality_breakdown,
            token_eff=token_efficiency,
            cost_eff=cost_efficiency,
        )

        return EfficiencyScore(
            variant_id=variant_id,
            quality_score=average_quality,
            total_tokens=tokens,
            total_costUSD=cost,
            efficiency_score=efficiency_score,
            quality_breakdown=quality_breakdown,
            token_efficiency=token_efficiency,
            cost_efficiency=cost_efficiency,
            weight_config=self.weight_config,
            explanation=explanation,
            prompt_length=prompt_length,
        )

    def _build_explanation(
        self,
        variant_id: str,
        quality_score: float,
        tokens: int,
        cost: float,
        efficiency: float,
        quality_breakdown: Dict[str, float],
        token_eff: float,
        cost_eff: float,
    ) -> str:
        """Build a human-readable explanation of the efficiency score."""
        parts = [
            f"Variant '{variant_id}': Efficiency Score = {efficiency:.3f}",
            f"  - Quality Score: {quality_score:.3f} (avg across {len(quality_breakdown)} metrics)",
            f"  - Token Efficiency: {token_eff:.3f} ({tokens} tokens)",
            f"  - Cost Efficiency: {cost_eff:.3f} (${cost:.6f})",
        ]

        # Distribution details
        total_weight = self.quality_weight + self.token_weight + self.cost_weight
        q_w = self.quality_weight / total_weight
        t_w = self.token_weight / total_weight
        c_w = self.cost_weight / total_weight

        parts.append(f"  - Weight分配: quality={q_w:.2f}, token={t_w:.2f}, cost={c_w:.2f}")

        # Find top metrics
        top_metrics = sorted(quality_breakdown.items(), key=lambda x: x[1], reverse=True)[:3]
        if top_metrics:
            top_names = [f"{k}({v:.2f})" for k, v in top_metrics]
            parts.append(f"  - Top metrics: {', '.join(top_names)}")

        return "\n".join(parts)

    def rank_variants(self, scores: List[EfficiencyScore]) -> EfficiencyRanking:
        """
        Rank a list of efficiency scores.

        Args:
            scores: List of EfficiencyScore objects

        Returns:
            EfficiencyRanking with sorted variants and statistics
        """
        return EfficiencyRanking(variants=list(scores))

    def extract_patterns(self, ranked_scores: EfficiencyRanking, min_samples: int = 3) -> Dict[str, Any]:
        """
        Extract patterns from efficient prompts.

        Analyzes successful prompts to identify common characteristics
        that correlate with high efficiency scores.

        Args:
            ranked_scores: EfficiencyRanking with sorted variants
            min_samples: Minimum number of samples for pattern extraction

        Returns:
            Dictionary with extracted patterns
        """
        patterns = {
            "high_efficiency_prompts": [],
            "common_characteristics": {},
            " avoid_patterns": [],
            "recommendations": [],
        }

        if not ranked_scores.variants or len(ranked_scores.variants) < min_samples:
            patterns["error"] = f"Not enough samples (need {min_samples}, got {len(ranked_scores.variants)})"
            return patterns

        # Get top performers
        top_variants = [v for v in ranked_scores.variants if v.efficiency_score >= ranked_scores.average_efficiency]

        # Analyze prompt length patterns
        if top_variants:
            lengths = [v.prompt_length for v in top_variants]
            avg_length = sum(lengths) / len(lengths)
            patterns["common_characteristics"]["optimal_prompt_length"] = round(avg_length, 1)

            # Analyze efficiency patterns
            high_efficiency_prompts = []
            for v in ranked_scores.variants[:5]:  # Top 5
                high_efficiency_prompts.append({
                    "variant_id": v.variant_id,
                    "efficiency_score": v.efficiency_score,
                    "quality_score": v.quality_score,
                    "total_tokens": v.total_tokens,
                    "total_costUSD": v.total_costUSD,
                })
            patterns["high_efficiency_prompts"] = high_efficiency_prompts

        # Identify patterns by comparing high vs low efficiency
        if len(ranked_scores.variants) >= 2 * min_samples:
            high_eff = ranked_scores.variants[:min_samples]
            low_eff = ranked_scores.variants[-min_samples:]

            # Compare token efficiency
            high_token_eff = sum(v.token_efficiency for v in high_eff) / len(high_eff)
            low_token_eff = sum(v.token_efficiency for v in low_eff) / len(low_eff)

            if high_token_eff > low_token_eff + 0.1:
                patterns["common_characteristics"]["token_efficiency_factor"] = "shorter_prompts_correlate_with_higher_efficiency"
                patterns["recommendations"].append("Consider trimming prompt to reduce token usage")

            # Compare quality patterns
            high_quality = sum(v.quality_score for v in high_eff) / len(high_eff)
            low_quality = sum(v.quality_score for v in low_eff) / len(low_eff)

            if high_quality > low_quality + 0.1:
                patterns["recommendations"].append("Focus on quality improvements for better efficiency")

            # Cost patterns
            high_cost = sum(v.total_costUSD for v in high_eff) / len(high_eff)
            low_cost = sum(v.total_costUSD for v in low_eff) / len(low_eff)

            if high_cost < low_cost * 0.8:
                patterns["common_characteristics"]["cost_efficiency_factor"] = "low_cost_is_critical_for_efficiency"
                patterns["recommendations"].append("Optimize for lower cost by reducing output length")

        # Add general recommendations
        if not patterns.get("recommendations"):
            patterns["recommendations"] = [
                "Test different prompt styles to find efficiency sweet spot",
                "Consider using numbering or bullet points for structured outputs",
                "Be explicit about desired output length",
            ]

        return patterns

    def calculate_efficiency_batch(
        self,
        results: List[Dict[str, Any]],
    ) -> EfficiencyRanking:
        """
        Calculate efficiency for multiple variants at once.

        Args:
            results: List of dicts with 'quality_metrics', 'response', 'variant_id', 'prompt_length'

        Returns:
            EfficiencyRanking with all variants scored and ranked
        """
        scores = []
        for result in results:
            score = self.calculate_efficiency(
                quality_metrics=result.get("quality_metrics"),
                response=result.get("response"),
                variant_id=result.get("variant_id", "unknown"),
                prompt_length=result.get("prompt_length", 0),
            )
            scores.append(score)

        return self.rank_variants(scores)


# Convenience function for quick use
def calculate_prompt_efficiency(
    quality_metrics: QualityMetrics,
    response: Optional[LLMResponse] = None,
    variant_id: str = "unknown",
    prompt_length: int = 0,
    weight_config: str = "balanced",
) -> EfficiencyScore:
    """
    Quick function to calculate prompt efficiency.

    Args:
        quality_metrics: QualityMetrics with evaluation results
        response: Optional LLMResponse with token usage
        variant_id: Variant identifier
        prompt_length: Length of prompt in characters
        weight_config: Weight configuration

    Returns:
        EfficiencyScore object
    """
    scorer = EfficiencyScorer(weight_config=weight_config)
    return scorer.calculate_efficiency(
        quality_metrics=quality_metrics,
        response=response,
        variant_id=variant_id,
        prompt_length=prompt_length,
    )


if __name__ == "__main__":
    # Test the efficiency scorer
    print("Testing EfficiencyScorer...\n")

    # Create mock metrics
    metrics = QualityMetrics(
        output_id="test_1",
        task_description="Test task",
    )
    metrics.add_metric(MetricResult(name="relevance", score=0.85))
    metrics.add_metric(MetricResult(name="completeness", score=0.75))
    metrics.add_metric(MetricResult(name="coherence", score=0.90))

    # Create mock response
    response = LLMResponse(
        text="Test output",
        usage=TokenUsage(input_tokens=50, output_tokens=100, total_tokens=150),
        model="gpt-4",
        input_costUSD=0.0015,
        output_costUSD=0.003,
        total_costUSD=0.0045,
        latency_ms=200.0,
    )

    # Test different weight configurations
    for config in ["balanced", "quality_first", "cost_first"]:
        print(f"=== Weight Config: {config} ===")
        if config == "quality_first":
            scorer = EfficiencyScorer(weight_config=config, quality_weight=0.8, token_weight=0.1, cost_weight=0.1)
        elif config == "cost_first":
            scorer = EfficiencyScorer(weight_config=config, quality_weight=0.3, token_weight=0.35, cost_weight=0.35)
        else:
            scorer = EfficiencyScorer(weight_config=config)

        score = scorer.calculate_efficiency(
            quality_metrics=metrics,
            response=response,
            variant_id="variant_1",
            prompt_length=80,
        )
        print(score.explanation)
        print()

    # Test ranking
    print("=== Testing Ranking ===")
    scorer = EfficiencyScorer()
    scores = [
        scorer.calculate_efficiency(metrics, response, "v1", 80),
        scorer.calculate_efficiency(metrics, response, "v2", 150),
        scorer.calculate_efficiency(metrics, response, "v3", 200),
    ]
    ranking = scorer.rank_variants(scores)
    print(f"Best variant: {ranking.best_variant.variant_id} (efficiency: {ranking.best_variant.efficiency_score:.3f})")
    print(f"Average efficiency: {ranking.average_efficiency:.3f}")
    print(f"Efficiency range: {ranking.efficiency_range:.3f}")

    # Test pattern extraction
    print("\n=== Testing Pattern Extraction ===")
    patterns = scorer.extract_patterns(ranking)
    print(f"Optimal prompt length: {patterns.get('common_characteristics', {}).get('optimal_prompt_length', 'N/A')}")
