#!/usr/bin/env python3
"""
Tests for the LLM API client module.
"""

import pytest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.api_client import (
    LLMClient,
    TokenUsage,
    LLMResponse,
    PromptVariant,
    MODEL_PRICING,
    test_simple_prompt,
    LITELLM_AVAILABLE,
)


class TestModelPricing:
    """Tests for model pricing."""

    def test_known_model_has_pricing(self):
        """Test that known models have pricing information."""
        assert "gpt-4" in MODEL_PRICING
        assert "claude-3-sonnet-20240229" in MODEL_PRICING

    def test_pricing_has_input_output(self):
        """Test that pricing dict has required keys."""
        pricing = MODEL_PRICING["gpt-4"]
        assert "input" in pricing
        assert "output" in pricing

    def test_unknown_model_default_pricing(self):
        """Test that unknown models get default pricing."""
        client = LLMClient()
        pricing = client.get_model_cost("unknown-model-123")
        assert pricing["input"] > 0
        assert pricing["output"] > 0


class TestTokenUsage:
    """Tests for TokenUsage dataclass."""

    def test_token_usage_initialization(self):
        """Test TokenUsage initialization."""
        usage = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150)
        assert usage.input_tokens == 100
        assert usage.output_tokens == 50
        assert usage.total_tokens == 150

    def test_token_usage_to_dict(self):
        """Test TokenUsage to_dict method."""
        usage = TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30)
        d = usage.to_dict()
        assert d == {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}


class TestLLMResponse:
    """Tests for LLMResponse dataclass."""

    def test_llm_response_initialization(self):
        """Test LLMResponse initialization."""
        usage = TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30)
        response = LLMResponse(
            text="Hello",
            usage=usage,
            model="gpt-4",
            input_costUSD=0.0003,
            output_costUSD=0.0006,
            total_costUSD=0.0009,
            latency_ms=150.0,
        )
        assert response.text == "Hello"
        assert response.model == "gpt-4"
        assert response.total_costUSD == 0.0009
        assert response.latency_ms == 150.0

    def test_llm_response_to_dict(self):
        """Test LLMResponse to_dict method."""
        usage = TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30)
        response = LLMResponse(
            text="Test",
            usage=usage,
            model="gpt-3.5-turbo",
        )
        d = response.to_dict()
        assert "text" in d
        assert "usage" in d
        assert "model" in d
        assert "cost" in d
        assert "latency_ms" in d


class TestPromptVariant:
    """Tests for PromptVariant dataclass."""

    def test_prompt_variant_initialization(self):
        """Test PromptVariant initialization."""
        variant = PromptVariant(
            prompt="Test prompt",
            method="synonym_replacement",
            temperature=1.0,
        )
        assert variant.prompt == "Test prompt"
        assert variant.method == "synonym_replacement"
        assert variant.temperature == 1.0
        assert variant.variant_id.startswith("variant_")

    def test_prompt_variant_uniqueness(self):
        """Test that variant IDs are unique."""
        v1 = PromptVariant(prompt="x", method="m1")
        v2 = PromptVariant(prompt="x", method="m2")
        assert v1.variant_id != v2.variant_id


class TestLLMClient:
    """Tests for LLMClient class."""

    def test_client_initialization(self):
        """Test LLMClient initialization with defaults."""
        client = LLMClient()
        assert client.default_model == "gpt-4"
        assert client.default_temperature == 1.0
        assert client.enable_retries is True
        assert client.max_retries == 3

    def test_client_initialization_with_custom_params(self):
        """Test LLMClient initialization with custom parameters."""
        client = LLMClient(
            default_model="claude-3-sonnet",
            temperature=0.7,
            enable_retries=False,
            max_retries=5,
        )
        assert client.default_model == "claude-3-sonnet"
        assert client.default_temperature == 0.7
        assert client.enable_retries is False
        assert client.max_retries == 5

    def test_get_model_cost_known(self):
        """Test get_model_cost for known models."""
        client = LLMClient()
        pricing = client.get_model_cost("gpt-4")
        assert pricing["input"] == 30.0
        assert pricing["output"] == 60.0

    def test_get_model_cost_unknown(self):
        """Test get_model_cost for unknown models."""
        client = LLMClient()
        pricing = client.get_model_cost("unknown-123")
        assert pricing["input"] > 0
        assert pricing["output"] > 0

    def test_calculate_token_costs(self):
        """Test calculate_token_costs method."""
        client = LLMClient()
        usage = TokenUsage(input_tokens=1000, output_tokens=500, total_tokens=1500)
        costs = client.calculate_token_costs("gpt-4", usage)

        # GPT-4: $30/1M input, $60/1M output
        # 1000 input tokens = $0.03
        # 500 output tokens = $0.03
        assert costs["input_costUSD"] == 0.03
        assert costs["output_costUSD"] == 0.03
        assert costs["total_costUSD"] == 0.06

    def test_calculate_token_costs_small(self):
        """Test calculate_token_costs for small token counts."""
        client = LLMClient()
        usage = TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30)
        costs = client.calculate_token_costs("gpt-3.5-turbo", usage)

        # GPT-3.5: $0.5/1M input, $1.5/1M output
        assert costs["input_costUSD"] > 0
        assert costs["output_costUSD"] > 0
        assert costs["total_costUSD"] > 0

    def test_statistics_initially_zero(self):
        """Test that statistics start at zero."""
        client = LLMClient()
        stats = client.get_statistics()
        assert stats["total_input_tokens"] == 0
        assert stats["total_output_tokens"] == 0
        assert stats["total_costUSD"] == 0.0
        assert stats["call_count"] == 0

    def test_reset_statistics(self):
        """Test reset_statistics method."""
        client = LLMClient()
        client.total_input_tokens = 1000
        client.total_output_tokens = 500
        client.total_costUSD = 0.01
        client.call_count = 5

        client.reset_statistics()

        stats = client.get_statistics()
        assert stats["total_input_tokens"] == 0
        assert stats["total_output_tokens"] == 0
        assert stats["total_costUSD"] == 0.0
        assert stats["call_count"] == 0

    def test_average_cost_per_call(self):
        """Test average cost calculation."""
        client = LLMClient()
        client.total_costUSD = 1.0
        client.call_count = 4
        stats = client.get_statistics()
        assert stats["average_cost_per_call"] == 0.25

    def test_detect_provider_openai_model_with_key(self, monkeypatch):
        """Test provider detection for OpenAI model with API key."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        client = LLMClient()
        provider = client._detect_provider("gpt-4")
        assert provider == "openai"

    def test_detect_provider_anthropic_model_with_key(self, monkeypatch):
        """Test provider detection for Anthropic model with API key."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "xak-test-key")
        client = LLMClient()
        provider = client._detect_provider("claude-3-sonnet")
        assert provider == "anthropic"

    def test_detect_provider_no_key_returns_none(self):
        """Test provider detection returns None when no key available."""
        client = LLMClient()
        assert client._detect_provider("gpt-4") is None
        assert client._detect_provider("claude-3-sonnet") is None

    def test_generate_variants(self):
        """Test prompt variant generation."""
        client = LLMClient()
        variants = client.generate_variants("Test prompt", count=5)

        assert len(variants) == 5
        for i, variant in enumerate(variants):
            assert variant.prompt == "Test prompt"
            assert variant.method == "temperature_sampling"
            # Temperature should be in range [0.7, 1.3]
            assert 0.7 <= variant.temperature <= 1.3

    def test_generate_variants_temperature_range(self):
        """Test variant generation with custom temperature range."""
        client = LLMClient()
        variants = client.generate_variants("Test", count=3, temperature_range=(0.5, 1.5))

        assert len(variants) == 3
        temps = [v.temperature for v in variants]
        assert min(temps) == 0.5
        assert max(temps) == 1.5


class TestLLMClientIntegration:
    """Integration tests for LLMClient (uses real API if keys available)."""

    def test_full_statistics_flow(self):
        """Test statistics accumulate correctly."""
        client = LLMClient()
        client.total_input_tokens = 100
        client.total_output_tokens = 50
        client.total_costUSD = 0.001

        stats = client.get_statistics()

        assert stats["total_input_tokens"] == 100
        assert stats["total_output_tokens"] == 50
        assert stats["total_costUSD"] == 0.001

    def test_test_simple_prompt_with_no_keys(self, capsys):
        """Test test_simple_prompt function when no API keys are available."""
        result = test_simple_prompt()
        # Should return mock response when no keys available
        assert result is not None
        assert result.text == "Hello! I'm a mock response demonstrating the API client structure."

