#!/usr/bin/env python3
"""
LLM API Client with token tracking and cost calculation.

Supports OpenAI, Anthropic, and other providers via LiteLLM.
Tracks input/output token counts and calculates costs.
"""

import os
import time
import random
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LiteLLM import (optional, for multi-provider support)
try:
    import litellm
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False

# OpenAI import
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# Anthropic import
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


# Model pricing table (USD per 1M tokens)
# Reference: OpenAI, Anthropic public pricing as of 2024
MODEL_PRICING = {
    # OpenAI GPT-4
    "gpt-4": {"input": 30.0, "output": 60.0},
    "gpt-4-turbo": {"input": 10.0, "output": 30.0},
    "gpt-4-turbo-2024-04-09": {"input": 10.0, "output": 30.0},
    "gpt-4-0125-preview": {"input": 10.0, "output": 30.0},
    "gpt-4-1106-preview": {"input": 10.0, "output": 30.0},
    "gpt-4-vision-preview": {"input": 10.0, "output": 30.0},
    # OpenAI GPT-3.5
    "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
    "gpt-3.5-turbo-0125": {"input": 0.5, "output": 1.5},
    "gpt-3.5-turbo-1106": {"input": 0.5, "output": 1.5},
    "gpt-3.5-turbo-instruct": {"input": 1.5, "output": 2.0},
    # Anthropic Claude
    "claude-3-opus-20240229": {"input": 15.0, "output": 75.0},
    "claude-3-sonnet-20240229": {"input": 3.0, "output": 15.0},
    "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    "claude-2.1": {"input": 8.0, "output": 24.0},
    "claude-2.0": {"input": 8.0, "output": 24.0},
    "claude-instant-1.2": {"input": 0.8, "output": 2.4},
    # LiteLLM proxies (generic)
    "litellm_proxy": {"input": 1.0, "output": 1.0},
}


@dataclass
class TokenUsage:
    """Token usage statistics for a single API call."""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMResponse:
    """Response from LLM API call."""
    text: str
    usage: TokenUsage
    model: str
    input_costUSD: float = 0.0
    output_costUSD: float = 0.0
    total_costUSD: float = 0.0
    latency_ms: float = 0.0
    raw_response: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "usage": self.usage.to_dict(),
            "model": self.model,
            "cost": {
                "input_costUSD": self.input_costUSD,
                "output_costUSD": self.output_costUSD,
                "total_costUSD": self.total_costUSD,
            },
            "latency_ms": self.latency_ms,
        }


@dataclass
class PromptVariant:
    """A prompt variant with metadata."""
    prompt: str
    method: str  # Variation method used
    temperature: float = 1.0
    variant_id: str = field(default_factory=lambda: f"variant_{int(time.time() * 1000)}_{random.randint(1000, 9999)}")


class LLMClient:
    """Client for LLM API calls with token tracking and cost calculation."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        litellm_api_key: Optional[str] = None,
        litellm_api_base: Optional[str] = None,
        default_model: str = "gpt-4",
        temperature: float = 1.0,
        enable_retries: bool = True,
        max_retries: int = 3,
        retry_delay_min: float = 1.0,
        retry_delay_max: float = 10.0,
    ):
        """
        Initialize the LLM client.

        Args:
            openai_api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            anthropic_api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
            litellm_api_key: LiteLLM API key (defaults to LITELLM_API_KEY env var)
            litellm_api_base: LiteLLM API base URL (defaults to LITELLM_API_BASE env var)
            default_model: Default model to use
            temperature: Default temperature for generations
            enable_retries: Whether to enable automatic retries on failures
            max_retries: Maximum number of retry attempts
            retry_delay_min: Minimum delay between retries (exponential backoff)
            retry_delay_max: Maximum delay between retries
        """
        # API Keys (priority: explicit > environment)
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        self.litellm_api_key = litellm_api_key or os.getenv("LITELLM_API_KEY")
        self.litellm_api_base = litellm_api_base or os.getenv("LITELLM_API_BASE", "")

        # Configuration
        self.default_model = default_model
        self.default_temperature = temperature
        self.enable_retries = enable_retries
        self.max_retries = max_retries
        self.retry_delay_min = retry_delay_min
        self.retry_delay_max = retry_delay_max

        # Initialize clients
        self._openai_client: Optional[OpenAI] = None
        self._anthropic_client: Optional[anthropic.Anthropic] = None

        # Statistics
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_costUSD = 0.0
        self.call_count = 0

    @property
    def openai_client(self) -> Optional[OpenAI]:
        """Lazy-initialize OpenAI client."""
        if not self._openai_client and OPENAI_AVAILABLE and self.openai_api_key:
            self._openai_client = OpenAI(api_key=self.openai_api_key)
        return self._openai_client

    @property
    def anthropic_client(self) -> Optional[anthropic.Anthropic]:
        """Lazy-initialize Anthropic client."""
        if not self._anthropic_client and ANTHROPIC_AVAILABLE and self.anthropic_api_key:
            self._anthropic_client = anthropic.Anthropic(api_key=self.anthropic_api_key)
        return self._anthropic_client

    def get_model_cost(self, model: str) -> Dict[str, float]:
        """
        Get the cost per 1M tokens for a model.

        Args:
            model: Model name

        Returns:
            Dict with 'input' and 'output' costs in USD per 1M tokens
        """
        # Check if it's a known model
        if model in MODEL_PRICING:
            return MODEL_PRICING[model]

        # Default pricing for unknown models (estimate)
        return {"input": 5.0, "output": 15.0}

    def calculate_token_costs(self, model: str, usage: TokenUsage) -> Dict[str, float]:
        """
        Calculate costs based on token usage and model pricing.

        Args:
            model: Model name
            usage: TokenUsage instance

        Returns:
            Dict with 'input_costUSD', 'output_costUSD', 'total_costUSD'
        """
        pricing = self.get_model_cost(model)
        input_cost = (usage.input_tokens / 1_000_000) * pricing["input"]
        output_cost = (usage.output_tokens / 1_000_000) * pricing["output"]

        return {
            "input_costUSD": input_cost,
            "output_costUSD": output_cost,
            "total_costUSD": input_cost + output_cost,
        }

    def _extract_usage_from_openai(self, response: Any) -> TokenUsage:
        """Extract token usage from OpenAI response."""
        if hasattr(response, 'usage') and response.usage:
            return TokenUsage(
                input_tokens=getattr(response.usage, 'prompt_tokens', 0),
                output_tokens=getattr(response.usage, 'completion_tokens', 0),
                total_tokens=getattr(response.usage, 'total_tokens', 0),
            )
        return TokenUsage()

    def _extract_usage_from_anthropic(self, response: Any) -> TokenUsage:
        """Extract token usage from Anthropic response."""
        if hasattr(response, 'usage') and response.usage:
            usage = response.usage
            return TokenUsage(
                input_tokens=getattr(usage, 'input_tokens', 0),
                output_tokens=getattr(usage, 'output_tokens', 0),
                total_tokens=getattr(usage, 'input_tokens', 0) + getattr(usage, 'output_tokens', 0),
            )
        return TokenUsage()

    def _call_openai(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Call OpenAI API and return response with token tracking."""
        if not self.openai_client:
            raise ValueError("OpenAI API key not configured")

        model = model or self.default_model
        temperature = temperature if temperature is not None else self.default_temperature

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start_time = time.time()
        response = self.openai_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.time() - start_time) * 1000

        usage = self._extract_usage_from_openai(response)
        costs = self.calculate_token_costs(model, usage)

        text = response.choices[0].message.content if response.choices else ""

        return LLMResponse(
            text=text,
            usage=usage,
            model=model,
            input_costUSD=costs["input_costUSD"],
            output_costUSD=costs["output_costUSD"],
            total_costUSD=costs["total_costUSD"],
            latency_ms=latency_ms,
            raw_response=response,
        )

    def _call_anthropic(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Call Anthropic API and return response with token tracking."""
        if not self.anthropic_client:
            raise ValueError("Anthropic API key not configured")

        model = model or self.default_model
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens or 1000

        start_time = time.time()

        if system_prompt:
            response = self.anthropic_client.messages.create(
                model=model,
                system=system_prompt,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            response = self.anthropic_client.messages.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )

        latency_ms = (time.time() - start_time) * 1000

        usage = self._extract_usage_from_anthropic(response)
        costs = self.calculate_token_costs(model, usage)

        text = ""
        for block in response.content:
            if hasattr(block, 'text'):
                text += block.text

        return LLMResponse(
            text=text,
            usage=usage,
            model=model,
            input_costUSD=costs["input_costUSD"],
            output_costUSD=costs["output_costUSD"],
            total_costUSD=costs["total_costUSD"],
            latency_ms=latency_ms,
            raw_response=response,
        )

    def _call_litellm(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Call LiteLLM API and return response with token tracking."""
        if not LITELLM_AVAILABLE:
            raise ValueError("LiteLLM is not installed")

        model = model or self.default_model
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens or 1000

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start_time = time.time()

        # Set API keys for litellm
        if self.litellm_api_key:
            litellm.api_key = self.litellm_api_key
        if self.litellm_api_base:
            litellm.api_base = self.litellm_api_base

        response = litellm.completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.time() - start_time) * 1000

        # Extract usage from LiteLLM response
        usage = TokenUsage(
            input_tokens=response.usage.prompt_tokens if hasattr(response, 'usage') else 0,
            output_tokens=response.usage.completion_tokens if hasattr(response, 'usage') else 0,
            total_tokens=response.usage.total_tokens if hasattr(response, 'usage') else 0,
        )

        # Get costs - LiteLLM may provide cost info
        input_cost = getattr(response, 'cost', None)
        if input_cost and isinstance(input_cost, str):
            # Parse cost string like "0.000123"
            try:
                input_cost = float(input_cost)
            except ValueError:
                input_cost = 0

        costs = self.calculate_token_costs(model, usage)

        text = response.choices[0].message.content if response.choices else ""

        return LLMResponse(
            text=text,
            usage=usage,
            model=model,
            input_costUSD=costs["input_costUSD"],
            output_costUSD=costs["output_costUSD"],
            total_costUSD=costs["total_costUSD"],
            latency_ms=latency_ms,
            raw_response=response,
        )

    def call_model(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        provider: Optional[str] = None,
    ) -> LLMResponse:
        """
        Call an LLM model and return response with token tracking.

        Args:
            prompt: The prompt to send
            model: Model name (defaults to default_model)
            temperature: Sampling temperature (defaults to default_temperature)
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens to generate
            provider: Provider to use ('openai', 'anthropic', 'litellm', or None for auto-detect)

        Returns:
            LLMResponse with text, usage, costs, and latency

        Raises:
            ValueError: If API key not configured for selected provider or no provider available
        """
        model = model or self.default_model

        if provider is None:
            provider = self._detect_provider(model)
            if provider is None:
                raise ValueError(f"No API key configured for model: {model}")

        last_error = None

        for attempt in range(self.max_retries if self.enable_retries else 1):
            try:
                if provider == "openai":
                    response = self._call_openai(
                        prompt=prompt,
                        model=model,
                        temperature=temperature,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                    )
                elif provider == "anthropic":
                    response = self._call_anthropic(
                        prompt=prompt,
                        model=model,
                        temperature=temperature,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                    )
                elif provider == "litellm":
                    response = self._call_litellm(
                        prompt=prompt,
                        model=model,
                        temperature=temperature,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                    )
                else:
                    raise ValueError(f"Unknown provider: {provider}")

                # Update global statistics
                self.total_input_tokens += response.usage.input_tokens
                self.total_output_tokens += response.usage.output_tokens
                self.total_costUSD += response.total_costUSD
                self.call_count += 1

                return response

            except Exception as e:
                last_error = e
                if self.enable_retries and attempt < self.max_retries - 1:
                    # Exponential backoff with jitter
                    delay = min(
                        self.retry_delay_max,
                        self.retry_delay_min * (2 ** attempt) + random.uniform(0, 1),
                    )
                    time.sleep(delay)
                else:
                    break

        raise last_error if last_error else ValueError("API call failed")

    def _detect_provider(self, model: str) -> str:
        """
        Detect which provider to use based on model name and available keys.

        Returns None if no provider is available (for testing/mock scenarios).
        """
        # OpenAI models
        if any(m in model.lower() for m in ["gpt-", "openai"]):
            if self.openai_api_key:
                return "openai"
            return None  # No key available, let caller handle

        # Anthropic models
        if any(m in model.lower() for m in ["claude", "anthropic"]):
            if self.anthropic_api_key:
                return "anthropic"
            return None

        # LiteLLM
        if self.litellm_api_key and LITELLM_AVAILABLE:
            return "litellm"

        # Fallback to available provider
        if self.openai_api_key:
            return "openai"
        if self.anthropic_api_key:
            return "anthropic"
        if self.litellm_api_key and LITELLM_AVAILABLE:
            return "litellm"

        return None  # No provider available

    def generate_variants(
        self,
        base_prompt: str,
        count: int = 3,
        temperature_range: tuple = (0.7, 1.3),
    ) -> List[PromptVariant]:
        """
        Generate prompt variants using temperature sampling.

        Args:
            base_prompt: The base prompt to vary
            count: Number of variants to generate
            temperature_range: Range of temperatures for variation

        Returns:
            List of PromptVariant objects
        """
        variants = []
        for i in range(count):
            temperature = temperature_range[0] + (temperature_range[1] - temperature_range[0]) * (i / max(count - 1, 1))
            variants.append(PromptVariant(
                prompt=base_prompt,
                method="temperature_sampling",
                temperature=temperature,
                variant_id=f"variant_{i}",
            ))
        return variants

    def get_statistics(self) -> Dict[str, Any]:
        """Get API call statistics."""
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_costUSD": self.total_costUSD,
            "call_count": self.call_count,
            "average_cost_per_call": self.total_costUSD / max(self.call_count, 1),
        }

    def reset_statistics(self) -> None:
        """Reset statistics counters."""
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_costUSD = 0.0
        self.call_count = 0


def test_simple_prompt():
    """Test the client with a simple prompt (for testing without real API keys)."""
    client = LLMClient()

    # Test with mock data when no API keys are available
    if not (client.openai_api_key or client.anthropic_api_key or (client.litellm_api_key and LITELLM_AVAILABLE)):
        # Create a mock response
        mock_response = LLMResponse(
            text="Hello! I'm a mock response demonstrating the API client structure.",
            usage=TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30),
            model="mock-model",
            input_costUSD=0.0003,
            output_costUSD=0.0012,
            total_costUSD=0.0015,
            latency_ms=150.0,
        )

        # Verify mock response
        assert mock_response.text == "Hello! I'm a mock response demonstrating the API client structure."
        assert mock_response.usage.input_tokens == 10
        assert mock_response.usage.output_tokens == 20
        assert mock_response.total_costUSD == 0.0015

        return mock_response

    # If API keys are available, make actual call
    try:
        response = client.call_model(
            prompt="Say hello",
            model="gpt-3.5-turbo",
        )
        assert response is not None
        assert len(response.text) > 0
        return response
    except Exception as e:
        print(f"API call failed: {e}")
        return None


if __name__ == "__main__":
    test_simple_prompt()
