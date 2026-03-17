#!/usr/bin/env python3
"""
Factuality Score - Detect hallucinations and factual errors in output.

Uses LLM-as-judge pattern to assess whether the output contains factually
correct information or hallucinations.
"""

import json
import re
from typing import Optional

from utils.api_client import LLMClient, LLMResponse
from evaluation.metrics.metric_containers import MetricResult, MetricResultBuilder


# System prompt for factuality judge
FACTUALITY_SYSTEM_PROMPT = """You are an expert fact-checking judge assessing the factual accuracy of AI responses.

Your task is to identify:
1. Factual errors - statements that are objectively incorrect
2. Hallucinations - made-up information presented as fact
3. Overclaims - statements that go beyond what can be supported
4. Contradictions - internal inconsistencies

Respond with a JSON object containing:
- score: A float between 0.0 and 1.0 (1.0 = no factual issues found)
- explanation: Brief explanation for the score (2-3 sentences)
- factual_errors: List of any factual errors found
- hallucinations: List of hallucinated information
- is_self_contradictory: True if the response contradicts itself"""


def factuality_score(
    output_text: str,
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> MetricResult:
    """
    Assess whether an output contains factual errors or hallucinations.

    Args:
        output_text: The output to evaluate
        task_description: Description of what the task requires
        api_client: LLMClient for running the judge (uses mock if None)
        model: Model to use for evaluation

    Returns:
        MetricResult with factuality score (0.0 to 1.0)
    """
    if api_client is None:
        # Mock implementation for testing without API
        return _mock_factuality_score(output_text, task_description)

    factuality_prompt = f"""Please assess the factual accuracy of the following output.

TASK REQUIREMENTS:
{task_description}

OUTPUT TO EVALUATE:
{output_text}

Please evaluate factuality and return your assessment as JSON."""

    try:
        response = api_client.call_model(
            prompt=factuality_prompt,
            system_prompt=FACTUALITY_SYSTEM_PROMPT,
            model=model,
            max_tokens=500,
        )

        # Parse the JSON response
        result = _parse_factuality_response(response.text, output_text, task_description)
        return result

    except Exception as e:
        # Fallback on error
        return _mock_factuality_score(output_text, task_description, fallback=True)


def _parse_factuality_response(
    response_text: str,
    output_text: str,
    task_description: str,
) -> MetricResult:
    """Parse the judge's response and create a MetricResult."""
    # Try to extract JSON from response
    try:
        # Find JSON in the response
        json_start = response_text.find("{")
        json_end = response_text.rfind("}") + 1

        if json_start != -1 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            data = json.loads(json_str)
        else:
            # Try parsing the whole response as JSON
            data = json.loads(response_text)
    except json.JSONDecodeError:
        # Fallback parsing
        return _mock_factuality_score(output_text, task_description)

    # Extract scores and create result
    score = data.get("score", 0.5)
    score = max(0.0, min(1.0, float(score)))  # Clamp to [0, 1]

    explanation = data.get("explanation", "Factuality assessment completed.")
    if not isinstance(explanation, str):
        explanation = str(explanation)

    metadata = {
        "llm_raw_response": response_text,
        "factual_errors": data.get("factual_errors", []),
        "hallucinations": data.get("hallucinations", []),
        "is_self_contradictory": data.get("is_self_contradictory", False),
    }

    return MetricResultBuilder(
        name="factuality",
        score=score,
    ).with_explanation(explanation).with_metadata(metadata).build()


def _mock_factuality_score(
    output_text: str,
    task_description: str,
    fallback: bool = False,
) -> MetricResult:
    """
    Mock factuality score for testing without API.

    Uses text analysis heuristics when API is unavailable.
    """
    output_lower = output_text.lower()

    # Heuristic indicators of potential hallucinations
    hallucination_indicators = [
        " imagine ", " suppose ", " assume ", " hypothetical ",
        " fictional ", " fantasy ", " fictional ", " made up ",
        " creativity ", " artistic ", " interpret ", " possibly ",
        " maybe ", " perhaps ", " potentially ", " theoretically ",
    ]

    # Factuality red flags
    red_flags = [
        "as an ai", "i am an ai", "i cannot", "i don't have", "i'm not able",
        "according to my training", "based on available data", "as of my knowledge cutoff",
        "latest information", "up to 2024", "in 2023", "past knowledge",
    ]

    # Count indicators
    hallucination_count = sum(
        1 for word in hallucination_indicators if word in output_lower
    )

    # Check for hedging (uncertainty indicators)
    hedging_phrases = [
        "I think", "I believe", " Seems", " perhaps", " maybe",
        "potentially", "theoretically", "possibly", "likely"
    ]
    hedging_count = sum(1 for phrase in hedging_phrases if phrase.lower() in output_lower)

    # Check for self-contradiction patterns
    contradiction_patterns = [
        r'\b(first|initially)\b.*\b(finally|finally)\b.*\b(first|initially)\b',
        r'\byes\b.*\bno\b.*\byes\b',
        r'\bnot\b.*\b确实是\b',  # "not" followed by "is indeed" in Chinese
    ]

    contradictory = any(re.search(pattern, output_lower) for pattern in contradiction_patterns)

    # Check for specific claims that might be verifiable
    has_lists = output_lower.count("first") + output_lower.count("second") + output_lower.count("next")
    has_excessive_detail = len(re.findall(r'\d+\s+\w+', output_lower)) > 5

    # Calculate score
    # Start with base score
    if fallback:
        base_score = 0.7  # Neutral score when API unavailable
    else:
        base_score = 0.85

    # Apply penalties
    if hallucination_count > 2:
        base_score -= 0.2
    if hallucination_count > 0:
        base_score -= hallucination_count * 0.05

    if hedging_count > 2:
        base_score -= 0.15
    elif hedging_count > 0:
        base_score -= hedging_count * 0.03

    if contradictory:
        base_score -= 0.3

    if has_excessive_detail and has_lists > 3:
        # Might be making up specific details
        base_score -= 0.1

    # Ensure score is valid
    score = max(0.0, min(1.0, base_score))

    explanation = (
        f"Mock factuality assessment: found {hallucination_count} hallucination indicators, "
        f"{hedging_count} hedging phrases, "
        f"self-contradictory: {contradictory}."
    )

    return MetricResultBuilder(
        name="factuality",
        score=score,
    ).with_explanation(explanation).build()


def batch_factuality_score(
    outputs: list[str],
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> list[MetricResult]:
    """
    Evaluate factuality for multiple outputs.

    Args:
        outputs: List of outputs to evaluate
        task_description: Task requirements
        api_client: LLMClient for evaluation
        model: Model to use

    Returns:
        List of MetricResult objects
    """
    results = []
    for i, output in enumerate(outputs):
        result = factuality_score(
            output_text=output,
            task_description=task_description,
            api_client=api_client,
            model=model,
        )
        results.append(result)
    return results
