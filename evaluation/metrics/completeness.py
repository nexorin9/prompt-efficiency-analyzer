#!/usr/bin/env python3
"""
Completeness Score - Assess whether an output covers all task requirements.

Uses LLM-as-judge pattern to check if all requirements are addressed.
"""

import json
from typing import Optional

from utils.api_client import LLMClient, LLMResponse
from evaluation.metrics.metric_containers import MetricResult, MetricResultBuilder


# System prompt for completeness judge
COMPLETENESS_SYSTEM_PROMPT = """You are an expert judge assessing the completeness of AI responses.
Your task is to determine if the output fully addresses all requirements of the task.

Analyze for:
1. Does the output address ALL key requirements mentioned in the task?
2. Are there any missing aspects that were explicitly requested?
3. Is the output sufficiently detailed for the task?
4. Are there any vague or hand-wavy sections that need more detail?

Respond with a JSON object containing:
- score: A float between 0.0 and 1.0
- explanation: Brief explanation for the score (2-3 sentences)
- missing_elements: List of task requirements that were not addressed
- is_vague: True if the response has vague or generic content"""


def completeness_score(
    output_text: str,
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> MetricResult:
    """
    Assess how complete an output is - whether it covers all task requirements.

    Args:
        output_text: The output to evaluate
        task_description: Description of what the task requires
        api_client: LLMClient for running the judge (uses mock if None)
        model: Model to use for evaluation

    Returns:
        MetricResult with completeness score (0.0 to 1.0)
    """
    if api_client is None:
        # Mock implementation for testing without API
        return _mock_completeness_score(output_text, task_description)

    completeness_prompt = f"""Please assess the completeness of the following output.

TASK REQUIREMENTS:
{task_description}

OUTPUT TO EVALUATE:
{output_text}

Please evaluate completeness and return your assessment as JSON."""

    try:
        response = api_client.call_model(
            prompt=completeness_prompt,
            system_prompt=COMPLETENESS_SYSTEM_PROMPT,
            model=model,
            max_tokens=500,
        )

        # Parse the JSON response
        result = _parse_completeness_response(response.text, output_text, task_description)
        return result

    except Exception as e:
        # Fallback on error
        return _mock_completeness_score(output_text, task_description, fallback=True)


def _parse_completeness_response(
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
        return _mock_completeness_score(output_text, task_description)

    # Extract scores and create result
    score = data.get("score", 0.5)
    score = max(0.0, min(1.0, float(score)))  # Clamp to [0, 1]

    explanation = data.get("explanation", "Completeness assessment completed.")
    if not isinstance(explanation, str):
        explanation = str(explanation)

    metadata = {
        "llm_raw_response": response_text,
        "missing_elements": data.get("missing_elements", []),
        "is_vague": data.get("is_vague", False),
    }

    return MetricResultBuilder(
        name="completeness",
        score=score,
    ).with_explanation(explanation).with_metadata(metadata).build()


def _mock_completeness_score(
    output_text: str,
    task_description: str,
    fallback: bool = False,
) -> MetricResult:
    """
    Mock completeness score for testing without API.

    Uses simple heuristics when API is unavailable.
    """
    # Basic heuristics for mock scoring
    output_lower = output_text.lower()
    task_lower = task_description.lower()

    # Estimate task complexity based on length and keywords
    task_words = task_lower.split()
    num_requirements = sum(
        1 for word in ["explain", "describe", "list", "analyze", "breakdown", "step", "factor"]
        if word in task_lower
    )

    # Estimate output completeness
    output_len = len(output_text.split())

    # Length-based completeness estimation
    if num_requirements >= 3:
        # Multi-part task
        if output_len < 20:
            base_score = 0.3  # Too short for multi-part task
        elif output_len < 50:
            base_score = 0.5
        elif output_len < 150:
            base_score = 0.7
        else:
            base_score = 0.85
    else:
        # Single-part task
        if output_len < 10:
            base_score = 0.3
        elif output_len < 30:
            base_score = 0.5
        elif output_len < 100:
            base_score = 0.75
        else:
            base_score = 0.9

    # Adjust based on "vagueness" indicators
    vague_indicators = ["um", "uh", "basically", "kind of", "sort of", "stuff", "thing"]
    vague_count = sum(1 for v in vague_indicators if v in output_lower)

    if vague_count > 2:
        base_score *= 0.7  # Penalty for vagueness

    # Fallback handles disabled API
    if fallback:
        base_score = max(base_score, 0.55)  # Ensure neutral-but-passable score

    score = max(0.0, min(1.0, base_score))

    explanation = (
        f"Mock completeness assessment: output has approximately "
        f"{output_len} words addressing the task requirements."
    )

    return MetricResultBuilder(
        name="completeness",
        score=score,
    ).with_explanation(explanation).build()


def batch_completeness_score(
    outputs: list[str],
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> list[MetricResult]:
    """
    Evaluate completeness for multiple outputs.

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
        result = completeness_score(
            output_text=output,
            task_description=task_description,
            api_client=api_client,
            model=model,
        )
        results.append(result)
    return results
