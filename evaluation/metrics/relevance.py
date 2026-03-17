#!/usr/bin/env python3
"""
Relevance Score - Measure how relevant an output is to the task requirements.

Uses LLM-as-judge pattern with deterministic prompts to assess relevance.
"""

import json
from typing import Optional

from utils.api_client import LLMClient, LLMResponse
from evaluation.metrics.metric_containers import MetricResult, MetricResultBuilder


# System prompt for relevance judge
RELEVANCE_SYSTEM_PROMPT = """You are an expert judge assessing the relevance of AI responses.
Your task is to determine how well the output addresses the given task requirements.

Pay close attention to:
1. Does the output address the core requirements of the task?
2. Is the content on-topic and focused?
3. Are there significant off-topic sections?
4. Does the output provide useful information for the task?

Respond with a JSON object containing:
- score: A float between 0.0 and 1.0
- explanation: Brief explanation for the score (2-3 sentences)
- is_distracted: True if the response veers off-topic multiple times
- missing_key_points: List of key requirements that were not addressed"""


def relevance_score(
    output_text: str,
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> MetricResult:
    """
    Assess how relevant an output is to the task requirements.

    Args:
        output_text: The output to evaluate
        task_description: Description of what the task requires
        api_client: LLMClient for running the judge (uses mock if None)
        model: Model to use for evaluation

    Returns:
        MetricResult with relevance score (0.0 to 1.0)
    """
    if api_client is None:
        # Mock implementation for testing without API
        return _mock_relevance_score(output_text, task_description)

    relevance_prompt = f"""Please assess the relevance of the following output to the given task.

TASK REQUIREMENTS:
{task_description}

OUTPUT TO EVALUATE:
{output_text}

Please evaluate relevance and return your assessment as JSON."""

    try:
        response = api_client.call_model(
            prompt=relevance_prompt,
            system_prompt=RELEVANCE_SYSTEM_PROMPT,
            model=model,
            max_tokens=500,
        )

        # Parse the JSON response
        result = _parse_relevance_response(response.text, output_text, task_description)
        return result

    except Exception as e:
        # Fallback on error
        return _mock_relevance_score(output_text, task_description, fallback=True)


def _parse_relevance_response(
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
        return _mock_relevance_score(output_text, task_description)

    # Extract scores and create result
    score = data.get("score", 0.5)
    score = max(0.0, min(1.0, float(score)))  # Clamp to [0, 1]

    explanation = data.get("explanation", "Relevance assessment completed.")
    if not isinstance(explanation, str):
        explanation = str(explanation)

    metadata = {
        "llm_raw_response": response_text,
        "is_distracted": data.get("is_distracted", False),
        "missing_key_points": data.get("missing_key_points", []),
    }

    return MetricResultBuilder(
        name="relevance",
        score=score,
    ).with_explanation(explanation).with_metadata(metadata).build()


def _mock_relevance_score(
    output_text: str,
    task_description: str,
    fallback: bool = False,
) -> MetricResult:
    """
    Mock relevance score for testing without API.

    Uses simple heuristics when API is unavailable.
    """
    # Basic heuristics for mock scoring
    output_lower = output_text.lower()
    task_lower = task_description.lower()

    # Key words in task
    task_keywords = set(task_lower.split()) - {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for"
    }

    # Count keyword matches
    output_words = set(output_lower.split())
    if task_keywords:
        match_ratio = len(output_words & task_keywords) / len(task_keywords)
    else:
        match_ratio = 0.5

    # Length-based adjustments
    output_len = len(output_text.split())
    if output_len < 5:
        length_factor = 0.3  # Too short
    elif output_len < 15:
        length_factor = 0.7  # Somewhat short
    elif output_len > 500:
        length_factor = 0.9  # Very long, maybe off-topic
    else:
        length_factor = 1.0

    # Calculate base score
    if fallback:
        # When API truly unavailable, use neutral score
        base_score = 0.65
    else:
        base_score = 0.5 + 0.4 * match_ratio * length_factor

    # Clamping
    score = max(0.0, min(1.0, base_score))

    explanation = (
        f"Mock relevance assessment: output addresses approximately "
        f"{int(match_ratio * 100)}% of task requirements."
    )

    return MetricResultBuilder(
        name="relevance",
        score=score,
    ).with_explanation(explanation).build()


def batch_relevance_score(
    outputs: list[str],
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> list[MetricResult]:
    """
    Evaluate relevance for multiple outputs.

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
        result = relevance_score(
            output_text=output,
            task_description=task_description,
            api_client=api_client,
            model=model,
        )
        results.append(result)
    return results
