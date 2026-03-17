#!/usr/bin/env python3
"""
Coherence Score - Evaluate logical flow and consistency of output.

Uses LLM-as-judge pattern to assess how well-structured and coherent the output is.
"""

import json
import re
from typing import Optional

from utils.api_client import LLMClient, LLMResponse
from evaluation.metrics.metric_containers import MetricResult, MetricResultBuilder


# System prompt for coherence judge
COHERENCE_SYSTEM_PROMPT = """You are an expert judge assessing the coherence of AI responses.
Your task is to determine how well-structured, logical, and coherent the output is.

Evaluate:
1. Logical flow - does the output follow a clear progression?
2. Structural organization - is it well-paragraphed and organized?
3. Consistency - are there contradictions or confusing shifts?
4. Clarity - is the meaning clear and unambiguous?

Respond with a JSON object containing:
- score: A float between 0.0 and 1.0
- explanation: Brief explanation for the score (2-3 sentences)
- structural_issues: List of issues found (e.g., 'missing transitions', 'jumping topics')
- has_fragments: True if the response has incomplete sentences or fragments"""


def coherence_score(
    output_text: str,
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> MetricResult:
    """
    Assess how coherent an output is - its logical flow and structure.

    Args:
        output_text: The output to evaluate
        task_description: Description of what the task requires
        api_client: LLMClient for running the judge (uses mock if None)
        model: Model to use for evaluation

    Returns:
        MetricResult with coherence score (0.0 to 1.0)
    """
    if api_client is None:
        # Mock implementation for testing without API
        return _mock_coherence_score(output_text, task_description)

    coherence_prompt = f"""Please assess the coherence and structure of the following output.

TASK REQUIREMENTS:
{task_description}

OUTPUT TO EVALUATE:
{output_text}

Please evaluate coherence and return your assessment as JSON."""

    try:
        response = api_client.call_model(
            prompt=coherence_prompt,
            system_prompt=COHERENCE_SYSTEM_PROMPT,
            model=model,
            max_tokens=500,
        )

        # Parse the JSON response
        result = _parse_coherence_response(response.text, output_text, task_description)
        return result

    except Exception as e:
        # Fallback on error
        return _mock_coherence_score(output_text, task_description, fallback=True)


def _parse_coherence_response(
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
        return _mock_coherence_score(output_text, task_description)

    # Extract scores and create result
    score = data.get("score", 0.5)
    score = max(0.0, min(1.0, float(score)))  # Clamp to [0, 1]

    explanation = data.get("explanation", "Coherence assessment completed.")
    if not isinstance(explanation, str):
        explanation = str(explanation)

    metadata = {
        "llm_raw_response": response_text,
        "structural_issues": data.get("structural_issues", []),
        "has_fragments": data.get("has_fragments", False),
    }

    return MetricResultBuilder(
        name="coherence",
        score=score,
    ).with_explanation(explanation).with_metadata(metadata).build()


def _mock_coherence_score(
    output_text: str,
    task_description: str,
    fallback: bool = False,
) -> MetricResult:
    """
    Mock coherence score for testing without API.

    Uses text analysis heuristics when API is unavailable.
    """
    # Analyze text structure
    sentences = re.split(r'[.!?]+', output_text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Calculate average sentence length
    if sentences:
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
    else:
        avg_sentence_length = 0

    # Count paragraphs (by newlines)
    paragraphs = [p.strip() for p in output_text.split('\n\n') if p.strip()]
    num_paragraphs = len(paragraphs)

    # Analyze for coherence indicators
    transition_words = [
        'first', 'second', 'third', 'next', 'finally', 'therefore', 'thus',
        'however', 'moreover', 'furthermore', 'additionally', 'specifically',
        'for example', 'for instance', 'in contrast', 'on the other hand',
        'meanwhile', 'subsequently', 'consequently', 'as a result',
        'in summary', 'to conclude', 'overall'
    ]

    output_lower = output_text.lower()
    transition_count = sum(
        1 for word in transition_words if word in output_lower
    )

    # Calculate coherence score components
    transition_bonus = min(transition_count * 0.05, 0.15)  # Max 15% bonus for transitions

    # Paragraph count scoring
    if num_paragraphs == 0:
        paragraph_score = 0.3
    elif num_paragraphs == 1:
        paragraph_score = 0.6  # Single paragraph is okay but not ideal
    elif num_paragraphs <= 3:
        paragraph_score = 0.85  # Well-structured
    else:
        paragraph_score = 0.95

    # Sentence length scoring (optimal: 15-30 words)
    if avg_sentence_length < 5:
        sentence_score = 0.5  # Too short, fragmented
    elif avg_sentence_length <= 30:
        sentence_score = 0.9  # Optimal range
    elif avg_sentence_length <= 45:
        sentence_score = 0.75  # A bit long but acceptable
    else:
        sentence_score = 0.5  # Too long, may be convoluted

    # Calculate combined score
    base_score = (
        0.3 * transition_bonus +
        0.35 * paragraph_score +
        0.35 * sentence_score
    )

    # Fallback handling
    if fallback:
        base_score = max(base_score, 0.55)

    # Clamp to valid range
    score = max(0.0, min(1.0, base_score))

    explanation = (
        f"Mock coherence assessment: {num_paragraphs} paragraph(s), "
        f"avg sentence length {avg_sentence_length:.1f} words, "
        f"{transition_count} transition words found."
    )

    return MetricResultBuilder(
        name="coherence",
        score=score,
    ).with_explanation(explanation).build()


def batch_coherence_score(
    outputs: list[str],
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> list[MetricResult]:
    """
    Evaluate coherence for multiple outputs.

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
        result = coherence_score(
            output_text=output,
            task_description=task_description,
            api_client=api_client,
            model=model,
        )
        results.append(result)
    return results
