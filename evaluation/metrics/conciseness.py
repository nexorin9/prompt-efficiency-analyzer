#!/usr/bin/env python3
"""
Conciseness Score - Measure output verbosity and efficiency.

Assesses how concise an output is relative to its content and task requirements.
"""

import json
import re
from typing import Optional

from utils.api_client import LLMClient, LLMResponse
from evaluation.metrics.metric_containers import MetricResult, MetricResultBuilder


# System prompt for conciseness judge
CONCISENESS_SYSTEM_PROMPT = """You are an expert judge assessing the conciseness and efficiency of AI responses.

Your task is to evaluate:
1. Verbosity - does the output use more words than needed?
2. Redundancy - does it repeat information unnecessarily?
3. Directness - does it get to the point quickly?
4. Information density - how much useful information per word?

Respond with a JSON object containing:
- score: A float between 0.0 and 1.0 (1.0 = perfectly concise)
- explanation: Brief explanation for the score (2-3 sentences)
- redundancy_count: Number of redundant phrases found
- verbosity_rating: "concise", "moderate", or "verbose"
- word_to_info_ratio: Estimation of words per unit of information"""


def conciseness_score(
    output_text: str,
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> MetricResult:
    """
    Assess how concise an output is relative to its content.

    Args:
        output_text: The output to evaluate
        task_description: Description of what the task requires
        api_client: LLMClient for running the judge (uses mock if None)
        model: Model to use for evaluation

    Returns:
        MetricResult with conciseness score (0.0 to 1.0)
    """
    if api_client is None:
        # Mock implementation for testing without API
        return _mock_conciseness_score(output_text, task_description)

    conciseness_prompt = f"""Please assess the conciseness of the following output.

TASK REQUIREMENTS:
{task_description}

OUTPUT TO EVALUATE:
{output_text}

Please evaluate conciseness and return your assessment as JSON."""

    try:
        response = api_client.call_model(
            prompt=conciseness_prompt,
            system_prompt=CONCISENESS_SYSTEM_PROMPT,
            model=model,
            max_tokens=500,
        )

        # Parse the JSON response
        result = _parse_conciseness_response(response.text, output_text, task_description)
        return result

    except Exception as e:
        # Fallback on error
        return _mock_conciseness_score(output_text, task_description, fallback=True)


def _parse_conciseness_response(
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
        return _mock_conciseness_score(output_text, task_description)

    # Extract scores and create result
    score = data.get("score", 0.5)
    score = max(0.0, min(1.0, float(score)))  # Clamp to [0, 1]

    explanation = data.get("explanation", "Conciseness assessment completed.")
    if not isinstance(explanation, str):
        explanation = str(explanation)

    metadata = {
        "llm_raw_response": response_text,
        "redundancy_count": data.get("redundancy_count", 0),
        "verbosity_rating": data.get("verbosity_rating", "moderate"),
        "word_to_info_ratio": data.get("word_to_info_ratio", 0),
    }

    return MetricResultBuilder(
        name="conciseness",
        score=score,
    ).with_explanation(explanation).with_metadata(metadata).build()


def _mock_conciseness_score(
    output_text: str,
    task_description: str,
    fallback: bool = False,
) -> MetricResult:
    """
    Mock conciseness score for testing without API.

    Uses text analysis heuristics when API is unavailable.
    """
    # Calculate word counts
    words = output_text.split()
    num_words = len(words)

    # Count sentences
    sentences = re.split(r'[.!?]+', output_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    num_sentences = len(sentences)

    # Calculate average sentence length
    if num_sentences > 0:
        avg_sentence_length = num_words / num_sentences
    else:
        avg_sentence_length = 0

    #特征词（表达搭桥词、冗余表达）
    filler_words = [
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "must", "shall", "can", "need",
        "dare", "ought", "used", "int", "c", "v", "u", "yr", "qty", "ext",
        "however", "therefore", "thus", "moreover", "furthermore", "additionally",
        "specifically", "generally", "basically", "literally", "really",
        "actually", "quite", "relatively", "fairly", "somewhat", "rather",
        "certainly", "undoubtedly", "clearly", "obviously", "truly",
        "completely", "entirely", "absolutely", "totally", "utterly",
        "sort of", "kind of", "type of", "bit of", "a bit", "kinda", "sorta",
    ]

    # Count redundant phrases
    redundant_phrases = [
        "in order to", "due to the fact that", "at this point in time",
        "it is important to note that", "in conclusion", "in summary",
        "the fact that", "process by which", "going to", "in terms of",
        "each and every", ".free text", "end to end", "first and foremost",
        " Fact of the matter is", "At the end of the day", "In my opinion",
        "As a matter of fact", "In the process", "In the event that",
        "In lieu of", "With regard to", "With respect to", "For all intents and purposes",
    ]

    output_lower = output_text.lower()
    redundant_count = sum(1 for phrase in redundant_phrases if phrase.lower() in output_lower)

    # Count filler words ratio
    filler_count = sum(
        1 for word in words if word.lower() in filler_words
    )
    filler_ratio = filler_count / num_words if num_words > 0 else 0

    # Check for directness (first-person knowledge claims)
    direct_patterns = [
        r"\bi can\b", r"\bi will\b", r"\bi'm\b", r"\bi directly\b",
    ]
    is_direct = any(re.search(pattern, output_lower) for pattern in direct_patterns)

    # Calculate expected word count based on task
    task_lower = task_description.lower()
    task_complexity = 1.0

    if any(word in task_lower for word in ["explain", "describe", "analyze", "breakdown"]):
        task_complexity = 2.0
    if any(word in task_lower for word in ["list", "enumerate", "itemize"]):
        task_complexity = 1.5
    if any(word in task_lower for word in ["summarize", "short", "concise"]):
        task_complexity = 0.5
    if any(word in task_lower for word in ["brief", "minimal", "minimalist"]):
        task_complexity = 0.3

    # Expected words based on task complexity
    expected_words = 50 * task_complexity

    # Calculate redundancy score
    # Higher ratio of filler words = lower score
    filler_penalty = min(filler_ratio * 2, 0.3)

    # Redundant phrase penalty
    redundant_penalty = min(redundant_count * 0.05, 0.2)

    # Verbosity penalty (too long for the task)
    if num_words > expected_words * 3:
        verbosity_penalty = 0.3
    elif num_words > expected_words * 2:
        verbosity_penalty = 0.2
    elif num_words > expected_words * 1.5:
        verbosity_penalty = 0.1
    else:
        verbosity_penalty = 0

    # Sentence length penalty (very long sentences can be less concise)
    if avg_sentence_length > 30:
        sentence_penalty = 0.15
    elif avg_sentence_length > 20:
        sentence_penalty = 0.05
    else:
        sentence_penalty = 0

    # Calculate base score
    if fallback:
        base_score = 0.7  # Neutral when API unavailable
    else:
        base_score = 0.85

    base_score -= filler_penalty + redundant_penalty + verbosity_penalty + sentence_penalty

    # Ensure score is valid
    score = max(0.0, min(1.0, base_score))

    # Determine verbosity rating
    if score >= 0.8:
        rating = "concise"
    elif score >= 0.6:
        rating = "moderate"
    else:
        rating = "verbose"

    explanation = (
        f"Mock conciseness assessment: {num_words} words, "
        f"avg sentence length {avg_sentence_length:.1f} words, "
        f"{redundant_count} redundant phrases, "
        f"{filler_count} filler words ({filler_ratio:.1%} ratio), "
        f"rating: {rating}."
    )

    return MetricResultBuilder(
        name="conciseness",
        score=score,
    ).with_explanation(explanation).build()


def batch_conciseness_score(
    outputs: list[str],
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> list[MetricResult]:
    """
    Evaluate conciseness for multiple outputs.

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
        result = conciseness_score(
            output_text=output,
            task_description=task_description,
            api_client=api_client,
            model=model,
        )
        results.append(result)
    return results
