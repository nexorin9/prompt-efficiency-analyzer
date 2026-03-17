#!/usr/bin/env python3
"""
Creativity Score - Assess originality and creativity of phrasing.

Evaluates how creative and original the output is in its expression and phrasing.
"""

import json
import re
from typing import Optional

from utils.api_client import LLMClient, LLMResponse
from evaluation.metrics.metric_containers import MetricResult, MetricResultBuilder


# System prompt for creativity judge
CREATIVITY_SYSTEM_PROMPT = """You are an expert judge assessing the creativity and originality of AI responses.

Your task is to evaluate:
1. Original phrasing - does it use clichés or fresh expressions?
2. Unconventional approaches - does it think outside the box?
3. Expressive language - does it use vivid or interesting language?
4. Novel combinations - does it combine ideas in new ways?

Respond with a JSON object containing:
- score: A float between 0.0 and 1.0 (1.0 = highly creative)
- explanation: Brief explanation for the score (2-3 sentences)
- cliché_count: Number of clichés or overused phrases found
- vocabulary_richness: Estimation of vocabulary diversity
- originality_rating: "conventional", "moderate", or "creative"
- notable_phrases: List of particularly creative phrases found"""


def creativity_score(
    output_text: str,
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> MetricResult:
    """
    Assess the creativity and originality of an output's phrasing.

    Args:
        output_text: The output to evaluate
        task_description: Description of what the task requires
        api_client: LLMClient for running the judge (uses mock if None)
        model: Model to use for evaluation

    Returns:
        MetricResult with creativity score (0.0 to 1.0)
    """
    if api_client is None:
        # Mock implementation for testing without API
        return _mock_creativity_score(output_text, task_description)

    creativity_prompt = f"""Please assess the creativity and originality of the following output.

TASK REQUIREMENTS:
{task_description}

OUTPUT TO EVALUATE:
{output_text}

Please evaluate creativity and return your assessment as JSON."""

    try:
        response = api_client.call_model(
            prompt=creativity_prompt,
            system_prompt=CREATIVITY_SYSTEM_PROMPT,
            model=model,
            max_tokens=500,
        )

        # Parse the JSON response
        result = _parse_creativity_response(response.text, output_text, task_description)
        return result

    except Exception as e:
        # Fallback on error
        return _mock_creativity_score(output_text, task_description, fallback=True)


def _parse_creativity_response(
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
        return _mock_creativity_score(output_text, task_description)

    # Extract scores and create result
    score = data.get("score", 0.5)
    score = max(0.0, min(1.0, float(score)))  # Clamp to [0, 1]

    explanation = data.get("explanation", "Creativity assessment completed.")
    if not isinstance(explanation, str):
        explanation = str(explanation)

    metadata = {
        "llm_raw_response": response_text,
        "cliché_count": data.get("cliché_count", 0),
        "vocabulary_richness": data.get("vocabulary_richness", 0),
        "originality_rating": data.get("originality_rating", "moderate"),
        "notable_phrases": data.get("notable_phrases", []),
    }

    return MetricResultBuilder(
        name="creativity",
        score=score,
    ).with_explanation(explanation).with_metadata(metadata).build()


def _mock_creativity_score(
    output_text: str,
    task_description: str,
    fallback: bool = False,
) -> MetricResult:
    """
    Mock creativity score for testing without API.

    Uses text analysis heuristics when API is unavailable.
    """
    # Tokenize
    words = output_text.split()
    num_words = len(words)

    # Get unique words (for vocabulary richness)
    unique_words = set(w.lower().strip('.,!?;"\'') for w in words if w.isalpha())
    num_unique = len(unique_words)

    # Vocabulary richness ratio
    if num_words > 0:
        vocab_richness = num_unique / num_words
    else:
        vocab_richness = 0

    # Calculate type-token ratio (TTR)
    words_clean = [w.lower().strip('.,!?;"\'') for w in words if w.isalpha()]
    if len(words_clean) > 0:
        type_token_ratio = len(set(words_clean)) / len(words_clean)
    else:
        type_token_ratio = 0

    # Common clichés to detect (and penalize)
    clichés = [
        "thinking outside the box", "low-hanging fruit", " elephant in the room",
        "ballpark figure", "back to the drawing board", "beat around the bush",
        "better late than never", "barking up the wrong tree", "piece of cake",
        "cost an arm and a leg", "case by case", "day in, day out", "eat humble pie",
        "fit as a fiddle", "give the benefit of the doubt", "hit the nail on the head",
        "let the cat out of the bag", "new kid on the block", "skeleton in the closet",
        "under the weather", "word of mouth", "small talk", " grande dame",
        "make a long story short", "spill the beans", "top of the morning",
        "when pigs fly", "kick the bucket", "Achilles heel", "snake in the grass",
        "bee's knees", "cat's pajamas", "piece of the pie", "the real deal",
        "piece of work", "back to square one", "burn the midnight oil", "beware the ides of march",
        "better analysis", "aforementioned", "heretofore", "therefore", "in conclusion",
        "as mentioned earlier", "to cut a long story short", "at the end of the day",
        "think outside the box", "synergy", "paradigm shift", "game changer",
        "DNA", "in a nutshell", "bite the bullet", "break the冰", "冰", "冰",
    ]

    output_lower = output_text.lower()
    cliché_count = sum(1 for c in clichés if c.lower() in output_lower)

    # Count poetic devices
    alliteration_count = _count_alliteration(output_text)
    metaphor_count = _count_metaphors(output_text)
    simile_count = _count_similes(output_text)
    rhetorical_count = _count_rhetorical_devices(output_text)

    poetic_devices = alliteration_count + metaphor_count + simile_count + rhetorical_count

    # Check for varied sentence structure
    sentences = re.split(r'[.!?]+', output_text)
    sentences = [s.strip() for s in sentences if s.strip()]

    sentence_length_variability = _calculate_sentence_length_variance(sentences)

    # Check for expressive vocabulary
    expressive_words = [
        "vibrant", "captivating", "mesmerizing", "exquisite", "phenomenal",
        "extraordinary", "magnificent", "fabulous", "wonderful", "amazing",
        "stunning", "breathtaking", "incredible", "fascinating", "engaging",
        "compelling", "provocative", "innovative", "groundbreaking", "revolutionary",
        "transformative", "inspiring", "motivating", "empowering", "liberating",
        "transcendent", "elegant", "sophisticated", "nuanced", "multifaceted",
    ]

    expressive_count = sum(1 for word in expressive_words if word in output_lower)

    # Calculate base score
    if fallback:
        base_score = 0.65  # Neutral when API unavailable
    else:
        base_score = 0.75

    # Apply penalties for clichés
    cliché_penalty = min(cliché_count * 0.05, 0.3)
    base_score -= cliché_penalty

    # Apply bonuses for poetic devices (but cap at 0.1 total)
    poetic_bonus = min(poetic_devices * 0.03, 0.1)
    base_score += poetic_bonus

    # Bonus for expressive vocabulary
    expressive_bonus = min(expressive_count * 0.02, 0.08)
    base_score += expressive_bonus

    # Bonus for varied sentence structure
    if sentence_length_variability > 100:  # High variability
        base_score += 0.05

    # Vocabulary richness bonus
    if vocab_richness > 0.8:  # Very rich vocabulary
        base_score += 0.05
    elif vocab_richness > 0.7:
        base_score += 0.03

    # Ensure score is valid
    score = max(0.0, min(1.0, base_score))

    # Determine originality rating
    if score >= 0.75:
        rating = "creative"
    elif score >= 0.5:
        rating = "moderate"
    else:
        rating = "conventional"

    explanation = (
        f"Mock creativity assessment: vocab richness {vocab_richness:.2%}, "
        f"{cliché_count} clichés found, {poetic_devices} poetic devices, "
        f"score: {score:.2f}, rating: {rating}."
    )

    return MetricResultBuilder(
        name="creativity",
        score=score,
    ).with_explanation(explanation).build()


def _count_alliteration(text: str) -> int:
    """Count instances of alliteration (repeated starting sounds)."""
    words = text.lower().split()
    if len(words) < 3:
        return 0

    alliteration_count = 0
    for i in range(len(words) - 2):
        if words[i][0] == words[i + 1][0] == words[i + 2][0]:
            if words[i][0].isalpha():  # Only count actual letters
                alliteration_count += 1
    return alliteration_count


def _count_metaphors(text: str) -> int:
    """Count potential metaphor patterns."""
    metaphor_patterns = [
        r"\bheart of \w+",  # heart of gold, heart of the matter
        r"\blight of \w+",  # light of my life
        r"\btimes are \w+",  # times are hard
        r"\bworld of \w+",  # world of hurt
        r"\bneedle in a haystack",  # rare find
        r"\bdrop in the ocean",  # tiny part of much larger whole
        r"\bcarr force of \w+",  # massive impact
        r"\bgolden opportunity",  # valuable chance
        r"\biceberg principle",  # visible part is small portion
        r"\bthinking cap",  # for thinking
    ]

    count = 0
    for pattern in metaphor_patterns:
        if re.search(pattern, text.lower()):
            count += 1
    return count


def _count_similes(text: str) -> int:
    """Count similes (comparisons using 'like' or 'as')."""
    simile_patterns = [
        r"\bas \w+ as \w+",  # as busy as a bee
        r"\blike \w+ \w+",  # like a fish out of water
        r"\blike \w+",  # like lightning
        r"\bas \w+",  # as fast as light
    ]

    count = 0
    for pattern in simile_patterns:
        count += len(re.findall(pattern, text.lower()))
    return count


def _count_rhetorical_devices(text: str) -> int:
    """Count rhetorical devices like allusions, paradoxes, etc."""
    devices = 0

    # Rhetorical questions
    if "?" in text:
        questions = text.split("?")
        if len(questions) > 1:
            devices += len(questions) - 1

    # Paradox patterns
    paradoxWords = ["but", "yet", "however", "although", "though"]
    for word in paradoxWords:
        if word.lower() in text.lower():
            devices += 1
            break

    # Antithesis (opposition contrast)
    antithesis_pairs = [
        ("love", "hate"), ("light", "dark"), ("hot", "cold"), ("hard", "soft"),
        ("fast", "slow"), ("old", "new"), ("before", "after"), ("win", "lose"),
    ]
    text_lower = text.lower()
    for pair in antithesis_pairs:
        if pair[0] in text_lower and pair[1] in text_lower:
            devices += 1
            break

    return devices


def _calculate_sentence_length_variance(sentences: list) -> float:
    """Calculate variance in sentence lengths."""
    if len(sentences) < 2:
        return 0.0

    lengths = [len(s.split()) for s in sentences]
    mean_length = sum(lengths) / len(lengths)
    variance = sum((l - mean_length) ** 2 for l in lengths) / len(lengths)
    return variance


def batch_creativity_score(
    outputs: list[str],
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> list[MetricResult]:
    """
    Evaluate creativity for multiple outputs.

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
        result = creativity_score(
            output_text=output,
            task_description=task_description,
            api_client=api_client,
            model=model,
        )
        results.append(result)
    return results
