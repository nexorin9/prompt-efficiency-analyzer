#!/usr/bin/env python3
"""
Error Metrics - Detect syntax issues and structural problems in output.

Assesses code-like syntax errors, structural issues, and formatting problems.
"""

import json
import re
from typing import Optional

from utils.api_client import LLMClient, LLMResponse
from evaluation.metrics.metric_containers import MetricResult, MetricResultBuilder


# System prompt for error judge
ERROR_SYSTEM_PROMPT = """You are an expert code and text quality judge assessing syntax and structural issues in responses.

Your task is to identify:
1. Syntax errors - incomplete code, broken syntax, unclosed brackets
2. Formatting issues - missing punctuation, inconsistent spacing
3. Structural problems - incomplete thoughts, abrupt endings
4. Code-specific issues - missing imports, undefined variables

Respond with a JSON object containing:
- score: A float between 0.0 and 1.0 (1.0 = no errors found)
- explanation: Brief explanation for the score (2-3 sentences)
- syntax_errors: List of syntax errors found
- formatting_issues: List of formatting problems found
- structural_issues: List of structural problems found
- has_incomplete_code: True if code appears incomplete"""


def error_score(
    output_text: str,
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> MetricResult:
    """
    Assess syntax and structural errors in an output.

    Args:
        output_text: The output to evaluate
        task_description: Description of what the task requires
        api_client: LLMClient for running the judge (uses mock if None)
        model: Model to use for evaluation

    Returns:
        MetricResult with error score (0.0 to 1.0)
    """
    if api_client is None:
        # Mock implementation for testing without API
        return _mock_error_score(output_text, task_description)

    error_prompt = f"""Please assess the syntax and structural quality of the following output.

TASK REQUIREMENTS:
{task_description}

OUTPUT TO EVALUATE:
{output_text}

Please evaluate error presence and return your assessment as JSON."""

    try:
        response = api_client.call_model(
            prompt=error_prompt,
            system_prompt=ERROR_SYSTEM_PROMPT,
            model=model,
            max_tokens=500,
        )

        # Parse the JSON response
        result = _parse_error_response(response.text, output_text, task_description)
        return result

    except Exception as e:
        # Fallback on error
        return _mock_error_score(output_text, task_description, fallback=True)


def _parse_error_response(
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
        return _mock_error_score(output_text, task_description)

    # Extract scores and create result
    score = data.get("score", 1.0)
    score = max(0.0, min(1.0, float(score)))  # Clamp to [0, 1]

    explanation = data.get("explanation", "Error assessment completed.")
    if not isinstance(explanation, str):
        explanation = str(explanation)

    metadata = {
        "llm_raw_response": response_text,
        "syntax_errors": data.get("syntax_errors", []),
        "formatting_issues": data.get("formatting_issues", []),
        "structural_issues": data.get("structural_issues", []),
        "has_incomplete_code": data.get("has_incomplete_code", False),
    }

    return MetricResultBuilder(
        name="error",
        score=score,
    ).with_explanation(explanation).with_metadata(metadata).build()


def _mock_error_score(
    output_text: str,
    task_description: str,
    fallback: bool = False,
) -> MetricResult:
    """
    Mock error score for testing without API.

    Uses text analysis heuristics when API is unavailable.
    """
    # Check for common syntax errors
    syntax_errors = _detect_syntax_errors(output_text)
    formatting_issues = _detect_formatting_issues(output_text)
    structural_issues = _detect_structural_issues(output_text)

    #Overall error count
    total_errors = len(syntax_errors) + len(formatting_issues) + len(structural_issues)

    # Calculate base score
    if fallback:
        base_score = 0.9  # Neutral when API unavailable
    else:
        base_score = 1.0

    # Apply penalties for each error type
    syntax_penalty = min(len(syntax_errors) * 0.1, 0.4)
    formatting_penalty = min(len(formatting_issues) * 0.05, 0.2)
    structural_penalty = min(len(structural_issues) * 0.08, 0.3)

    base_score -= syntax_penalty + formatting_penalty + structural_penalty

    # Ensure score is valid
    score = max(0.0, min(1.0, base_score))

    explanation = (
        f"Mock error assessment: {len(syntax_errors)} syntax errors, "
        f"{len(formatting_issues)} formatting issues, "
        f"{len(structural_issues)} structural issues, "
        f"total errors: {total_errors}."
    )

    return MetricResultBuilder(
        name="error",
        score=score,
    ).with_explanation(explanation).build()


def _detect_syntax_errors(text: str) -> list:
    """Detect syntax errors in text."""
    errors = []

    # Unclosed brackets
    open_parens = text.count("(")
    close_parens = text.count(")")
    if open_parens != close_parens:
        errors.append("Unclosed parentheses")

    open_braces = text.count("{")
    close_braces = text.count("}")
    if open_braces != close_braces:
        errors.append("Unclosed braces")

    open_brackets = text.count("[")
    close_brackets = text.count("]")
    if open_brackets != close_brackets:
        errors.append("Unclosed brackets")

    # Unclosed quotes
    single_quotes = text.count("'")
    double_quotes = text.count('"')
    if single_quotes % 2 != 0:
        errors.append("Unclosed single quotes")
    if double_quotes % 2 != 0:
        errors.append("Unclosed double quotes")

    # Incomplete code patterns
    incomplete_patterns = [
        (r"\bclass\b[^:]*$", "Incomplete class definition"),
        (r"\bdef\b[^:]*$", "Incomplete function definition"),
        (r"\bif\b[^:]*$", "Incomplete if statement"),
        (r"\bfor\b[^:]*$", "Incomplete for loop"),
        (r"\bwhile\b[^:]*$", "Incomplete while loop"),
        (r"\btry\b[^:]*$", "Incomplete try block"),
        (r"\bexcept\b[^:]*$", "Incomplete except block"),
        (r"\bwith\b[^:]*$", "Incomplete with statement"),
    ]

    lines = text.split('\n')
    for line in lines:
        for pattern, error_msg in incomplete_patterns:
            if re.search(pattern, line):
                errors.append(error_msg)
                break  # Only report once per line

    # Watch for markdown code fences without closing
    if text.count("```") % 2 != 0:
        errors.append("Unclosed code fence")

    # Detect Obviously broken patterns
    if re.search(r'\w+\s*=\s*$', text, re.MULTILINE):
        errors.append("Incomplete variable assignment")

    if re.search(r'\.\s*$', text, re.MULTILINE):
        errors.append("Dangling method call")

    return errors


def _detect_formatting_issues(text: str) -> list:
    """Detect formatting issues in text."""
    issues = []

    # Multiple spaces
    if re.search(r' {2,}', text):
        issues.append("Multiple consecutive spaces found")

    # Tab character
    if '\t' in text:
        issues.append("Tab characters found")

    # Trailing whitespace
    lines = text.split('\n')
    trailing_spaces = sum(1 for line in lines if line != line.rstrip())
    if trailing_spaces > 0:
        issues.append(f"Trailing whitespace on {trailing_spaces} line(s)")

    # Missing space after punctuation
    if re.search(r'[a-z][.!?][A-Z]', text):
        issues.append("Missing space after punctuation")

    # Multiple punctuation marks
    if re.search(r'[.!?]{2,}', text):
        issues.append("Multiple punctuation marks")

    # Leading whitespace on lines (inconsistent indentation)
    lines_with_leading = [line for line in lines if line and line[0] == ' ']
    if len(lines_with_leading) > len(lines) * 0.5:
        issues.append("Most lines have leading whitespace (inconsistent)")

    # Check for mixed line endings
    if '\r\n' in text and '\n' in text.replace('\r\n', ''):
        issues.append("Mixed line endings (\\r\\n and \\n)")

    return issues


def _detect_structural_issues(text: str) -> list:
    """Detect structural issues in text."""
    issues = []

    # Truncated ending
    truncated_patterns = [
        r'\.$',  # Ends with period (good)
        r'!$',  # Ends with exclamation (good)
        r'\?$',  # Ends with question (good)
        r'[^.!?]$',  # Doesn't end with proper punctuation
    ]

    if not re.search(r'[.!?]$', text.strip()):
        issues.append("Incomplete sentence ending")

    # too short
    words = text.split()
    if len(words) < 5:
        issues.append("Output is very short (less than 5 words)")

    # Mostly capital letters (shouting)
    if text.isupper():
        issues.append("Entire output in uppercase")

    # Abrupt ending
    abrupt_endings = [
        "为止", " implementation", " approach", " solution", " example",
        " further", " more", " continue", " follow", " next",
    ]
    text_lower = text.lower().strip()
    for ending in abrupt_endings:
        if text_lower.endswith(ending):
            issues.append(f"Abrupt ending with '{ending.strip()}'")
            break

    # Check for incomplete thoughts
    incomplete_thoughts = [
        r'\bfor example,\s*$',  # Incomplete example
        r'\bfor instance,\s*$',  # Incomplete instance
        r'\bas a result,\s*$',  # Incomplete consequence
        r'\btherefore,\s*$',  # Incomplete conclusion
        r'\bconsequently,\s*$',  # Incomplete result
        r'\bhowever,\s*$',  # Incomplete contrast
        r'\bmoreover,\s*$',  # Incomplete addition
        r'\btherefore\s*$',  # Incomplete conclusion (no comma)
    ]

    for pattern in incomplete_thoughts:
        if re.search(pattern, text_lower):
            issues.append("Incomplete thought pattern")
            break

    return issues


def batch_error_score(
    outputs: list[str],
    task_description: str,
    api_client: Optional[LLMClient] = None,
    model: str = "gpt-3.5-turbo",
) -> list[MetricResult]:
    """
    Evaluate error metrics for multiple outputs.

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
        result = error_score(
            output_text=output,
            task_description=task_description,
            api_client=api_client,
            model=model,
        )
        results.append(result)
    return results
