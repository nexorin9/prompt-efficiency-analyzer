# Prompt Efficiency Analyzer

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Alpha-yellow.svg)]()

</div>

A CLI tool that measures prompt quality through "output efficiency cost" - automatically generates multiple prompt variants and analyzes which prompts achieve high-quality outputs with minimal token cost.

## Introduction

In LLM application development, prompt engineering has a decisive impact on output quality. However, high quality often comes at the cost of higher token usage. `Prompt Efficiency Analyzer` helps you find the **balance between quality and efficiency**:

- **Auto-generate prompt variants**: Generate diverse prompts through methods like synonym substitution, structural variations, role switching, and style adjustments
- **Multi-dimensional quality assessment**: Use LLM as a judge to evaluate prompts for relevance, completeness, coherence, factuality, conciseness, and creativity
- **Efficiency scoring system**: Combine quality scores with token/cost metrics to calculate efficiency scores
- **Pattern extraction**: Extract reusable patterns and best practices from efficient prompts

## Installation

```bash
cd prompt-efficiency-analyzer
python -m pip install -e .
```

Or install manually:

```bash
pip install -r requirements.txt
```

## Configuration Before Use

1. Copy `.env.example` and rename it to `.env`:

```bash
cp .env.example .env
```

2. Edit `.env` and fill in your API keys:

```env
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

## Common Examples

### Example 1: Quick Prompt Efficiency Evaluation

Quickly evaluate a prompt using preset configuration:

```bash
python main.py analyze \
    --prompt "Explain black holes in simple language" \
    --task "Scientific popularization explanation" \
    --config quick
```

### Example 2: In-Depth Prompt Analysis

Perform complete analysis using detailed configuration:

```bash
python main.py analyze \
    --prompt "Write a social media crawler" \
    --task "Python web crawler tutorial" \
    --variants 10 \
    --model gpt-4 \
    --output text
```

### Example 3: View All Efficient Prompt Patterns

After generating multiple variants, the system automatically extracts patterns from efficient prompts:

```bash
python main.py analyze \
    --prompt "How to learn machine learning" \
    --task "Learning path planning" \
    --variants 15 \
    --output text
```

At the end of the report, you will see:
- **PATTERNS FROM EFFICIENT PROMPTS**: Common characteristics of efficient prompts
- **Recommendations**: Improvement suggestions

### Example 4: Batch Generate Prompt Variants

Generate only a list of variants without calling LLM:

```bash
python main.py generate \
    --prompt "Write unit tests" \
    --count 20 \
    --method all
```

### Example 5: Create Custom Prompt Presets

Create and save custom presets:

```bash
# Create custom preset
python main.py preset create my-preset \
    --variants 8 \
    --methods synonym,structure,role \
    --temperature 0.8 \
    --use-llm

# List all presets
python main.py preset list

# Use custom preset
python main.py analyze \
    --prompt "your prompt" \
    --task "your task" \
    --config my-preset
```

### Example 6: JSON Format Output

For programmatic processing:

```bash
python main.py analyze \
    --prompt "API design best practices" \
    --task "Technical documentation" \
    --output json > results.json

# View results
cat results.json
```

## Basic Usage

### Analyze Prompt Efficiency

```bash
python main.py analyze \
    --prompt "Explain quantum computing" \
    --task "Educational explanation" \
    --variants 5 \
    --output json
```

### Generate Prompt Variants

```bash
python main.py generate \
    --prompt "Write a Python function" \
    --count 5 \
    --method all
```

### View Help

```bash
python main.py --help
```

## Command Reference

### `analyze`

Complete workflow for analyzing prompt efficiency:

```bash
python main.py analyze [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--prompt, -p` | Baseline prompt to analyze (required) | - |
| `--task, -t` | Task description (required) | - |
| `--variants, -v` | Number of variants to generate | 5 |
| `--model, -m` | Model to use (optional) | Default model |
| `--output, -o` | Output format: text or json | text |

### `generate`

Generate prompt variants:

```bash
python main.py generate [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--prompt, -p` | Baseline prompt (required) | - |
| `--count, -c` | Number of variants | 5 |
| `--method` | Variation method: all, synonym, structure, role, style | all |

## Variation Methods

- **synonym**: Synonym substitution
- **structure**: Structural variation (direct, step-by-step, Socratic)
- **role**: Role variation (expert, teacher, friend, critic, assistant)
- **style**: Style variation (formal/informal, concise/detailed)
- **all**: Combines all methods

## Project Structure

```
prompt-efficiency-analyzer/
├── main.py                 # CLI entry point
├── requirements.txt        # Dependencies
├── .env.example           # Environment variables example
├── .gitignore             # Git ignore configuration
├── prompts/               # Prompt modules
│   ├── __init__.py
│   └── generator.py       # Variant generator
├── evaluation/            # Evaluation modules
│   ├── __init__.py
│   └── metrics/           # Quality metrics
│       ├── __init__.py
│       └── ...
├── utils/                 # Utility modules
│   ├── __init__.py
│   └── api_client.py      # LLM API client
├── tests/                 # Test files
│   ├── __init__.py
│   └── ...
└── README.md
```

## Testing

```bash
python -m pytest tests/ -v
```

## Contributing

Issues and Pull Requests are welcome!

## License

MIT License - See [LICENSE](LICENSE)

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee!

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Coin | Address |
|------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
