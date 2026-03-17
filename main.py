#!/usr/bin/env python3
"""
Prompt Efficiency Analyzer - A CLI tool for measuring prompt quality by output efficiency cost.

This tool automatically generates multiple prompt variants and analyzes which prompts
lead to high-quality outputs with minimal token cost.
"""

import argparse
import sys
import json
from pathlib import Path
from typing import List, Dict, Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils.api_client import LLMClient, LLMResponse
from prompt.generator import PromptVariantGenerator
from evaluation.metrics import (
    relevance_score,
    completeness_score,
    coherence_score,
    factuality_score,
    conciseness_score,
    creativity_score,
    QualityMetrics,
)
from prompt.scoring import EfficiencyScorer
from config import Config, get_config, EvaluationPreset, get_preset_config, save_config_file


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="prompt-efficiency-analyzer",
        description="Measure prompt quality by output efficiency cost",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a prompt
  python main.py analyze --prompt "Explain quantum computing" --task "Educational explanation"

  # Generate prompt variants
  python main.py generate --prompt "Write a Python function" --count 5

  # Show help
  python main.py --help
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Analyze command
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze prompt efficiency by generating variants and evaluating quality",
    )
    analyze_parser.add_argument(
        "--prompt", "-p", required=True, help="The base prompt to analyze"
    )
    analyze_parser.add_argument(
        "--task", "-t", required=True, help="Description of the task"
    )
    analyze_parser.add_argument(
        "--variants", "-v", type=int, default=5, help="Number of variants to generate"
    )
    analyze_parser.add_argument(
        "--model", "-m", default=None, help="Model to use (overrides default)"
    )
    analyze_parser.add_argument(
        "--output",
        "-o",
        choices=["text", "json"],
        default="text",
        help="Output format",
    )
    analyze_parser.add_argument(
        "--config", "-c", default=None, help="Configuration preset name or config file path"
    )

    # Generate command
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate prompt variants for a given prompt",
    )
    generate_parser.add_argument(
        "--prompt", "-p", required=True, help="The base prompt"
    )
    generate_parser.add_argument(
        "--count", "-c", type=int, default=5, help="Number of variants to generate"
    )
    generate_parser.add_argument(
        "--method",
        choices=["all", "synonym", "structure", "role", "style"],
        default="all",
        help="Variation methods to use",
    )
    generate_parser.add_argument(
        "--config", "-g", default=None, help="Configuration preset name or config file path"
    )

    # Preset command for preset management
    preset_parser = subparsers.add_parser(
        "preset",
        help="Manage configuration presets",
    )
    preset_subparsers = preset_parser.add_subparsers(dest="preset_command", help="Preset commands")

    # preset list
    preset_list_parser = preset_subparsers.add_parser(
        "list", help="List all available presets"
    )

    # preset show
    preset_show_parser = preset_subparsers.add_parser(
        "show", help="Show details of a specific preset"
    )
    preset_show_parser.add_argument(
        "name", help="Name of the preset to show"
    )

    # preset create
    preset_create_parser = preset_subparsers.add_parser(
        "create", help="Create a new custom preset"
    )
    preset_create_parser.add_argument(
        "name", help="Name for the new preset"
    )
    preset_create_parser.add_argument(
        "--variants", "-v", type=int, default=5, help="Number of variants"
    )
    preset_create_parser.add_argument(
        "--methods", "-m", default=None, help="Variation methods (comma-separated)"
    )
    preset_create_parser.add_argument(
        "--temperature", "-t", type=float, default=0.8, help="Temperature for LLM generation"
    )
    preset_create_parser.add_argument(
        "--use-llm", action="store_true", default=None, help="Use LLM for variant generation"
    )
    preset_create_parser.add_argument(
        "--no-llm", action="store_true", default=None, help="Do not use LLM for variant generation"
    )

    # preset delete
    preset_delete_parser = preset_subparsers.add_parser(
        "delete", help="Delete a custom preset"
    )
    preset_delete_parser.add_argument(
        "name", help="Name of the preset to delete"
    )

    # Help command
    subparsers.add_parser("help", help="Show this help message and exit")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Initialize config (may load from file)
    config = get_config()

    # Handle preset command separately
    if args.command == "preset":
        handle_preset(config, args)
        return

    # Load config preset if specified
    if args.config is not None:
        preset_config = get_preset_config(args.config)
        if args.command == "analyze":
            args.variants = preset_config.get("variants", args.variants)
        # Note: Preset methods are used in handle_analyze via config

    # Initialize API client
    api_client = LLMClient()

    if args.command == "analyze":
        handle_analyze(api_client, args, config)
    elif args.command == "generate":
        handle_generate(api_client, args, config)
    elif args.command == "help":
        parser.print_help()


def handle_analyze(api_client: LLMClient, args, config: Config):
    """Handle the analyze command - full evaluation workflow."""
    print(f"\n{'='*60}")
    print("Prompt Efficiency Analyzer")
    print(f"{'='*60}\n")
    print(f"Base prompt: {args.prompt}")
    print(f"Task: {args.task}")
    print(f"Variants to generate: {args.variants}")
    print(f"Model: {args.model or config.default_model}\n")

    # determine methods to use
    methods = config.default_variation_methods
    use_llm = config.use_llm_for_generation
    llm_temp = config.llm_temperature_range[1]

    # Step 1: Generate prompt variants
    print("[1/4] Generating prompt variants...")
    generator = PromptVariantGenerator(api_client=api_client)
    variants = generator.generate_variants(
        base_prompt=args.prompt,
        count=args.variants,
        methods=methods,
        use_llm=use_llm,
        llm_temp=llm_temp,
    )
    print(f"  Generated {len(variants)} variants\n")

    # Step 2: Evaluate each variant
    print("[2/4] Evaluating variants...")
    evaluation_results = []

    for i, variant in enumerate(variants, 1):
        print(f"  Evaluating variant {i}/{len(variants)}...")
        try:
            # Call the model with the variant prompt
            response = api_client.call_model(
                prompt=variant.prompt,
                model=args.model,
                temperature=0.7,
                max_tokens=1000,
            )

            # Evaluate quality metrics
            quality_metrics = evaluate_output(
                output_text=response.text,
                task_description=args.task,
                variant_id=variant.variant_id,
                api_client=api_client,
            )

            evaluation_results.append({
                'variant': variant,
                'response': response,
                'quality_metrics': quality_metrics,
            })
            print(f"    Tokens: {response.usage.total_tokens}, Cost: ${response.total_costUSD:.6f}")

        except Exception as e:
            print(f"    Error evaluating variant: {e}")
            evaluation_results.append({
                'variant': variant,
                'response': None,
                'quality_metrics': None,
                'error': str(e),
            })

    print()

    # Step 3: Calculate efficiency scores
    print("[3/4] Calculating efficiency scores...")
    scorer = EfficiencyScorer()
    scored_results = []

    for result in evaluation_results:
        if result['quality_metrics'] and result['response']:
            score = scorer.calculate_efficiency(
                quality_metrics=result['quality_metrics'],
                response=result['response'],
                variant_id=result['variant'].variant_id,
                prompt_length=len(result['variant'].prompt),
            )
            scored_results.append(score)
            print(f"  {result['variant'].variant_id}: efficiency={score.efficiency_score:.3f}")

    # Step 4: Generate report
    print("\n[4/4] Generating report...\n")

    # Sort by efficiency
    ranked = sorted(scored_results, key=lambda x: x.efficiency_score, reverse=True)

    if args.output == "text":
        print_report_text(ranked, vars(args))
    else:
        print_report_json(ranked, vars(args), evaluation_results)


def evaluate_output(
    output_text: str,
    task_description: str,
    variant_id: str,
    api_client: LLMClient,
) -> QualityMetrics:
    """
    Evaluate the quality of an output using multiple metrics.

    Args:
        output_text: The output to evaluate
        task_description: Description of the task
        variant_id: Identifier for the variant
        api_client: LLMClient for LLM-as-judge evaluations

    Returns:
        QualityMetrics with all metric results
    """
    metrics = QualityMetrics(
        output_id=variant_id,
        task_description=task_description,
    )

    # Evaluate each metric - all functions return MetricResult
    try:
        relevance = relevance_score(output_text, task_description, api_client)
        if relevance:
            metrics.add_metric(relevance)
    except Exception:
        pass

    try:
        completeness = completeness_score(output_text, task_description, api_client)
        if completeness:
            metrics.add_metric(completeness)
    except Exception:
        pass

    try:
        coherence = coherence_score(output_text, task_description, api_client)
        if coherence:
            metrics.add_metric(coherence)
    except Exception:
        pass

    try:
        factuality = factuality_score(output_text, task_description, api_client)
        if factuality:
            metrics.add_metric(factuality)
    except Exception:
        pass

    try:
        conciseness = conciseness_score(output_text, task_description, api_client)
        if conciseness:
            metrics.add_metric(conciseness)
    except Exception:
        pass

    try:
        creativity = creativity_score(output_text, task_description, api_client)
        if creativity:
            metrics.add_metric(creativity)
    except Exception:
        pass

    return metrics


def print_report_text(ranked_results: List[Any], args: Dict[str, Any]):
    """Print evaluation report in text format."""
    print("="*60)
    print("EVALUATION REPORT")
    print("="*60)

    # Summary statistics
    if ranked_results:
        avg_efficiency = sum(r.efficiency_score for r in ranked_results) / len(ranked_results)
        avg_tokens = sum(r.total_tokens for r in ranked_results) / len(ranked_results)
        avg_cost = sum(r.total_costUSD for r in ranked_results) / len(ranked_results)

        print(f"\nSummary:")
        print(f"  Total variants evaluated: {len(ranked_results)}")
        print(f"  Average efficiency: {avg_efficiency:.3f}")
        print(f"  Average tokens: {avg_tokens:.1f}")
        print(f"  Average cost: ${avg_cost:.6f}")

    # Rankings
    print(f"\n{'Rank':<5} {'Variant ID':<25} {'Efficiency':<12} {'Quality':<10} {'Tokens':<8} {'Cost':<10}")
    print("-" * 70)

    for i, result in enumerate(ranked_results, 1):
        print(f"{i:<5} {result.variant_id:<25} {result.efficiency_score:<12.3f} "
              f"{result.quality_score:<10.3f} {result.total_tokens:<8} ${result.total_costUSD:<10.6f}")

    # Best variant details
    if ranked_results:
        best = ranked_results[0]
        print(f"\n{'='*60}")
        print("BEST PERFORMING VARIANT")
        print(f"{'='*60}")
        print(f"\nVariant ID: {best.variant_id}")
        print(f"Efficiency Score: {best.efficiency_score:.3f}")
        print(f"Quality Score: {best.quality_score:.3f}")
        print(f"\nQuality Breakdown:")
        for metric_name, metric_score in best.quality_breakdown.items():
            print(f"  - {metric_name}: {metric_score:.3f}")
        print(f"\nToken Efficiency: {best.token_efficiency:.3f}")
        print(f"Cost Efficiency: {best.cost_efficiency:.3f}")
        print(f"\n{best.explanation}")

    # Pattern extraction
    if len(ranked_results) >= 3:
        print(f"\n{'='*60}")
        print("PATTERNS FROM EFFICIENT PROMPTS")
        print(f"{'='*60}")
        patterns = extract_patterns_from_results(ranked_results)
        for pattern_type, pattern_data in patterns.items():
            print(f"\n{pattern_type}:")
            if isinstance(pattern_data, dict):
                for key, value in pattern_data.items():
                    print(f"  - {key}: {value}")
            else:
                print(f"  {pattern_data}")


def extract_patterns_from_results(ranked_results: List[Any]) -> Dict[str, Any]:
    """Extract common patterns from efficient prompts."""
    patterns = {}

    if len(ranked_results) < 3:
        return {"info": "Need at least 3 results for pattern analysis"}

    # Calculate correlations
    top_results = ranked_results[:max(1, len(ranked_results)//2)]
    bottom_results = ranked_results[max(1, len(ranked_results)//2):]

    # Analyze token efficiency correlation
    top_avg_tokens = sum(r.total_tokens for r in top_results) / len(top_results)
    bottom_avg_tokens = sum(r.total_tokens for r in bottom_results) / len(bottom_results)

    if top_avg_tokens < bottom_avg_tokens * 0.9:
        patterns["Token Patterns"] = {
            "top_variants_use_fewer_tokens": True,
            "top_avg_tokens": round(top_avg_tokens, 1),
            "bottom_avg_tokens": round(bottom_avg_tokens, 1),
            "recommendation": "Shorter prompts tend to be more efficient"
        }

    # Analyze quality correlation
    top_avg_quality = sum(r.quality_score for r in top_results) / len(top_results)
    bottom_avg_quality = sum(r.quality_score for r in bottom_results) / len(bottom_results)

    if top_avg_quality > bottom_avg_quality + 0.1:
        patterns["Quality Patterns"] = {
            "high_quality_leads_to_higher_efficiency": True,
            "top_avg_quality": round(top_avg_quality, 3),
            "bottom_avg_quality": round(bottom_avg_quality, 3),
            "recommendation": "Focus on quality improvements"
        }

    return patterns


def print_report_json(ranked_results: List[Any], args: Dict[str, Any], evaluation_results: List[Dict]):
    """Print evaluation report in JSON format."""
    report = {
        "summary": {
            "total_variants": len(ranked_results),
            "base_prompt": args.get("prompt", ""),
            "task_description": args.get("task", ""),
        },
        "rankings": [
            {
                "rank": i + 1,
                "variant_id": r.variant_id,
                "efficiency_score": r.efficiency_score,
                "quality_score": r.quality_score,
                "total_tokens": r.total_tokens,
                "total_costUSD": r.total_costUSD,
            }
            for i, r in enumerate(ranked_results)
        ],
        "best_variant": {
            "variant_id": ranked_results[0].variant_id if ranked_results else None,
            "efficiency_score": ranked_results[0].efficiency_score if ranked_results else None,
            "quality_score": ranked_results[0].quality_score if ranked_results else None,
        } if ranked_results else None,
        "evaluation_details": [
            {
                "variant_id": r['variant'].variant_id if r['variant'] else None,
                "has_response": r['response'] is not None,
                "has_metrics": r['quality_metrics'] is not None,
                "error": r.get('error'),
            }
            for r in evaluation_results
        ],
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))


def handle_generate(api_client: LLMClient, args, config: Config):
    """Handle the generate command."""
    print(f"Generating prompt variants...")
    print(f"Base prompt: {args.prompt}")
    print(f"Count: {args.count}")
    print(f"Method: {args.method}")

    # Use config if available for variant generation
    if config:
        methods = config.default_variation_methods if args.method == "all" else [args.method]
        use_llm = config.use_llm_for_generation if args.method == "all" else False
        print(f"Using methods: {methods}")

    # Initialize generator
    generator = PromptVariantGenerator(api_client=api_client if config.use_llm_for_generation else None)

    # Generate variants
    variants = generator.generate_variants(
        base_prompt=args.prompt,
        count=args.count,
        methods=methods,
        use_llm=config.use_llm_for_generation if args.method == "all" else False,
        llm_temp=config.llm_temperature_range[1] if config else 0.8,
    )

    print(f"\nGenerated {len(variants)} variants:\n")
    for i, variant in enumerate(variants, 1):
        print(f"{i}. [ID: {variant.variant_id}] [Method: {variant.method}]")
        print(f"   {variant.prompt}")
        print()


def handle_preset(config: Config, args):
    """Handle preset management commands."""
    if args.preset_command is None:
        print("Usage: prompt-efficiency-analyzer preset <list|show|create|delete>")
        print("\nCommands:")
        print("  list    List all available presets")
        print("  show    Show details of a specific preset")
        print("  create  Create a new custom preset")
        print("  delete  Delete a custom preset")
        return

    if args.preset_command == "list":
        print("Available Presets:")
        print("-" * 40)
        for preset_name in config.list_presets():
            preset = config.get_preset(preset_name)
            if preset:
                is_custom = " (custom)" if preset_name in config.custom_presets else ""
                print(f"  - {preset_name}{is_custom}: {preset.description or 'No description'}")

    elif args.preset_command == "show":
        preset = config.get_preset(args.name)
        if preset:
            print(f"Preset: {preset.name}")
            print(f"Description: {preset.description}")
            print(f"Variants: {preset.variants}")
            print(f"Methods: {', '.join(preset.methods)}")
            print(f"Use LLM: {preset.use_llm}")
            print(f"Temperature: {preset.temperature}")
        else:
            print(f"Error: Preset '{args.name}' not found")
            print(f"Available presets: {', '.join(config.list_presets())}")

    elif args.preset_command == "create":
        # Parse methods
        methods = ["synonym", "structure", "role", "style"]
        if args.methods:
            methods = [m.strip() for m in args.methods.split(",")]

        use_llm = True
        if args.no_llm:
            use_llm = False
        elif args.use_llm is not None:
            use_llm = args.use_llm

        preset = EvaluationPreset(
            name=args.name,
            variants=args.variants,
            methods=methods,
            use_llm=use_llm,
            temperature=args.temperature,
            description=f"Custom preset created by user",
        )

        config.save_custom_preset(preset)
        save_config_file(config)
        print(f"Created preset: {preset.name}")

    elif args.preset_command == "delete":
        if config.delete_custom_preset(args.name):
            save_config_file(config)
            print(f"Deleted preset: {args.name}")
        else:
            print(f"Error: Preset '{args.name}' not found (cannot delete built-in presets)")

    else:
        print(f"Unknown preset command: {args.preset_command}")


if __name__ == "__main__":
    main()
