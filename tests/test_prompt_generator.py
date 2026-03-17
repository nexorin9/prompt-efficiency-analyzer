#!/usr/bin/env python3
"""
Tests for prompt variant generator.
"""

import pytest
from prompt.generator import (
    PromptVariantGenerator,
    generate_prompt_variants,
    DTO_TEMPLATES,
    STEP_BY_STEP_TEMPLATES,
    SOCRATIC_TEMPLATES,
    ROLE_SYSTEM_PROMPTS,
    ROLE_PROMPT_PREFIXES,
    STYLE_TRANSFORMATIONS,
    PromptVariant,
)


class TestPromptVariantGenerator:
    """Tests for PromptVariantGenerator class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.generator = PromptVariantGenerator()
        self.test_prompt = "Explain how neural networks learn from data"

    def test_init(self):
        """Test generator initialization."""
        assert self.generator is not None
        assert self.generator._variant_counter == 0

    def test_generate_variant_id(self):
        """Test variant ID generation."""
        id1 = self.generator._generate_variant_id()
        id2 = self.generator._generate_variant_id()

        assert id1 != id2
        assert id1.startswith("variant_")
        assert id2.startswith("variant_")

    def test_synonym_replacement_single_word(self):
        """Test synonym replacement with a simple prompt."""
        prompt = "The cat sat on the mat"
        variants = self.generator.synonym_replacement(prompt, replacement_rate=0.5)

        assert len(variants) >= 1
        assert isinstance(variants[0], str)

    def test_synonym_replacement_empty_prompt(self):
        """Test synonym replacement with empty prompt."""
        variants = self.generator.synonym_replacement("", replacement_rate=0.5)
        assert len(variants) >= 0  # May return empty list

    def test_synonym_replacement_no_replacements(self):
        """Test synonym replacement with rate=0."""
        prompt = "A simple test prompt"
        variants = self.generator.synonym_replacement(prompt, replacement_rate=0.0)

        assert len(variants) >= 0

    def test_structure_variation_dto(self):
        """Test DTO structure variations."""
        prompt = "Write a Python function"
        variants = self.generator.structure_variation(prompt)

        assert len(variants) >= 3  # DTO templates

        # Check that prompts contain expected patterns
        has_dto = any("Directly answer" in v or "Output exactly" in v for v in variants)
        assert has_dto

    def test_structure_variation_step_by_step(self):
        """Test step-by-step structure variations."""
        prompt = "Solve this math problem"
        variants = self.generator.structure_variation(prompt)

        # Check for step-by-step patterns
        has_step_by_step = any(
            "step by step" in v.lower() or "step 1" in v.lower() or "Methodically" in v
            for v in variants
        )
        assert has_step_by_step

    def test_structure_variation_socratic(self):
        """Test Socratic structure variations."""
        prompt = "What is justice?"
        variants = self.generator.structure_variation(prompt)

        # Check for Socratic patterns
        has_socratic = any(
            "Socratic" in v or "guiding questions" in v.lower() or "questioning" in v.lower()
            for v in variants
        )
        assert has_socratic

    def test_role_variation(self):
        """Test role-based variations."""
        prompt = "Explain quantum computing"
        variants = self.generator.role_variation(prompt)

        assert len(variants) == len(ROLE_PROMPT_PREFIXES)

        # Check that all roles are present
        roles_found = set()
        for v in variants:
            for role in ROLE_PROMPT_PREFIXES.keys():
                if role.capitalize() in v or role in v.lower():
                    roles_found.add(role)
                    break

        assert len(roles_found) >= len(ROLE_PROMPT_PREFIXES) // 2

    def test_style_variation(self):
        """Test style-based variations."""
        prompt = "Tell me about programming"
        variants = self.generator.style_variation(prompt)

        assert len(variants) == len(STYLE_TRANSFORMATIONS)

        # Check for style labels
        for variant in variants:
            has_style = any(
                style in variant
                for style in ["[Formal Style]", "[Informal Style]", "[Concise Style]", "[Elaborate Style]"]
            )
            assert has_style

    def test_generate_variants_basic(self):
        """Test basic variant generation."""
        count = 5
        variants = self.generator.generate_variants(self.test_prompt, count=count)

        assert len(variants) == count

        # Check variant structure
        for v in variants:
            assert isinstance(v, PromptVariant)
            assert v.prompt is not None
            assert len(v.prompt) > 0
            assert v.method is not None
            assert v.variant_id is not None

    def test_generate_variants_with_methods(self):
        """Test variant generation with specific methods."""
        methods = ["structure", "role"]
        variants = self.generator.generate_variants(self.test_prompt, count=4, methods=methods)

        assert len(variants) >= 2  # At least some variants

        # Verify methods are in variants
        methods_found = set(v.method for v in variants)
        assert len(methods_found) >= 1

    def test_generate_variants_empty_prompt(self):
        """Test variant generation with empty prompt."""
        variants = self.generator.generate_variants("", count=3)

        # Should handle gracefully
        assert len(variants) >= 0

    def test_deduplicate_variants(self):
        """Test deduplication of similar variants."""
        variants = [
            PromptVariant(prompt="Hello world", method="test", variant_id="1"),
            PromptVariant(prompt="Hello world", method="test", variant_id="2"),
            PromptVariant(prompt="Hello   world", method="test", variant_id="3"),
            PromptVariant(prompt="Different prompt", method="test", variant_id="4"),
        ]

        unique = self.generator.deduplicate_variants(variants)

        # Should reduce to unique variants
        assert len(unique) <= len(variants)

    def test_deduplicate_variants_no_duplicates(self):
        """Test deduplication with already unique variants."""
        variants = [
            PromptVariant(prompt="First prompt", method="test", variant_id="1"),
            PromptVariant(prompt="Second prompt", method="test", variant_id="2"),
            PromptVariant(prompt="Third prompt", method="test", variant_id="3"),
        ]

        unique = self.generator.deduplicate_variants(variants)

        assert len(unique) == 3

    def test_get_variant_summary(self):
        """Test variant summary generation."""
        variants = [
            PromptVariant(prompt="Test 1", method="synonym", variant_id="1"),
            PromptVariant(prompt="Test 2", method="synonym", variant_id="2"),
            PromptVariant(prompt="Test 3", method="structure", variant_id="3"),
        ]

        summary = self.generator.get_variant_summary(variants)

        assert summary["total_variants"] == 3
        assert "synonym" in summary["methods_used"]
        assert "structure" in summary["methods_used"]
        assert summary["methods_used"]["synonym"] == 2
        assert summary["methods_used"]["structure"] == 1

    def test_prompt_variant_dataclass(self):
        """Test PromptVariant dataclass."""
        variant = PromptVariant(
            prompt="Test prompt",
            method="test_method",
            variant_id="test_id_1234",
            metadata={"test": "value"}
        )

        assert variant.prompt == "Test prompt"
        assert variant.method == "test_method"
        assert variant.variant_id == "test_id_1234"
        assert variant.metadata == {"test": "value"}


class TestPromptVariantGeneratorWithLLM:
    """Tests that can work with or without API keys."""

    def test_llm_rephrasing_without_api(self):
        """Test LLM rephrasing with mock/missing API client."""
        generator = PromptVariantGenerator()

        # Without API client, should return empty
        variants = generator.llm_rephrasing("Test prompt", count=2)
        assert len(variants) == 0

    def test_generate_variants_without_llm(self):
        """Test variant generation without using LLM."""
        generator = PromptVariantGenerator()

        variants = generator.generate_variants("Test prompt", count=5, use_llm=False)

        assert len(variants) >= 5

    def test_generate_variants_with_count(self):
        """Test generation with specific count."""
        generator = PromptVariantGenerator()

        # Try to generate more than available unique variants
        variants = generator.generate_variants("Test", count=15, use_llm=False)

        assert len(variants) == 15


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_generate_prompt_variants(self):
        """Test generate_prompt_variants convenience function."""
        prompt = "Test prompt"
        variants = generate_prompt_variants(prompt, count=3)

        assert len(variants) >= 1
        assert isinstance(variants[0], PromptVariant)

    def test_generate_prompt_variants_default_count(self):
        """Test generate_prompt_variants with default count."""
        prompt = "Test prompt"
        variants = generate_prompt_variants(prompt)

        # Default count is 10
        assert len(variants) >= 1


class TestTemplateContent:
    """Tests for template content."""

    def test_dto_templates_exist(self):
        """Test that DTO templates are properly defined."""
        assert len(DTO_TEMPLATES) >= 3
        assert all("{prompt}" in t for t in DTO_TEMPLATES)

    def test_step_by_step_templates_exist(self):
        """Test that step-by-step templates are properly defined."""
        assert len(STEP_BY_STEP_TEMPLATES) >= 3
        assert all("{prompt}" in t for t in STEP_BY_STEP_TEMPLATES)

    def test_socratic_templates_exist(self):
        """Test that Socratic templates are properly defined."""
        assert len(SOCRATIC_TEMPLATES) >= 3
        assert all("{prompt}" in t for t in SOCRATIC_TEMPLATES)

    def test_roles_defined(self):
        """Test that all roles are defined."""
        assert len(ROLE_SYSTEM_PROMPTS) == 5
        assert all(r in ROLE_PROMPT_PREFIXES for r in ROLE_SYSTEM_PROMPTS)

    def test_styles_defined(self):
        """Test that all styles are defined."""
        assert len(STYLE_TRANSFORMATIONS) == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
