#!/usr/bin/env python3
"""
Prompt Variant Generator

Creates diverse prompt variations using multiple transformation strategies:
- Synonym replacement
- Structure variation (DTO, Step-by-step, Socratic)
- Role variation (expert, teacher, friend, critic, assistant)
- Style variation (formal/informal, concise/elaborate)
"""

import random
import re
from dataclasses import dataclass
from typing import List, Set, Optional, Dict
from nltk.corpus import wordnet
from utils.api_client import LLMClient, LLMResponse


# Set up wordnet (download if needed)
try:
    wordnet.ensure_loaded()
except:
    import nltk
    nltk.download('wordnet', quiet=True)
    wordnet.ensure_loaded()


#DIRECTOBJECT  - 直接输出目标 (DTO)
DTO_TEMPLATES = [
    "Directly answer: {prompt}",
    "Output exactly: {prompt}",
    "Provide a direct response to: {prompt}",
    "Answer immediately without explanation: {prompt}",
    "Give the shortest correct answer to: {prompt}",
]

#Step-by-step Templates
STEP_BY_STEP_TEMPLATES = [
    "Let's solve this step by step. First, understand the problem: {prompt}. Then, work through the solution carefully.",
    "Break this down into steps to solve: {prompt}",
    "Step 1: Analyze {prompt}. Step 2: Consider all aspects. Step 3: Provide a comprehensive answer.",
    "Solve the following problem by thinking through it carefully: {prompt}",
    "Methodically approach {prompt} and provide a thorough solution.",
]

# Socratic method templates
SOCRATIC_TEMPLATES = [
    "Use the Socratic method to explore: {prompt}. Ask guiding questions to help the learner discover the answer.",
    "Turn {prompt} into a Socratic dialogue. Encourage critical thinking through questioning.",
    "Use Socratic questioning to examine: {prompt}. Focus on probing assumptions and exploring implications.",
    "Approach {prompt} through Socratic dialogue - ask questions that lead to deeper understanding.",
    "Transform {prompt} into a Socratic exploration. Emphasize questioning over direct answers.",
]


# Role templates - each role has different warming
ROLE_SYSTEM_PROMPTS = {
    "expert": "You are an expert in this field with deep knowledge and precision.",
    "teacher": "You are a patient teacher who explains concepts clearly and encourages learning.",
    "friend": "You are a helpful friend speaking casually and observationally.",
    "critic": "You are a critical thinker who questions assumptions and looks for flaws.",
    "assistant": "You are a general-purpose helpful assistant focused on being useful.",
}

ROLE_PROMPT_PREFIXES = {
    "expert": "[Expert Mode] Based on your deep expertise:\n",
    "teacher": "[Teacher Mode] Let me explain this concept:\n",
    "friend": "[Friend Mode] Here's my take on this:\n",
    "critic": "[Critic Mode] Let me examine this critically:\n",
    "assistant": "[Assistant Mode] I'll help you with this:\n",
}


# Style variations
STYLE_TRANSFORMATIONS = {
    "formal": {
        "rewrites": {
            "hi": "hello",
            "hello": "greetings",
            "thanks": "thank you",
            "save": "preserve",
            "get": "obtain",
            "use": "utilize",
            "tell": "inform",
            "ask": "inquire",
            "help": "assist",
            "show": "demonstrate",
        },
        "style": "formal",
    },
    "informal": {
        "rewrites": {
            "hello": "hi",
            "greetings": "hey",
            "thank you": "thanks",
            "preserve": "save",
            "obtain": "get",
            "utilize": "use",
            "inform": "tell",
            "inquire": "ask",
            "assist": "help",
            "demonstrate": "show",
        },
        "style": "informal",
    },
    "concise": {
        "rewrites": {
            "in order to": "to",
            "due to the fact that": "because",
            "at this point in time": "now",
            "it is important to note that": "note",
            "in conclusion": "finally",
        },
        "style": "concise",
    },
    "elaborate": {
        "rewrites": {
            "to": "in order to",
            "because": "due to the fact that",
            "now": "at this point in time",
            "note": "it is important to note that",
            "finally": "in conclusion",
        },
        "style": "elaborate",
    },
}


@dataclass
class PromptVariant:
    """Represents a generated prompt variant."""
    prompt: str
    method: str
    variant_id: str
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class PromptVariantGenerator:
    """
    Generates diverse prompt variations using multiple transformation strategies.
    """

    def __init__(self, api_client: Optional[LLMClient] = None):
        """
        Initialize the generator.

        Args:
            api_client: Optional LLMClient for LLM-driven transformations
        """
        self.api_client = api_client
        self._variant_counter = 0

    def _generate_variant_id(self) -> str:
        """Generate a unique variant ID."""
        self._variant_counter += 1
        return f"variant_{self._variant_counter}_{random.randint(1000, 9999)}"

    def synonym_replacement(self, prompt: str, replacement_rate: float = 0.3) -> List[str]:
        """
        Replace words with synonyms using WordNet.

        Args:
            prompt: Original prompt
            replacement_rate: Fraction of words to replace (0.0 to 1.0)

        Returns:
            List of prompts with synonym replacements
        """
        # Tokenize (simple split for now)
        words = prompt.split()
        num_replacements = max(1, int(len(words) * replacement_rate))

        variants = []

        # Try multiple replacement iterations
        for _ in range(3):
            synonym_prompt = words.copy()
            replaced = 0
            indices_to_replace = random.sample(range(len(words)), min(num_replacements, len(words)))

            for idx in indices_to_replace:
                word = words[idx]
                # Get wordnet synonyms
                synonyms = []
                for synset in wordnet.synsets(word):
                    for lemma in synset.lemmas():
                        synonym = lemma.name().replace('_', ' ')
                        if synonym.lower() != word.lower():
                            synonyms.append(synonym)

                if synonyms:
                    synonym_prompt[idx] = random.choice(synonyms)
                    replaced += 1

            if replaced > 0:
                variant = ' '.join(synonym_prompt)
                # Clean up spacing issues
                variant = re.sub(r'\s+', ' ', variant).strip()
                variants.append(variant)

        return variants[:3]  # Return up to 3 unique variants

    def llm_rephrasing(self, prompt: str, count: int = 3, temperature: float = 0.7) -> List[str]:
        """
        Use LLM to rephrase the prompt in different ways.

        Args:
            prompt: Original prompt
            count: Number of variants to generate
            temperature: Temperature for generation diversity

        Returns:
            List of rephrased prompts
        """
        if not self.api_client:
            return []

        system_prompt = """You are a prompt engineering expert. Your task is to rephrase given prompts
while preserving the core intent. Generate creative but equivalent variations that maintain the same
objective while using different wording."""

        rephrase_prompt = f"""Please rephrase the following prompt in {count} different ways.
Each version should:
- Preserve the core intent and requirements
- Use different wording and structure
- Be equally effective for the target LLM

Original prompt: "{prompt}"

Return ONLY the {count} rephrased prompts, one per line, numbered 1-{count}.
Do not include any other text."""

        try:
            response = self.api_client.call_model(
                prompt=rephrase_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=500,
            )

            # Parse the response
            variants = []
            for line in response.text.strip().split('\n'):
                line = line.strip()
                # Clean up numbering if present
                line = re.sub(r'^\d+[\).\s]*', '', line).strip()
                if line and len(line) > 10:  # Filter out very short lines
                    variants.append(line)

            return variants[:count]

        except Exception:
            return []

    def structure_variation(self, prompt: str) -> List[str]:
        """
        Create variants by changing the response structure.

        Methods:
        - DTO (Direct Output): Get straight to the point
        - Step-by-step: Break down the reasoning
        - Socratic: Use questioning to guide

        Args:
            prompt: Original prompt

        Returns:
            List of structurally varied prompts
        """
        variants = []

        # DTO variants
        for template in DTO_TEMPLATES:
            variants.append(template.format(prompt=prompt))

        # Step-by-step variants
        for template in STEP_BY_STEP_TEMPLATES:
            variants.append(template.format(prompt=prompt))

        # Socratic variants
        for template in SOCRATIC_TEMPLATES:
            variants.append(template.format(prompt=prompt))

        return variants

    def role_variation(self, prompt: str) -> List[str]:
        """
        Create variants by changing the assumed persona/role.

        Args:
            prompt: Original prompt

        Returns:
            List of role-variant prompts
        """
        variants = []

        for role, system_prompt in ROLE_SYSTEM_PROMPTS.items():
            role_prompt = ROLE_PROMPT_PREFIXES[role] + prompt
            variants.append(role_prompt)

        return variants

    def style_variation(self, prompt: str) -> List[str]:
        """
        Create variants by changing the writing style.

        Args:
            prompt: Original prompt

        Returns:
            List of style-variant prompts
        """
        variants = []

        for style_name, transformation in STYLE_TRANSFORMATIONS.items():
            style_prompt = prompt

            # Apply rewrites
            for target, replacement in transformation["rewrites"].items():
                #_CASE_insensitive replacement
                pattern = re.compile(re.escape(target), re.IGNORECASE)
                style_prompt = pattern.sub(replacement, style_prompt)

            variants.append(f"[{style_name.capitalize()} Style] {style_prompt}")

        return variants

    def generate_variants(
        self,
        base_prompt: str,
        count: int = 10,
        methods: Optional[List[str]] = None,
        use_llm: bool = True,
        llm_temp: float = 0.8,
    ) -> List[PromptVariant]:
        """
        Generate a diverse set of prompt variants.

        Args:
            base_prompt: The original prompt to vary
            count: Target number of variants to generate
            methods: List of methods to use ['synonym', 'structure', 'role', 'style', 'llm']
            use_llm: Whether to use LLM for rephrasing (if available)
            llm_temp: Temperature for LLM transformations

        Returns:
            List of unique PromptVariant objects
        """
        if methods is None:
            methods = ['synonym', 'structure', 'role', 'style', 'llm']

        if not base_prompt:
            return []

        variants: Set[str] = set()
        variant_objects: List[PromptVariant] = []

        # Track which methods have been used for diversity
        methods_used: Set[str] = set()

        # Always include the original
        variants.add(base_prompt)

        # Synonym replacement
        if 'synonym' in methods:
            synonym_results = self.synonym_replacement(base_prompt)
            for text in synonym_results:
                if text not in variants:
                    variants.add(text)
                    variant_objects.append(PromptVariant(
                        prompt=text,
                        method="synonym_replacement",
                        variant_id=self._generate_variant_id(),
                        metadata={"source": "synonym"}
                    ))
                    methods_used.add("synonym")

        # Structure variation
        if 'structure' in methods:
            structure_results = self.structure_variation(base_prompt)
            for text in structure_results:
                if text not in variants:
                    variants.add(text)
                    variant_objects.append(PromptVariant(
                        prompt=text,
                        method="structure_variation",
                        variant_id=self._generate_variant_id(),
                        metadata={"structure_type": text.split('[')[0].strip()} if '[' in text else None
                    ))
                    methods_used.add("structure")

        # Role variation
        if 'role' in methods:
            role_results = self.role_variation(base_prompt)
            for text in role_results:
                if text not in variants:
                    variants.add(text)
                    variant_objects.append(PromptVariant(
                        prompt=text,
                        method="role_variation",
                        variant_id=self._generate_variant_id(),
                        metadata={"role": text.split('[')[0].strip()} if '[' in text else None
                    ))
                    methods_used.add("role")

        # Style variation
        if 'style' in methods:
            style_results = self.style_variation(base_prompt)
            for text in style_results:
                if text not in variants:
                    variants.add(text)
                    variant_objects.append(PromptVariant(
                        prompt=text,
                        method="style_variation",
                        variant_id=self._generate_variant_id(),
                        metadata={"style": text.split('[')[1].split(']')[0]} if '[' in text else None
                    ))
                    methods_used.add("style")

        # LLM rephrasing (if available and requested)
        if use_llm and ('llm' in methods) and self.api_client:
            try:
                llm_results = self.llm_rephrasing(base_prompt, count=3, temperature=llm_temp)
                for text in llm_results:
                    if text not in variants:
                        variants.add(text)
                        variant_objects.append(PromptVariant(
                            prompt=text,
                            method="llm_rephrasing",
                            variant_id=self._generate_variant_id(),
                            metadata={"temperature": llm_temp}
                        ))
                        methods_used.add("llm")
            except Exception:
                pass  # LLM failed, continue with other methods

        # If we don't have enough variants, use LLM with higher temp
        while len(variant_objects) < count and use_llm and self.api_client:
            try:
                llm_results = self.llm_rephrasing(
                    base_prompt,
                    count=min(count - len(variant_objects) + 1, 5),
                    temperature=llm_temp + 0.3
                )
                for text in llm_results:
                    if text not in variants and len(variant_objects) < count:
                        variants.add(text)
                        variant_objects.append(PromptVariant(
                            prompt=text,
                            method="llm_rephrasing_diverse",
                            variant_id=self._generate_variant_id(),
                            metadata={"temperature": llm_temp + 0.3}
                        ))
            except Exception:
                break

        # If still not enough, create simple variations
        while len(variant_objects) < count:
            simple_prompt = f"{base_prompt} (Variant {len(variant_objects) + 1})"
            if simple_prompt not in variants:
                variants.add(simple_prompt)
                variant_objects.append(PromptVariant(
                    prompt=simple_prompt,
                    method="simple_augmentation",
                    variant_id=self._generate_variant_id(),
                    metadata={"source": "simple"}
                ))

        return variant_objects[:count]

    def deduplicate_variants(self, variants: List[PromptVariant]) -> List[PromptVariant]:
        """
        Remove near-duplicate variants based on text similarity.

        Args:
            variants: List of PromptVariant objects

        Returns:
            List of unique variants
        """
        unique_prompts: Set[str] = set()
        result: List[PromptVariant] = []

        for variant in variants:
            prompt = variant.prompt.strip().lower()

            # Remove extra whitespace for comparison
            normalized = ' '.join(prompt.split())

            # Simple textual similarity check
            is_duplicate = False
            for existing in unique_prompts:
                if self._similarity_score(normalized, existing) > 0.85:
                    is_duplicate = True
                    break

            if not is_duplicate and normalized not in unique_prompts:
                unique_prompts.add(normalized)
                result.append(variant)

        return result

    def _similarity_score(self, text1: str, text2: str) -> float:
        """
        Calculate simple similarity score between two texts.

        Uses word overlap as a proxy for similarity.
        """
        words1 = set(text1.split())
        words2 = set(text2.split())

        if not words1 or not words2:
            return 0.0

        intersection = words1 & words2
        union = words1 | words2

        return len(intersection) / len(union) if union else 0.0

    def get_variant_summary(self, variants: List[PromptVariant]) -> Dict:
        """Get summary statistics for a set of variants."""
        methods = {}
        for v in variants:
            m = v.method
            methods[m] = methods.get(m, 0) + 1

        return {
            "total_variants": len(variants),
            "methods_used": methods,
            "avg_length": sum(len(v.prompt) for v in variants) / max(len(variants), 1),
        }


# Convenience function for quick use
def generate_prompt_variants(
    base_prompt: str,
    count: int = 10,
    methods: Optional[List[str]] = None,
    use_llm: bool = True,
) -> List[PromptVariant]:
    """
    Convenience function to generate prompt variants.

    Args:
        base_prompt: Original prompt
        count: Number of variants
        methods: List of methods to use
        use_llm: Whether to use LLM for additional variants

    Returns:
        List of PromptVariant objects
    """
    generator = PromptVariantGenerator()
    return generator.generate_variants(
        base_prompt=base_prompt,
        count=count,
        methods=methods,
        use_llm=use_llm,
    )


if __name__ == "__main__":
    # Test the generator
    print("Testing PromptVariantGenerator...")

    test_prompt = "Explain how neural networks learn from data"
    generator = PromptVariantGenerator()

    print(f"\nBase prompt: {test_prompt}\n")

    # Test each method
    print("=== Structure Variations ===")
    for v in generator.structure_variation(test_prompt):
        print(f"- {v}")

    print("\n=== Role Variations ===")
    for v in generator.role_variation(test_prompt):
        print(f"- {v}")

    print("\n=== Style Variations ===")
    for v in generator.style_variation(test_prompt):
        print(f"- {v}")

    print("\n=== Full Generation ===")
    variants = generator.generate_variants(test_prompt, count=8)
    for v in variants:
        print(f"[{v.method}] {v.prompt}")
