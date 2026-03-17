#!/usr/bin/env python3
"""
Configuration and presets system for Prompt Efficiency Analyzer.

Provides default settings, preset configurations, and config file support.
"""

import os
import json
import configparser
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional
from pathlib import Path

# Default configuration values
DEFAULT_CONFIG = {
    # API settings
    "default_model": "gpt-4",
    "default_temperature": 1.0,
    "max_retries": 3,
    "retry_delay_min": 1.0,
    "retry_delay_max": 10.0,

    # Evaluation settings
    "default_variants": 5,
    "min_variants": 3,
    "max_variants": 20,

    # Scoring weights
    "quality_weight": 0.5,
    "token_weight": 0.3,
    "cost_weight": 0.2,

    # Evaluation methods
    "default_variation_methods": ["synonym", "structure", "role", "style", "llm"],
    "use_llm_for_generation": True,
    "llm_temperature_range": [0.7, 1.3],

    # Output settings
    "output_format": "text",  # "text" or "json"
    "show_details": True,
    "show_patterns": True,

    # Presets configuration
    "presets": {
        "quick": {
            "variants": 3,
            "methods": ["synonym", "role"],
            " llm_generation": False,
            "temperature": 0.7,
        },
        "thorough": {
            "variants": 10,
            "methods": ["synonym", "structure", "role", "style", "llm"],
            "llm_generation": True,
            "temperature": 1.0,
        },
        "custom": {
            "variants": 5,
            "methods": ["synonym", "structure", "role", "style"],
            "llm_generation": True,
            "temperature": 0.8,
        },
    },
}

# Config file name
CONFIG_FILE_NAME = ".prompt_efficiency_rc"
CONFIG_FILE_NAMES = [".prompt_efficiency_rc", ".prompt_efficiency_rc"]

# Config directory (user home)
CONFIG_DIR = Path.home() / ".prompt_efficiency_analyzer"


@dataclass
class EvaluationPreset:
    """Evaluation preset configuration."""
    name: str
    variants: int = 5
    methods: List[str] = field(default_factory=lambda: ["synonym", "structure", "role", "style"])
    use_llm: bool = True
    temperature: float = 0.8
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "variants": self.variants,
            "methods": self.methods,
            "use_llm": self.use_llm,
            "temperature": self.temperature,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationPreset":
        return cls(
            name=data.get("name", "unnamed"),
            variants=data.get("variants", 5),
            methods=data.get("methods", ["synonym", "structure", "role", "style"]),
            use_llm=data.get("use_llm", True),
            temperature=data.get("temperature", 0.8),
            description=data.get("description", ""),
        )

    @classmethod
    def quick(cls) -> "EvaluationPreset":
        return cls(
            name="quick",
            variants=3,
            methods=["synonym", "role"],
            use_llm=False,
            temperature=0.7,
            description="Fast evaluation with minimal variants",
        )

    @classmethod
    def thorough(cls) -> "EvaluationPreset":
        return cls(
            name="thorough",
            variants=10,
            methods=["synonym", "structure", "role", "style", "llm"],
            use_llm=True,
            temperature=1.0,
            description="Comprehensive evaluation with maximum variants",
        )

    @classmethod
    def custom(cls) -> "EvaluationPreset":
        return cls(
            name="custom",
            variants=5,
            methods=["synonym", "structure", "role", "style"],
            use_llm=True,
            temperature=0.8,
            description="Balanced evaluation with moderate variants",
        )


@dataclass
class Config:
    """Main configuration class."""
    # API settings
    default_model: str = DEFAULT_CONFIG["default_model"]
    default_temperature: float = DEFAULT_CONFIG["default_temperature"]
    max_retries: int = DEFAULT_CONFIG["max_retries"]
    retry_delay_min: float = DEFAULT_CONFIG["retry_delay_min"]
    retry_delay_max: float = DEFAULT_CONFIG["retry_delay_max"]

    # Evaluation settings
    default_variants: int = DEFAULT_CONFIG["default_variants"]
    min_variants: int = DEFAULT_CONFIG["min_variants"]
    max_variants: int = DEFAULT_CONFIG["max_variants"]

    # Scoring weights
    quality_weight: float = DEFAULT_CONFIG["quality_weight"]
    token_weight: float = DEFAULT_CONFIG["token_weight"]
    cost_weight: float = DEFAULT_CONFIG["cost_weight"]

    # Variation methods
    default_variation_methods: List[str] = field(
        default_factory=lambda: DEFAULT_CONFIG["default_variation_methods"]
    )
    use_llm_for_generation: bool = DEFAULT_CONFIG["use_llm_for_generation"]
    llm_temperature_range: List[float] = field(
        default_factory=lambda: DEFAULT_CONFIG["llm_temperature_range"]
    )

    # Output settings
    output_format: str = DEFAULT_CONFIG["output_format"]
    show_details: bool = DEFAULT_CONFIG["show_details"]
    show_patterns: bool = DEFAULT_CONFIG["show_patterns"]

    # Presets
    presets: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: DEFAULT_CONFIG["presets"]
    )

    # Custom presets storage
    custom_presets: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "default_model": self.default_model,
            "default_temperature": self.default_temperature,
            "max_retries": self.max_retries,
            "retry_delay_min": self.retry_delay_min,
            "retry_delay_max": self.retry_delay_max,
            "default_variants": self.default_variants,
            "min_variants": self.min_variants,
            "max_variants": self.max_variants,
            "quality_weight": self.quality_weight,
            "token_weight": self.token_weight,
            "cost_weight": self.cost_weight,
            "default_variation_methods": self.default_variation_methods,
            "use_llm_for_generation": self.use_llm_for_generation,
            "llm_temperature_range": self.llm_temperature_range,
            "output_format": self.output_format,
            "show_details": self.show_details,
            "show_patterns": self.show_patterns,
            "presets": self.presets,
            "custom_presets": self.custom_presets,
        }

    def get_preset(self, name: str) -> Optional[EvaluationPreset]:
        """Get a preset by name."""
        # Check custom presets first
        if name in self.custom_presets:
            return EvaluationPreset.from_dict(self.custom_presets[name])

        # Check built-in presets
        builtin_config = self.presets.get(name)
        if builtin_config:
            return EvaluationPreset(
                name=name,
                variants=builtin_config.get("variants", 5),
                methods=builtin_config.get("methods", ["synonym"]),
                use_llm=builtin_config.get("use_llm", False),
                temperature=builtin_config.get("temperature", 0.8),
                description=self._get_preset_description(name),
            )

        return None

    def _get_preset_description(self, name: str) -> str:
        """Get description for built-in preset."""
        descriptions = {
            "quick": "Fast evaluation with minimal variants",
            "thorough": "Comprehensive evaluation with maximum variants",
            "custom": "Balanced evaluation with moderate variants",
            "default": "Standard evaluation settings",
        }
        return descriptions.get(name, "")

    def list_presets(self) -> List[str]:
        """List all available preset names."""
        return list(self.presets.keys()) + list(self.custom_presets.keys())

    def save_custom_preset(self, preset: EvaluationPreset) -> bool:
        """Save a custom preset."""
        self.custom_presets[preset.name] = preset.to_dict()
        return True

    def delete_custom_preset(self, name: str) -> bool:
        """Delete a custom preset."""
        if name in self.custom_presets:
            del self.custom_presets[name]
            return True
        return False

    def validate_variant_count(self, count: int) -> int:
        """Validate and adjust variant count."""
        return max(self.min_variants, min(self.max_variants, count))


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get or create the global config instance."""
    global _config
    if _config is None:
        _config = Config()

        # Try to load from config file
        load_config_file(_config)

    return _config


def load_config_file(config: Config) -> bool:
    """Load configuration from config file."""
    config_path = find_config_file()
    if config_path is None:
        return False

    try:
        # Try JSON format first
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Update config from loaded data
        _update_config_from_dict(config, data)
        return True
    except (json.JSONDecodeError, IOError):
        # Try INI format as fallback
        try:
            parser = configparser.ConfigParser()
            parser.read(config_path, encoding="utf-8")

            # Parse INI file
            if parser.has_section("api"):
                if parser.has_option("api", "default_model"):
                    config.default_model = parser.get("api", "default_model")
                if parser.has_option("api", "default_temperature"):
                    config.default_temperature = parser.getfloat("api", "default_temperature")

            if parser.has_section("evaluation"):
                if parser.has_option("evaluation", "default_variants"):
                    config.default_variants = parser.getint("evaluation", "default_variants")

            return True
        except Exception:
            return False


def _update_config_from_dict(config: Config, data: Dict[str, Any]) -> None:
    """Update config from dictionary."""
    for key, value in data.items():
        if hasattr(config, key):
            setattr(config, key, value)


def find_config_file() -> Optional[Path]:
    """Find configuration file in standard locations."""
    # Check current directory
    for name in CONFIG_FILE_NAMES:
        config_path = Path.cwd() / name
        if config_path.exists():
            return config_path

    # Check config directory
    for name in CONFIG_FILE_NAMES:
        config_path = CONFIG_DIR / name
        if config_path.exists():
            return config_path

    return None


def save_config_file(config: Config) -> Path:
    """Save configuration to config file."""
    # Ensure config directory exists
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    config_path = CONFIG_DIR / CONFIG_FILE_NAME

    # Save as JSON
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=2, ensure_ascii=False)

    return config_path


def get_preset_config(preset_name: str) -> Dict[str, Any]:
    """Get configuration values for a named preset."""
    config = get_config()
    preset = config.get_preset(preset_name)

    if preset:
        return {
            "variants": preset.variants,
            "methods": preset.methods,
            "use_llm": preset.use_llm,
            "temperature": preset.temperature,
        }

    # Default fallback
    return {
        "variants": config.default_variants,
        "methods": config.default_variation_methods,
        "use_llm": config.use_llm_for_generation,
        "temperature": config.default_temperature,
    }
