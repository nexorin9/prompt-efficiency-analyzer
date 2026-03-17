from setuptools import setup, find_packages

setup(
    name="prompt-efficiency-analyzer",
    version="0.1.0",
    description="A CLI tool that measures prompt quality by 'output efficiency cost'",
    author="Claude Agent",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "openai",
        "anthropic",
        "litellm",
        "numpy",
        "scikit-learn",
    ],
    entry_points={
        "console_scripts": [
            "prompt-analyzer=prompt_efficiency_analyzer.main:main",
            "prompt-efficiency-analyzer=prompt_efficiency_analyzer.main:main",
        ],
    },
)
