"""
LLM Evaluation & Benchmarking Framework
========================================
A comprehensive toolkit for evaluating large language models across
multiple benchmarks, metrics, and providers.

Author: Vishnu Kumar A.K. <vishnukumarak2002@gmail.com>
License: MIT
"""

__version__ = "0.1.0"
__author__ = "Vishnu Kumar A.K."
__email__ = "vishnukumarak2002@gmail.com"

from src.models.base import BaseModel, ModelResponse, ModelConfig
from src.evaluator.runner import EvaluationRunner
from src.evaluator.reporter import EvaluationReporter

__all__ = [
    "__version__",
    "BaseModel",
    "ModelResponse",
    "ModelConfig",
    "EvaluationRunner",
    "EvaluationReporter",
]

