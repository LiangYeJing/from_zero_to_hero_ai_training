"""Modular data collection and preparation pipeline."""

from data_pipeline.core.context import PipelineContext
from data_pipeline.core.result import StageResult
from data_pipeline.pipeline.engine import Pipeline

__all__ = ["Pipeline", "PipelineContext", "StageResult"]
