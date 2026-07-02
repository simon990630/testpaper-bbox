"""Testpaper BBox Objective — hardcoded workflow.

A code implementation of the `testpaper-bbox-objective` skill: given a
test-paper image and a set of target objective questions, it runs a
three-stage glm-5v-turbo pipeline (classify -> OCR -> route+generate) to
produce normalized bounding boxes, then crops them.

Public entry points live in :mod:`workflow.pipeline`.
"""

from .pipeline import (
    parse_intent,
    run_bbox_pipeline,
    answer_with_crops,
    QuestionResult,
    PipelineResult,
)

__all__ = [
    "parse_intent",
    "run_bbox_pipeline",
    "answer_with_crops",
    "QuestionResult",
    "PipelineResult",
]
