"""Pluggable, Cost-Tiered Three-Modality Auto-Judge Subsystem (Text / Image / Video)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "AutoJudgeEngine": (".image_judge", "AutoJudgeEngine"),
    "AutoJudgeResult": (".image_judge", "AutoJudgeResult"),
    "CalibrationMetrics": (".image_judge", "CalibrationMetrics"),
    "PairwiseJudgeResult": (".image_judge", "PairwiseJudgeResult"),
    "RubricScores": (".image_judge", "RubricScores"),
    "compute_calibration_metrics": (".image_judge", "compute_calibration_metrics"),
    "AhoCorasickMatcher": (".l1_operators", "AhoCorasickMatcher"),
    "register_default_l1_text_operators": (".l1_operators", "register_default_l1_text_operators"),
    "register_default_l1_visual_operators": (".l1_operators", "register_default_l1_visual_operators"),
    "JudgeCostTier": (".operators", "JudgeCostTier"),
    "JudgeExecutionContext": (".operators", "JudgeExecutionContext"),
    "JudgeOperatorOutput": (".operators", "JudgeOperatorOutput"),
    "JudgeOperatorRegistry": (".operators", "JudgeOperatorRegistry"),
    "JudgeOperatorSpec": (".operators", "JudgeOperatorSpec"),
    "JudgePipelineResult": (".operators", "JudgePipelineResult"),
    "JudgeRole": (".operators", "JudgeRole"),
    "TextAutoJudgeEngine": (".text_judge", "TextAutoJudgeEngine"),
    "TextAutoJudgeResult": (".text_judge", "TextAutoJudgeResult"),
    "TextJudgeContext": (".text_judge", "TextJudgeContext"),
    "TextJudgeOperatorRegistry": (".text_judge", "TextJudgeOperatorRegistry"),
    "TextJudgeOperatorSpec": (".text_judge", "TextJudgeOperatorSpec"),
    "TextRubricScores": (".text_judge", "TextRubricScores"),
    "VideoAutoJudgeEngine": (".video_judge", "VideoAutoJudgeEngine"),
    "VideoAutoJudgeResult": (".video_judge", "VideoAutoJudgeResult"),
    "VideoJudgeContext": (".video_judge", "VideoJudgeContext"),
    "VideoJudgeOperatorRegistry": (".video_judge", "VideoJudgeOperatorRegistry"),
    "VideoJudgeOperatorSpec": (".video_judge", "VideoJudgeOperatorSpec"),
    "VideoProbeInfo": (".video_judge", "VideoProbeInfo"),
    "VideoRubricScores": (".video_judge", "VideoRubricScores"),
    "probe_video_metadata": (".video_judge", "probe_video_metadata"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
