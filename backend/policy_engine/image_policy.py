"""Deterministic image preprocessing recommendations without execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, Optional

from backend.profiler.image_profiler import (
    ImageBasicProperties,
    ImageFinding,
    ImageIntensityStatistics,
    ImageProfileResult,
    ImageQualityIndicators,
)


Priority = Literal["high", "medium", "low"]
RiskLevel = Literal["low", "medium", "high"]
ApprovalStatus = Literal["pending", "approved", "rejected"]


@dataclass(frozen=True)
class ImagePolicyConfig:
    """Caller-controlled operation preferences and generic policy limits.

    Setting an option requests consideration, not execution or approval.
    ``normalization_output_range`` is expressed in normalized output units and
    is a desired output range, not an assumption about source image semantics.
    """

    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    clahe_minimum_contrast_std_normalized: Optional[float] = None
    normalization_output_range: Optional[tuple[float, float]] = None
    noise_assessment: Optional[str] = None
    denoising_method: Optional[str] = None
    denoising_parameters: dict[str, Any] = field(default_factory=dict)
    resize_target_size: Optional[tuple[int, int]] = None  # (width, height)
    preserve_aspect_ratio: bool = True
    resize_padding: Optional[str] = None
    resize_interpolation: Optional[str] = None
    require_grayscale: bool = False
    operation_risks: dict[str, RiskLevel] = field(default_factory=dict)
    operation_priorities: dict[str, Priority] = field(default_factory=dict)


@dataclass(frozen=True)
class ImagePolicyRecommendation:
    """One stable, approval-pending recommendation; never an execution record."""

    recommendation_id: str
    operation: str
    explanation: str
    supporting_evidence: dict[str, Any]
    suggested_parameters: dict[str, Any]
    risk_level: RiskLevel
    priority: Priority
    approval_status: ApprovalStatus = "pending"
    requires_user_approval: bool = True
    additional_configuration_needed: list[str] = field(default_factory=list)


@dataclass
class ImagePolicyResult:
    recommendations: list[ImagePolicyRecommendation]
    warnings: list[str]
    profile_findings_considered: list[str]
    policy_configuration: dict[str, Any]
    status: str
    recommendation_counts: dict[str, int] = field(default_factory=dict)


_OPERATIONS = {"clahe", "intensity_normalization", "denoising", "resizing", "grayscale_conversion"}


def _validate_config(config: ImagePolicyConfig) -> None:
    if not isinstance(config.clahe_clip_limit, (int, float)) or isinstance(config.clahe_clip_limit, bool) or not math.isfinite(float(config.clahe_clip_limit)) or config.clahe_clip_limit <= 0:
        raise ValueError("clahe_clip_limit must be finite and greater than zero")
    if (not isinstance(config.clahe_tile_grid_size, tuple) or len(config.clahe_tile_grid_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in config.clahe_tile_grid_size)):
        raise ValueError("clahe_tile_grid_size must contain two positive integers")
    threshold = config.clahe_minimum_contrast_std_normalized
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)) or not 0 <= threshold <= 1):
        raise ValueError("clahe_minimum_contrast_std_normalized must be None or between 0 and 1")
    output_range = config.normalization_output_range
    if output_range is not None and (not isinstance(output_range, tuple) or len(output_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in output_range)
            or output_range[0] >= output_range[1]):
        raise ValueError("normalization_output_range must be a finite increasing pair")
    target = config.resize_target_size
    if target is not None and (not isinstance(target, tuple) or len(target) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in target)):
        raise ValueError("resize_target_size must contain positive (width, height) integers")
    if config.noise_assessment is not None and (not isinstance(config.noise_assessment, str) or not config.noise_assessment.strip()):
        raise ValueError("noise_assessment must be None or a non-empty caller-supplied description")
    if config.denoising_method is not None and (not isinstance(config.denoising_method, str) or not config.denoising_method.strip()):
        raise ValueError("denoising_method must be None or a non-empty method name")
    if config.resize_padding is not None and (not isinstance(config.resize_padding, str) or not config.resize_padding.strip()):
        raise ValueError("resize_padding must be None or a non-empty preference")
    if config.resize_interpolation is not None and (not isinstance(config.resize_interpolation, str) or not config.resize_interpolation.strip()):
        raise ValueError("resize_interpolation must be None or a non-empty preference")
    for option_name, values, allowed in (
        ("operation_risks", config.operation_risks, {"low", "medium", "high"}),
        ("operation_priorities", config.operation_priorities, {"low", "medium", "high"}),
    ):
        if not isinstance(values, dict) or any(
            not isinstance(key, str) or key not in _OPERATIONS
            or not isinstance(value, str) or value not in allowed
            for key, value in values.items()
        ):
            raise ValueError(f"{option_name} must map supported operations to valid levels")
    if not isinstance(config.denoising_parameters, dict):
        raise ValueError("denoising_parameters must be a dictionary")
    if not isinstance(config.require_grayscale, bool) or not isinstance(config.preserve_aspect_ratio, bool):
        raise ValueError("boolean policy options must be bool values")


def _profile_evidence(profile: ImageProfileResult) -> tuple[dict[str, Any], set[str], list[str]]:
    quality = profile.quality_indicators
    findings = {finding.finding_id: finding for finding in profile.detected_characteristics}
    evidence: dict[str, Any] = {}
    for finding_id, finding in findings.items():
        evidence[finding_id] = dict(finding.evidence)
    # Include actual metrics even if a caller constructed a profile without findings.
    metrics = {
        "mean_brightness_normalized": quality.mean_brightness_normalized,
        "contrast_standard_deviation_normalized": quality.contrast_standard_deviation_normalized,
        "contrast_percentile_range_normalized": quality.contrast_percentile_range_normalized,
        "fraction_with_clipped_channels": quality.fraction_with_clipped_channels,
        "dtype": profile.basic_properties.dtype,
        "bit_depth": profile.basic_properties.bit_depth,
    }
    return {"findings": evidence, "metrics": metrics}, set(findings), list(findings)


def generate_image_policy(
    profile: ImageProfileResult,
    config: Optional[ImagePolicyConfig] = None,
) -> ImagePolicyResult:
    """Translate observed profile findings and explicit requests into suggestions.

    This function does not transform pixels, mutate the profile, or approve any
    operation. Denoising is suggested only when the caller supplies an explicit
    noise assessment; entropy and sharpness are not treated as noise evidence.
    """
    if not isinstance(profile, ImageProfileResult):
        raise TypeError("profile must be an ImageProfileResult returned by the image profiler")
    if (not isinstance(profile.basic_properties, ImageBasicProperties)
            or not isinstance(profile.quality_indicators, ImageQualityIndicators)
            or not isinstance(profile.intensity_statistics, ImageIntensityStatistics)
            or not isinstance(profile.detected_characteristics, list)
            or any(not isinstance(finding, ImageFinding) for finding in profile.detected_characteristics)
            or not isinstance(profile.warnings, list)
            or any(not isinstance(warning, str) for warning in profile.warnings)):
        raise ValueError("profile is missing valid image properties, statistics, findings, or warnings")
    if (profile.basic_properties.width <= 0 or profile.basic_properties.height <= 0
            or profile.basic_properties.channels not in {1, 3, 4}
            or not isinstance(profile.basic_properties.dtype, str)):
        raise ValueError("profile contains invalid image dimensions, channels, findings, or warnings")
    if config is None:
        config = ImagePolicyConfig()
    if not isinstance(config, ImagePolicyConfig):
        raise TypeError("config must be an ImagePolicyConfig")
    _validate_config(config)

    evidence, finding_ids, considered = _profile_evidence(profile)
    quality = profile.quality_indicators
    metrics = evidence["metrics"]
    warnings = list(profile.warnings)
    recommendations: list[ImagePolicyRecommendation] = []

    def add(operation: str, explanation: str, support: dict[str, Any], params: dict[str, Any],
            risk: RiskLevel, priority: Priority, missing: Optional[list[str]] = None) -> None:
        recommendations.append(ImagePolicyRecommendation(
            recommendation_id=f"image:{operation}", operation=operation,
            explanation=explanation, supporting_evidence=support,
            suggested_parameters=params,
            risk_level=config.operation_risks.get(operation, risk),
            priority=config.operation_priorities.get(operation, priority),
            additional_configuration_needed=missing or [],
        ))

    low_contrast = quality.low_contrast_candidate and "low_contrast_candidate" in finding_ids
    contrast = quality.contrast_standard_deviation_normalized
    if low_contrast and (config.clahe_minimum_contrast_std_normalized is None or contrast is None or contrast <= config.clahe_minimum_contrast_std_normalized):
        add("clahe", "The profiler identified a low-contrast candidate. CLAHE may improve local contrast, but can amplify noise, edges, and artifacts; inspect the result before use.",
            {"finding_id": "low_contrast_candidate", **evidence["findings"]["low_contrast_candidate"], "contrast_standard_deviation_normalized": contrast},
            {"clip_limit": config.clahe_clip_limit, "tile_grid_size": list(config.clahe_tile_grid_size)}, "medium", "medium")

    exposure_findings = [name for name in ("possible_underexposure", "possible_overexposure") if getattr(quality, name) and name in finding_ids]
    # A configured range is an explicit caller request. Exposure findings
    # alone do not invent a destination range.
    normalization_needed = config.normalization_output_range is not None
    if normalization_needed:
        output_range = list(config.normalization_output_range)
        add("intensity_normalization", "The caller explicitly configured an output range. This is a per-image mapping based on the observed intensity distribution; verify that rescaling preserves the source's intended intensity semantics.",
            {"finding_ids": exposure_findings, "mean_brightness_normalized": quality.mean_brightness_normalized,
             "observed_minimum": profile.intensity_statistics.minimum, "observed_maximum": profile.intensity_statistics.maximum,
             "source_dtype": profile.basic_properties.dtype, "source_bit_depth": profile.basic_properties.bit_depth},
            {"output_range": output_range, "scope": "per_image", "source_dtype": profile.basic_properties.dtype,
             "source_bit_depth": profile.basic_properties.bit_depth, "output_dtype": "caller/preprocessor choice"}, "high", "medium")

    if config.noise_assessment:
        add("denoising", "Denoising is considered only because the caller supplied this noise assessment. The profiler does not estimate noise reliably; denoising can erase meaningful edges and texture, so validate visually and against the task.",
            {"source": "caller_supplied_noise_assessment", "assessment": config.noise_assessment},
            {"method": config.denoising_method, **config.denoising_parameters}, "high", "low",
            [] if config.denoising_method else ["Choose a denoising method and validate its parameters."])

    if config.resize_target_size is not None:
        params: dict[str, Any] = {"target_size": list(config.resize_target_size), "preserve_aspect_ratio": config.preserve_aspect_ratio}
        if config.resize_padding is not None:
            params["padding"] = config.resize_padding
        if config.resize_interpolation is not None:
            params["interpolation"] = config.resize_interpolation
        add("resizing", "A target size was explicitly configured. Preserve aspect ratio according to the requested policy; resizing can alter spatial detail.",
            {"configured_target_size": list(config.resize_target_size), "source_width": profile.basic_properties.width, "source_height": profile.basic_properties.height},
            params, "medium", "medium")

    if config.require_grayscale and profile.basic_properties.channels > 1:
        add("grayscale_conversion", "The caller explicitly requires a grayscale workflow. Conversion discards color-channel information; confirm that this is appropriate for the downstream task.",
            {"source_channels": profile.basic_properties.channels, "source_mode": profile.basic_properties.decoded_mode,
             "workflow_requirement": True}, {"method": "explicitly choose a luminance conversion in the downstream preprocessor"}, "medium", "medium",
            ["Select and approve a grayscale conversion method."])

    counts = {
        "recommended": len(recommendations), "approved": 0, "rejected": 0,
        "pending_approval": len(recommendations), "executed": 0,
    }
    return ImagePolicyResult(
        recommendations=recommendations,
        warnings=warnings,
        profile_findings_considered=considered,
        policy_configuration=asdict(config),
        status="recommendations_pending_approval" if recommendations else "no_recommendations",
        recommendation_counts=counts,
    )
