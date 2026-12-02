"""Deterministic image preprocessing recommendations without execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, Optional

from backend.denoising_validation import validate_denoising_parameters
from backend.policy_engine.image_requirements import (
    ColorRepresentationRequirement,
    ExternalNoiseAssessmentRequirement,
    ImageAspectRatioRequirement,
    ImageDataTypeRequirement,
    ImageDimensionRequirement,
    ImageIntensityRangeRequirement,
    ImageRequirementCheck,
    ImageWorkflowRequirements,
)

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
    decision_trace: list["ImagePolicyDecisionTrace"] = field(default_factory=list)
    requirement_checks: list[ImageRequirementCheck] = field(default_factory=list)


DecisionStatus = Literal[
    "rule_not_applicable",
    "evidence_insufficient",
    "caller_configuration_missing",
    "invalid_configuration",
    "recommendation_generated",
    "requirement_satisfied",
    "requirement_mismatch",
    "unsupported_requirement",
]


@dataclass(frozen=True)
class ImagePolicyDecisionTrace:
    """Auditable outcome for one policy rule evaluation."""

    rule_id: str
    operation: str
    status: DecisionStatus
    reason: str
    evidence_required: list[str] = field(default_factory=list)
    evidence_present: list[str] = field(default_factory=list)
    evidence_missing: list[str] = field(default_factory=list)
    configuration_required: list[str] = field(default_factory=list)
    configuration_missing: list[str] = field(default_factory=list)
    configuration_used: dict[str, Any] = field(default_factory=dict)
    recommendation_id: Optional[str] = None
    requirement_id: Optional[str] = None


class ImagePolicyConfigurationError(ValueError):
    """Invalid policy settings, with a structured trace for the rejected rule."""

    def __init__(self, message: str, decision_trace: list[ImagePolicyDecisionTrace]):
        super().__init__(message)
        self.decision_trace = decision_trace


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
    if config.denoising_method is not None and not isinstance(config.denoising_method, str):
        raise ValueError("denoising_method must be None or a supported method name")
    if config.denoising_method is not None and not config.denoising_method.strip():
        raise ValueError("denoising_method must be None or a supported method name")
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
    try:
        validate_denoising_parameters(
            config.denoising_method, config.denoising_parameters, allow_incomplete=True,
        )
    except ValueError as error:
        raise ImagePolicyConfigurationError(
            str(error),
            [ImagePolicyDecisionTrace(
                rule_id="denoising_configuration",
                operation="denoising",
                status="invalid_configuration",
                reason=str(error),
                configuration_required=["denoising_method", "kernel_size", "sigma (Gaussian only)"],
                configuration_used={
                    "denoising_method": config.denoising_method,
                    "denoising_parameters": dict(config.denoising_parameters)
                    if isinstance(config.denoising_parameters, dict) else config.denoising_parameters,
                },
            )],
        ) from error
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
    try:
        _validate_config(config)
    except ImagePolicyConfigurationError:
        raise
    except ValueError as error:
        raise ImagePolicyConfigurationError(
            str(error),
            [ImagePolicyDecisionTrace(
                rule_id="policy_configuration",
                operation="configuration",
                status="invalid_configuration",
                reason=str(error),
            )],
        ) from error

    evidence, finding_ids, considered = _profile_evidence(profile)
    quality = profile.quality_indicators
    metrics = evidence["metrics"]
    warnings = list(profile.warnings)
    recommendations: list[ImagePolicyRecommendation] = []
    decision_trace: list[ImagePolicyDecisionTrace] = []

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
    clahe_evidence_required = ["quality.low_contrast_candidate", "finding:low_contrast_candidate"]
    clahe_evidence_present = [
        f"quality.low_contrast_candidate={quality.low_contrast_candidate}"
    ]
    if "low_contrast_candidate" in finding_ids:
        clahe_evidence_present.append("finding:low_contrast_candidate")
    clahe_threshold_passes = (
        config.clahe_minimum_contrast_std_normalized is None
        or contrast is None
        or contrast <= config.clahe_minimum_contrast_std_normalized
    )
    if low_contrast and clahe_threshold_passes:
        add("clahe", "The profiler identified a low-contrast candidate. CLAHE may improve local contrast, but can amplify noise, edges, and artifacts; inspect the result before use.",
            {"finding_id": "low_contrast_candidate", **evidence["findings"]["low_contrast_candidate"], "contrast_standard_deviation_normalized": contrast},
            {"clip_limit": config.clahe_clip_limit, "tile_grid_size": list(config.clahe_tile_grid_size)}, "medium", "medium")
        decision_trace.append(ImagePolicyDecisionTrace(
            "low_contrast_clahe", "clahe", "recommendation_generated",
            "The profile's low-contrast flag and finding matched the configured policy limit.",
            clahe_evidence_required, clahe_evidence_present,
            configuration_used={"clahe_minimum_contrast_std_normalized": config.clahe_minimum_contrast_std_normalized},
            recommendation_id="image:clahe",
        ))
    elif quality.low_contrast_candidate and "low_contrast_candidate" not in finding_ids:
        decision_trace.append(ImagePolicyDecisionTrace(
            "low_contrast_clahe", "clahe", "evidence_insufficient",
            "The profiler flag is present but its supporting finding is missing.",
            clahe_evidence_required, clahe_evidence_present,
            ["finding:low_contrast_candidate"],
        ))
    elif low_contrast and not clahe_threshold_passes:
        decision_trace.append(ImagePolicyDecisionTrace(
            "low_contrast_clahe", "clahe", "rule_not_applicable",
            "Measured contrast is above the caller-configured CLAHE minimum-contrast limit.",
            clahe_evidence_required, clahe_evidence_present,
            configuration_required=["clahe_minimum_contrast_std_normalized"],
            configuration_used={"clahe_minimum_contrast_std_normalized": config.clahe_minimum_contrast_std_normalized,
                                "contrast_standard_deviation_normalized": contrast},
        ))
    else:
        decision_trace.append(ImagePolicyDecisionTrace(
            "low_contrast_clahe", "clahe", "rule_not_applicable",
            "The profile does not identify a low-contrast candidate.",
            clahe_evidence_required, clahe_evidence_present,
            configuration_used={"clahe_minimum_contrast_std_normalized": config.clahe_minimum_contrast_std_normalized},
        ))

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
        decision_trace.append(ImagePolicyDecisionTrace(
            "configured_intensity_normalization", "intensity_normalization", "recommendation_generated",
            "The caller configured an output range; profile measurements are supporting context, not a trigger.",
            configuration_required=["normalization_output_range"],
            configuration_used={"normalization_output_range": output_range},
            recommendation_id="image:intensity_normalization",
        ))
    else:
        decision_trace.append(ImagePolicyDecisionTrace(
            "configured_intensity_normalization", "intensity_normalization", "caller_configuration_missing",
            "No output range was supplied; exposure findings do not select a destination range.",
            configuration_required=["normalization_output_range"],
            configuration_missing=["normalization_output_range"],
            evidence_present=exposure_findings,
        ))

    denoising_missing: list[str] = []
    if not config.noise_assessment:
        denoising_missing.append("noise_assessment")
    if config.denoising_method is None:
        denoising_missing.append("denoising_method")
    parameter_missing = validate_denoising_parameters(
        config.denoising_method, config.denoising_parameters, allow_incomplete=True,
    )
    denoising_missing.extend(
        f"denoising_parameters.{name}" for name in parameter_missing if name != "method"
    )
    if config.denoising_method is None and "method" in parameter_missing:
        denoising_missing.append("denoising_method")
    if config.noise_assessment and not denoising_missing:
        add("denoising", "Denoising is considered only because the caller supplied this noise assessment. The profiler does not estimate noise reliably; denoising can erase meaningful edges and texture, so validate visually and against the task.",
            {"source": "caller_supplied_noise_assessment", "assessment": config.noise_assessment},
            {"method": config.denoising_method, **config.denoising_parameters}, "high", "low",
            [])
        decision_trace.append(ImagePolicyDecisionTrace(
            "caller_assessed_denoising", "denoising", "recommendation_generated",
            "Caller noise assessment and all method-specific preprocessing parameters are present and valid.",
            configuration_required=["noise_assessment", "denoising_method", "denoising_parameters.kernel_size"]
                + (["denoising_parameters.sigma"] if config.denoising_method == "gaussian" else []),
            configuration_used={"noise_assessment": config.noise_assessment,
                                "method": config.denoising_method,
                                **config.denoising_parameters},
            recommendation_id="image:denoising",
        ))
    else:
        decision_trace.append(ImagePolicyDecisionTrace(
            "caller_assessed_denoising", "denoising", "caller_configuration_missing",
            "Denoising requires explicit caller noise assessment and complete method-specific parameters.",
            configuration_required=["noise_assessment", "denoising_method", "denoising_parameters.kernel_size"]
                + (["denoising_parameters.sigma"] if config.denoising_method == "gaussian" else []),
            configuration_missing=sorted(set(denoising_missing)),
            configuration_used={"noise_assessment": config.noise_assessment,
                                "method": config.denoising_method,
                                **config.denoising_parameters},
        ))

    if config.resize_target_size is not None:
        params: dict[str, Any] = {"target_size": list(config.resize_target_size), "preserve_aspect_ratio": config.preserve_aspect_ratio}
        if config.resize_padding is not None:
            params["padding"] = config.resize_padding
        if config.resize_interpolation is not None:
            params["interpolation"] = config.resize_interpolation
        add("resizing", "A target size was explicitly configured. Preserve aspect ratio according to the requested policy; resizing can alter spatial detail.",
            {"configured_target_size": list(config.resize_target_size), "source_width": profile.basic_properties.width, "source_height": profile.basic_properties.height},
            params, "medium", "medium")
        decision_trace.append(ImagePolicyDecisionTrace(
            "configured_resizing", "resizing", "recommendation_generated",
            "The caller supplied a resize target; no profile finding is required by this rule.",
            configuration_required=["resize_target_size"],
            configuration_used={"resize_target_size": list(config.resize_target_size)},
            recommendation_id="image:resizing",
        ))
    else:
        decision_trace.append(ImagePolicyDecisionTrace(
            "configured_resizing", "resizing", "caller_configuration_missing",
            "No resize target was supplied.",
            configuration_required=["resize_target_size"],
            configuration_missing=["resize_target_size"],
        ))

    if config.require_grayscale and profile.basic_properties.channels > 1:
        add("grayscale_conversion", "The caller explicitly requires a grayscale workflow. Conversion discards color-channel information; confirm that this is appropriate for the downstream task.",
            {"source_channels": profile.basic_properties.channels, "source_mode": profile.basic_properties.decoded_mode,
             "workflow_requirement": True}, {"method": "explicitly choose a luminance conversion in the downstream preprocessor"}, "medium", "medium",
            ["Select and approve a grayscale conversion method."])
        decision_trace.append(ImagePolicyDecisionTrace(
            "required_grayscale_workflow", "grayscale_conversion", "recommendation_generated",
            "The caller requires grayscale and the profile has multiple channels.",
            evidence_required=["basic_properties.channels > 1"],
            evidence_present=[f"channels={profile.basic_properties.channels}"],
            configuration_required=["require_grayscale"],
            configuration_used={"require_grayscale": True},
            recommendation_id="image:grayscale_conversion",
        ))
    elif profile.basic_properties.channels == 1:
        decision_trace.append(ImagePolicyDecisionTrace(
            "required_grayscale_workflow", "grayscale_conversion", "rule_not_applicable",
            "The profile is already single-channel grayscale.",
            evidence_required=["basic_properties.channels > 1"],
            evidence_present=["channels=1"],
        ))
    else:
        decision_trace.append(ImagePolicyDecisionTrace(
            "required_grayscale_workflow", "grayscale_conversion", "caller_configuration_missing",
            "The image has multiple channels, but the caller did not require grayscale.",
            evidence_required=["basic_properties.channels > 1"],
            evidence_present=[f"channels={profile.basic_properties.channels}"],
            configuration_required=["require_grayscale"],
            configuration_missing=["require_grayscale"],
        ))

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
        decision_trace=decision_trace,
    )


def _requirement_conflict(operation: str, message: str) -> ImagePolicyConfigurationError:
    return ImagePolicyConfigurationError(
        message,
        [ImagePolicyDecisionTrace(
            rule_id="legacy_requirement_conflict",
            operation=operation,
            status="invalid_configuration",
            reason=message,
        )],
    )


def _validate_legacy_requirement_compatibility(
    config: ImagePolicyConfig,
    requirements: ImageWorkflowRequirements,
) -> None:
    """Reject operation requests that disagree with explicitly declared requirements."""
    if config.normalization_output_range is not None:
        target = requirements.intensity_range
        if target is None or tuple(config.normalization_output_range) != (target.minimum, target.maximum):
            raise _requirement_conflict(
                "intensity_normalization",
                "Legacy normalization_output_range conflicts with or is absent from workflow intensity_range.",
            )
    if config.resize_target_size is not None:
        target = requirements.dimensions
        if (target is None or target.match != "exact_canvas"
                or tuple(config.resize_target_size) != (target.width, target.height)):
            raise _requirement_conflict(
                "resizing",
                "Legacy resize_target_size conflicts with workflow dimensions; task-aware resizing requires matching exact_canvas dimensions.",
            )
    if config.resize_padding is not None:
        target = requirements.dimensions
        if target is None or config.resize_padding != target.padding:
            raise _requirement_conflict(
                "resizing", "Legacy resize_padding conflicts with the workflow dimension requirement."
            )
    if config.resize_interpolation is not None:
        target = requirements.dimensions
        if target is None or config.resize_interpolation != target.interpolation:
            raise _requirement_conflict(
                "resizing", "Legacy resize_interpolation conflicts with the workflow dimension requirement."
            )
    if config.resize_target_size is not None and not config.preserve_aspect_ratio:
        raise _requirement_conflict(
            "resizing", "The current preprocessor does not support resizing without preserving aspect ratio."
        )
    if config.require_grayscale:
        target = requirements.color_representation
        if target is None or target.representation != "grayscale":
            raise _requirement_conflict(
                "grayscale_conversion",
                "Legacy require_grayscale conflicts with the declared workflow color representation.",
            )
    legacy_noise_is_set = bool(
        config.noise_assessment or config.denoising_method or config.denoising_parameters
    )
    if legacy_noise_is_set:
        target = requirements.noise_assessment
        if (target is None or target.assessment != "positive"
                or config.noise_assessment != target.evidence
                or config.denoising_method != target.method
                or config.denoising_parameters != target.denoising_parameters):
            raise _requirement_conflict(
                "denoising",
                "Legacy denoising settings conflict with the external noise assessment requirement.",
            )


def _profile_range_for_requirement(
    profile: ImageProfileResult,
    channel_scope: str,
) -> tuple[Optional[tuple[float, float]], Optional[str], Optional[str]]:
    """Return extrema already stored in profile statistics, without pixel analysis."""
    transparent_count = profile.quality_indicators.fully_transparent_pixel_count
    if (transparent_count and profile.profiling_metadata.get("transparent_pixel_policy") != "include"):
        return None, None, "Transparent pixels may be absent from the stored channel statistics."

    properties = profile.basic_properties
    stats = []
    source: list[str] = []
    if properties.channels == 1:
        stats = [profile.intensity_statistics]
        source = ["intensity_statistics"]
    else:
        stats = [item.statistics for item in profile.channel_statistics]
        source = [f"channel_statistics.{item.channel}" for item in profile.channel_statistics]
        if channel_scope == "all_channels" and properties.channels == 4:
            if profile.alpha_statistics is None:
                return None, None, "RGBA profile is missing alpha_statistics."
            stats.append(profile.alpha_statistics)
            source.append("alpha_statistics")

    if not stats or any(item.minimum is None or item.maximum is None for item in stats):
        return None, None, "Stored profile statistics do not contain complete intensity extrema."
    return (
        (min(float(item.minimum) for item in stats), max(float(item.maximum) for item in stats)),
        ", ".join(source),
        None,
    )


def evaluate_image_workflow_policy(
    profile: ImageProfileResult,
    requirements: ImageWorkflowRequirements,
    policy_config: Optional[ImagePolicyConfig] = None,
) -> ImagePolicyResult:
    """Compare stored profile observations with downstream requirements.

    This function uses existing ``ImageProfileResult`` values only. It never
    loads pixels, recalculates metrics, approves recommendations, or executes
    preprocessing. The default CLAHE quality rule is retained independently.
    """
    if not isinstance(requirements, ImageWorkflowRequirements):
        raise TypeError("requirements must be an ImageWorkflowRequirements instance")
    config = policy_config or ImagePolicyConfig()
    if not isinstance(config, ImagePolicyConfig):
        raise TypeError("policy_config must be an ImagePolicyConfig or None")
    try:
        _validate_config(config)
    except ImagePolicyConfigurationError:
        raise
    except ValueError as error:
        raise ImagePolicyConfigurationError(
            str(error), [ImagePolicyDecisionTrace(
                "policy_configuration", "configuration", "invalid_configuration", str(error),
            )],
        ) from error
    _validate_legacy_requirement_compatibility(config, requirements)

    # Only carry over quality-rule tuning and display metadata. Legacy operation
    # requests are not silently reinterpreted as task requirements.
    quality_config = ImagePolicyConfig(
        clahe_clip_limit=config.clahe_clip_limit,
        clahe_tile_grid_size=config.clahe_tile_grid_size,
        clahe_minimum_contrast_std_normalized=config.clahe_minimum_contrast_std_normalized,
        operation_risks=dict(config.operation_risks),
        operation_priorities=dict(config.operation_priorities),
    )
    quality_result = generate_image_policy(profile, quality_config)
    recommendations = list(quality_result.recommendations)
    decision_trace = [
        trace for trace in quality_result.decision_trace if trace.rule_id == "low_contrast_clahe"
    ]
    checks: list[ImageRequirementCheck] = []
    operation_support: dict[str, list[dict[str, Any]]] = {}
    operation_params: dict[str, dict[str, Any]] = {}

    def register_operation(
        operation: str,
        parameters: dict[str, Any],
        support: dict[str, Any],
    ) -> str:
        operation_params.setdefault(operation, parameters)
        operation_support.setdefault(operation, []).append(support)
        return f"image:{operation}"

    def record(
        name: str,
        required: Any,
        observed: Any,
        status: str,
        reason: str,
        evidence_source: Optional[str],
        *,
        operation: Optional[str] = None,
        parameters: Optional[dict[str, Any]] = None,
    ) -> None:
        recommendation_id = None
        if status == "mismatch" and operation is not None and parameters is not None:
            recommendation_id = register_operation(
                operation, parameters,
                {"requirement": name, "required": required, "observed": observed,
                 "evidence_source": evidence_source},
            )
        check = ImageRequirementCheck(
            requirement=name, required_value=required, observed_value=observed,
            status=status, reason=reason, evidence_source=evidence_source,
            recommendation_id=recommendation_id,
        )
        checks.append(check)
        trace_status = {
            "satisfied": "requirement_satisfied",
            "mismatch": "requirement_mismatch",
            "unmeasurable": "evidence_insufficient",
            "unsupported": "unsupported_requirement",
        }[status]
        if status == "mismatch" and recommendation_id is not None:
            trace_status = "recommendation_generated"
        decision_trace.append(ImagePolicyDecisionTrace(
            rule_id=f"workflow_requirement:{name}",
            operation=operation or name,
            status=trace_status,
            reason=reason,
            evidence_required=[evidence_source] if evidence_source else [],
            evidence_present=[evidence_source] if evidence_source else [],
            recommendation_id=recommendation_id,
            requirement_id=name,
        ))

    basic = profile.basic_properties

    if requirements.dimensions is not None:
        target = requirements.dimensions
        observed = {"width": basic.width, "height": basic.height}
        if target.match == "exact_canvas":
            satisfied = basic.width == target.width and basic.height == target.height
        else:
            satisfied = basic.width <= target.width and basic.height <= target.height
        if satisfied:
            record("dimensions", {"width": target.width, "height": target.height, "match": target.match},
                   observed, "satisfied", "Stored dimensions satisfy the declared dimension requirement.",
                   "basic_properties.width,height")
        else:
            resize_supported = True
            unsupported_reason = ""
            source_ratio = basic.aspect_ratio
            target_ratio = target.width / target.height
            if target.match == "exact_canvas" and target.padding is None and not math.isclose(
                source_ratio, target_ratio, rel_tol=0.0, abs_tol=1e-9,
            ):
                resize_supported = False
                unsupported_reason = (
                    "Exact target canvas needs padding when its aspect ratio differs; the current resize preserves aspect ratio."
                )
            if target.padding_value is not None:
                dtype_max = {"uint8": 255, "uint16": 65535}.get(basic.dtype)
                values = target.padding_value if isinstance(target.padding_value, tuple) else (target.padding_value,)
                if dtype_max is None or any(value > dtype_max for value in values):
                    resize_supported = False
                    unsupported_reason = "Padding values must fit the source image's integer dtype."
                expected_channels = basic.channels
                if len(values) not in {1, expected_channels}:
                    resize_supported = False
                    unsupported_reason = "Padding value channel count must be one or match the input channels."
            if resize_supported:
                params = {
                    "target_size": [target.width, target.height],
                    "preserve_aspect_ratio": True,
                    "interpolation": target.interpolation,
                }
                if target.padding is not None:
                    params["padding"] = target.padding
                if target.padding_value is not None:
                    params["padding_value"] = target.padding_value
                record("dimensions", {"width": target.width, "height": target.height, "match": target.match},
                       observed, "mismatch", "Stored dimensions exceed or differ from the declared target; aspect-preserving resize can satisfy this requirement.",
                       "basic_properties.width,height", operation="resizing", parameters=params)
            else:
                record("dimensions", {"width": target.width, "height": target.height, "match": target.match},
                       observed, "unsupported", unsupported_reason, "basic_properties.width,height")

    if requirements.aspect_ratio is not None:
        target = requirements.aspect_ratio
        observed = basic.aspect_ratio
        satisfied = abs(observed - target.ratio) <= target.tolerance
        if satisfied:
            record("aspect_ratio", {"ratio": target.ratio, "tolerance": target.tolerance, "scope": target.scope},
                   observed, "satisfied", "Stored image aspect ratio satisfies the declared requirement.",
                   "basic_properties.aspect_ratio")
        else:
            supported = (
                target.scope == "canvas"
                and requirements.dimensions is not None
                and requirements.dimensions.match == "exact_canvas"
                and requirements.dimensions.padding is not None
            )
            if supported:
                dim = requirements.dimensions
                params = {
                    "target_size": [dim.width, dim.height], "preserve_aspect_ratio": True,
                    "padding": dim.padding, "interpolation": dim.interpolation,
                }
                if dim.padding_value is not None:
                    params["padding_value"] = dim.padding_value
                record("aspect_ratio", {"ratio": target.ratio, "tolerance": target.tolerance, "scope": target.scope},
                       observed, "mismatch", "The target canvas ratio differs; exact-canvas resize with padding satisfies the canvas requirement.",
                       "basic_properties.aspect_ratio", operation="resizing", parameters=params)
            else:
                reason = (
                    "The current preprocessor preserves content aspect ratio and has no crop or stretch operation."
                    if target.scope == "content" else
                    "Canvas aspect ratio requires an exact dimension target with a supported padding strategy."
                )
                record("aspect_ratio", {"ratio": target.ratio, "tolerance": target.tolerance, "scope": target.scope},
                       observed, "unsupported", reason, "basic_properties.aspect_ratio")

    if requirements.color_representation is not None:
        target_rep = requirements.color_representation.representation
        observed = {"mode": basic.decoded_mode, "channels": basic.channels}
        expected_mode = {"grayscale": "L", "rgb": "RGB", "rgba": "RGBA"}[target_rep]
        expected_channels = {"L": 1, "RGB": 3, "RGBA": 4}[expected_mode]
        if basic.channels == expected_channels:
            record("color_representation", target_rep, observed, "satisfied",
                   "Stored decoded mode and channel count match the requirement.",
                   "basic_properties.decoded_mode,channels")
        elif target_rep == "grayscale" and basic.channels == 3:
            record("color_representation", target_rep, observed, "mismatch",
                   "RGB to single-channel grayscale is supported by the current preprocessor.",
                   "basic_properties.decoded_mode,channels", operation="grayscale_conversion",
                   parameters={"method": "Rec. 709 luminance"})
        else:
            record("color_representation", target_rep, observed, "unsupported",
                   "The current preprocessor cannot satisfy this color conversion while preserving its supported alpha semantics.",
                   "basic_properties.decoded_mode,channels")

    if requirements.intensity_range is not None:
        target = requirements.intensity_range
        observed_range, source, unmeasurable_reason = _profile_range_for_requirement(profile, target.channel_scope)
        if observed_range is None:
            record("intensity_range", {"minimum": target.minimum, "maximum": target.maximum,
                                       "channel_scope": target.channel_scope}, None, "unmeasurable",
                   unmeasurable_reason or "Stored profile extrema are unavailable.", source)
        else:
            low, high = observed_range
            satisfied = low >= target.minimum and high <= target.maximum
            required = {"minimum": target.minimum, "maximum": target.maximum,
                        "channel_scope": target.channel_scope}
            observed = {"minimum": low, "maximum": high}
            if satisfied:
                record("intensity_range", required, observed, "satisfied",
                       "Stored channel extrema are within the declared intensity bounds.", source)
            else:
                alpha_outside = (
                    basic.channels == 4 and target.channel_scope == "all_channels"
                    and profile.alpha_statistics is not None
                    and (profile.alpha_statistics.minimum is None or profile.alpha_statistics.maximum is None
                         or profile.alpha_statistics.minimum < target.minimum
                         or profile.alpha_statistics.maximum > target.maximum)
                )
                if alpha_outside:
                    record("intensity_range", required, observed, "unsupported",
                           "Normalization preserves RGBA alpha values without intensity scaling, so it cannot satisfy all-channel range bounds.",
                           source)
                else:
                    dtype_req = requirements.data_type
                    output_dtype = dtype_req.dtype if dtype_req is not None else "caller/preprocessor choice"
                    if dtype_req is not None and dtype_req.dtype in {"uint8", "uint16"}:
                        output_max = {"uint8": 255, "uint16": 65535}[dtype_req.dtype]
                        alpha_max = profile.alpha_statistics.maximum if profile.alpha_statistics else None
                        if basic.channels == 4 and alpha_max is not None and alpha_max > output_max:
                            output_dtype = "caller/preprocessor choice"
                    params = {
                        "output_range": [target.minimum, target.maximum],
                        "scope": "per_image",
                        "source_dtype": basic.dtype,
                        "source_bit_depth": basic.bit_depth,
                        "output_dtype": output_dtype,
                    }
                    record("intensity_range", required, observed, "mismatch",
                           "Stored channel extrema fall outside the declared bounds; configured normalization can map them to the required range.",
                           source, operation="intensity_normalization", parameters=params)

    if requirements.data_type is not None:
        target_dtype = requirements.data_type.dtype
        observed_dtype = basic.dtype
        if observed_dtype == target_dtype:
            record("data_type", target_dtype, observed_dtype, "satisfied",
                   "Stored profile data type matches the requirement.", "basic_properties.dtype")
        elif target_dtype == "float32" and requirements.intensity_range is not None:
            # The matching intensity check creates the complete normalization recommendation.
            matching = next((item for item in checks if item.requirement == "intensity_range"), None)
            if matching is not None and matching.status in {"mismatch", "satisfied"}:
                record("data_type", target_dtype, observed_dtype, "mismatch",
                       "Normalization to the declared intensity range can produce float32 output.",
                       "basic_properties.dtype", operation="intensity_normalization",
                       parameters={
                           "output_range": [requirements.intensity_range.minimum, requirements.intensity_range.maximum],
                           "scope": "per_image", "source_dtype": basic.dtype,
                           "source_bit_depth": basic.bit_depth, "output_dtype": "float32",
                       })
            else:
                record("data_type", target_dtype, observed_dtype, "unsupported",
                       "The current preprocessor only changes data type as part of normalization, which requires an intensity range.",
                       "basic_properties.dtype")
        elif target_dtype in {"uint8", "uint16"} and requirements.intensity_range is not None:
            target_maximum = {"uint8": 255, "uint16": 65535}[target_dtype]
            alpha_max = profile.alpha_statistics.maximum if profile.alpha_statistics else None
            alpha_fits = basic.channels != 4 or alpha_max is None or alpha_max <= target_maximum
            if alpha_fits:
                record("data_type", target_dtype, observed_dtype, "mismatch",
                       "Normalization to the declared intensity range can produce the required integer output type.",
                       "basic_properties.dtype", operation="intensity_normalization",
                       parameters={
                           "output_range": [requirements.intensity_range.minimum, requirements.intensity_range.maximum],
                           "scope": "per_image", "source_dtype": basic.dtype,
                           "source_bit_depth": basic.bit_depth, "output_dtype": target_dtype,
                       })
            else:
                record("data_type", target_dtype, observed_dtype, "unsupported",
                       "RGBA alpha values exceed the requested integer dtype and the preprocessor preserves alpha.",
                       "basic_properties.dtype,alpha_statistics.maximum")
        else:
            record("data_type", target_dtype, observed_dtype, "unsupported",
                   "A dtype-only conversion is not available; provide a compatible intensity range for normalization.",
                   "basic_properties.dtype")

    if requirements.noise_assessment is not None:
        noise = requirements.noise_assessment
        observed = {"assessment": noise.assessment, "evidence": noise.evidence, "assessor": noise.assessor}
        if noise.assessment == "negative":
            record("external_noise_assessment", "no denoising required", observed, "satisfied",
                   "External assessment found no noise requiring denoising.", "noise_assessment")
        else:
            params = {"method": noise.method, **noise.denoising_parameters}
            record("external_noise_assessment", "positive noise assessment addressed", observed,
                   "mismatch", "External positive noise assessment and validated method parameters request denoising.",
                   "external assessor-provided noise assessment", operation="denoising", parameters=params)

    # Materialize one recommendation per operation even when multiple declared
    # requirements are jointly satisfied by that operation.
    for operation, parameters in operation_params.items():
        support = {"requirements": operation_support[operation]}
        defaults = {
            "resizing": ("medium", "medium", "The image dimensions differ from the downstream workflow requirements."),
            "grayscale_conversion": ("medium", "medium", "The current color representation does not meet the downstream workflow requirement."),
            "intensity_normalization": ("high", "medium", "The stored channel range or dtype does not meet the downstream workflow requirement."),
            "denoising": ("high", "low", "The external assessment reported noise and supplied valid denoising parameters."),
        }
        priority, risk, explanation = defaults[operation]
        recommendations.append(ImagePolicyRecommendation(
            recommendation_id=f"image:{operation}", operation=operation,
            explanation=explanation, supporting_evidence=support,
            suggested_parameters=parameters,
            risk_level=config.operation_risks.get(operation, risk),
            priority=config.operation_priorities.get(operation, priority),
        ))

    warnings = list(quality_result.warnings)
    legacy_noop_messages = (
        (config.normalization_output_range is not None, "intensity_range", "intensity_normalization"),
        (config.resize_target_size is not None, "dimensions", "resizing"),
        (config.require_grayscale, "color_representation", "grayscale_conversion"),
    )
    for configured, requirement_name, operation in legacy_noop_messages:
        if not configured or operation in operation_params:
            continue
        requirement_check = next((item for item in checks if item.requirement == requirement_name), None)
        if requirement_check is not None and requirement_check.status == "satisfied":
            warnings.append(
                f"Legacy {operation} setting was not applied because its matching workflow requirement is already satisfied."
            )

    recommendations_by_operation = {item.operation: item for item in recommendations}
    checks = [
        ImageRequirementCheck(
            requirement=item.requirement, required_value=item.required_value,
            observed_value=item.observed_value, status=item.status, reason=item.reason,
            evidence_source=item.evidence_source,
            recommendation_id=(item.recommendation_id
                               if item.recommendation_id is None
                               or item.recommendation_id.split(":", 1)[1] in recommendations_by_operation
                               else None),
        )
        for item in checks
    ]
    counts = {
        "recommended": len(recommendations), "approved": 0, "rejected": 0,
        "pending_approval": len(recommendations), "executed": 0,
    }
    return ImagePolicyResult(
        recommendations=recommendations,
        warnings=warnings,
        profile_findings_considered=list(quality_result.profile_findings_considered),
        policy_configuration={
            "legacy_policy_configuration": asdict(config),
            "workflow_requirements": asdict(requirements),
        },
        status="recommendations_pending_approval" if recommendations else "no_recommendations",
        recommendation_counts=counts,
        decision_trace=decision_trace,
        requirement_checks=checks,
    )
