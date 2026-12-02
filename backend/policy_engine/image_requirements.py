"""Immutable downstream requirements for task-aware image policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Optional

from backend.denoising_validation import validate_denoising_parameters


ColorRepresentation = Literal["grayscale", "rgb", "rgba"]
SupportedImageDtype = Literal["uint8", "uint16", "float32"]
PaddingStrategy = Literal["constant", "reflect", "reflect_101", "replicate"]
Interpolation = Literal["nearest", "linear", "cubic", "area", "lanczos4"]


@dataclass(frozen=True)
class ImageDimensionRequirement:
    """Requested dimensions in width, height order."""

    width: int
    height: int
    match: Literal["exact_canvas", "fit_within"] = "exact_canvas"
    preserve_aspect_ratio: bool = True
    padding: Optional[PaddingStrategy] = None
    padding_value: Optional[int | float | tuple[int | float, ...]] = None
    interpolation: Interpolation = "linear"

    def __post_init__(self) -> None:
        for name, value in (("width", self.width), ("height", self.height)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.match, str) or self.match not in {"exact_canvas", "fit_within"}:
            raise ValueError("match must be 'exact_canvas' or 'fit_within'")
        if self.preserve_aspect_ratio is not True:
            raise ValueError("the current image preprocessor only supports aspect-ratio-preserving resize")
        if self.padding is not None and (
            not isinstance(self.padding, str)
            or self.padding not in {"constant", "reflect", "reflect_101", "replicate"}
        ):
            raise ValueError("padding must be a supported resize padding strategy")
        if self.match == "fit_within" and self.padding is not None:
            raise ValueError("padding is only valid for an exact_canvas requirement")
        if self.padding_value is not None and self.padding is None:
            raise ValueError("padding_value requires a padding strategy")
        values = self.padding_value if isinstance(self.padding_value, tuple) else (self.padding_value,)
        if self.padding_value is not None and (
            not values or any(isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(float(value)) or value < 0 for value in values)
        ):
            raise ValueError("padding_value must contain finite non-negative numbers")
        if (not isinstance(self.interpolation, str)
                or self.interpolation not in {"nearest", "linear", "cubic", "area", "lanczos4"}):
            raise ValueError("interpolation must be supported by the image preprocessor")


@dataclass(frozen=True)
class ColorRepresentationRequirement:
    representation: ColorRepresentation

    def __post_init__(self) -> None:
        if (not isinstance(self.representation, str)
                or self.representation not in {"grayscale", "rgb", "rgba"}):
            raise ValueError("representation must be 'grayscale', 'rgb', or 'rgba'")


@dataclass(frozen=True)
class ImageDataTypeRequirement:
    dtype: SupportedImageDtype

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, str) or self.dtype not in {"uint8", "uint16", "float32"}:
            raise ValueError("dtype must be one of uint8, uint16, or float32")


@dataclass(frozen=True)
class ImageIntensityRangeRequirement:
    minimum: float
    maximum: float
    channel_scope: Literal["color_channels", "all_channels"] = "color_channels"

    def __post_init__(self) -> None:
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in (self.minimum, self.maximum)):
            raise ValueError("intensity range bounds must be finite numbers")
        if self.minimum >= self.maximum:
            raise ValueError("intensity range minimum must be less than maximum")
        if (not isinstance(self.channel_scope, str)
                or self.channel_scope not in {"color_channels", "all_channels"}):
            raise ValueError("channel_scope must be 'color_channels' or 'all_channels'")


@dataclass(frozen=True)
class ImageAspectRatioRequirement:
    ratio: float
    tolerance: float = 0.0
    scope: Literal["content", "canvas"] = "content"

    def __post_init__(self) -> None:
        if (isinstance(self.ratio, bool) or not isinstance(self.ratio, (int, float))
                or not math.isfinite(float(self.ratio)) or self.ratio <= 0):
            raise ValueError("aspect ratio must be a finite positive number")
        if (isinstance(self.tolerance, bool) or not isinstance(self.tolerance, (int, float))
                or not math.isfinite(float(self.tolerance)) or self.tolerance < 0):
            raise ValueError("aspect ratio tolerance must be a finite non-negative number")
        if not isinstance(self.scope, str) or self.scope not in {"content", "canvas"}:
            raise ValueError("aspect ratio scope must be 'content' or 'canvas'")


@dataclass(frozen=True)
class ExternalNoiseAssessmentRequirement:
    """Externally assessed noise state; profiler metrics are not noise evidence."""

    assessment: Literal["positive", "negative"]
    evidence: str
    assessor: str
    method: Optional[Literal["gaussian", "median"]] = None
    kernel_size: Optional[int | tuple[int, int]] = None
    sigma: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.assessment, str) or self.assessment not in {"positive", "negative"}:
            raise ValueError("assessment must be 'positive' or 'negative'")
        if not isinstance(self.evidence, str) or not self.evidence.strip():
            raise ValueError("external noise assessment evidence must be non-empty")
        if not isinstance(self.assessor, str) or not self.assessor.strip():
            raise ValueError("external noise assessment assessor must be non-empty")
        parameters: dict[str, Any] = {}
        if self.kernel_size is not None:
            parameters["kernel_size"] = self.kernel_size
        if self.sigma is not None:
            parameters["sigma"] = self.sigma
        if self.assessment == "negative":
            if self.method is not None or parameters:
                raise ValueError("negative noise assessment cannot request a denoising method or parameters")
            return
        try:
            missing = validate_denoising_parameters(self.method, parameters, allow_incomplete=True)
        except ValueError as error:
            raise ValueError(f"invalid denoising requirement: {error}") from error
        missing_fields = [field for field in missing if field != "method"]
        if self.method is None:
            missing_fields.insert(0, "method")
        if missing_fields:
            raise ValueError("positive noise assessment requires valid method parameters: "
                             + ", ".join(missing_fields))

    @property
    def denoising_parameters(self) -> dict[str, Any]:
        parameters: dict[str, Any] = {}
        if self.kernel_size is not None:
            parameters["kernel_size"] = self.kernel_size
        if self.sigma is not None:
            parameters["sigma"] = self.sigma
        return parameters


@dataclass(frozen=True)
class ImageWorkflowRequirements:
    """Optional downstream constraints; omitted fields are not requirements."""

    dimensions: Optional[ImageDimensionRequirement] = None
    color_representation: Optional[ColorRepresentationRequirement] = None
    data_type: Optional[ImageDataTypeRequirement] = None
    intensity_range: Optional[ImageIntensityRangeRequirement] = None
    aspect_ratio: Optional[ImageAspectRatioRequirement] = None
    noise_assessment: Optional[ExternalNoiseAssessmentRequirement] = None

    def __post_init__(self) -> None:
        expected_types = (
            ("dimensions", self.dimensions, ImageDimensionRequirement),
            ("color_representation", self.color_representation, ColorRepresentationRequirement),
            ("data_type", self.data_type, ImageDataTypeRequirement),
            ("intensity_range", self.intensity_range, ImageIntensityRangeRequirement),
            ("aspect_ratio", self.aspect_ratio, ImageAspectRatioRequirement),
            ("noise_assessment", self.noise_assessment, ExternalNoiseAssessmentRequirement),
        )
        for name, value, expected in expected_types:
            if value is not None and not isinstance(value, expected):
                raise TypeError(f"{name} must be {expected.__name__} or None")
        if (self.aspect_ratio is not None and self.aspect_ratio.scope == "canvas"
                and self.dimensions is not None):
            if self.dimensions.match != "exact_canvas":
                raise ValueError("canvas aspect ratio requires an exact_canvas dimension requirement")
            target_ratio = self.dimensions.width / self.dimensions.height
            if abs(target_ratio - self.aspect_ratio.ratio) > self.aspect_ratio.tolerance:
                raise ValueError("canvas aspect ratio conflicts with the target dimensions")
        if self.data_type is not None and self.intensity_range is not None:
            if self.data_type.dtype == "uint8" and (
                self.intensity_range.minimum < 0 or self.intensity_range.maximum > 255
            ):
                raise ValueError("intensity range must fit the required uint8 data type")
            if self.data_type.dtype == "uint16" and (
                self.intensity_range.minimum < 0 or self.intensity_range.maximum > 65535
            ):
                raise ValueError("intensity range must fit the required uint16 data type")
        if self.data_type is not None and self.data_type.dtype == "float32":
            float32_max = 3.4028234663852886e38
            if self.intensity_range is not None and max(
                abs(self.intensity_range.minimum), abs(self.intensity_range.maximum)
            ) > float32_max:
                raise ValueError("intensity range must fit the required float32 data type")
        elif self.intensity_range is not None and max(
            abs(self.intensity_range.minimum), abs(self.intensity_range.maximum)
        ) > 3.4028234663852886e38:
            raise ValueError("intensity range exceeds the supported float32 output range")


RequirementCheckStatus = Literal[
    "satisfied", "mismatch", "unmeasurable", "unsupported",
]


@dataclass(frozen=True)
class ImageRequirementCheck:
    requirement: str
    required_value: Any
    observed_value: Any
    status: RequirementCheckStatus
    reason: str
    evidence_source: Optional[str] = None
    recommendation_id: Optional[str] = None
