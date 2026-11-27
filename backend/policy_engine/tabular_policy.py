"""Deterministic, explainable preprocessing recommendations for tabular data."""

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from backend.profiler.tabular_profiler import ColumnRef, TabularProfile, format_percentage


TaskType = Literal["classification", "regression", "unspecified"]
Priority = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class PolicyRecommendation:
    """A single suggestion; this module never executes its recommended action."""

    column_name: Optional[str]
    column_position: Optional[int]
    issue_detected: str
    recommended_action: str
    reason: str
    priority: Priority
    requires_user_approval: bool
    safe_to_automate_later: bool
    metadata: Optional[dict[str, Any]] = None


@dataclass
class TabularPolicyResult:
    """Structured dataset-level and column-level policy output."""

    task_type: TaskType
    target_columns: list[ColumnRef] = field(default_factory=list)
    dataset_recommendations: list[PolicyRecommendation] = field(default_factory=list)
    column_recommendations: list[PolicyRecommendation] = field(default_factory=list)
    summary_counts: dict[str, int] = field(default_factory=dict)
    explanations: list[str] = field(default_factory=list)


def _priority_for_missing(
    missing_percentage: float,
    high_missing_percentage: float,
    medium_missing_percentage: float,
) -> Priority:
    if missing_percentage >= high_missing_percentage:
        return "high"
    if missing_percentage >= medium_missing_percentage:
        return "medium"
    return "low"


def _recommendation(
    issue: str,
    action: str,
    reason: str,
    priority: Priority,
    *,
    column: Optional[ColumnRef] = None,
    approval: bool = True,
    safe: bool = False,
    metadata: Optional[dict[str, Any]] = None,
) -> PolicyRecommendation:
    return PolicyRecommendation(
        column_name=column.name if column else None,
        column_position=column.position if column else None,
        issue_detected=issue,
        recommended_action=action,
        reason=reason,
        priority=priority,
        requires_user_approval=approval,
        safe_to_automate_later=safe,
        metadata=metadata,
    )


def _resolve_targets(
    profile: TabularProfile,
    target_column: str | ColumnRef | None,
) -> tuple[list[ColumnRef], list[str]]:
    """Resolve an explicit target by name/position, protecting ambiguous labels."""
    notes: list[str] = []
    refs = [item.column for item in profile.column_classifications]

    if target_column is None:
        target = profile.target_analysis
        if target is None:
            return [], notes
        if target.error:
            notes.append(f"Profiler target analysis is unavailable: {target.error}")
            return [], notes
        if 0 <= target.column.position < len(refs):
            return [refs[target.column.position]], notes
        notes.append("Profiler target analysis references a column position outside this profile.")
        return [], notes

    if isinstance(target_column, ColumnRef):
        if 0 <= target_column.position < len(refs):
            return [refs[target_column.position]], notes
        notes.append(f"Target position {target_column.position} is not present in the profile.")
        return [], notes

    name = str(target_column)
    matches = [column for column in refs if column.name == name]
    if not matches:
        notes.append(f"Target column {name!r} was not found; no column was treated as the target.")
    elif len(matches) > 1:
        notes.append(
            f"Target label {name!r} is duplicated. All matching positions are protected; "
            "pass a ColumnRef with a position to select one target precisely."
        )
    return matches, notes


def generate_tabular_policy(
    profile: TabularProfile,
    target_column: str | ColumnRef | None = None,
    task_type: TaskType = "unspecified",
    *,
    missing_value_threshold: float = 0.0,
    high_missing_percentage: float = 50.0,
    medium_missing_percentage: float = 20.0,
    imbalance_ratio_threshold: float = 3.0,
) -> TabularPolicyResult:
    """Convert existing profiler findings into recommendations without mutation.

    ``missing_value_threshold`` is the minimum missing percentage at which
    non-empty columns receive a recommendation. Completely empty columns are
    always sent for review. Missing issue priority defaults to low below 20%,
    medium from 20%, and high from 50%; these percentage boundaries can be
    configured. Class imbalance is flagged at or above the configured ratio.

    Only findings present in ``profile`` produce recommendations. Suggested
    operations are never executed. A target column is protected from ordinary
    feature recommendations; missing or constant targets receive review-only
    guidance when those findings exist.
    """
    if not isinstance(profile, TabularProfile):
        raise TypeError("profile must be a TabularProfile returned by the tabular profiler")
    if task_type not in {"classification", "regression", "unspecified"}:
        raise ValueError("task_type must be classification, regression, or unspecified")
    for name, value in (
        ("missing_value_threshold", missing_value_threshold),
        ("high_missing_percentage", high_missing_percentage),
        ("medium_missing_percentage", medium_missing_percentage),
    ):
        if not isinstance(value, (int, float)) or not 0 <= value <= 100:
            raise ValueError(f"{name} must be between 0 and 100")
    if medium_missing_percentage > high_missing_percentage:
        raise ValueError("medium_missing_percentage cannot exceed high_missing_percentage")
    if imbalance_ratio_threshold < 1:
        raise ValueError("imbalance_ratio_threshold must be at least 1")

    targets, explanations = _resolve_targets(profile, target_column)
    target_positions = {target.position for target in targets}
    result = TabularPolicyResult(task_type=task_type, target_columns=targets, explanations=explanations)

    missing_by_position = {item.column.position: item for item in profile.missing_values.columns}
    numerical_positions = {item.column.position for item in profile.numerical_statistics}
    categorical_positions = {item.column.position for item in profile.categorical_statistics}
    empty_positions = {item.position for item in profile.data_quality.completely_empty_columns}
    outlier_positions = {item.position for item in profile.data_quality.columns_with_potential_outliers}
    constant_positions = {item.position for item in profile.data_quality.constant_columns}
    near_constant_positions = {item.position for item in profile.data_quality.near_constant_columns}
    high_cardinality_positions = {
        item.position for item in profile.data_quality.high_cardinality_categorical_columns
    }
    identifiers_by_position = {
        item.column.position: item for item in profile.data_quality.identifier_candidates
    }

    for classification in profile.column_classifications:
        column = classification.column
        position = column.position
        is_target = position in target_positions
        missing = missing_by_position.get(position)
        is_empty = position in empty_positions

        if is_empty:
            if is_target:
                result.column_recommendations.append(_recommendation(
                    "completely empty target column",
                    "Review the target definition and source data; do not drop the target automatically.",
                    "The profiler reports no non-missing target values, so ordinary imputation cannot recover its labels.",
                    "high", column=column,
                ))
            else:
                result.column_recommendations.append(_recommendation(
                    "completely empty column",
                    "Drop this feature only after review, or investigate the source data.",
                    "The profiler reports that every value is missing; median/mode imputation is not appropriate.",
                    "high", column=column,
                ))
        elif (
            missing is not None
            and missing.missing_count > 0
            and missing.missing_percentage >= missing_value_threshold
        ):
            priority = _priority_for_missing(
                missing.missing_percentage,
                high_missing_percentage,
                medium_missing_percentage,
            )
            missing_percentage_text = format_percentage(missing.missing_percentage)
            if is_target:
                result.column_recommendations.append(_recommendation(
                    "missing target values",
                    "Review rows with missing target values and choose task-specific handling.",
                    f"The target has {missing_percentage_text} missing values; feature imputation rules should not be applied to target labels by default.",
                    priority, column=column,
                ))
            elif position in identifiers_by_position:
                identifier = identifiers_by_position[position]
                evidence = "; ".join(identifier.evidence)
                if missing.missing_percentage >= high_missing_percentage:
                    missing_action = (
                        f"With {missing_percentage_text} missing values, consider excluding this identifier feature after review. "
                        "If retained, assess whether missingness is informative or should be represented as an explicit category; "
                        "do not impute numeric IDs as measurements."
                    )
                else:
                    missing_action = (
                        "Review whether to preserve the missing identifiers, represent missingness as an explicit category, "
                        "or exclude this feature; do not impute numeric IDs as measurements."
                    )
                result.column_recommendations.append(_recommendation(
                    "missing values in identifier-like column",
                    missing_action,
                    f"The profiler reports {missing_percentage_text} missing values. Identifier evidence: {evidence}",
                    priority, column=column,
                ))
            elif classification.kind == "numerical":
                result.column_recommendations.append(_recommendation(
                    "missing numerical values",
                    "Consider median imputation after checking the distribution and task context.",
                    f"The profiler reports {missing_percentage_text} missing values; the median is a robust default for numerical features.",
                    priority, column=column, safe=True,
                ))
            elif classification.kind == "categorical":
                result.column_recommendations.append(_recommendation(
                    "missing categorical values",
                    "Consider mode imputation or an explicit 'Unknown' category after review.",
                    f"The profiler reports {missing_percentage_text} missing values; the most frequent category is a simple baseline to evaluate.",
                    priority, column=column, safe=True,
                ))
            else:
                result.column_recommendations.append(_recommendation(
                    "missing values in nonstandard column",
                    "Review the column type and choose a type-appropriate missing-value strategy.",
                    f"The profiler reports {missing_percentage_text} missing values in a {classification.kind} column; no generic imputation rule is assumed.",
                    priority, column=column,
                ))

        # Do not suggest ordinary feature transformations for target columns.
        if is_target:
            if position in constant_positions and not is_empty:
                result.column_recommendations.append(_recommendation(
                    "constant target column",
                    "Review whether a constant target is valid for the selected task.",
                    "The profiler reports one non-missing target value; the target itself must not be dropped by a feature rule.",
                    "high", column=column,
                ))
            if position in outlier_positions and task_type == "regression":
                result.column_recommendations.append(_recommendation(
                    "potential outliers in regression target",
                    "Review the target observations and task context; do not remove them automatically.",
                    "The profiler's IQR rule found potential target outliers, which may be valid outcomes.",
                    "medium", column=column,
                ))
            continue

        identifier = identifiers_by_position.get(position)
        if identifier is not None:
            evidence = "; ".join(identifier.evidence)
            if identifier.candidate_type == "row_index":
                result.column_recommendations.append(_recommendation(
                    "possible row index",
                    "Review whether this column only records row order; do not drop it automatically.",
                    f"Identifier analysis marked this as a {identifier.strength} row-index candidate "
                    f"(confidence {identifier.confidence:.2f}): {evidence}",
                    "medium", column=column,
                ))
            else:
                result.column_recommendations.append(_recommendation(
                    "identifier-like column",
                    "Review whether this identifier should be excluded from model features; do not encode or drop it automatically.",
                    f"Identifier analysis marked this as a {identifier.strength} candidate "
                    f"(confidence {identifier.confidence:.2f}): {evidence}",
                    "medium", column=column,
                ))
            continue

        inference = classification.datetime_inference
        if inference is not None and inference.ambiguous:
            candidate_text = ", ".join(inference.candidate_formats)
            result.column_recommendations.append(_recommendation(
                "ambiguous datetime-like column",
                "Confirm the intended date ordering and format before converting or extracting date features.",
                f"Multiple formats parse {inference.parse_success_ratio:.1%} of non-missing values "
                f"with different interpretations: {candidate_text}.",
                "medium", column=column,
                metadata={"datetime_inference": {
                    "ambiguous": True,
                    "candidate_formats": list(inference.candidate_formats),
                    "parse_success_ratio": inference.parse_success_ratio,
                }},
            ))
            continue

        if position in outlier_positions:
            result.column_recommendations.append(_recommendation(
                "potential numerical outliers",
                "Evaluate outlier treatment and validate flagged observations before any change.",
                "The profiler detected values outside the IQR bounds; this is a signal for review, not proof of erroneous data.",
                "medium", column=column,
            ))
        if position in constant_positions and not is_empty:
            result.column_recommendations.append(_recommendation(
                "constant feature",
                "Consider dropping this column from model features after confirming it is not needed downstream.",
                "The profiler reports only one observed non-missing value, so this feature provides no variation in this dataset.",
                "medium", column=column,
            ))
        if position in near_constant_positions:
            result.column_recommendations.append(_recommendation(
                "near-constant feature",
                "Evaluate whether this column provides useful information before retaining it as a feature.",
                f"The dominant value meets the profiler's near-constant threshold of {profile.data_quality.near_constant_threshold:.0%}.",
                "low", column=column,
            ))
        if position in high_cardinality_positions:
            result.column_recommendations.append(_recommendation(
                "high-cardinality categorical feature",
                "Review encoding strategy and downstream model constraints; do not automatically one-hot encode.",
                "The profiler flagged this categorical feature as high-cardinality; encoding choices can affect dimensionality and model behavior.",
                "medium", column=column,
            ))
        if classification.kind == "datetime":
            details = "The profiler identifies this column as datetime; date parts may be useful, but no transformation is performed."
            if inference is not None and inference.inferred_format:
                details = (
                    f"String datetime inference parsed {inference.parse_success_ratio:.1%} of non-missing values "
                    f"using {inference.inferred_format!r}; date parts may be useful, but no conversion is applied."
                )
            result.column_recommendations.append(_recommendation(
                "datetime feature",
                "Review parsing, then consider whether year, month, day, or weekday features are useful for the task.",
                details,
                "low", column=column,
                metadata={"datetime_inference": {
                    "ambiguous": False,
                    "inferred_format": inference.inferred_format if inference else None,
                    "parse_success_ratio": inference.parse_success_ratio if inference else None,
                }},
            ))

    duplicate_rows = profile.overview.duplicate_rows
    if duplicate_rows > 0:
        duplicate_fraction = duplicate_rows / profile.overview.rows if profile.overview.rows else 0.0
        priority: Priority = "high" if duplicate_fraction >= 0.2 else "medium"
        result.dataset_recommendations.append(_recommendation(
            "duplicate rows",
            "Review duplicate rows and remove them only if they are unintended for this dataset and task.",
            f"The profiler found {duplicate_rows} duplicate row(s); repeated observations may be valid, so removal requires review.",
            priority,
        ))

    target_profile = profile.target_analysis
    target_position = targets[0].position if len(targets) == 1 else None
    target_analysis_matches = (
        target_profile is not None
        and target_profile.error is None
        and target_position is not None
        and target_profile.column.position == target_position
    )
    if (
        target_analysis_matches
        and target_profile.is_classification_target
        and task_type != "regression"
        and target_profile.class_imbalance_ratio is not None
        and target_profile.class_imbalance_ratio >= imbalance_ratio_threshold
    ):
        ratio = target_profile.class_imbalance_ratio
        priority = "high" if ratio >= max(10.0, imbalance_ratio_threshold * 2) else "medium"
        result.dataset_recommendations.append(_recommendation(
            "potential target class imbalance",
            "Evaluate class distribution, task metrics, and suitable imbalance strategies before modeling.",
            f"The profiler reports a largest-to-smallest class ratio of {ratio:.2f}:1; this warrants evaluation, not automatic resampling.",
            priority,
            column=targets[0],
        ))

    recommendations = result.dataset_recommendations + result.column_recommendations
    result.summary_counts = {
        priority: sum(item.priority == priority for item in recommendations)
        for priority in ("high", "medium", "low")
    }
    result.explanations.extend(item.reason for item in recommendations)
    if not recommendations:
        result.explanations.append("No configured policy rules matched the findings present in the profiler result.")
    return result
