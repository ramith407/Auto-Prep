"""User-facing summaries and rendering for image profile results."""

from __future__ import annotations

import streamlit as st

from backend.profiler.image_profiler import ImageProfileResult


def image_profile_display_data(profile: ImageProfileResult) -> dict:
    """Convert profile dataclasses into a small UI-friendly plain-data view."""
    basic = profile.basic_properties
    stats = profile.intensity_statistics
    quality = profile.quality_indicators
    return {
        "basic": {
            "width": basic.width, "height": basic.height, "aspect_ratio": basic.aspect_ratio,
            "channels": basic.channels, "dtype": basic.dtype, "bit_depth": basic.bit_depth,
            "memory_usage_bytes": basic.memory_usage_bytes,
        },
        "intensity": {
            "minimum": stats.minimum, "maximum": stats.maximum, "mean": stats.mean,
            "median": stats.median, "standard_deviation": stats.standard_deviation,
            "dynamic_range": stats.dynamic_range, "percentile_1": stats.percentile_1,
            "percentile_25": stats.percentile_25, "percentile_75": stats.percentile_75,
            "percentile_99": stats.percentile_99, "entropy_bits": stats.histogram.entropy_bits,
        },
        "quality": {
            "brightness_normalized": quality.mean_brightness_normalized,
            "contrast_std_normalized": quality.contrast_standard_deviation_normalized,
            "contrast_range_normalized": quality.contrast_percentile_range_normalized,
            "sharpness_laplacian_variance": quality.laplacian_variance_normalized,
            "clipped_pixel_fraction": quality.fraction_with_clipped_channels,
            "possible_underexposure": quality.possible_underexposure,
            "possible_overexposure": quality.possible_overexposure,
            "low_contrast_candidate": quality.low_contrast_candidate,
            "possible_blur": quality.possible_blur,
            "near_constant_image": quality.near_constant_image,
        },
        "findings": [
            {"id": item.finding_id, "description": item.description,
             "evidence": item.evidence, "severity": item.severity}
            for item in profile.detected_characteristics
        ],
        "warnings": list(profile.warnings),
        "histogram": {
            "counts": list(stats.histogram.counts), "bins": stats.histogram.bins,
            "minimum": stats.histogram.range_minimum,
            "maximum_exclusive": stats.histogram.range_maximum_exclusive,
        },
    }


def display_image_profile(profile: ImageProfileResult) -> None:
    """Render readable profile summaries, metrics, histogram, and findings."""
    data = image_profile_display_data(profile)
    basic = data["basic"]
    intensity = data["intensity"]
    quality = data["quality"]
    st.subheader("Image profile")
    metrics = st.columns(4)
    metrics[0].metric("Image size", f"{basic['width']} × {basic['height']}")
    metrics[1].metric("Intensity range", f"{intensity['minimum']} – {intensity['maximum']}")
    metrics[2].metric("Mean intensity", "—" if intensity["mean"] is None else f"{intensity['mean']:.3f}")
    metrics[3].metric("Entropy", f"{intensity['entropy_bits']:.3f} bits")
    st.caption(
        f"{basic['channels']} channel(s) · {basic['dtype']} ({basic['bit_depth']}-bit) · "
        f"aspect ratio {basic['aspect_ratio']:.3f} · {basic['memory_usage_bytes']:,} bytes in memory"
    )

    with st.expander("Intensity statistics and histogram", expanded=False):
        stat_columns = st.columns(4)
        for index, (label, key) in enumerate((
            ("Median", "median"), ("Standard deviation", "standard_deviation"),
            ("Dynamic range", "dynamic_range"), ("25th percentile", "percentile_25"),
            ("75th percentile", "percentile_75"), ("1st percentile", "percentile_1"),
            ("99th percentile", "percentile_99"),
        )):
            value = intensity[key]
            stat_columns[index % 4].metric(label, "—" if value is None else f"{value:.4g}")
        histogram = data["histogram"]
        st.bar_chart({"Pixel count": histogram["counts"]}, x_label="Intensity bin", y_label="Pixels")
        st.caption(
            f"{histogram['bins']} bins over [{histogram['minimum']:g}, "
            f"{histogram['maximum_exclusive']:g}); entropy is Shannon entropy of these bins."
        )
        if profile.channel_statistics:
            st.markdown("**Channel statistics**")
            st.dataframe([
                {"Channel": channel.channel, "Mean": channel.statistics.mean,
                 "Standard deviation": channel.statistics.standard_deviation,
                 "Minimum": channel.statistics.minimum, "Maximum": channel.statistics.maximum}
                for channel in profile.channel_statistics
            ], hide_index=True, width="stretch")
        if profile.alpha_statistics is not None:
            alpha = profile.alpha_statistics
            st.caption(f"Alpha: mean {alpha.mean}, range {alpha.minimum}–{alpha.maximum} across {alpha.sample_count:,} pixels.")

    st.markdown("**Quality indicators**")
    quality_columns = st.columns(4)
    quality_columns[0].metric("Brightness", "—" if quality["brightness_normalized"] is None else f"{quality['brightness_normalized']:.3f} normalized")
    quality_columns[1].metric("Contrast", "—" if quality["contrast_std_normalized"] is None else f"{quality['contrast_std_normalized']:.3f} normalized SD")
    quality_columns[2].metric("Sharpness estimate", "—" if quality["sharpness_laplacian_variance"] is None else f"{quality['sharpness_laplacian_variance']:.5g}")
    quality_columns[3].metric("Pixels with clipped channels", "—" if quality["clipped_pixel_fraction"] is None else f"{quality['clipped_pixel_fraction']:.2%}")
    st.caption("Sharpness, brightness, contrast, and clipping flags are screening heuristics, not diagnoses or clinical quality scores.")

    findings = data["findings"]
    if findings:
        st.markdown("**Detected characteristics**")
        st.dataframe([
            {"Finding": item["id"], "Description": item["description"],
             "Severity": item["severity"] or "—", "Evidence": str(item["evidence"])}
            for item in findings
        ], hide_index=True, width="stretch")
    else:
        st.info("No configured profile findings were detected.")
    for warning in data["warnings"]:
        st.warning(warning)
