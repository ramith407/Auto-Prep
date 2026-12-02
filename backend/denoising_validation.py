"""Shared validation for image denoising recommendation and execution inputs."""

from __future__ import annotations

import math
from typing import Any


def validate_denoising_parameters(
    method: Any,
    parameters: Any,
    *,
    allow_incomplete: bool = False,
) -> list[str]:
    """Validate the preprocessor's Gaussian and median denoising contract.

    When ``allow_incomplete`` is true, absent required values are returned as
    field names. Supplied but invalid values are always rejected.
    """
    if not isinstance(parameters, dict):
        raise ValueError("denoising parameters must be a dictionary")

    if method is None:
        if not allow_incomplete:
            raise ValueError("denoising method must be 'gaussian' or 'median'")
        unknown = set(parameters) - {"kernel_size", "sigma"}
        if unknown:
            raise ValueError(f"unexpected denoising parameter(s): {sorted(unknown)}")
        missing = ["method"]
        if "kernel_size" not in parameters:
            missing.append("kernel_size")
        return missing

    if not isinstance(method, str) or method not in {"gaussian", "median"}:
        raise ValueError("denoising method must be 'gaussian' or 'median'")

    allowed = {"kernel_size", "sigma"} if method == "gaussian" else {"kernel_size"}
    unexpected = set(parameters) - allowed
    if unexpected:
        raise ValueError(f"unexpected parameter(s) for {method} denoising: {sorted(unexpected)}")

    missing: list[str] = []
    if "kernel_size" not in parameters:
        missing.append("kernel_size")
    if method == "gaussian" and "sigma" not in parameters:
        missing.append("sigma")
    kernel = parameters.get("kernel_size")
    if method == "median":
        if "kernel_size" in parameters and (
            isinstance(kernel, bool) or not isinstance(kernel, int) or kernel < 3 or kernel % 2 == 0
        ):
            raise ValueError("median kernel_size must be an odd integer of at least 3")
        if "sigma" in parameters:
            raise ValueError("sigma is only valid for Gaussian denoising")
    else:
        if "kernel_size" not in parameters:
            valid_kernel = True
        elif isinstance(kernel, int) and not isinstance(kernel, bool):
            valid_kernel = kernel > 0 and kernel % 2 == 1
        elif isinstance(kernel, (list, tuple)) and len(kernel) == 2:
            valid_kernel = all(
                isinstance(value, int) and not isinstance(value, bool)
                and value > 0 and value % 2 == 1
                for value in kernel
            )
        else:
            valid_kernel = False
        if not valid_kernel:
            raise ValueError("Gaussian kernel_size must be an odd positive integer or pair")
        sigma = parameters.get("sigma")
        if "sigma" in parameters and (isinstance(sigma, bool) or not isinstance(sigma, (int, float))
                or not math.isfinite(float(sigma)) or sigma < 0):
            raise ValueError("Gaussian sigma must be a finite non-negative number")
    if missing and allow_incomplete:
        return missing
    if "kernel_size" in missing:
        raise ValueError("denoising kernel_size is required")
    if "sigma" in missing:
        raise ValueError("Gaussian denoising requires an explicit sigma parameter")
    return []
