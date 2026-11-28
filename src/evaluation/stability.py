from __future__ import annotations
import numpy as np
from typing import Optional


def condition_number(A: np.ndarray, p: Optional[int | float] = 2) -> float:
    """عدد شرط ماتریس (هرچه بزرگ‌تر → ناپایدارتر)."""
    if A is None or A.size == 0:
        return float("inf")
    try:
        return float(np.linalg.cond(A, p=p))
    except np.linalg.LinAlgError:
        return float("inf")


def vandermonde_matrix(x: np.ndarray, degree: int) -> np.ndarray:
    """ماتریس ون‌درموند با ستون‌های x^deg ... x^0"""
    return np.vander(x, N=degree + 1, increasing=False)