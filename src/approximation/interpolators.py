from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline, BarycentricInterpolator
from typing import Optional
from .bases import ApproximationResult


def fit_barycentric(x: np.ndarray, y: np.ndarray, degree: int = None) -> ApproximationResult:
    """
    درون‌یابی Barycentric.
    degree اینجا استفاده نمی‌شود؛ روی همه نقاط داده درون‌یابی می‌کند.
    برای مقایسه با چندجمله‌ای‌های درجه پایین، معمولاً روی زیرمجموعه‌ای از نقاط استفاده می‌شود.
    """
    # برای پایداری، نقاط را مرتب می‌کنیم
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    # حذف نقاط تکراری x
    unique_x, idx = np.unique(xs, return_index=True)
    ys = ys[idx]
    model = BarycentricInterpolator(unique_x, ys)
    y_pred = model(x)
    return ApproximationResult("Barycentric", y_pred, design_matrix=None, model=model)


def fit_cubic_spline(x: np.ndarray, y: np.ndarray, degree: int = None) -> ApproximationResult:
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    unique_x, idx = np.unique(xs, return_index=True)
    ys = ys[idx]
    model = CubicSpline(unique_x, ys, bc_type="natural")
    y_pred = model(x)
    return ApproximationResult("Cubic Spline", y_pred, design_matrix=None, model=model)


AVAILABLE_INTERPOLATORS = {
    "Barycentric": fit_barycentric,
    "Cubic Spline": fit_cubic_spline,
}