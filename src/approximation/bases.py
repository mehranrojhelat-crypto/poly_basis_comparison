from __future__ import annotations
import numpy as np
from numpy.polynomial.chebyshev import Chebyshev
from numpy.polynomial.hermite import Hermite
from numpy.polynomial.legendre import Legendre
from typing import Tuple, Optional
from ..evaluation.stability import condition_number, vandermonde_matrix


class ApproximationResult:
    def __init__(
        self,
        name: str,
        y_pred: np.ndarray,
        design_matrix: Optional[np.ndarray] = None,
        coeffs: Optional[np.ndarray] = None,
        model=None,
    ):
        self.name = name
        self.y_pred = y_pred
        self.design_matrix = design_matrix
        self.coeffs = coeffs
        self.model = model
        self.cond = condition_number(design_matrix) if design_matrix is not None else float("nan")


def fit_monomial(x: np.ndarray, y: np.ndarray, degree: int) -> ApproximationResult:
    """برازش در پایه توانی با lstsq (پایدارتر از polyfit در درجات بالا)."""
    V = vandermonde_matrix(x, degree)
    coeffs, _, rank, s = np.linalg.lstsq(V, y, rcond=None)
    y_pred = V @ coeffs
    return ApproximationResult("Monomial (lstsq)", y_pred, design_matrix=V, coeffs=coeffs)


def fit_polyfit(x: np.ndarray, y: np.ndarray, degree: int) -> ApproximationResult:
    """همان polyfit استاندارد numpy (برای مقایسه)."""
    coeffs = np.polyfit(x, y, degree)
    p = np.poly1d(coeffs)
    y_pred = p(x)
    V = vandermonde_matrix(x, degree)
    return ApproximationResult("polyfit", y_pred, design_matrix=V, coeffs=coeffs, model=p)


def _map_to_standard(x: np.ndarray, domain: Tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    a, b = x.min(), x.max()
    if np.isclose(a, b):
        return np.zeros_like(x)
    return domain[0] + (domain[1] - domain[0]) * (x - a) / (b - a)


def fit_chebyshev(x: np.ndarray, y: np.ndarray, degree: int) -> ApproximationResult:
    x_mapped = _map_to_standard(x)
    model = Chebyshev.fit(x_mapped, y, degree, domain=[-1, 1])
    y_pred = model(x_mapped)
    # ماتریس طراحی تقریبی در پایه Chebyshev
    from numpy.polynomial.chebyshev import chebvander
    A = chebvander(x_mapped, degree)
    return ApproximationResult("Chebyshev", y_pred, design_matrix=A, model=model)


def fit_hermite(x: np.ndarray, y: np.ndarray, degree: int) -> ApproximationResult:
    """چندجمله‌ای‌های متعامد Hermite (نه درون‌یابی Hermite با مشتق)."""
    model = Hermite.fit(x, y, degree)
    y_pred = model(x)
    from numpy.polynomial.hermite import hermvander
    A = hermvander(x, degree)
    return ApproximationResult("Hermite (orthogonal)", y_pred, design_matrix=A, model=model)


def fit_legendre(x: np.ndarray, y: np.ndarray, degree: int) -> ApproximationResult:
    x_mapped = _map_to_standard(x)
    model = Legendre.fit(x_mapped, y, degree, domain=[-1, 1])
    y_pred = model(x_mapped)
    from numpy.polynomial.legendre import legvander
    A = legvander(x_mapped, degree)
    return ApproximationResult("Legendre", y_pred, design_matrix=A, model=model)


AVAILABLE_BASIS_METHODS = {
    "Monomial (lstsq)": fit_monomial,
    "polyfit": fit_polyfit,
    "Chebyshev": fit_chebyshev,
    "Hermite (orthogonal)": fit_hermite,
    "Legendre": fit_legendre,
}