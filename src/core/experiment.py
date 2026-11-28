from __future__ import annotations
import time
import numpy as np
from typing import Dict, List, Any, Callable, Optional
from dataclasses import dataclass, field

from ..approximation.bases import AVAILABLE_BASIS_METHODS, ApproximationResult
from ..approximation.interpolators import AVAILABLE_INTERPOLATORS
from ..evaluation.metrics import compute_all_metrics


@dataclass
class MethodResult:
    name: str
    train_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    dense_metrics: Dict[str, float]          # خطا نسبت به تابع واقعی روی شبکه متراکم
    condition_number: float
    execution_time: float
    y_train_pred: np.ndarray
    y_test_pred: np.ndarray
    y_dense_pred: np.ndarray


@dataclass
class ExperimentConfig:
    degree: int = 3
    methods: Optional[List[str]] = None
    test_size: float = 0.25
    random_state: int = 42
    noise_std: float = 0.25
    n_points: int = 40
    x_range: tuple = (-2.0, 2.0)


def generate_synthetic_data(
    n_points: int = 40,
    x_range: tuple = (-2.0, 2.0),
    noise_std: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.linspace(x_range[0], x_range[1], n_points)
    y_true = 0.8 * x**3 - 1.5 * x**2 + 0.3 * x + 2 + 0.4 * np.sin(3 * x)
    y = y_true + noise_std * rng.standard_normal(n_points)
    return x, y, y_true


def train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    y_true: np.ndarray,
    test_size: float = 0.25,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    n = len(x)
    indices = np.arange(n)
    rng.shuffle(indices)
    n_test = max(1, int(n * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return (
        x[train_idx], y[train_idx], y_true[train_idx],
        x[test_idx], y[test_idx], y_true[test_idx],
    )


def get_all_methods() -> Dict[str, Callable]:
    methods = {}
    methods.update(AVAILABLE_BASIS_METHODS)
    methods.update(AVAILABLE_INTERPOLATORS)
    return methods


def run_single_method(
    name: str,
    fit_fn: Callable,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    x_dense: np.ndarray,
    y_dense_true: np.ndarray,
    degree: int,
) -> MethodResult:
    t0 = time.perf_counter()

    # برازش روی داده آموزش
    # بعضی روش‌ها (spline/barycentric) degree را نادیده می‌گیرند
    try:
        result: ApproximationResult = fit_fn(x_train, y_train, degree)
    except TypeError:
        result = fit_fn(x_train, y_train)

    elapsed = time.perf_counter() - t0

    # پیش‌بینی
    # برای مدل‌هایی که model دارند، از model استفاده می‌کنیم
    def predict(x_new: np.ndarray) -> np.ndarray:
        if result.model is not None:
            # نگاشت دامنه برای Chebyshev/Legendre
            if name in ("Chebyshev", "Legendre"):
                a, b = x_train.min(), x_train.max()
                if np.isclose(a, b):
                    x_m = np.zeros_like(x_new)
                else:
                    x_m = -1.0 + 2.0 * (x_new - a) / (b - a)
                return result.model(x_m)
            try:
                return result.model(x_new)
            except Exception:
                pass
        # fallback: فقط روی نقاط آموزش مقدار داریم
        if len(x_new) == len(result.y_pred) and np.allclose(x_new, x_train):
            return result.y_pred
        # برای monomial/polyfit با ضرایب
        if result.coeffs is not None and name in ("Monomial (lstsq)", "polyfit"):
            return np.polyval(result.coeffs, x_new)
        # آخرین راه: درون‌یابی خطی ساده از پیش‌بینی آموزش
        order = np.argsort(x_train)
        return np.interp(x_new, x_train[order], result.y_pred[order])

    y_train_pred = predict(x_train)
    y_test_pred = predict(x_test)
    y_dense_pred = predict(x_dense)

    return MethodResult(
        name=name,
        train_metrics=compute_all_metrics(y_train, y_train_pred),
        test_metrics=compute_all_metrics(y_test, y_test_pred),
        dense_metrics=compute_all_metrics(y_dense_true, y_dense_pred),
        condition_number=result.cond,
        execution_time=elapsed,
        y_train_pred=y_train_pred,
        y_test_pred=y_test_pred,
        y_dense_pred=y_dense_pred,
    )


def run_experiment(
    x: np.ndarray,
    y: np.ndarray,
    y_true: np.ndarray,
    config: ExperimentConfig,
) -> Dict[str, MethodResult]:
    x_train, y_train, _, x_test, y_test, _ = train_test_split(
        x, y, y_true, test_size=config.test_size, seed=config.random_state
    )

    # شبکه متراکم برای ارزیابی نسبت به تابع واقعی
    x_dense = np.linspace(x.min(), x.max(), 400)
    # بازسازی y_true روی شبکه متراکم (همان فرمول مصنوعی)
    y_dense_true = 0.8 * x_dense**3 - 1.5 * x_dense**2 + 0.3 * x_dense + 2 + 0.4 * np.sin(3 * x_dense)

    all_methods = get_all_methods()
    selected = config.methods or list(all_methods.keys())

    results = {}
    for name in selected:
        if name not in all_methods:
            continue
        results[name] = run_single_method(
            name,
            all_methods[name],
            x_train, y_train,
            x_test, y_test,
            x_dense, y_dense_true,
            config.degree,
        )
    return results


def run_degree_sweep(
    x: np.ndarray,
    y: np.ndarray,
    y_true: np.ndarray,
    degrees: List[int],
    methods: Optional[List[str]] = None,
    test_size: float = 0.25,
    seed: int = 42,
) -> Dict[str, Dict[int, MethodResult]]:
    """برای هر روش، نتایج را روی درجات مختلف برمی‌گرداند."""
    all_methods = get_all_methods()
    selected = methods or [m for m in all_methods if m not in ("Barycentric", "Cubic Spline")]
    out: Dict[str, Dict[int, MethodResult]] = {m: {} for m in selected}

    for deg in degrees:
        cfg = ExperimentConfig(degree=deg, methods=selected, test_size=test_size, random_state=seed)
        res = run_experiment(x, y, y_true, cfg)
        for name, mr in res.items():
            out[name][deg] = mr
    return out