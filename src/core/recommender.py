from __future__ import annotations
from typing import Dict, List, Tuple
from .experiment import MethodResult


def recommend_best(
    results: Dict[str, MethodResult],
    weights: Dict[str, float] | None = None,
) -> Tuple[str, Dict[str, float], str]:
    """
    انتخاب بهترین روش بر اساس امتیاز ترکیبی.

    weights پیش‌فرض:
      - test_rmse : مهم‌ترین معیار تعمیم
      - dense_rmse: خطا نسبت به تابع واقعی
      - log_cond  : پایداری عددی
      - time      : هزینه محاسباتی
    """
    if weights is None:
        weights = {
            "test_rmse": 0.40,
            "dense_rmse": 0.30,
            "log_cond": 0.20,
            "time": 0.10,
        }

    scores = {}
    details = {}

    # نرمال‌سازی ساده با رتبه یا مقیاس min-max
    names = list(results.keys())
    if not names:
        return "", {}, "نتیجه‌ای موجود نیست."

    test_rmses = np.array([results[n].test_metrics["rmse"] for n in names])
    dense_rmses = np.array([results[n].dense_metrics["rmse"] for n in names])
    log_conds = np.array([
        np.log10(max(results[n].condition_number, 1.0))
        if np.isfinite(results[n].condition_number)
        else 16.0
        for n in names
    ])
    times = np.array([results[n].execution_time for n in names])

    def minmax(a):
        a = np.asarray(a, dtype=float)
        rng = a.max() - a.min()
        if rng < 1e-15:
            return np.zeros_like(a)
        return (a - a.min()) / rng

    # هرچه کمتر بهتر → امتیاز = 1 - نرمال‌شده
    s_test = 1.0 - minmax(test_rmses)
    s_dense = 1.0 - minmax(dense_rmses)
    s_cond = 1.0 - minmax(log_conds)
    s_time = 1.0 - minmax(times)

    for i, name in enumerate(names):
        score = (
            weights["test_rmse"] * s_test[i]
            + weights["dense_rmse"] * s_dense[i]
            + weights["log_cond"] * s_cond[i]
            + weights["time"] * s_time[i]
        )
        scores[name] = float(score)
        details[name] = {
            "score": float(score),
            "test_rmse": float(test_rmses[i]),
            "dense_rmse": float(dense_rmses[i]),
            "condition_number": float(results[name].condition_number),
            "time": float(times[i]),
        }

    best = max(scores, key=scores.get)
    reason_parts = []
    r = results[best]
    reason_parts.append(f"Test RMSE = {r.test_metrics['rmse']:.4f}")
    reason_parts.append(f"Dense RMSE = {r.dense_metrics['rmse']:.4f}")
    if np.isfinite(r.condition_number):
        reason_parts.append(f"شرط ماتریس ≈ {r.condition_number:.2e}")
    reason_parts.append(f"زمان ≈ {r.execution_time*1000:.2f} ms")
    reason = " | ".join(reason_parts)

    return best, details, reason


# برای استفاده از numpy در recommender
import numpy as np