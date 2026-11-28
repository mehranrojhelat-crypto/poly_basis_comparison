from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional
from ..core.experiment import MethodResult


def plot_approximations(
    x: np.ndarray,
    y: np.ndarray,
    y_true: np.ndarray,
    results: Dict[str, MethodResult],
    x_dense: np.ndarray,
    title: str = "مقایسه روش‌های تقریب",
):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(x, y, c="k", s=35, alpha=0.7, label="داده نویزی", zorder=5)
    ax.plot(x_dense, y_true, "k--", lw=1.5, alpha=0.6, label="تابع واقعی")

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(results), 1)))
    for (name, res), c in zip(results.items(), colors):
        ax.plot(x_dense, res.y_dense_pred, lw=2, label=name, color=c)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_error_bars(results: Dict[str, MethodResult], metric: str = "rmse", on: str = "test"):
    names = list(results.keys())
    if on == "test":
        vals = [results[n].test_metrics[metric] for n in names]
        title = f"مقایسه {metric.upper()} روی داده آزمون"
    elif on == "dense":
        vals = [results[n].dense_metrics[metric] for n in names]
        title = f"مقایسه {metric.upper()} نسبت به تابع واقعی"
    else:
        vals = [results[n].train_metrics[metric] for n in names]
        title = f"مقایسه {metric.upper()} روی داده آموزش"

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(names, vals, alpha=0.8)
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.4f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return fig


def plot_degree_sweep(
    sweep: Dict[str, Dict[int, MethodResult]],
    metric: str = "rmse",
    on: str = "test",
):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, deg_map in sweep.items():
        degrees = sorted(deg_map.keys())
        if on == "test":
            vals = [deg_map[d].test_metrics[metric] for d in degrees]
        elif on == "dense":
            vals = [deg_map[d].dense_metrics[metric] for d in degrees]
        else:
            vals = [deg_map[d].train_metrics[metric] for d in degrees]
        ax.plot(degrees, vals, marker="o", lw=2, label=name)

    ax.set_xlabel("درجه چندجمله‌ای")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"تأثیر درجه بر {metric.upper()} ({on})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_condition_numbers(results: Dict[str, MethodResult]):
    names = []
    vals = []
    for n, r in results.items():
        if np.isfinite(r.condition_number):
            names.append(n)
            vals.append(r.condition_number)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    if not names:
        ax.text(0.5, 0.5, "عدد شرط برای این روش‌ها تعریف نشده", ha="center")
        return fig
    ax.bar(names, vals, alpha=0.8, color="coral")
    ax.set_yscale("log")
    ax.set_ylabel("Condition Number (log scale)")
    ax.set_title("پایداری عددی (عدد شرط ماتریس طراحی)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig