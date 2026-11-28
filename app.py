import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.core.experiment import (
    generate_synthetic_data,
    run_experiment,
    run_degree_sweep,
    ExperimentConfig,
    get_all_methods,
)
from src.core.recommender import recommend_best
from src.visualization.plots import (
    plot_approximations,
    plot_error_bars,
    plot_degree_sweep,
    plot_condition_numbers,
)

st.set_page_config(page_title="Polynomial Approximation Laboratory", layout="wide")
st.title("Polynomial Approximation Laboratory (PAL)")
st.caption("مقایسه دقت، پایداری عددی و تعمیم‌پذیری روش‌های تقریب چندجمله‌ای")

# --- Sidebar ---
st.sidebar.header("تنظیمات آزمایش")

n_points = st.sidebar.slider("تعداد نقاط", 15, 200, 40)
noise_std = st.sidebar.slider("انحراف معیار نویز", 0.0, 1.0, 0.25, 0.05)
degree = st.sidebar.slider("درجه چندجمله‌ای", 1, 20, 3)
test_size = st.sidebar.slider("نسبت داده آزمون", 0.1, 0.5, 0.25, 0.05)
seed = st.sidebar.number_input("Seed", 0, 9999, 42)

all_method_names = list(get_all_methods().keys())
default_methods = ["Monomial (lstsq)", "Chebyshev", "Legendre", "Hermite (orthogonal)", "Cubic Spline"]
selected_methods = st.sidebar.multiselect(
    "روش‌ها",
    all_method_names,
    default=[m for m in default_methods if m in all_method_names],
)

run_btn = st.sidebar.button("اجرای آزمایش", type="primary")
sweep_btn = st.sidebar.button("مقایسه درجات (۱ تا ۱۵)")

# --- داده ---
x, y, y_true = generate_synthetic_data(
    n_points=n_points, noise_std=noise_std, seed=seed
)
x_dense = np.linspace(x.min(), x.max(), 400)
y_dense_true = 0.8 * x_dense**3 - 1.5 * x_dense**2 + 0.3 * x_dense + 2 + 0.4 * np.sin(3 * x_dense)

if run_btn or "results" not in st.session_state:
    if not selected_methods:
        st.warning("حداقل یک روش انتخاب کنید.")
        st.stop()

    cfg = ExperimentConfig(
        degree=degree,
        methods=selected_methods,
        test_size=test_size,
        random_state=seed,
        noise_std=noise_std,
        n_points=n_points,
    )
    results = run_experiment(x, y, y_true, cfg)
    st.session_state["results"] = results
    st.session_state["cfg"] = cfg

results = st.session_state.get("results", {})

if results:
    best, details, reason = recommend_best(results)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("بهترین روش", best)
    with col2:
        st.metric("Test RMSE", f"{results[best].test_metrics['rmse']:.4f}")
    with col3:
        cond = results[best].condition_number
        st.metric("Condition Number", f"{cond:.2e}" if np.isfinite(cond) else "N/A")

    st.info(f"**دلیل انتخاب:** {reason}")

    # جدول معیارها
    rows = []
    for name, r in results.items():
        rows.append({
            "روش": name,
            "Train RMSE": r.train_metrics["rmse"],
            "Test RMSE": r.test_metrics["rmse"],
            "Dense RMSE": r.dense_metrics["rmse"],
            "MAE (test)": r.test_metrics["mae"],
            "Max Err (test)": r.test_metrics["max_error"],
            "R² (test)": r.test_metrics["r2"],
            "Cond #": r.condition_number if np.isfinite(r.condition_number) else np.nan,
            "Time (ms)": r.execution_time * 1000,
        })
    df = pd.DataFrame(rows).set_index("روش")
    st.subheader("جدول معیارها")
    st.dataframe(
        df.style.format({
            "Train RMSE": "{:.4f}",
            "Test RMSE": "{:.4f}",
            "Dense RMSE": "{:.4f}",
            "MAE (test)": "{:.4f}",
            "Max Err (test)": "{:.4f}",
            "R² (test)": "{:.4f}",
            "Cond #": "{:.2e}",
            "Time (ms)": "{:.2f}",
        }),
        use_container_width=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(["تقریب‌ها", "خطاها", "پایداری عددی", "Sweep درجه"])

    with tab1:
        fig = plot_approximations(x, y, y_dense_true, results, x_dense)
        st.pyplot(fig)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(plot_error_bars(results, "rmse", "test"))
        with c2:
            st.pyplot(plot_error_bars(results, "rmse", "dense"))

    with tab3:
        st.pyplot(plot_condition_numbers(results))
        st.markdown(
            """
            **تفسیر عدد شرط:**  
            - نزدیک به ۱ → پایدار  
            - > ۱۰⁶ → هشدار  
            - > ۱۰¹⁰ → ناپایداری جدی (به‌خصوص در پایه توانی با درجه بالا)
            """
        )

    with tab4:
        if sweep_btn or "sweep" in st.session_state:
            with st.spinner("در حال اجرای sweep درجات..."):
                degrees = list(range(1, 16))
                poly_methods = [m for m in selected_methods if m not in ("Barycentric", "Cubic Spline")]
                sweep = run_degree_sweep(x, y, y_true, degrees, methods=poly_methods or None, seed=seed)
                st.session_state["sweep"] = sweep
            sweep = st.session_state["sweep"]
            st.pyplot(plot_degree_sweep(sweep, "rmse", "test"))
            st.pyplot(plot_degree_sweep(sweep, "rmse", "dense"))
        else:
            st.write("دکمه **مقایسه درجات** را از نوار کناری بزنید.")

st.sidebar.markdown("---")
st.sidebar.markdown("PAL v0.2 — Polynomial Approximation Laboratory")
