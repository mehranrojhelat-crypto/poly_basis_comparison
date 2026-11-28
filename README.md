```markdown
# Polynomial Approximation Laboratory (PAL)

آزمایشگاه محاسباتی برای مقایسه دقت، پایداری عددی و تعمیم‌پذیری روش‌های تقریب چندجمله‌ای.

## قابلیت‌ها

- روش‌ها: Monomial (lstsq)، polyfit، Chebyshev، Legendre، Hermite (orthogonal)، Barycentric، Cubic Spline
- معیارها: RMSE / MAE / Max Error / R² روی Train، Test و شبکه متراکم
- عدد شرط ماتریس طراحی
- مقایسه درجات ۱–۱۵
- پیشنهاد خودکار بهترین روش
- رابط تعاملی Streamlit
- ماژول مستقل MATLAB

## نصب و اجرا

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## ساختار پروژه

```text
poly_basis_comparison/
├── data/
├── src/
│   ├── approximation/
│   │   ├── bases.py
│   │   └── interpolators.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── stability.py
│   ├── visualization/
│   │   └── plots.py
│   └── core/
│       ├── experiment.py
│       └── recommender.py
├── matlab/
│   ├── run_comparison.m
│   └── numerical_stability.m
├── app.py
├── requirements.txt
└── README.md
```

## نکته علمی

پایه‌های چندجمله‌ای درجه یکسان در حالت ایده‌آل فضای یکسانی را پوشش می‌دهند.  
ارزش مقایسه در پایداری عددی، رفتار در درجات بالا، هزینه محاسباتی و خطای تعمیم است، نه فقط RMSE روی داده آموزش.

## MATLAB

```matlab
cd matlab
run_comparison
numerical_stability
```
```
