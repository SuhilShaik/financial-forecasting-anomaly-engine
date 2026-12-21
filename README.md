# financial-forecasting-anomaly-engine
AI-driven time-series cash flow forecasting and AP/AR anomaly detection engine built with Python &amp; Scikit-Learn
# Financial Forecasting, Tax Compliance & Forensic Anomaly Engine

An end-to-end **AI/ML & Enterprise Finance** engineering suite uniting **6+ years of Indian ERP/finance workflows** with production Python analytics, machine learning, FastAPI microservices, and an interactive Streamlit dashboard.

---

## The 8 Pillars Covered

1. **Accounting & Financial Reporting** — Double-entry Trial Balance verification, P&L / EBITDA margin summary, Liquidity & Solvency ratios (Current, Quick, Debt/Equity), DSO & DPO tracking.
2. **GST Filing & Indirect Tax** — Automated GSTR-2B ITC reconciliation, missing/excess ITC risk quantification, GSTR-1 / GSTR-3B / GSTR-9 / GSTR-9C compliance calendar & late-fee logic.
3. **TDS Filing & Direct Tax (TY 2026-27)** — Mapped to the **Income-tax Act, 2025** (effective April 1, 2026): translates legacy Sections (`194C`, `194J`, `194I`, `194H`, `194Q`) to **Section 393(1)**, references quarterly **Form 138 / Form 140**, flags missing PAN (20% rate) & threshold breaches, and estimates **1%/month** (non-deduction) and **1.5%/month** (late deposit) interest.
4. **Financial & Cost Management** — Budget vs. Actual variance analysis, Contribution Margin Ratio, Annual Break-Even Revenue, and **Ridge Regression** time-series cash flow forecasting (Fourier seasonality + lag-1, strictly time-split validation MAE/RMSE).
5. **Advisory & Strategy** — Base, Upside (+15%), and Downside (-20% − ₹1.5L) 6-month cash flow scenarios, Working Capital cash conversion gap, and metric-driven executive action recommendations.
6. **Forensics & Special Mandates** — Multi-feature **`IsolationForest`** anomaly scoring, **Benford's Law** first-digit MAD test, exact duplicate invoice detection, and sub-₹30,000 `194C` threshold-splitting detection.
7. **Governance & Leadership** — Segregation of Duties (Maker ≠ Checker) enforcement, weighted 0–100 Governance Health Index, and a tamper-evident **SHA-256** cryptographic audit log chain.

---

## Project Structure
```text
financial-forecasting-anomaly-engine/
├── src/
│   ├── data_generator.py    # Synthetic Indian ERP & AP/AR dataset with planted anomalies
│   ├── engine.py            # Core 8-pillar analytics, tax, ML & governance engine
│   └── app.py               # FastAPI REST service
├── tests/
│   └── test_engine.py       # Automated pytest verification suite
├── dashboard.py             # Interactive Streamlit executive dashboard
├── Dockerfile               # Containerized deployment build
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
