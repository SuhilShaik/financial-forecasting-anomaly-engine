"""FastAPI Service for the Financial Forecasting, Tax & Anomaly Engine."""

from fastapi import FastAPI, Query
from src.data_generator import generate_enterprise_dataset
from src.engine import (
    AccountingReporter,
    AdvisoryStrategyEngine,
    ForecastingCostEngine,
    ForensicsEngine,
    GovernanceEngine,
    TaxComplianceEngine,
    run_enterprise_suite,
)

app = FastAPI(
    title="Financial Forecasting, Tax Compliance & Anomaly Engine",
    description=(
        "Enterprise AI/ML suite covering Accounting & Reporting, GST/TDS Compliance "
        "(Income-tax Act, 2025 / TY 2026-27), Cost & Cash Flow Forecasting, "
        "Forensics (IsolationForest + Benford's Law), Advisory, and Governance."
    ),
    version="1.0.0",
)

monthly_df, ledger_df = generate_enterprise_dataset()


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "financial-forecasting-anomaly-engine"}


@app.get("/run-full-audit")
def full_audit(horizon_months: int = Query(default=6, ge=1, le=24)):
    return run_enterprise_suite(monthly_df, ledger_df, horizon_months=horizon_months)


@app.get("/accounting")
def accounting():
    return AccountingReporter().analyze(monthly_df, ledger_df)


@app.get("/tax-compliance")
def tax_compliance():
    return TaxComplianceEngine().analyze(monthly_df, ledger_df)


@app.get("/forecast")
def forecast(horizon_months: int = Query(default=6, ge=1, le=24)):
    return ForecastingCostEngine().analyze(monthly_df, horizon_months=horizon_months)


@app.get("/forensics")
def forensics():
    return ForensicsEngine().analyze(ledger_df)


@app.get("/governance")
def governance():
    acc = AccountingReporter().analyze(monthly_df, ledger_df)
    tax = TaxComplianceEngine().analyze(monthly_df, ledger_df)
    frn = ForensicsEngine().analyze(ledger_df)
    return GovernanceEngine().analyze(ledger_df, acc, tax, frn)


@app.get("/advisory")
def advisory(horizon_months: int = Query(default=6, ge=1, le=24)):
    acc = AccountingReporter().analyze(monthly_df, ledger_df)
    tax = TaxComplianceEngine().analyze(monthly_df, ledger_df)
    fc = ForecastingCostEngine().analyze(monthly_df, horizon_months=horizon_months)
    frn = ForensicsEngine().analyze(ledger_df)
    return AdvisoryStrategyEngine().analyze(acc, tax, fc, frn)
