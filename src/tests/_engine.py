"""Unit tests covering all 8 CA & Enterprise Finance pillars."""

from src.data_generator import generate_enterprise_dataset
from src.engine import run_enterprise_suite


def test_full_enterprise_suite_detects_planted_anomalies():
    monthly_df, ledger_df = generate_enterprise_dataset(seed=42)
    report = run_enterprise_suite(monthly_df, ledger_df, horizon_months=6)

    # 1. Accounting & Reporting
    assert report["accounting_and_reporting"]["trial_balance_balanced"] is True

    # 2. TDS (Income-tax Act, 2025 / TY 2026-27) & GST GSTR-2B reconciliation
    assert report["taxation_gst_and_tds"]["tds_summary"]["flagged_count"] == 5
    assert report["taxation_gst_and_tds"]["gst_summary"]["gstr2b_mismatch_count"] == 2

    # 3. Cash Flow Forecasting
    assert len(report["forecasting_and_cost_management"]["forecast"]) == 6
    assert report["forecasting_and_cost_management"]["model_metrics"]["mae_inr"] >= 0

    # 4. Forensics (Duplicates, Splitting, Isolation Forest, Benford)
    frn = report["forensics_and_special_mandates"]
    assert len(frn["duplicate_invoices"]) == 2
    split_ids = {row["invoice_id"] for row in frn["threshold_splitting_flags"]}
    assert {"INV-2026-9011", "INV-2026-9012", "INV-2026-9013"}.issubset(split_ids)
    assert frn["isolation_forest_outlier_count"] >= 1

    # 5. Advisory & Governance
    assert len(report["advisory_and_strategy"]["strategic_recommendations"]) >= 3
    assert report["governance_and_leadership"]["sod_violation_count"] == 2
    assert len(report["governance_and_leadership"]["audit_trail_sha256"]) == 5
