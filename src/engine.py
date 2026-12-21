"""Core AI/ML Financial Forecasting, Indian Tax (GST/TDS), Forensics & Governance Engine."""

from datetime import date, timedelta
import hashlib
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler


# Income-tax Act, 2025 (effective April 1, 2026; Tax Year 2026-27) TDS rules
TDS_RULES_TY_2026_27: Dict[str, Dict[str, Any]] = {
    "194C": {
        "new_section": "Sec 393(1) Sl. 6(i)",
        "description": "Contractors & Manpower Supply",
        "threshold_type": "single_or_agg",
        "single_limit": 30_000.0,
        "annual_limit": 1_00_000.0,
        "rate_ind_huf": 0.01,
        "rate_other": 0.02,
    },
    "194J_PROF": {
        "new_section": "Sec 393(1) Sl. 6(iii)",
        "description": "Professional Services",
        "threshold_type": "annual",
        "annual_limit": 50_000.0,
        "rate_ind_huf": 0.10,
        "rate_other": 0.10,
    },
    "194J_TECH": {
        "new_section": "Sec 393(1) Sl. 6(iii)",
        "description": "Technical Services",
        "threshold_type": "annual",
        "annual_limit": 50_000.0,
        "rate_ind_huf": 0.02,
        "rate_other": 0.02,
    },
    "194I_LAND": {
        "new_section": "Sec 393(1) Sl. 2(ii)(b)",
        "description": "Rent - Land, Building or Furniture",
        "threshold_type": "monthly",
        "monthly_limit": 50_000.0,
        "rate_ind_huf": 0.10,
        "rate_other": 0.10,
    },
    "194I_PLANT": {
        "new_section": "Sec 393(1) Sl. 2(ii)(a)",
        "description": "Rent - Plant, Machinery or Equipment",
        "threshold_type": "monthly",
        "monthly_limit": 50_000.0,
        "rate_ind_huf": 0.02,
        "rate_other": 0.02,
    },
    "194H": {
        "new_section": "Sec 393(1) Sl. 1(ii)",
        "description": "Commission or Brokerage",
        "threshold_type": "annual",
        "annual_limit": 20_000.0,
        "rate_ind_huf": 0.02,
        "rate_other": 0.02,
    },
    "194Q": {
        "new_section": "Sec 393(1) Sl. 8(ii)",
        "description": "Purchase of Goods (excess over Rs 50L)",
        "threshold_type": "annual_excess",
        "annual_limit": 50_00_000.0,
        "rate_ind_huf": 0.001,
        "rate_other": 0.001,
    },
}


def _months_part_count(start_dt: date, end_dt: date) -> int:
    """Count calendar months (or part thereof) for TDS interest accrual."""
    if end_dt <= start_dt:
        return 0
    return (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month) + 1


def _next_tds_deposit_due_date(inv_dt: date) -> date:
    """Monthly TDS deposit due date: 7th of next month (Apr 30 for March)."""
    if inv_dt.month == 3:
        return date(inv_dt.year, 4, 30)
    next_month_first = (inv_dt.replace(day=28) + timedelta(days=4)).replace(day=1)
    return next_month_first.replace(day=7)


# 1. Accounting & Financial Reporting Pillar
class AccountingReporter:
    def analyze(self, monthly_df: pd.DataFrame, ledger_df: pd.DataFrame) -> Dict[str, Any]:
        latest_12 = monthly_df.tail(12)
        annual_rev = float(latest_12["revenue"].sum())
        annual_cogs = float(latest_12["cogs"].sum())
        annual_fixed = float(latest_12["opex_fixed"].sum())
        annual_var = float(latest_12["opex_variable"].sum())
        gross_profit = annual_rev - annual_cogs
        ebitda = gross_profit - (annual_fixed + annual_var)
        net_cash_12m = float(latest_12["net_cash_flow"].sum())

        last = monthly_df.iloc[-1]
        current_assets = float(last["current_assets"])
        inventory = float(last["inventory"])
        current_liab = float(last["current_liabilities"])
        debt = float(last["debt"])
        equity = float(last["equity"])

        total_dr = round(float(ledger_df["taxable_amount"].sum() + ledger_df["gst_amount"].sum()), 2)
        total_cr = round(float(ledger_df["total_amount"].sum()), 2)
        tb_balanced = abs(total_dr - total_cr) < 0.05

        return {
            "trial_balance_debits_inr": total_dr,
            "trial_balance_credits_inr": total_cr,
            "trial_balance_balanced": tb_balanced,
            "annual_revenue_inr": round(annual_rev, 2),
            "gross_profit_inr": round(gross_profit, 2),
            "ebitda_inr": round(ebitda, 2),
            "ebitda_margin_pct": round((ebitda / annual_rev) * 100.0, 2),
            "net_cash_flow_12m_inr": round(net_cash_12m, 2),
            "ratios": {
                "current_ratio": round(current_assets / current_liab, 2),
                "quick_ratio": round((current_assets - inventory) / current_liab, 2),
                "debt_to_equity": round(debt / equity, 2),
                "gross_margin_pct": round((gross_profit / annual_rev) * 100.0, 2),
                "avg_dso_days": round(float(latest_12["dso_days"].mean()), 1),
                "avg_dpo_days": round(float(latest_12["dpo_days"].mean()), 1),
            },
        }


# 2. Taxation (Direct & Indirect) + GST Filing + TDS Filing Pillar
class TaxComplianceEngine:
    def analyze(self, monthly_df: pd.DataFrame, ledger_df: pd.DataFrame, as_of: date | None = None) -> Dict[str, Any]:
        eval_date = as_of or date(2026, 12, 21)
        df = ledger_df.copy()
        df["invoice_dt"] = pd.to_datetime(df["invoice_date"]).dt.date
        df["year_month"] = pd.to_datetime(df["invoice_date"]).dt.to_period("M").astype(str)

        df = df.sort_values(["vendor_id", "legacy_tds_section", "invoice_dt", "invoice_id"]).reset_index(drop=True)
        df["vendor_annual_total"] = df.groupby(["vendor_id", "legacy_tds_section"])["taxable_amount"].transform("sum")
        df["vendor_monthly_total"] = df.groupby(["vendor_id", "legacy_tds_section", "year_month"])["taxable_amount"].transform("sum")
        df["cum_vendor_sec"] = df.groupby(["vendor_id", "legacy_tds_section"])["taxable_amount"].cumsum()

        tds_findings: List[Dict[str, Any]] = []
        gst_findings: List[Dict[str, Any]] = []
        total_tds_shortfall = 0.0
        total_tds_interest = 0.0
        total_itc_claimed = float(df["gst_amount"].sum())
        total_itc_2b = float(df["gstr2b_gst_amount"].sum())

        for _, row in df.iterrows():
            sec = row["legacy_tds_section"]
            rule = TDS_RULES_TY_2026_27[sec]
            base = float(row["taxable_amount"])
            taxable_for_tds = base
            applicable = False

            if rule["threshold_type"] == "single_or_agg":
                applicable = (base > rule["single_limit"]) or (float(row["vendor_annual_total"]) > rule["annual_limit"])
            elif rule["threshold_type"] == "annual":
                applicable = float(row["vendor_annual_total"]) > rule["annual_limit"]
            elif rule["threshold_type"] == "monthly":
                applicable = float(row["vendor_monthly_total"]) > rule["monthly_limit"]
            elif rule["threshold_type"] == "annual_excess":
                curr_cum = float(row["cum_vendor_sec"])
                prev_cum = curr_cum - base
                taxable_for_tds = max(0.0, curr_cum - rule["annual_limit"]) - max(0.0, prev_cum - rule["annual_limit"])
                applicable = taxable_for_tds > 0.0

            rate = rule["rate_ind_huf"] if row["vendor_type"] == "IND_HUF" else rule["rate_other"]
            pan_missing = not str(row["pan"]).strip()
            if pan_missing and applicable:
                rate = max(rate, 0.20)

            expected_tds = round(taxable_for_tds * rate, 2) if applicable else 0.0
            actual_tds = float(row["tds_deducted"])
            shortfall = round(max(0.0, expected_tds - actual_tds), 2)

            inv_dt = row["invoice_dt"]
            due_deposit = _next_tds_deposit_due_date(inv_dt)
            dep_str = str(row["tds_deposited_date"]).strip()
            late_deposit = False
            interest = 0.0

            if shortfall > 1.0:
                m_non_deduct = _months_part_count(inv_dt, eval_date)
                interest += round(shortfall * 0.01 * m_non_deduct, 2)
                total_tds_shortfall += shortfall

            if actual_tds > 0 and dep_str:
                dep_dt = date.fromisoformat(dep_str)
                if dep_dt > due_deposit:
                    late_deposit = True
                    m_late_dep = _months_part_count(inv_dt, dep_dt)
                    interest += round(actual_tds * 0.015 * m_late_dep, 2)

            if shortfall > 1.0 or pan_missing or late_deposit:
                total_tds_interest += interest
                tds_findings.append({
                    "invoice_id": row["invoice_id"],
                    "vendor_name": row["vendor_name"],
                    "legacy_section": sec,
                    "ita_2025_section": rule["new_section"],
                    "expected_tds_inr": expected_tds,
                    "actual_tds_inr": actual_tds,
                    "shortfall_inr": shortfall,
                    "pan_missing": pan_missing,
                    "late_deposit": late_deposit,
                    "estimated_interest_inr": round(interest, 2),
                })

            gst_diff = round(float(row["gst_amount"]) - float(row["gstr2b_gst_amount"]), 2)
            if (not bool(row["in_gstr2b"])) or abs(gst_diff) > 1.0:
                gst_findings.append({
                    "invoice_id": row["invoice_id"],
                    "vendor_name": row["vendor_name"],
                    "gstin": row["gstin"],
                    "books_gst_inr": float(row["gst_amount"]),
                    "gstr2b_gst_inr": float(row["gstr2b_gst_amount"]),
                    "itc_at_risk_inr": max(0.0, gst_diff),
                    "reason": "Missing in GSTR-2B" if not bool(row["in_gstr2b"]) else "Amount mismatch vs GSTR-2B",
                })

        last_month_rev = float(monthly_df.iloc[-1]["revenue"])
        output_gst = round(last_month_rev * 0.18, 2)
        annual_turnover = float(monthly_df.tail(12)["revenue"].sum())
        net_itc_risk = round(sum(f["itc_at_risk_inr"] for f in gst_findings), 2)

        return {
            "tax_year": "2026-27 (Income-tax Act, 2025)",
            "tds_summary": {
                "total_tds_deducted_inr": round(float(df["tds_deducted"].sum()), 2),
                "total_tds_shortfall_inr": round(total_tds_shortfall, 2),
                "total_estimated_interest_inr": round(total_tds_interest, 2),
                "flagged_count": len(tds_findings),
                "quarterly_forms": {
                    "salary_form": "Form 138 (Sec 392) - Due Jul 31 / Oct 31 / Jan 31 / May 31",
                    "non_salary_resident_form": "Form 140 (Sec 393(1)) - Quarterly",
                    "monthly_deposit_due": "7th of following month (Apr 30 for March)",
                },
            },
            "tds_findings": tds_findings,
            "gst_summary": {
                "annual_turnover_inr": round(annual_turnover, 2),
                "latest_month_est_output_gst_inr": output_gst,
                "books_itc_claimed_inr": round(total_itc_claimed, 2),
                "gstr2b_eligible_itc_inr": round(total_itc_2b, 2),
                "itc_at_risk_inr": net_itc_risk,
                "gstr2b_mismatch_count": len(gst_findings),
                "filing_calendar": {
                    "GSTR-1": "11th of next month (Monthly) | 13th after quarter (QRMP)",
                    "GSTR-3B": "20th of next month (Monthly) | 22nd/24th after quarter (QRMP)",
                    "GSTR-9_required": annual_turnover > 2_00_00_000,
                    "GSTR-9C_required": annual_turnover > 5_00_00_000,
                    "late_fee_rule": "Rs 50/day regular (Rs 25 CGST + Rs 25 SGST) | Rs 20/day NIL",
                },
            },
            "gst_findings": gst_findings,
        }


# 3. Financial & Cost Management + Time-Series Forecasting Pillar
class ForecastingCostEngine:
    def analyze(self, monthly_df: pd.DataFrame, horizon_months: int = 6) -> Dict[str, Any]:
        df = monthly_df.copy().reset_index(drop=True)
        df["t"] = np.arange(len(df))
        df["sin_m"] = np.sin(2 * np.pi * (df["t"] % 12) / 12.0)
        df["cos_m"] = np.cos(2 * np.pi * (df["t"] % 12) / 12.0)
        df["lag1_cf"] = df["net_cash_flow"].shift(1)
        model_df = df.dropna().reset_index(drop=True)

        features_cf = ["t", "sin_m", "cos_m", "lag1_cf"]
        train, test = model_df.iloc[:-6], model_df.iloc[-6:]

        ridge_cf = Ridge(alpha=1.0).fit(train[features_cf], train["net_cash_flow"])
        val_preds = ridge_cf.predict(test[features_cf])
        mae = float(mean_absolute_error(test["net_cash_flow"], val_preds))
        rmse = float(np.sqrt(mean_squared_error(test["net_cash_flow"], val_preds)))

        ridge_cf_full = Ridge(alpha=1.0).fit(model_df[features_cf], model_df["net_cash_flow"])
        last_t = int(df["t"].iloc[-1])
        last_cf = float(df["net_cash_flow"].iloc[-1])
        last_month_dt = pd.to_datetime(df["month"].iloc[-1] + "-01")

        forecast_rows = []
        for step in range(1, horizon_months + 1):
            t_next = last_t + step
            x_next = pd.DataFrame([{
                "t": t_next,
                "sin_m": math.sin(2 * math.pi * (t_next % 12) / 12.0),
                "cos_m": math.cos(2 * math.pi * (t_next % 12) / 12.0),
                "lag1_cf": last_cf,
            }])
            pred_cf = float(ridge_cf_full.predict(x_next)[0])
            f_month = (last_month_dt + pd.DateOffset(months=step)).strftime("%Y-%m")
            forecast_rows.append({
                "month": f_month,
                "base_cash_flow_inr": round(pred_cf, 2),
                "upside_cash_flow_inr": round(pred_cf * 1.15, 2),
                "downside_cash_flow_inr": round(pred_cf * 0.80 - 1_50_000.0, 2),
            })
            last_cf = pred_cf

        last12 = monthly_df.tail(12)
        actual_rev = float(last12["revenue"].sum())
        budget_rev = float(last12["budget_revenue"].sum())
        actual_opex = float((last12["opex_fixed"] + last12["opex_variable"]).sum())
        budget_opex = float(last12["budget_opex"].sum())
        var_cost_total = float((last12["cogs"] + last12["opex_variable"]).sum())
        fixed_cost_total = float(last12["opex_fixed"].sum())
        cm_ratio = max(0.05, (actual_rev - var_cost_total) / actual_rev)
        break_even_annual = fixed_cost_total / cm_ratio

        return {
            "model_metrics": {
                "algorithm": "Ridge Regression (Time Trend + Fourier Seasonality + Lag-1)",
                "validation_window_months": 6,
                "mae_inr": round(mae, 2),
                "rmse_inr": round(rmse, 2),
            },
            "forecast": forecast_rows,
            "cost_and_variance": {
                "revenue_variance_inr": round(actual_rev - budget_rev, 2),
                "revenue_variance_pct": round(((actual_rev - budget_rev) / budget_rev) * 100.0, 2),
                "opex_variance_inr": round(actual_opex - budget_opex, 2),
                "opex_variance_status": "Unfavorable" if actual_opex > budget_opex else "Favorable",
                "contribution_margin_ratio_pct": round(cm_ratio * 100.0, 2),
                "break_even_annual_revenue_inr": round(break_even_annual, 2),
            },
        }


# 4. Forensics & Special Mandates Pillar
class ForensicsEngine:
    def analyze(self, ledger_df: pd.DataFrame) -> Dict[str, Any]:
        df = ledger_df.copy()
        inv_dates = pd.to_datetime(df["invoice_date"])
        df["is_weekend"] = inv_dates.dt.dayofweek.isin([5, 6]).astype(int)
        df["is_round_1k"] = (df["taxable_amount"] % 1000 == 0).astype(int)
        df["gst_gap"] = (df["gst_amount"] - df["gstr2b_gst_amount"]).abs()
        df["vendor_mean"] = df.groupby("vendor_id")["taxable_amount"].transform("mean")
        df["vendor_std"] = df.groupby("vendor_id")["taxable_amount"].transform("std").replace(0, 1.0).fillna(1.0)
        df["amount_zscore"] = ((df["taxable_amount"] - df["vendor_mean"]) / df["vendor_std"]).abs()

        feat_cols = ["taxable_amount", "gst_gap", "is_weekend", "is_round_1k", "amount_zscore"]
        X = StandardScaler().fit_transform(df[feat_cols].fillna(0.0))
        iso = IsolationForest(contamination=0.05, random_state=42)
        df["iso_anomaly"] = iso.fit_predict(X) == -1
        df["anomaly_score"] = np.round(-iso.score_samples(X), 4)

        dup_mask = df.duplicated(subset=["vendor_id", "taxable_amount", "invoice_date"], keep=False)
        duplicates = df.loc[dup_mask, ["invoice_id", "vendor_name", "invoice_date", "taxable_amount"]].to_dict("records")

        split_df = df[(df["legacy_tds_section"] == "194C") & (df["taxable_amount"].between(25_000, 29_999.99))]
        split_groups = split_df.groupby("vendor_id").filter(lambda g: len(g) >= 2)
        splitting_flags = split_groups[["invoice_id", "vendor_name", "invoice_date", "taxable_amount"]].to_dict("records")

        def _first_digit(val: float) -> int:
            s = f"{abs(val):.2f}".replace(".", "").lstrip("0")
            return int(s[0]) if s else 1

        digits = df["taxable_amount"].apply(_first_digit)
        observed = digits.value_counts(normalize=True).reindex(range(1, 10), fill_value=0.0)
        expected = pd.Series({d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)})
        mad = float((observed - expected).abs().mean())
        benford_status = (
            "Close conformity" if mad < 0.006
            else "Acceptable conformity" if mad < 0.012
            else "Marginally acceptable" if mad < 0.015
            else "Non-conformity (Investigate)"
        )

        ml_outliers = (
            df.loc[df["iso_anomaly"], ["invoice_id", "vendor_name", "invoice_date", "taxable_amount", "anomaly_score", "is_weekend", "gst_gap"]]
            .sort_values("anomaly_score", ascending=False)
            .to_dict("records")
        )

        return {
            "isolation_forest_outlier_count": len(ml_outliers),
            "ml_outliers": ml_outliers,
            "duplicate_invoices": duplicates,
            "threshold_splitting_flags": splitting_flags,
            "benfords_law": {
                "mad": round(mad, 4),
                "status": benford_status,
                "observed_pct": {str(k): round(float(v) * 100.0, 2) for k, v in observed.items()},
                "expected_pct": {str(k): round(float(v) * 100.0, 2) for k, v in expected.items()},
            },
        }


# 5. Advisory & Strategy Pillar
class AdvisoryStrategyEngine:
    def analyze(self, accounting: Dict[str, Any], tax: Dict[str, Any], forecast: Dict[str, Any], forensics: Dict[str, Any]) -> Dict[str, Any]:
        dso = accounting["ratios"]["avg_dso_days"]
        dpo = accounting["ratios"]["avg_dpo_days"]
        cash_conversion_gap = round(dso - dpo, 1)
        downside_6m_cf = sum(row["downside_cash_flow_inr"] for row in forecast["forecast"])
        base_6m_cf = sum(row["base_cash_flow_inr"] for row in forecast["forecast"])

        recs: List[str] = []
        if tax["gst_summary"]["itc_at_risk_inr"] > 0:
            recs.append(
                f"Hold vendor payments on {tax['gst_summary']['gstr2b_mismatch_count']} mismatched GST invoices to protect "
                f"Rs {tax['gst_summary']['itc_at_risk_inr']:,.0f} of eligible Input Tax Credit."
            )
        if tax["tds_summary"]["total_tds_shortfall_inr"] > 0:
            recs.append(
                f"Remediate Rs {tax['tds_summary']['total_tds_shortfall_inr']:,.0f} TDS shortfall under Income-tax Act, 2025 "
                f"Sec 393 promptly to curb Rs {tax['tds_summary']['total_estimated_interest_inr']:,.0f}+ accruing interest."
            )
        if len(forensics["threshold_splitting_flags"]) >= 2:
            recs.append(
                "Review repeat sub-Rs 30,000 contractor bills flagged for potential Sec 393(1) Sl. 6(i) (legacy 194C) splitting."
            )
        if cash_conversion_gap > 0:
            recs.append(
                f"Working capital cash gap is {cash_conversion_gap} days (DSO {dso} vs DPO {dpo}); automate AR reminders to accelerate collections."
            )
        if forecast["cost_and_variance"]["opex_variance_status"] == "Unfavorable":
            recs.append(
                f"OpEx exceeded budget by Rs {forecast['cost_and_variance']['opex_variance_inr']:,.0f}; review discretionary fixed costs before next quarter."
            )

        return {
            "working_capital_gap_days": cash_conversion_gap,
            "projected_6m_base_cash_inr": round(base_6m_cf, 2),
            "projected_6m_downside_cash_inr": round(downside_6m_cf, 2),
            "strategic_recommendations": recs,
        }


# 6. Governance & Leadership Pillar (SoD + SHA-256 Tamper-Evident Audit Trail)
class GovernanceEngine:
    def analyze(self, ledger_df: pd.DataFrame, accounting: Dict[str, Any], tax: Dict[str, Any], forensics: Dict[str, Any]) -> Dict[str, Any]:
        sod_df = ledger_df[ledger_df["created_by"] == ledger_df["approved_by"]]
        sod_violations = sod_df[["invoice_id", "vendor_name", "taxable_amount", "created_by", "approved_by"]].to_dict("records")

        score = 100.0
        if not accounting["trial_balance_balanced"]:
            score -= 25.0
        score -= min(20.0, len(sod_violations) * 6.0)
        score -= min(20.0, tax["tds_summary"]["flagged_count"] * 3.0)
        score -= min(20.0, tax["gst_summary"]["gstr2b_mismatch_count"] * 5.0)
        score -= min(15.0, len(forensics["duplicate_invoices"]) * 4.0)
        score = round(max(0.0, score), 1)

        events = [
            ("TRIAL_BALANCE", f"balanced={accounting['trial_balance_balanced']}"),
            ("TDS_COMPLIANCE_TY2627", f"flagged={tax['tds_summary']['flagged_count']};shortfall={tax['tds_summary']['total_tds_shortfall_inr']}"),
            ("GST_GSTR2B_RECON", f"mismatches={tax['gst_summary']['gstr2b_mismatch_count']};itc_risk={tax['gst_summary']['itc_at_risk_inr']}"),
            ("FORENSICS_SCAN", f"outliers={forensics['isolation_forest_outlier_count']};dups={len(forensics['duplicate_invoices'])}"),
            ("SOD_CONTROLS", f"violations={len(sod_violations)};governance_score={score}"),
        ]
        prev_hash = "0" * 64
        audit_chain: List[Dict[str, str]] = []
        for seq, (event_type, details) in enumerate(events, start=1):
            payload = f"{seq}|{event_type}|{details}|{prev_hash}"
            curr_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            audit_chain.append({
                "seq": str(seq),
                "event_type": event_type,
                "details": details,
                "prev_hash": prev_hash[:16],
                "sha256_hash": curr_hash[:16],
            })
            prev_hash = curr_hash

        return {
            "governance_health_score": score,
            "sod_violation_count": len(sod_violations),
            "sod_violations": sod_violations,
            "audit_trail_sha256": audit_chain,
        }


def run_enterprise_suite(monthly_df: pd.DataFrame, ledger_df: pd.DataFrame, horizon_months: int = 6) -> Dict[str, Any]:
    accounting = AccountingReporter().analyze(monthly_df, ledger_df)
    tax = TaxComplianceEngine().analyze(monthly_df, ledger_df)
    forecast = ForecastingCostEngine().analyze(monthly_df, horizon_months=horizon_months)
    forensics = ForensicsEngine().analyze(ledger_df)
    advisory = AdvisoryStrategyEngine().analyze(accounting, tax, forecast, forensics)
    governance = GovernanceEngine().analyze(ledger_df, accounting, tax, forensics)

    return {
        "accounting_and_reporting": accounting,
        "taxation_gst_and_tds": tax,
        "forecasting_and_cost_management": forecast,
        "forensics_and_special_mandates": forensics,
        "advisory_and_strategy": advisory,
        "governance_and_leadership": governance,
    }
