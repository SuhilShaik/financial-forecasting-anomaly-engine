"""Synthetic Indian Enterprise ERP & Financial Dataset Generator (TY 2026-27)."""

from datetime import date, timedelta
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


def generate_enterprise_dataset(seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 36 months of financials plus AP/AR vendor ledger with planted anomalies."""
    rng = np.random.default_rng(seed)

    # 1. 36 months of Accounting, Cost & Cash Flow data (Jan 2024 - Dec 2026)
    months = pd.date_range("2024-01-01", periods=36, freq="MS")
    t = np.arange(36)
    seasonal = 1.0 + 0.14 * np.sin(2 * np.pi * t / 12) + 0.05 * np.cos(4 * np.pi * t / 12)

    revenue = np.round((42_00_000 + t * 1_15_000) * seasonal + rng.normal(0, 1_80_000, 36), 2)
    cogs = np.round(revenue * rng.uniform(0.51, 0.56, 36), 2)
    opex_fixed = np.round(9_50_000 + t * 12_000 + rng.normal(0, 25_000, 36), 2)
    opex_variable = np.round(revenue * rng.uniform(0.08, 0.11, 36), 2)
    budget_revenue = np.round((41_50_000 + t * 1_10_000) * seasonal, 2)
    budget_opex = np.round(opex_fixed * 0.96 + budget_revenue * 0.09, 2)

    cash_inflow = np.round(revenue * rng.uniform(0.90, 1.04, 36), 2)
    cash_outflow = np.round((cogs + opex_fixed + opex_variable) * rng.uniform(0.92, 1.03, 36), 2)
    net_cash_flow = np.round(cash_inflow - cash_outflow, 2)

    monthly_df = pd.DataFrame({
        "month": months.strftime("%Y-%m"),
        "revenue": revenue,
        "budget_revenue": budget_revenue,
        "cogs": cogs,
        "opex_fixed": opex_fixed,
        "opex_variable": opex_variable,
        "budget_opex": budget_opex,
        "cash_inflow": cash_inflow,
        "cash_outflow": cash_outflow,
        "net_cash_flow": net_cash_flow,
        "dso_days": np.round(rng.uniform(36, 52, 36), 1),
        "dpo_days": np.round(rng.uniform(28, 42, 36), 1),
        "opening_cash": 1_50_00_000.0,
        "debt": 85_00_000.0,
        "equity": 2_40_00_000.0,
        "current_assets": np.round(1_85_00_000 + np.cumsum(net_cash_flow) * 0.4, 2),
        "inventory": 48_00_000.0,
        "current_liabilities": 92_00_000.0,
    })

    # 2. Vendor AP Ledger for Tax Year 2026-27 (Apr 2026 - Dec 2026)
    vendors = [
        ("V001", "Bharat Logistics Pvt Ltd", "COMPANY", "194C", "29AABCB1234F1Z5", "AABCB1234F"),
        ("V002", "Kurnool Tech Consultants", "COMPANY", "194J_TECH", "37AABCK5678G1Z2", "AABCK5678G"),
        ("V003", "Rao & Partners CA", "FIRM", "194J_PROF", "37AABFR9012H1Z8", "AABFR9012H"),
        ("V004", "Deccan Commercial Spaces", "COMPANY", "194I_LAND", "36AABCD3456J1Z1", "AABCD3456J"),
        ("V005", "Sri Sai Manpower Services", "IND_HUF", "194C", "37ABCPK7890K1Z4", "ABCPK7890K"),
        ("V006", "Apex Industrial Brokers", "COMPANY", "194H", "29AABCA2468L1Z9", "AABCA2468L"),
        ("V007", "Nandyal Raw Materials", "COMPANY", "194Q", "37AABCN1357M1Z3", "AABCN1357M"),
        ("V008", "Metro Plant Leasing", "COMPANY", "194I_PLANT", "36AABCM9753N1Z7", "AABCM9753N"),
    ]
    rate_map = {
        "194C": {"IND_HUF": 0.01, "OTHER": 0.02},
        "194J_PROF": {"IND_HUF": 0.10, "OTHER": 0.10},
        "194J_TECH": {"IND_HUF": 0.02, "OTHER": 0.02},
        "194I_LAND": {"IND_HUF": 0.10, "OTHER": 0.10},
        "194I_PLANT": {"IND_HUF": 0.02, "OTHER": 0.02},
        "194H": {"IND_HUF": 0.02, "OTHER": 0.02},
        "194Q": {"IND_HUF": 0.001, "OTHER": 0.001},
    }
    makers = ["maker_anita", "maker_rahul", "maker_suhil"]
    checkers = ["checker_priya", "cfo_vikram"]
    start_dt = date(2026, 4, 1)

    rows: List[Dict[str, Any]] = []
    for i in range(1, 145):
        v_id, v_name, v_type, sec, gstin, pan = vendors[i % len(vendors)]
        inv_dt = start_dt + timedelta(days=int(rng.integers(0, 260)))

        if sec == "194Q":
            base = float(rng.uniform(3_50_000, 12_00_000))
        elif sec == "194I_LAND":
            base = float(rng.uniform(55_000, 1_40_000))
        elif sec == "194J_PROF":
            base = float(rng.uniform(35_000, 1_10_000))
        else:
            base = float(rng.uniform(18_000, 1_25_000))
        base = round(base, 2)
        gst_rate = 18.0
        gst_amt = round(base * gst_rate / 100.0, 2)
        next_month_first = (inv_dt.replace(day=28) + timedelta(days=4)).replace(day=1)
        tds_deposit_dt = next_month_first.replace(day=6)

        rows.append({
            "invoice_id": f"INV-2026-{i:04d}",
            "invoice_date": inv_dt.isoformat(),
            "vendor_id": v_id,
            "vendor_name": v_name,
            "vendor_type": v_type,
            "gstin": gstin,
            "pan": pan,
            "legacy_tds_section": sec,
            "taxable_amount": base,
            "gst_rate": gst_rate,
            "gst_amount": gst_amt,
            "total_amount": round(base + gst_amt, 2),
            "tds_deducted": 0.0,
            "tds_deposited_date": tds_deposit_dt.isoformat(),
            "in_gstr2b": True,
            "gstr2b_gst_amount": gst_amt,
            "created_by": makers[i % len(makers)],
            "approved_by": checkers[0] if base < 2_50_000 else checkers[1],
        })

    # Compute accurate chronological baseline TDS (incl. cumulative Rs 50L excess for 194Q)
    base_df = pd.DataFrame(rows).sort_values(
        ["vendor_id", "legacy_tds_section", "invoice_date", "invoice_id"]
    ).reset_index(drop=True)
    cum_map: Dict[Tuple[str, str], float] = {}
    computed_tds: List[float] = []
    for _, r in base_df.iterrows():
        key = (str(r["vendor_id"]), str(r["legacy_tds_section"]))
        sec = str(r["legacy_tds_section"])
        amt = float(r["taxable_amount"])
        tds_rate = rate_map[sec]["IND_HUF" if r["vendor_type"] == "IND_HUF" else "OTHER"]
        if sec == "194Q":
            prev = cum_map.get(key, 0.0)
            curr = prev + amt
            cum_map[key] = curr
            taxable_excess = max(0.0, curr - 50_00_000.0) - max(0.0, prev - 50_00_000.0)
            computed_tds.append(round(taxable_excess * tds_rate, 2))
        else:
            computed_tds.append(round(amt * tds_rate, 2))
    base_df["tds_deducted"] = computed_tds
    rows = base_df.to_dict("records")

    # Planted anomalies for forensics, tax & governance testing
    # 1. Exact duplicate invoice (non-194Q vendor row so 194Q cumulative stays clean)
    dup_source = next(r for r in rows if r["legacy_tds_section"] == "194I_LAND")
    dup = dict(dup_source)
    dup["invoice_id"] = "INV-2026-9001"
    rows.append(dup)

    # 2. Threshold splitting just below Rs 30,000 (194C single bill limit) with zero TDS
    for k, amt in enumerate([29400.0, 29100.0, 29600.0], start=1):
        rows.append({
            "invoice_id": f"INV-2026-901{k}",
            "invoice_date": (date(2026, 8, 10) + timedelta(days=k)).isoformat(),
            "vendor_id": "V005",
            "vendor_name": "Sri Sai Manpower Services",
            "vendor_type": "IND_HUF",
            "gstin": "37ABCPK7890K1Z4",
            "pan": "ABCPK7890K",
            "legacy_tds_section": "194C",
            "taxable_amount": amt,
            "gst_rate": 18.0,
            "gst_amount": round(amt * 0.18, 2),
            "total_amount": round(amt * 1.18, 2),
            "tds_deducted": 0.0,
            "tds_deposited_date": "",
            "in_gstr2b": True,
            "gstr2b_gst_amount": round(amt * 0.18, 2),
            "created_by": "maker_rahul",
            "approved_by": "checker_priya",
        })

    # 3. Missing PAN (20% TDS), zero deduction, missing from GSTR-2B, and SoD violation
    rows.append({
        "invoice_id": "INV-2026-9020",
        "invoice_date": "2026-07-14",
        "vendor_id": "V003",
        "vendor_name": "Rao & Partners CA",
        "vendor_type": "FIRM",
        "gstin": "37AABFR9012H1Z8",
        "pan": "",
        "legacy_tds_section": "194J_PROF",
        "taxable_amount": 1_85_000.0,
        "gst_rate": 18.0,
        "gst_amount": 33_300.0,
        "total_amount": 2_18_300.0,
        "tds_deducted": 0.0,
        "tds_deposited_date": "",
        "in_gstr2b": False,
        "gstr2b_gst_amount": 0.0,
        "created_by": "maker_anita",
        "approved_by": "maker_anita",
    })

    # 4. Sunday round-sum outlier, late TDS deposit, excess ITC claim, and SoD violation
    rows.append({
        "invoice_id": "INV-2026-9030",
        "invoice_date": "2026-10-18",
        "vendor_id": "V006",
        "vendor_name": "Apex Industrial Brokers",
        "vendor_type": "COMPANY",
        "gstin": "29AABCA2468L1Z9",
        "pan": "AABCA2468L",
        "legacy_tds_section": "194H",
        "taxable_amount": 9_50_000.0,
        "gst_rate": 18.0,
        "gst_amount": 1_71_000.0,
        "total_amount": 11_21_000.0,
        "tds_deducted": 19_000.0,
        "tds_deposited_date": "2026-12-15",
        "in_gstr2b": True,
        "gstr2b_gst_amount": 85_000.0,
        "created_by": "maker_rahul",
        "approved_by": "maker_rahul",
    })

    ledger_df = pd.DataFrame(rows)
    return monthly_df, ledger_df
