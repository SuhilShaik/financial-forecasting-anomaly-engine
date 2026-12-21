"""Streamlit Executive Dashboard for all 8 CA & Enterprise Finance Pillars."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import generate_enterprise_dataset
from src.engine import run_enterprise_suite

st.set_page_config(
    page_title="Financial Forecasting & Anomaly Engine",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Financial Forecasting, Tax & Forensic Anomaly Engine")
st.caption(
    "Built by Suhil Shaik | Covers Accounting & Reporting, GST/TDS (Income-tax Act, 2025 / TY 2026-27), "
    "Cost Management, ML Cash Flow Forecasting, Forensics, Advisory & Governance."
)

horizon = st.sidebar.slider("Cash Flow Forecast Horizon (Months)", min_value=3, max_value=12, value=6)
seed = st.sidebar.number_input("Simulation Seed", min_value=1, max_value=999, value=42)

monthly_df, ledger_df = generate_enterprise_dataset(seed=int(seed))
report = run_enterprise_suite(monthly_df, ledger_df, horizon_months=horizon)

acc = report["accounting_and_reporting"]
tax = report["taxation_gst_and_tds"]
fc = report["forecasting_and_cost_management"]
frn = report["forensics_and_special_mandates"]
adv = report["advisory_and_strategy"]
gov = report["governance_and_leadership"]

# Top KPI Row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Annual Revenue", f"₹{acc['annual_revenue_inr']/1e7:.2f} Cr")
c2.metric("EBITDA Margin", f"{acc['ebitda_margin_pct']:.1f}%")
c3.metric(
    "TDS Shortfall + Int.",
    f"₹{tax['tds_summary']['total_tds_shortfall_inr'] + tax['tds_summary']['total_estimated_interest_inr']:,.0f}",
)
c4.metric("GST ITC at Risk", f"₹{tax['gst_summary']['itc_at_risk_inr']:,.0f}")
c5.metric("Governance Score", f"{gov['governance_health_score']}/100")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Accounting & Reporting",
    "2. GST & TDS Filing (Direct/Indirect)",
    "3. Forecasting & Cost Mgmt",
    "4. Forensics & Special Mandates",
    "5. Advisory & Strategy",
    "6. Governance & Audit Trail",
])

with tab1:
    st.subheader("Accounting & Financial Reporting")
    st.success(
        f"Trial Balance Check: {'BALANCED ✅' if acc['trial_balance_balanced'] else 'OUT OF BALANCE ❌'} "
        f"(Debits: ₹{acc['trial_balance_debits_inr']:,.2f} | Credits: ₹{acc['trial_balance_credits_inr']:,.2f})"
    )
    r_cols = st.columns(6)
    ratios = acc["ratios"]
    r_cols[0].metric("Current Ratio", ratios["current_ratio"])
    r_cols[1].metric("Quick Ratio", ratios["quick_ratio"])
    r_cols[2].metric("Debt / Equity", ratios["debt_to_equity"])
    r_cols[3].metric("Gross Margin", f"{ratios['gross_margin_pct']}%")
    r_cols[4].metric("Avg DSO", f"{ratios['avg_dso_days']} d")
    r_cols[5].metric("Avg DPO", f"{ratios['avg_dpo_days']} d")
    fig_pnl = px.bar(
        monthly_df.tail(12),
        x="month",
        y=["revenue", "cogs", "net_cash_flow"],
        barmode="group",
        title="Last 12 Months: Revenue, COGS & Net Cash Flow",
    )
    st.plotly_chart(fig_pnl, use_container_width=True)

with tab2:
    st.subheader(f"Taxation Compliance — {tax['tax_year']}")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Direct Tax & TDS Filing (Sec 392 / 393)**")
        st.json(tax["tds_summary"]["quarterly_forms"])
        st.dataframe(pd.DataFrame(tax["tds_findings"]), use_container_width=True)
    with t2:
        st.markdown("**Indirect Tax & GST Filing (GSTR-1 / 3B / 2B Recon)**")
        st.json(tax["gst_summary"]["filing_calendar"])
        st.dataframe(pd.DataFrame(tax["gst_findings"]), use_container_width=True)

with tab3:
    st.subheader("ML Cash Flow Forecasting & Cost Variance")
    st.caption(
        f"{fc['model_metrics']['algorithm']} | Validation MAE: ₹{fc['model_metrics']['mae_inr']:,.0f} | "
        f"RMSE: ₹{fc['model_metrics']['rmse_inr']:,.0f}"
    )
    fc_df = pd.DataFrame(fc["forecast"])
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=monthly_df["month"], y=monthly_df["net_cash_flow"], mode="lines+markers", name="Historical Net Cash Flow"))
    fig_fc.add_trace(go.Scatter(x=fc_df["month"], y=fc_df["base_cash_flow_inr"], mode="lines+markers", name="Base Forecast"))
    fig_fc.add_trace(go.Scatter(x=fc_df["month"], y=fc_df["upside_cash_flow_inr"], mode="lines", line=dict(dash="dash"), name="Upside (+15%)"))
    fig_fc.add_trace(go.Scatter(x=fc_df["month"], y=fc_df["downside_cash_flow_inr"], mode="lines", line=dict(dash="dash"), name="Downside (-20% - ₹1.5L)"))
    fig_fc.update_layout(title="Historical vs Forward Cash Flow Scenarios (INR)", xaxis_title="Month", yaxis_title="INR")
    st.plotly_chart(fig_fc, use_container_width=True)
    cv = fc["cost_and_variance"]
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Revenue Variance", f"₹{cv['revenue_variance_inr']:,.0f}", f"{cv['revenue_variance_pct']}%")
    v2.metric("OpEx Variance", f"₹{cv['opex_variance_inr']:,.0f}", cv["opex_variance_status"])
    v3.metric("Contribution Margin", f"{cv['contribution_margin_ratio_pct']}%")
    v4.metric("Annual Break-Even Rev.", f"₹{cv['break_even_annual_revenue_inr']/1e7:.2f} Cr")

with tab4:
    st.subheader("Forensics & Special Mandates")
    b = frn["benfords_law"]
    st.info(f"Benford's Law First-Digit Test — MAD: {b['mad']} ({b['status']})")
    b_df = pd.DataFrame({
        "Digit": list(b["observed_pct"].keys()),
        "Observed (%)": list(b["observed_pct"].values()),
        "Expected (%)": list(b["expected_pct"].values()),
    })
    fig_b = px.bar(b_df, x="Digit", y=["Observed (%)", "Expected (%)"], barmode="group", title="Benford's Law Distribution Check")
    st.plotly_chart(fig_b, use_container_width=True)
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(f"**Isolation Forest ML Outliers ({frn['isolation_forest_outlier_count']})**")
        st.dataframe(pd.DataFrame(frn["ml_outliers"]), use_container_width=True)
    with f2:
        st.markdown("**Duplicate Invoices**")
        st.dataframe(pd.DataFrame(frn["duplicate_invoices"]), use_container_width=True)
        st.markdown("**Threshold Splitting / Structuring Flags (Legacy 194C)**")
        st.dataframe(pd.DataFrame(frn["threshold_splitting_flags"]), use_container_width=True)

with tab5:
    st.subheader("Advisory & Strategy")
    a1, a2, a3 = st.columns(3)
    a1.metric("Working Capital Cash Gap", f"{adv['working_capital_gap_days']} days")
    a2.metric("6M Base Cash Projection", f"₹{adv['projected_6m_base_cash_inr']:,.0f}")
    a3.metric("6M Downside Cash Projection", f"₹{adv['projected_6m_downside_cash_inr']:,.0f}")
    st.markdown("### Executive Action Plan")
    for idx, rec in enumerate(adv["strategic_recommendations"], start=1):
        st.write(f"**{idx}.** {rec}")

with tab6:
    st.subheader("Governance, Segregation of Duties & Tamper-Evident Audit Trail")
    st.metric("Weighted Governance Health Index", f"{gov['governance_health_score']} / 100")
    st.markdown(f"**Segregation of Duties (SoD) Violations ({gov['sod_violation_count']})**")
    st.dataframe(pd.DataFrame(gov["sod_violations"]), use_container_width=True)
    st.markdown("**SHA-256 Cryptographic Audit Log Chain**")
    st.dataframe(pd.DataFrame(gov["audit_trail_sha256"]), use_container_width=True)
