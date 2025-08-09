import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import json
from datetime import date
import numpy as np
import plotly.io as pio

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from pacing.models import (
    Strategy, 
    PacingAssumptions, 
    Constraints, 
    OfferingSchedule, 
    PortfolioInputs,
    PodTargets,
    ExistingFund,
    FutureFund,
    FundAssumptions,
)

st.set_page_config(
    page_title="Pacing Planner",
    page_icon="📊",
    layout="wide"
)

# Set Plotly default font to Calibri
try:
    calibri_template = go.layout.Template(layout=go.Layout(font=dict(family="Calibri")))
    pio.templates["calibri_white"] = calibri_template + pio.templates["plotly_white"]
    pio.templates.default = "calibri_white"
except Exception:
    pass

# Inject global font and sidebar button styles
st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] * {
      font-family: Calibri, "Segoe UI", Arial, sans-serif;
    }
    /* Sidebar nav button styling */
    div[data-testid="stSidebar"] button[kind="secondary"] {
      width: 100%;
      text-align: left;
      border-radius: 10px;
      border: 1px solid #E0E3E7;
      background: linear-gradient(180deg, #FFFFFF 0%, #F7F8FA 100%);
      color: #1F2937;
      padding: 10px 12px;
      margin: 4px 0;
      box-shadow: 0 0 0 rgba(0,0,0,0);
      transition: all 120ms ease;
      font-weight: 500;
    }
    div[data-testid="stSidebar"] button[kind="secondary"]:hover:not(:disabled) {
      transform: translateY(-1px);
      box-shadow: 0 4px 10px rgba(0,0,0,0.08);
      border-color: #D1D5DB;
      background: linear-gradient(180deg, #FFFFFF 0%, #F2F4F7 100%);
    }
    /* Active tab state */
    div[data-testid="stSidebar"] button[kind="secondary"]:disabled {
      border-color: #3B82F6;
      background: linear-gradient(180deg, #EEF2FF 0%, #E0E7FF 100%);
      color: #1E40AF;
      opacity: 1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 Pacing Planner")
st.markdown("Plan your private market investment pacing strategy")

# Guidance readiness and trigger
if "guidance_calculated" not in st.session_state:
    st.session_state.guidance_calculated = False

def is_guidance_ready() -> tuple[bool, list[str]]:
    issues: list[str] = []
    tpv = float(st.session_state.get("total_portfolio_value", 0.0))
    if tpv <= 0:
        issues.append("Enter Total Portfolio Value (must be > 0)")
    g = float(st.session_state.get("pod_growth_pct", 0.0))
    s = float(st.session_state.get("pod_safety_pct", 0.0))
    d = float(st.session_state.get("pod_diversifiers_pct", 0.0))
    a = float(st.session_state.get("pod_aspirational_pct", 0.0))
    total = g + s + d + a
    if abs(total - 100.0) > 0.5:
        issues.append("Pod targets should sum to 100% (±0.5%)")
    if a <= 0:
        issues.append("Aspirational Pod target should be > 0%")
    return (len(issues) == 0, issues)

# --------------------
# Helpers
# --------------------

def format_currency(value: float) -> str:
    try:
        return f"{float(value):,.0f}"
    except Exception:
        return "0"


def parse_currency(text: str) -> float:
    try:
        s = str(text).replace("$", "").replace(",", "").strip()
        if s == "":
            return 0.0
        return float(s)
    except Exception:
        return 0.0


def money_input(label: str, value: float, key: str) -> float:
    default_str = format_currency(st.session_state.get(key, value))
    s = st.text_input(label, value=default_str, key=key)
    val = parse_currency(s)
    # Keep the raw numeric for downstream logic
    st.session_state[f"{key}__numeric"] = val
    return val

def compute_pod_expected_return_pct(pod_name: str) -> float:
    asset_df: pd.DataFrame = st.session_state.get("asset_classes_df", pd.DataFrame())
    pod_mix_df: pd.DataFrame = st.session_state.get("pod_mix_df", pd.DataFrame())
    if asset_df.empty or pod_mix_df.empty or pod_name not in pod_mix_df.columns:
        return 0.0
    # Map asset class to weight for this pod
    mix_map = {str(r["Asset Class"]): float(r.get(pod_name) or 0.0) for _, r in pod_mix_df.iterrows()}
    # Build aligned vectors
    names = list(asset_df["name"].astype(str))
    weights = np.array([mix_map.get(nm, 0.0) for nm in names], dtype=float)
    total = weights.sum()
    if total > 0:
        weights = weights / total
    er = np.array([float(x) for x in asset_df["expected_return"].fillna(0.0)], dtype=float) / 100.0
    exp_ret = float(weights @ er) * 100.0
    return exp_ret


def compute_plan_return_pct_from_cma_and_pods(
    growth_pct: float,
    safety_pct: float,
    diversifiers_pct: float,
    aspirational_pct: float,
) -> float:
    # Pod expected returns (%), weighted by pod targets (%)
    er_growth = compute_pod_expected_return_pct("Growth")
    er_safety = compute_pod_expected_return_pct("Safety")
    er_div = compute_pod_expected_return_pct("Diversifiers")
    er_asp = compute_pod_expected_return_pct("Aspirational")
    plan_ret = (
        (growth_pct / 100.0) * er_growth
        + (safety_pct / 100.0) * er_safety
        + (diversifiers_pct / 100.0) * er_div
        + (aspirational_pct / 100.0) * er_asp
    )
    return float(plan_ret)


def generate_takahashi_curves(horizon_years: int, peak_year: int, bow_factor: float) -> tuple[list[float], list[float]]:
    """Generate call and distribution curves using a simple Takahashi/J-curve heuristic.
    bow_factor in [0,1]: higher = more pronounced bow (more concentrated).
    """
    hz = max(1, int(horizon_years))
    t = np.arange(1, hz + 1, dtype=float)
    # Calls: gaussian centered at peak_year; sigma shrinks as bow increases
    center_c = float(np.clip(peak_year, 1, hz))
    sigma_base = max(0.8, hz / 6.0)
    sigma_c = max(0.8, sigma_base * (1.2 - bow_factor))
    calls = np.exp(-0.5 * ((t - center_c) / sigma_c) ** 2)
    calls = np.clip(calls, 0.0, None)
    calls_sum = calls.sum()
    calls = calls / calls_sum if calls_sum > 0 else np.ones_like(calls) / hz

    # Distributions: start after peak, centered later, slightly wider
    start_d = int(min(hz, max(1, peak_year + 1)))
    center_d = float(min(hz, start_d + max(1, int(hz * 0.3))))
    sigma_d = max(1.0, sigma_c * 1.25)
    dists = np.exp(-0.5 * ((t - center_d) / sigma_d) ** 2)
    dists[t < start_d] = 0.0
    dists_sum = dists.sum()
    dists = dists / dists_sum if dists_sum > 0 else np.zeros_like(dists)

    return (calls.tolist(), dists.tolist())

def compute_simple_irr(capital_called: float, nav: float, distributions: float, inception: date, as_of_year: int) -> float:
    """Approximate money-weighted IRR assuming all capital was called at inception and current value is NAV+distributions at as_of_year end."""
    try:
        if capital_called <= 0:
            return float('nan')
        # years since inception to end of as_of_year
        end_date = date(as_of_year, 12, 31)
        years = max(0.01, (end_date - inception).days / 365.25)
        tvpi = (distributions + nav) / capital_called if capital_called > 0 else float('nan')
        if tvpi <= 0:
            return float('nan')
        irr = tvpi ** (1.0 / years) - 1.0
        return float(irr * 100.0)
    except Exception:
        return float('nan')

ready, issues = is_guidance_ready()
cols_top = st.columns([1, 1, 2])
with cols_top[0]:
    calc_clicked = st.button("Calculate Guidance", type="primary", disabled=not ready)
with cols_top[1]:
    if st.button("Reset strategy names"):
        st.session_state["strategy_name_0"] = "Partners Fund"
        st.session_state["strategy_name_1"] = "Mayfair"
        st.session_state["strategy_name_2"] = "Co-Investment"
        st.rerun()
if not ready:
    st.caption("Complete required inputs before calculating:")
    for msg in issues:
        st.caption(f"- {msg}")

if calc_clicked:
    st.session_state.guidance_calculated = True

# --------------------
# Sidebar: Load/Save and Portfolio-level inputs + Navigation
# --------------------
with st.sidebar:
    st.header("Portfolio Configuration")

    # Load configuration
    with st.expander("Load configuration", expanded=False):
        uploaded = st.file_uploader("Upload JSON config", type=["json"], key="cfg_upload")
        if uploaded is not None:
            try:
                cfg = json.load(uploaded)
                # Portfolio top-level
                st.session_state["current_plan_assets"] = float(cfg.get("current_plan_assets", 1000.0))
                st.session_state["current_pm_nav"] = float(cfg.get("current_pm_nav", 100.0))
                st.session_state["target_pm_allocation_pct"] = float(cfg.get("target_pm_allocation", 0.2)) * 100.0
                st.session_state["horizon_years"] = int(cfg.get("horizon_years", 10))
                st.session_state["total_portfolio_value"] = float(cfg.get("total_portfolio_value", 0.0) or 0.0)

                # Pod targets
                pods = cfg.get("pod_targets", {})
                if pods:
                    st.session_state["pod_growth_pct"] = float(pods.get("growth", 0.0)) * 100.0
                    st.session_state["pod_safety_pct"] = float(pods.get("safety", 0.0)) * 100.0
                    st.session_state["pod_diversifiers_pct"] = float(pods.get("diversifiers", 0.0)) * 100.0
                    st.session_state["pod_aspirational_pct"] = float(pods.get("aspirational", 0.0)) * 100.0

                # Strategies
                strategies_cfg = cfg.get("strategies", [])
                for i in range(3):
                    strategy_obj = strategies_cfg[i] if i < len(strategies_cfg) else {}
                    st.session_state[f"strategy_name_{i}"] = strategy_obj.get("name", ["Partners Fund", "Mayfair", "Co-Investment"][i])
                    st.session_state[f"target_weight_{i}_pct"] = float(strategy_obj.get("target_weight", 1/3)) * 100.0

                # Assumptions
                assumptions_cfg = cfg.get("assumptions", {})
                st.session_state["pm_nav_return_pct"] = float(assumptions_cfg.get("pm_nav_return", 0.08)) * 100.0
                st.session_state["plan_return_pct"] = float(assumptions_cfg.get("plan_return", 0.05)) * 100.0
                st.session_state["mayfair_holding_period"] = int(assumptions_cfg.get("mayfair_holding_period_years", 5))
                # Curves
                call = assumptions_cfg.get("call_curve", [])
                dist = assumptions_cfg.get("distribution_curve", [])
                hz = st.session_state.get("horizon_years", 10)
                df = pd.DataFrame({
                    "Year": list(range(1, hz + 1)),
                    "Call": (call + [0.0] * max(0, hz - len(call)))[:hz],
                    "Distribution": (dist + [0.0] * max(0, hz - len(dist)))[:hz],
                })
                st.session_state.curves_df = df

                # Constraints
                constraints_cfg = cfg.get("constraints", {})
                st.session_state["min_annual_commitment"] = float(constraints_cfg.get("min_annual_commitment", 0.0))
                max_ac = constraints_cfg.get("max_annual_commitment", None)
                st.session_state["max_annual_commitment"] = None if max_ac is None else float(max_ac)
                st.session_state["yoy_change_cap_pct"] = float(constraints_cfg.get("yoy_change_cap", 0.25)) * 100.0

                # Offering schedule
                offering_cfg = cfg.get("offering_schedule", {})
                st.session_state["current_year"] = int(offering_cfg.get("current_year", 2025))
                st.session_state["co_invest_frequency_years"] = int(offering_cfg.get("co_invest_frequency_years", 2))
                st.session_state["co_invest_next_year"] = int(offering_cfg.get("co_invest_next_year", 2026))
                st.session_state["reallocate_if_unavailable"] = bool(offering_cfg.get("reallocate_if_unavailable", True))

                # Existing/Future funds
                existing_funds = cfg.get("existing_funds", []) or []
                st.session_state["existing_funds_df"] = pd.DataFrame(existing_funds) if existing_funds else pd.DataFrame(columns=[
                    "name","vehicle","total_commitment","total_called_capital","uncalled_capital","total_distributions","inception_date","nav"
                ])
                future_funds = cfg.get("future_funds", []) or []
                st.session_state["future_funds_df"] = pd.DataFrame(future_funds) if future_funds else pd.DataFrame(columns=[
                    "name","vehicle","planned_commitment"
                ])
                # Load fund assumptions map
                if "assumptions_map" in st.session_state:
                    st.session_state.assumptions_map.clear()
                for ef in existing_funds:
                    if ef.get("assumptions"):
                        get_assumptions_map()[("existing", ef.get("name"))] = ef["assumptions"]
                for ff in future_funds:
                    get_assumptions_map()[("future", ff.get("name"))] = ff.get("assumptions", {})

                st.success("Configuration loaded. UI updated.")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to load configuration: {e}")

    # Navigation (left-side tabs) via stylized buttons
    nav_items = [
        "Client portfolio data",
        "Current aspirational commitments and assumptions",
        "Future commitments and assumptions",
        "Capital market assumptions",
        "Deliverables",
        "Performance metrics",
    ]
    if "nav" not in st.session_state:
        st.session_state.nav = nav_items[0]
    for label in nav_items:
        is_active = (st.session_state.nav == label)
        if st.button(label, key=f"navbtn_{label}", disabled=is_active):
            st.session_state.nav = label
            st.rerun()

    # Planning horizon only
    horizon_years = st.number_input(
        "Planning Horizon (Years)", 
        value=int(st.session_state.get("horizon_years", 10)), 
        min_value=1, 
        max_value=20, 
        step=1,
        key="horizon_years"
    )

    st.caption("Set portfolio value and pod targets on the 'Client portfolio data' tab.")

# Selected nav for downstream sections
nav = st.session_state.nav

# --------------------
# Section rendering based on nav
# --------------------

if nav == "Client portfolio data":
    # Top-level required inputs
    st.subheader("Client Portfolio Targets")
    top_c1, top_c2, top_c3, top_c4, top_c5 = st.columns(5)
    with top_c1:
        total_portfolio_value = money_input("Total Portfolio Value ($)", value=float(st.session_state.get("total_portfolio_value", 0.0)), key="total_portfolio_value")
    with top_c2:
        pod_growth_pct = st.number_input("Growth Pod (%)", value=float(st.session_state.get("pod_growth_pct", 0.0)), min_value=0.0, max_value=100.0, step=0.5, key="pod_growth_pct")
    with top_c3:
        pod_safety_pct = st.number_input("Safety Pod (%)", value=float(st.session_state.get("pod_safety_pct", 0.0)), min_value=0.0, max_value=100.0, step=0.5, key="pod_safety_pct")
    with top_c4:
        pod_diversifiers_pct = st.number_input("Diversifiers Pod (%)", value=float(st.session_state.get("pod_diversifiers_pct", 0.0)), min_value=0.0, max_value=100.0, step=0.5, key="pod_diversifiers_pct")
    with top_c5:
        pod_aspirational_pct = st.number_input("Aspirational Pod (%)", value=float(st.session_state.get("pod_aspirational_pct", 0.0)), min_value=0.0, max_value=100.0, step=0.5, key="pod_aspirational_pct")

    pods_total = sum([pod_growth_pct, pod_safety_pct, pod_diversifiers_pct, pod_aspirational_pct])
    st.caption(f"Pods total: {pods_total:.1f}% (Normalize if needed)")
    if st.button("Normalize Pods to 100%"):
        if pods_total <= 0:
            st.session_state["pod_growth_pct"] = 25.0
            st.session_state["pod_safety_pct"] = 25.0
            st.session_state["pod_diversifiers_pct"] = 25.0
            st.session_state["pod_aspirational_pct"] = 25.0
        else:
            st.session_state["pod_growth_pct"] = round(100.0 * pod_growth_pct / pods_total, 2)
            st.session_state["pod_safety_pct"] = round(100.0 * pod_safety_pct / pods_total, 2)
            st.session_state["pod_diversifiers_pct"] = round(100.0 * pod_diversifiers_pct / pods_total, 2)
            st.session_state["pod_aspirational_pct"] = round(100.0 * pod_aspirational_pct / pods_total, 2)
        st.rerun()

    # Annual net flows just below portfolio targets
    annual_net_flows = money_input(
        "Annual net contributions / withdrawals ($)",
        value=float(st.session_state.get("annual_net_flows", 0.0)),
        key="annual_net_flows",
    )

    # Plan Return and tolerance near the top
    plan_return_pct = compute_plan_return_pct_from_cma_and_pods(
        growth_pct=pod_growth_pct,
        safety_pct=pod_safety_pct,
        diversifiers_pct=pod_diversifiers_pct,
        aspirational_pct=pod_aspirational_pct,
    )
    if pods_total > 0:
        st.metric("Total Plan Return (from CMAs)", f"{plan_return_pct:.2f}%")
    tol_col1, tol_col2 = st.columns([1, 3])
    with tol_col1:
        tolerance_band_pct = st.number_input(
            "Tolerance band (±%)",
            value=float(st.session_state.get("tolerance_band_pct", 10.0)),
            min_value=0.0,
            max_value=20.0,
            step=0.5,
            key="tolerance_band_pct",
        )

    # Commitment split (default 50/25/25) with manual inputs
    st.subheader("Commitment Split (%)")
    split_c1, split_c2, split_c3 = st.columns(3)
    with split_c1:
        partners_split_pct = st.number_input("Partners Fund", value=float(st.session_state.get("partners_split_pct", 50.0)), min_value=0.0, max_value=100.0, step=1.0, key="partners_split_pct")
    with split_c2:
        coinvest_split_pct = st.number_input("Co-Investment Fund", value=float(st.session_state.get("coinvest_split_pct", 25.0)), min_value=0.0, max_value=100.0, step=1.0, key="coinvest_split_pct")
    with split_c3:
        mayfair_split_pct = st.number_input("Mayfair", value=float(st.session_state.get("mayfair_split_pct", 25.0)), min_value=0.0, max_value=100.0, step=1.0, key="mayfair_split_pct")
    raw_total = partners_split_pct + coinvest_split_pct + mayfair_split_pct
    if raw_total > 0:
        partners_split_pct_n = 100.0 * partners_split_pct / raw_total
        coinvest_split_pct_n = min(50.0, 100.0 * coinvest_split_pct / raw_total)  # cap co-invest avg at 50%
        mayfair_split_pct_n = 100.0 - partners_split_pct_n - coinvest_split_pct_n
    else:
        partners_split_pct_n = coinvest_split_pct_n = mayfair_split_pct_n = 0.0
    st.caption(f"Normalized: Partners {partners_split_pct_n:.1f}%, Co-Invest {coinvest_split_pct_n:.1f}%, Mayfair {mayfair_split_pct_n:.1f}%")

    # Curves editor and other sections remain as before, but Strategy UI is omitted

    st.subheader("Portfolio Call & Distribution Curves (per year)")
    curves_df = ensure_curves_df(int(horizon_years))
    curves_df = st.data_editor(
        curves_df,
        num_rows="fixed",
        use_container_width=True,
        column_config={
            "Year": st.column_config.NumberColumn(disabled=True),
            "Call": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.4f"),
            "Distribution": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.4f"),
        },
        key="curves_editor",
    )
    st.session_state.curves_df = curves_df

    # Constraints & Offering schedule
    st.subheader("Constraints & Offering Schedule")
    colc, colo = st.columns(2)
    with colc:
        min_annual_commitment = st.number_input("Min Annual Commitment ($M)", value=float(st.session_state.get("min_annual_commitment", 0.0)), min_value=0.0, step=1.0, key="min_annual_commitment")
        max_annual_commitment = st.number_input("Max Annual Commitment ($M) (0 = None)", value=float(st.session_state.get("max_annual_commitment", 0.0) or 0.0), min_value=0.0, step=1.0, key="max_annual_commitment_input")
        max_annual_commitment_value = None if max_annual_commitment == 0 else max_annual_commitment
        yoy_change_cap_pct = st.number_input("YoY Change Cap (%)", value=float(st.session_state.get("yoy_change_cap_pct", 25.0)), min_value=0.0, max_value=100.0, step=1.0, key="yoy_change_cap_pct")
    with colo:
        current_year = st.number_input("Current Year", value=int(st.session_state.get("current_year", 2025)), step=1, key="current_year")
        co_invest_frequency_years = st.number_input("Co-Invest Frequency (Years)", value=int(st.session_state.get("co_invest_frequency_years", 2)), min_value=1, step=1, key="co_invest_frequency_years")
        co_invest_next_year = st.number_input("Co-Invest Next Year", value=int(st.session_state.get("co_invest_next_year", 2026)), step=1, key="co_invest_next_year")
        reallocate_if_unavailable = st.checkbox("Reallocate if unavailable", value=bool(st.session_state.get("reallocate_if_unavailable", True)), key="reallocate_if_unavailable")

    # Construct and summarize (strategies are placeholder; weights ignored)
    try:
        strategies = [
            Strategy(name=st.session_state.get("strategy_name_0", "Partners Fund"), target_weight=1/3),
            Strategy(name=st.session_state.get("strategy_name_1", "Mayfair"), target_weight=1/3),
            Strategy(name=st.session_state.get("strategy_name_2", "Co-Investment"), target_weight=1/3),
        ]
        pm_nav_return_pct_asp = compute_pod_expected_return_pct("Aspirational")
        portfolio_inputs = PortfolioInputs(
            current_plan_assets=0.0,
            current_pm_nav=0.0,
            target_pm_allocation=0.0,
            horizon_years=int(horizon_years),
            strategies=strategies,
            assumptions=PacingAssumptions(
                call_curve=list(st.session_state.curves_df["Call"])[: int(horizon_years)],
                distribution_curve=list(st.session_state.curves_df["Distribution"])[: int(horizon_years)],
                pm_nav_return=pm_nav_return_pct_asp / 100.0,
                plan_return=plan_return_pct / 100.0,
                mayfair_holding_period_years=int(st.session_state.get("mayfair_default_holding_period_years", 7)),
            ),
            constraints=Constraints(
                min_annual_commitment=float(min_annual_commitment),
                max_annual_commitment=(None if max_annual_commitment_value is None else float(max_annual_commitment_value)),
                yoy_change_cap=yoy_change_cap_pct / 100.0,
            ),
            offering_schedule=OfferingSchedule(
                current_year=int(current_year),
                co_invest_frequency_years=int(co_invest_frequency_years),
                co_invest_next_year=int(co_invest_next_year),
                reallocate_if_unavailable=bool(reallocate_if_unavailable),
            ),
            total_portfolio_value=float(total_portfolio_value) if total_portfolio_value else None,
            pod_targets=PodTargets(
                growth=pod_growth_pct / 100.0,
                safety=pod_safety_pct / 100.0,
                diversifiers=pod_diversifiers_pct / 100.0,
                aspirational=pod_aspirational_pct / 100.0,
            ),
        )

        st.success("✅ Configuration is valid!")

        # Summary
        st.subheader("Configuration Summary")
        summary_data = {
            "Metric": [
                "Total Portfolio Value",
                "Aspirational Target",
                "PM NAV Return (Aspirational)",
                "Plan Return (Total)",
                "YoY Change Cap",
            ],
            "Value": [
                f"${(total_portfolio_value or 0):,.0f}",
                f"{pod_aspirational_pct:.1f}% (tolerance ±{tolerance_band_pct:.1f}%)",
                f"{pm_nav_return_pct_asp:.1f}%",
                f"{plan_return_pct:.1f}%",
                f"{yoy_change_cap_pct:.0f}%",
            ],
        }
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, hide_index=True)

        # Guidance generation gated by button
        st.subheader("15-Year Commitment Guidance (dollar amounts)")
        if not st.session_state.get("guidance_calculated", False):
            st.info("Click 'Calculate Guidance' at the top after completing required inputs.")
        else:
            def next_15_year_guidance():
                tpv0 = float(st.session_state.get("total_portfolio_value", 0.0))
                # current aspirational NAV: sum of existing Mayfair NAVs
                current_priv_nav = 0.0
                if "existing_funds_df" in st.session_state and not st.session_state.existing_funds_df.empty:
                    mayfair_mask = st.session_state.existing_funds_df["vehicle"].astype(str) == "Mayfair"
                    current_priv_nav = float(st.session_state.existing_funds_df.loc[mayfair_mask, "nav"].fillna(0.0).sum())
                if tpv0 <= 0:
                    tpv0 = 0.0
                aspir_frac = (st.session_state.get("pod_aspirational_pct", pod_aspirational_pct) or 0.0) / 100.0
                target0 = tpv0 * aspir_frac
                band = (tolerance_band_pct or 0.0) / 100.0
                lower = target0 * (1 - band)
                upper = target0 * (1 + band)
                gap0 = 0.0 if (lower <= current_priv_nav <= upper) else max(0.0, target0 - current_priv_nav)

                # Derive N (years to close gap) to avoid overshooting upper band with year-1 calls
                port_call_curve = np.array(list(st.session_state.curves_df["Call"])[: int(horizon_years)], dtype=float)
                call0 = float(port_call_curve[0]) if port_call_curve.size > 0 else 1.0
                maintenance = float(st.session_state.get("maintenance_commitment__numeric", 0.0))
                N = 1
                if call0 > 0 and gap0 > 0:
                    for candidate in range(1, 11):
                        annual_total_test = (gap0 / candidate) + maintenance
                        projected_y1 = current_priv_nav + annual_total_test * call0
                        if projected_y1 <= upper:
                            N = candidate
                            break
                    else:
                        N = 10
                elif gap0 <= 0:
                    N = 1

                plan_ret = float(plan_return_pct) / 100.0
                current_year_val = int(st.session_state.get("current_year", 2025))
                freq = int(st.session_state.get("co_invest_frequency_years", 2))
                next_co_year = int(st.session_state.get("co_invest_next_year", current_year_val))

                # Use normalized splits; include vehicle if split > 0
                splits = {
                    "Partners": float(partners_split_pct_n),
                    "Co": float(coinvest_split_pct_n),
                    "Mayfair": float(mayfair_split_pct_n),
                }

                rows = []
                tpv = tpv0
                for i in range(1, 16):
                    year = current_year_val + i - 1
                    annual_total = (gap0 / N + maintenance) if (N > 0 and gap0 > 0 and i <= N) else maintenance

                    is_co_year = ((year - next_co_year) % freq == 0) and (splits["Co"] > 0)
                    if is_co_year:
                        co_share_y = min(100.0, 2.0 * splits["Co"])  # double in co years
                        other_sum = splits["Partners"] + splits["Mayfair"]
                        remainder = max(0.0, 100.0 - co_share_y)
                        if other_sum > 0:
                            p_share = remainder * (splits["Partners"] / other_sum)
                            m_share = remainder * (splits["Mayfair"] / other_sum)
                        else:
                            p_share, m_share = 0.0, 0.0
                        c_share = co_share_y
                    else:
                        other_sum = splits["Partners"] + splits["Mayfair"]
                        if other_sum > 0:
                            p_share = 100.0 * (splits["Partners"] / other_sum)
                            m_share = 100.0 * (splits["Mayfair"] / other_sum)
                        else:
                            p_share, m_share = 0.0, 0.0
                        c_share = 0.0

                    partners_amt = annual_total * p_share / 100.0
                    mayfair_amt = annual_total * m_share / 100.0
                    coinv_amt = annual_total * c_share / 100.0

                    if partners_amt > 0 and partners_amt < 150_000:
                        partners_amt = 150_000.0
                    if coinv_amt > 0 and coinv_amt < 150_000:
                        coinv_amt = 150_000.0
                    if mayfair_amt > 0:
                        if mayfair_amt < 250_000:
                            mayfair_amt = 250_000.0
                        blocks = np.ceil(mayfair_amt / 250_000.0)
                        mayfair_amt = blocks * 250_000.0

                    adjusted_total = partners_amt + mayfair_amt + coinv_amt

                    rows.append({
                        "Year": year,
                        "Total target ($)": annual_total,
                        "Partners Fund ($)": partners_amt,
                        "Co-Investment Fund ($)": coinv_amt,
                        "Mayfair ($)": mayfair_amt,
                        "Adjusted total ($)": adjusted_total,
                        "Co-Invest year": "Yes" if is_co_year else "No",
                    })

                    tpv = tpv * (1 + plan_ret) + float(st.session_state.get("annual_net_flows__numeric", 0.0))

                df = pd.DataFrame(rows)
                return df

            guidance_df = next_15_year_guidance()
            fmt = {
                "Total target ($)": "$%,.0f",
                "Partners Fund ($)": "$%,.0f",
                "Co-Investment Fund ($)": "$%,.0f",
                "Mayfair ($)": "$%,.0f",
                "Adjusted total ($)": "$%,.0f",
            }
            st.dataframe(guidance_df.style.format(fmt), hide_index=True, use_container_width=True)
            st.download_button("Download guidance (CSV)", data=guidance_df.to_csv(index=False), file_name="commitment_guidance.csv", mime="text/csv")

            # Funding plan and reserve only when calculated
            st.subheader("Funding Plan (sources of cash for calls)")
            # ... existing funding plan and reserve code remains ...

        # Download configuration
        st.subheader("Save / Export")
        config_json = json.dumps(portfolio_inputs.model_dump(), indent=2, default=str)
        st.download_button(label="Download configuration (JSON)", file_name="pacing_config.json", mime="application/json", data=config_json)
    except ValueError as e:
        st.error(f"❌ Configuration Error: {str(e)}")
        st.info("Please adjust the inputs to fix the validation error.")

elif nav == "Current aspirational commitments and assumptions":
    st.subheader("Existing Funds")
    if "existing_funds_df" not in st.session_state:
        st.session_state.existing_funds_df = pd.DataFrame(columns=[
            "name","vehicle","total_commitment","total_called_capital","uncalled_capital","total_distributions","inception_date","nav","projected_sale_year"
        ])
    # Prefill projected_sale_year for Mayfair if missing
    existing_prefill = st.session_state.existing_funds_df.copy()
    if "projected_sale_year" not in existing_prefill.columns:
        existing_prefill["projected_sale_year"] = np.nan
    def infer_sale_year(row):
        veh = row.get("vehicle")
        inc = row.get("inception_date")
        cur = row.get("projected_sale_year")
        if pd.notna(cur) and float(cur) > 0:
            return int(cur)
        try:
            if veh == "Mayfair" and pd.notna(inc) and inc != 0 and inc != "":
                inc_dt = inc if isinstance(inc, date) else date.fromisoformat(str(inc))
                return inc_dt.year + 7
        except Exception:
            return np.nan
        return np.nan
    existing_prefill["projected_sale_year"] = existing_prefill.apply(infer_sale_year, axis=1)

    existing_df = st.data_editor(
        existing_prefill,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "name": st.column_config.TextColumn("Name"),
            "vehicle": st.column_config.SelectboxColumn("Vehicle", options=VEHICLES),
            "total_commitment": st.column_config.NumberColumn("Total Commitment ($)", min_value=0.0, step=1000.0, format="$%,.0f"),
            "total_called_capital": st.column_config.NumberColumn("Called Capital ($)", min_value=0.0, step=1000.0, format="$%,.0f"),
            "uncalled_capital": st.column_config.NumberColumn("Uncalled Capital ($)", min_value=0.0, step=1000.0, format="$%,.0f"),
            "total_distributions": st.column_config.NumberColumn("Total Distributions ($)", min_value=0.0, step=1000.0, format="$%,.0f"),
            "inception_date": st.column_config.DateColumn("Inception Date"),
            "nav": st.column_config.NumberColumn("NAV ($)", min_value=0.0, step=1000.0, format="$%,.0f"),
            "projected_sale_year": st.column_config.NumberColumn("Projected Sale Year", min_value=1900, max_value=2100, step=1),
        },
        key="existing_funds_editor",
    )
    st.session_state.existing_funds_df = existing_df

    # Per-fund assumptions (existing)
    st.subheader("Fund Cash Flow Assumptions (Existing)")
    assump_map = get_assumptions_map()
    fund_names = list(existing_df["name"].dropna())
    selected_fund = st.selectbox("Select a fund", options=[""] + fund_names)
    if selected_fund:
        key = ("existing", selected_fund)
        hz = int(horizon_years)
        if key not in assump_map:
            assump_map[key] = {
                "use_takahashi": False,
                "takahashi_peak_year": 3,
                "takahashi_depth": 0.2,
                "takahashi_bow_factor": 0.5,
                "call_curve": [0.0] * hz,
                "distribution_curve": [0.0] * hz,
            }
        a = assump_map[key]
        with st.expander(f"Assumptions for {selected_fund}", expanded=True):
            toggle = st.checkbox("Use Takahashi-style model", value=bool(a.get("use_takahashi", False)), key=f"tk_toggle_existing_{selected_fund}")
            peak = st.number_input("Takahashi peak year", value=int(a.get("takahashi_peak_year", 3)), min_value=1, max_value=hz, step=1, key=f"tk_peak_existing_{selected_fund}")
            depth = st.number_input("Takahashi depth (0-1)", value=float(a.get("takahashi_depth", 0.2)), min_value=0.0, max_value=1.0, step=0.05, key=f"tk_depth_existing_{selected_fund}")
            bow = st.number_input("Takahashi bow factor (0-1)", value=float(a.get("takahashi_bow_factor", 0.5)), min_value=0.0, max_value=1.0, step=0.05, key=f"tk_bow_existing_{selected_fund}")

            # Generate curves when Takahashi is enabled
            if toggle:
                gen_calls, gen_dists = generate_takahashi_curves(hz, int(peak), float(bow))
                fund_df = pd.DataFrame({
                    "Year": list(range(1, hz + 1)),
                    "Call": gen_calls,
                    "Distribution": gen_dists,
                })
            else:
                fund_df = pd.DataFrame({
                    "Year": list(range(1, hz + 1)),
                    "Call": (a.get("call_curve") or [0.0] * hz)[:hz],
                    "Distribution": (a.get("distribution_curve") or [0.0] * hz)[:hz],
                })

            fund_df = st.data_editor(
                fund_df,
                num_rows="fixed",
                use_container_width=True,
                column_config={
                    "Year": st.column_config.NumberColumn(disabled=True),
                    "Call": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.4f"),
                    "Distribution": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.4f"),
                },
                key=f"fund_df_editor_existing_{selected_fund}",
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Normalize Call (fund)", key=f"norm_call_existing_{selected_fund}"):
                    fund_df["Call"] = normalize_series(list(fund_df["Call"]))
            with b2:
                if st.button("Normalize Distribution (fund)", key=f"norm_dist_existing_{selected_fund}"):
                    fund_df["Distribution"] = normalize_series(list(fund_df["Distribution"]))
            a["use_takahashi"] = toggle
            a["takahashi_peak_year"] = int(peak)
            a["takahashi_depth"] = float(depth)
            a["takahashi_bow_factor"] = float(bow)
            a["call_curve"] = list(fund_df["Call"])[:hz]
            a["distribution_curve"] = list(fund_df["Distribution"])[:hz]
            assump_map[key] = a

elif nav == "Future commitments and assumptions":
    st.subheader("Future Funds (Guidance)")
    # Default Mayfair holding period control
    st.number_input("Default Mayfair Holding Period (Years)", value=int(st.session_state.get("mayfair_default_holding_period_years", 7)), min_value=1, max_value=15, step=1, key="mayfair_default_holding_period_years")
    if "future_funds_df" not in st.session_state:
        st.session_state.future_funds_df = pd.DataFrame(columns=["name","vehicle","planned_commitment"])
    future_df = st.data_editor(
        st.session_state.future_funds_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "name": st.column_config.TextColumn("Name"),
            "vehicle": st.column_config.SelectboxColumn("Vehicle", options=VEHICLES),
            "planned_commitment": st.column_config.NumberColumn("Planned Commitment ($)", min_value=0.0, step=5000.0, format="$%,.0f"),
        },
        key="future_funds_editor",
    )
    st.session_state.future_funds_df = future_df

    if not future_df.empty:
        warnings = []
        for idx, row in future_df.iterrows():
            veh = row.get("vehicle")
            amt = float(row.get("planned_commitment") or 0.0)
            if veh == "Mayfair":
                if amt > 0 and amt < 250_000:
                    warnings.append(f"Row {idx+1}: Mayfair minimum is $250,000")
                if amt > 0 and (amt % 250_000) != 0:
                    warnings.append(f"Row {idx+1}: Mayfair amounts must be in $250,000 increments")
            elif veh in ("Partners Fund", "Co-Investment Fund"):
                if amt > 0 and amt < 150_000:
                    warnings.append(f"Row {idx+1}: Minimum commitment is $150,000 for {veh}")
        if warnings:
            st.warning("\n".join(warnings))

    # Per-future-fund assumptions
    st.subheader("Fund Cash Flow Assumptions (Future)")
    assump_map = get_assumptions_map()
    fund_names = list(future_df["name"].dropna())
    selected_fund = st.selectbox("Select a fund", options=[""] + fund_names)
    if selected_fund:
        key = ("future", selected_fund)
        hz = int(horizon_years)
        if key not in assump_map:
            assump_map[key] = {
                "use_takahashi": False,
                "takahashi_peak_year": 3,
                "takahashi_depth": 0.2,
                "takahashi_bow_factor": 0.5,
                "holding_period_years": int(st.session_state.get("mayfair_default_holding_period_years", 7)),
                "call_curve": [0.0] * hz,
                "distribution_curve": [0.0] * hz,
            }
        a = assump_map[key]
        with st.expander(f"Assumptions for {selected_fund}", expanded=True):
            toggle = st.checkbox("Use Takahashi-style model", value=bool(a.get("use_takahashi", False)), key=f"tk_toggle_future_{selected_fund}")
            peak = st.number_input("Takahashi peak year", value=int(a.get("takahashi_peak_year", 3)), min_value=1, max_value=hz, step=1, key=f"tk_peak_future_{selected_fund}")
            depth = st.number_input("Takahashi depth (0-1)", value=float(a.get("takahashi_depth", 0.2)), min_value=0.0, max_value=1.0, step=0.05, key=f"tk_depth_future_{selected_fund}")
            bow = st.number_input("Takahashi bow factor (0-1)", value=float(a.get("takahashi_bow_factor", 0.5)), min_value=0.0, max_value=1.0, step=0.05, key=f"tk_bow_future_{selected_fund}")
            # Mayfair-specific holding period override
            # If this future fund is Mayfair, allow override of holding period
            # We cannot detect vehicle here easily from assumptions; look up in future_funds_df
            try:
                veh = st.session_state.future_funds_df.loc[st.session_state.future_funds_df["name"]==selected_fund, "vehicle"].values[0]
            except Exception:
                veh = None
            if veh == "Mayfair":
                hp = st.number_input("Holding period (years)", value=int(a.get("holding_period_years", int(st.session_state.get("mayfair_default_holding_period_years", 7)))), min_value=1, max_value=15, step=1, key=f"hp_future_{selected_fund}")
                a["holding_period_years"] = int(hp)

            if toggle:
                gen_calls, gen_dists = generate_takahashi_curves(hz, int(peak), float(bow))
                fund_df = pd.DataFrame({
                    "Year": list(range(1, hz + 1)),
                    "Call": gen_calls,
                    "Distribution": gen_dists,
                })
            else:
                fund_df = pd.DataFrame({
                    "Year": list(range(1, hz + 1)),
                    "Call": (a.get("call_curve") or [0.0] * hz)[:hz],
                    "Distribution": (a.get("distribution_curve") or [0.0] * hz)[:hz],
                })

            fund_df = st.data_editor(
                fund_df,
                num_rows="fixed",
                use_container_width=True,
                column_config={
                    "Year": st.column_config.NumberColumn(disabled=True),
                    "Call": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.4f"),
                    "Distribution": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.4f"),
                },
                key=f"fund_df_editor_future_{selected_fund}",
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Normalize Call (fund)", key=f"norm_call_future_{selected_fund}"):
                    fund_df["Call"] = normalize_series(list(fund_df["Call"]))
            with b2:
                if st.button("Normalize Distribution (fund)", key=f"norm_dist_future_{selected_fund}"):
                    fund_df["Distribution"] = normalize_series(list(fund_df["Distribution"]))
            a["use_takahashi"] = toggle
            a["takahashi_peak_year"] = int(peak)
            a["takahashi_depth"] = float(depth)
            a["takahashi_bow_factor"] = float(bow)
            a["call_curve"] = list(fund_df["Call"])[:hz]
            a["distribution_curve"] = list(fund_df["Distribution"])[:hz]
            assump_map[key] = a

elif nav == "Capital market assumptions":
    st.subheader("Asset Classes")
    # Asset classes: name, expected_return (%), expected_stdev (%)
    if "asset_classes_df" not in st.session_state:
        st.session_state.asset_classes_df = pd.DataFrame([
            {"name": "US Equity", "expected_return": 7.0, "expected_stdev": 16.0},
            {"name": "Intl Equity", "expected_return": 7.5, "expected_stdev": 17.0},
            {"name": "US Bonds", "expected_return": 4.0, "expected_stdev": 6.0},
            {"name": "Hedge Funds", "expected_return": 6.0, "expected_stdev": 8.0},
            {"name": "Mayfair", "expected_return": 9.0, "expected_stdev": 20.0},
        ])
    asset_df = st.data_editor(
        st.session_state.asset_classes_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "name": st.column_config.TextColumn("Name"),
            "expected_return": st.column_config.NumberColumn("Exp Return (%)", step=0.1),
            "expected_stdev": st.column_config.NumberColumn("Exp Stdev (%)", min_value=0.0, step=0.1),
        },
        key="asset_classes_editor",
    )
    st.session_state.asset_classes_df = asset_df

    names = list(asset_df["name"].dropna())
    n = len(names)

    st.subheader("Correlation Matrix")
    # Initialize correlation matrix
    if "corr_df" not in st.session_state or list(st.session_state.corr_df.index) != names:
        corr = np.eye(n)
        st.session_state.corr_df = pd.DataFrame(corr, index=names, columns=names)
    corr_df = st.data_editor(
        st.session_state.corr_df,
        num_rows="fixed",
        use_container_width=True,
        key="corr_editor",
    )
    # Enforce symmetry and diagonals to 1
    corr_df = corr_df.fillna(0.0).astype(float)
    for i in range(n):
        corr_df.iat[i, i] = 1.0
        for j in range(i + 1, n):
            v = 0.5 * (corr_df.iat[i, j] + corr_df.iat[j, i])
            corr_df.iat[i, j] = v
            corr_df.iat[j, i] = v
    st.session_state.corr_df = corr_df

    st.subheader("Pod Asset Mix (%) by Asset Class")
    if "pod_mix_df" not in st.session_state or list(st.session_state.pod_mix_df["Asset Class"]) != names:
        st.session_state.pod_mix_df = pd.DataFrame({
            "Asset Class": names,
            "Growth": [0.0] * n,
            "Safety": [0.0] * n,
            "Diversifiers": [0.0] * n,
            "Aspirational": [0.0] * n,
        })
    pod_mix_df = st.data_editor(
        st.session_state.pod_mix_df,
        num_rows="fixed",
        use_container_width=True,
        column_config={
            "Asset Class": st.column_config.TextColumn(disabled=True),
            "Growth": st.column_config.NumberColumn(step=0.5),
            "Safety": st.column_config.NumberColumn(step=0.5),
            "Diversifiers": st.column_config.NumberColumn(step=0.5),
            "Aspirational": st.column_config.NumberColumn(step=0.5),
        },
        key="pod_mix_editor",
    )
    st.session_state.pod_mix_df = pod_mix_df

    # Compute pod expected return and risk
    def compute_stats(weights_pct: pd.Series) -> tuple[float, float]:
        if n == 0:
            return 0.0, 0.0
        w = np.array(weights_pct.fillna(0.0), dtype=float) / 100.0
        if w.sum() > 0:
            w = w / w.sum()
        mu = np.array([float(asset_df.loc[asset_df["name"] == nm, "expected_return"].values[0]) for nm in names]) / 100.0
        sigma = np.array([float(asset_df.loc[asset_df["name"] == nm, "expected_stdev"].values[0]) for nm in names]) / 100.0
        corr = st.session_state.corr_df.values.astype(float)
        cov = np.outer(sigma, sigma) * corr
        exp_ret = float(w @ mu)
        vol = float(np.sqrt(w @ cov @ w))
        return exp_ret * 100.0, vol * 100.0

    stats_rows = []
    for pod_col in ["Growth", "Safety", "Diversifiers", "Aspirational"]:
        er, vol = compute_stats(pod_mix_df[pod_col])
        stats_rows.append({"Pod": pod_col, "Exp Return (%)": round(er, 2), "Exp Stdev (%)": round(vol, 2)})
    st.subheader("Pod Return / Risk (from CMAs)")
    st.dataframe(pd.DataFrame(stats_rows), hide_index=True)

elif nav == "Deliverables":
    if not st.session_state.get("guidance_calculated", False):
        st.info("Click 'Calculate Guidance' at the top after completing required inputs.")
    else:
        st.subheader("5-Year Commitment Guidance (by strategy)")

        # Helper: build 5-year guidance using current settings
        def build_guidance(years_out: int = 5) -> pd.DataFrame:
            # Inputs from session/state
            tpv0 = float(st.session_state.get("total_portfolio_value", 0.0))
            if tpv0 <= 0:
                tpv0 = float(st.session_state.get("current_plan_assets", 1000.0)) * 1_000_000.0
            current_pm_nav_val = float(st.session_state.get("current_pm_nav", 100.0)) * 1_000_000.0
            aspir_frac = float(st.session_state.get("pod_aspirational_pct", 0.0)) / 100.0
            tolerance_band_pct = float(st.session_state.get("tolerance_band_pct", 2.0))
            band = tolerance_band_pct / 100.0
            years_to_target = int(st.session_state.get("years_to_target", 3))
            maintenance_commitment = float(st.session_state.get("maintenance_commitment", 0.0))
            # Already computed earlier; ensure consistent reuse
            plan_return_pct = compute_plan_return_pct_from_cma_and_pods(
                growth_pct=pod_growth_pct,
                safety_pct=pod_safety_pct,
                diversifiers_pct=pod_diversifiers_pct,
                aspirational_pct=pod_aspirational_pct,
            )
            current_year_val = int(st.session_state.get("current_year", 2025))
            freq = int(st.session_state.get("co_invest_frequency_years", 2))
            next_co_year = int(st.session_state.get("co_invest_next_year", current_year_val))
            include_partners = bool(st.session_state.get("include_partners", True))
            include_coinvest = bool(st.session_state.get("include_coinvest", True))
            include_mayfair = bool(st.session_state.get("include_mayfair", True))
            partners_split_pct = float(st.session_state.get("partners_split_pct", 50.0)) if include_partners else 0.0
            coinvest_split_pct = min(50.0, float(st.session_state.get("coinvest_split_pct", 25.0))) if include_coinvest else 0.0
            mayfair_split_pct = float(st.session_state.get("mayfair_split_pct", 25.0)) if include_mayfair else 0.0
            # Normalize active splits
            total_splits = partners_split_pct + coinvest_split_pct + mayfair_split_pct
            if total_splits > 0:
                partners_split_pct = 100.0 * partners_split_pct / total_splits
                coinvest_split_pct = 100.0 * coinvest_split_pct / total_splits
                mayfair_split_pct = 100.0 * mayfair_split_pct / total_splits
            else:
                partners_split_pct = coinvest_split_pct = mayfair_split_pct = 0.0

            # Gap to target at t0
            target0 = tpv0 * aspir_frac
            lower = target0 * (1 - band)
            upper = target0 * (1 + band)
            gap0 = 0.0 if (lower <= current_pm_nav_val <= upper) else max(0.0, target0 - current_pm_nav_val)

            rows = []
            for i in range(1, years_out + 1):
                year = current_year_val + i - 1
                # total target this year
                annual_total = (gap0 / years_to_target + maintenance_commitment) if i <= years_to_target else maintenance_commitment

                # Determine shares by availability to preserve average splits over 2-year windows
                is_co_year = ((year - next_co_year) % freq == 0) and (coinvest_split_pct > 0)
                if is_co_year:
                    co_share_y = min(100.0, 2.0 * coinvest_split_pct)
                    other_sum = (partners_split_pct if include_partners else 0.0) + (mayfair_split_pct if include_mayfair else 0.0)
                    remainder = max(0.0, 100.0 - co_share_y)
                    if other_sum > 0:
                        p_share = remainder * ((partners_split_pct if include_partners else 0.0) / other_sum)
                        m_share = remainder * ((mayfair_split_pct if include_mayfair else 0.0) / other_sum)
                    else:
                        p_share, m_share = 0.0, 0.0
                    c_share = co_share_y
                else:
                    other_sum = (partners_split_pct if include_partners else 0.0) + (mayfair_split_pct if include_mayfair else 0.0)
                    if other_sum > 0:
                        p_share = 100.0 * ((partners_split_pct if include_partners else 0.0) / other_sum)
                        m_share = 100.0 * ((mayfair_split_pct if include_mayfair else 0.0) / other_sum)
                    else:
                        p_share, m_share = 0.0, 0.0
                    c_share = 0.0

                partners_amt = annual_total * p_share / 100.0
                mayfair_amt = annual_total * m_share / 100.0
                coinv_amt = annual_total * c_share / 100.0

                # Apply minimums/increments
                if partners_amt > 0 and partners_amt < 150_000:
                    partners_amt = 150_000.0
                if coinv_amt > 0 and coinv_amt < 150_000:
                    coinv_amt = 150_000.0
                if mayfair_amt > 0:
                    if mayfair_amt < 250_000:
                        mayfair_amt = 250_000.0
                    blocks = np.ceil(mayfair_amt / 250_000.0)
                    mayfair_amt = blocks * 250_000.0

                adjusted_total = partners_amt + mayfair_amt + coinv_amt
                rows.append({
                    "Year": year,
                    "Partners Fund ($)": partners_amt,
                    "Co-Investment Fund ($)": coinv_amt,
                    "Mayfair ($)": mayfair_amt,
                    "Adjusted total ($)": adjusted_total,
                })
            return pd.DataFrame(rows)

        guid5 = build_guidance(5)

        # Stacked bar by strategy
        if not guid5.empty:
            fig = go.Figure()
            fig.add_bar(x=guid5["Year"], y=guid5["Partners Fund ($)"], name="Partners Fund")
            fig.add_bar(x=guid5["Year"], y=guid5["Co-Investment Fund ($)"], name="Co-Investment Fund")
            fig.add_bar(x=guid5["Year"], y=guid5["Mayfair ($)"], name="Mayfair")
            fig.update_layout(barmode="stack", height=400, title="Commitment Guidance by Strategy (Next 5 Years)", yaxis_tickformat=",.0f")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No guidance to display.")

        # Matching data table
        st.subheader("Data (same as chart)")
        st.dataframe(
            guid5.style.format({
                "Partners Fund ($)": "$%,.0f",
                "Co-Investment Fund ($)": "$%,.0f",
                "Mayfair ($)": "$%,.0f",
                "Adjusted total ($)": "$%,.0f",
            }),
            hide_index=True,
            use_container_width=True,
        )

        # Aspirational NAV and Total Portfolio Value (5-year projection)
        st.subheader("Aspirational NAV and Total Portfolio Value (Next 5 Years)")
        # Build calls/distributions from existing and guidance for 5 years
        start_year = int(st.session_state.get("current_year", 2025))
        years = [start_year + i for i in range(5)]
        calls = {y: 0.0 for y in years}
        dists = {y: 0.0 for y in years}

        # Portfolio-level curves used to spread flows
        curves_df = st.session_state.get("curves_df")
        if curves_df is None or curves_df.empty:
            call_curve = np.array([1.0])
            dist_curve = np.array([0.0])
        else:
            call_curve = np.array(list(curves_df["Call"])[:5], dtype=float)
            dist_curve = np.array(list(curves_df["Distribution"])[:5], dtype=float)
            call_curve = call_curve / call_curve.sum() if call_curve.sum() > 0 else np.array([1.0] + [0.0] * (len(years) - 1))
            dist_curve = dist_curve / dist_curve.sum() if dist_curve.sum() > 0 else np.zeros_like(call_curve)

        # Existing funds
        if "existing_funds_df" in st.session_state and not st.session_state.existing_funds_df.empty:
            for _, r in st.session_state.existing_funds_df.fillna(0).iterrows():
                name = str(r.get("name") or "").strip()
                uncalled = float(r.get("uncalled_capital") or 0.0)
                nav_val = float(r.get("nav") or 0.0)
                key = ("existing", name)
                a = get_assumptions_map().get(key)
                if uncalled > 0:
                    if a and a.get("call_curve"):
                        curve = np.array(a.get("call_curve")[:5], dtype=float)
                        curve = curve / curve.sum() if curve.sum() > 0 else np.ones_like(curve) / len(curve)
                        for i, y in enumerate(years[: len(curve)]):
                            calls[y] += uncalled * float(curve[i])
                    else:
                        # simple 4-year spread if no curve
                        weights = [0.30, 0.30, 0.25, 0.15]
                        for i, y in enumerate(years[:4]):
                            calls[y] += uncalled * weights[i]
                if nav_val > 0:
                    for i, y in enumerate(years[: len(dist_curve)]):
                        dists[y] += nav_val * float(dist_curve[i])

        # New guidance commitments
        for _, row in guid5.iterrows():
            year = int(row["Year"]) if "Year" in row else None
            if year is None:
                continue
            total_commit = float(row["Adjusted total ($)"]) if "Adjusted total ($)" in row else 0.0
            for i in range(len(years)):
                y = year + i
                if y in calls:
                    calls[y] += total_commit * float(call_curve[i if i < len(call_curve) else -1])
                if y in dists:
                    dists[y] += total_commit * float(dist_curve[i if i < len(dist_curve) else -1])

        # NAV and TPV projection
        pm_nav_return_pct = float(st.session_state.get("pm_nav_return_pct", 8.0))
        plan_return_pct = compute_plan_return_pct_from_cma_and_pods(
            growth_pct=st.session_state.get("pod_growth_pct", 0.0),
            safety_pct=st.session_state.get("pod_safety_pct", 0.0),
            diversifiers_pct=st.session_state.get("pod_diversifiers_pct", 0.0),
            aspirational_pct=st.session_state.get("pod_aspirational_pct", 0.0),
        )
        annual_net_flows = float(st.session_state.get("annual_net_flows", 0.0))

        aspir_nav = []
        total_pv = []
        # Start aspirational NAV from sum of existing Mayfair NAVs
        nav_t = 0.0
        if "existing_funds_df" in st.session_state and not st.session_state.existing_funds_df.empty:
            mayfair_mask = st.session_state.existing_funds_df["vehicle"].astype(str) == "Mayfair"
            nav_t = float(st.session_state.existing_funds_df.loc[mayfair_mask, "nav"].fillna(0.0).sum())
        tpv_t = float(st.session_state.get("total_portfolio_value", 0.0))
        if tpv_t <= 0:
            tpv_t = 0.0

        for idx, y in enumerate(years):
            # Update NAV: add calls, subtract distributions, then apply NAV return
            nav_t = (nav_t + float(calls.get(y, 0.0)) - float(dists.get(y, 0.0))) * (1 + pm_nav_return_pct / 100.0)
            aspir_nav.append(nav_t)
            # Total portfolio value: apply plan return and add net flows
            tpv_t = tpv_t * (1 + plan_return_pct / 100.0) + annual_net_flows
            total_pv.append(tpv_t)

        fig_nav = go.Figure()
        fig_nav.add_trace(go.Scatter(x=years, y=aspir_nav, mode="lines+markers", name="Aspirational NAV ($)", hovertemplate="$%{y:,.0f}<extra></extra>"))
        fig_nav.add_trace(go.Scatter(x=years, y=total_pv, mode="lines+markers", name="Total Portfolio Value ($)", hovertemplate="$%{y:,.0f}<extra></extra>"))
        fig_nav.update_layout(height=400, title="Aspirational NAV and Total Portfolio Value (Next 5 Years)", yaxis_tickformat=",.0f")
        st.plotly_chart(fig_nav, use_container_width=True)

elif nav == "Performance metrics":
    st.subheader("Existing Funds: Commitments and Performance")
    current_year_val = int(st.session_state.get("current_year", 2025))

    if "existing_funds_df" not in st.session_state or st.session_state.existing_funds_df.empty:
        st.info("No existing funds entered.")
    else:
        df = st.session_state.existing_funds_df.copy()
        # Ensure proper types
        for col in ["total_commitment", "total_called_capital", "uncalled_capital", "total_distributions", "nav"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        # Compute metrics
        dpi = df["total_distributions"] / df["total_called_capital"].replace(0, np.nan)
        rvpi = df["nav"] / df["total_called_capital"].replace(0, np.nan)
        tvpi = (df["total_distributions"] + df["nav"]) / df["total_called_capital"].replace(0, np.nan)
        irr_list = []
        for _, r in df.iterrows():
            inc = r.get("inception_date")
            try:
                inc_dt = inc if isinstance(inc, date) else (date.fromisoformat(str(inc)) if inc else date(current_year_val, 1, 1))
            except Exception:
                inc_dt = date(current_year_val, 1, 1)
            irr_val = compute_simple_irr(
                capital_called=float(r["total_called_capital"]),
                nav=float(r["nav"]),
                distributions=float(r["total_distributions"]),
                inception=inc_dt,
                as_of_year=current_year_val,
            )
            irr_list.append(irr_val)
        df_metrics = df.assign(
            DPI=dpi,
            RVPI=rvpi,
            TVPI=tvpi,
            IRR_pct=irr_list,
        )
        show_cols = [
            "name","vehicle","nav","total_commitment","total_called_capital","uncalled_capital","total_distributions","DPI","RVPI","TVPI","IRR_pct"
        ]
        df_show = df_metrics[show_cols].rename(columns={"IRR_pct":"IRR (%)", "nav":"NAV"})
        st.dataframe(
            df_show.style.format({
                "NAV": "$%,.0f",
                "total_commitment": "$%,.0f",
                "total_called_capital": "$%,.0f",
                "uncalled_capital": "$%,.0f",
                "total_distributions": "$%,.0f",
                "DPI": "{:.2f}",
                "RVPI": "{:.2f}",
                "TVPI": "{:.2f}",
                "IRR (%)": "{:.2f}",
            }),
            hide_index=True,
            use_container_width=True,
        )
        # Totals row
        tot_commit = float(df["total_commitment"].sum())
        tot_called = float(df["total_called_capital"].sum())
        tot_uncalled = float(df["uncalled_capital"].sum())
        tot_dists = float(df["total_distributions"].sum())
        tot_nav = float(df["nav"].sum())
        tot_dpi = (tot_dists / tot_called) if tot_called > 0 else np.nan
        tot_rvpi = (tot_nav / tot_called) if tot_called > 0 else np.nan
        tot_tvpi = ((tot_dists + tot_nav) / tot_called) if tot_called > 0 else np.nan
        # Portfolio-level IRR approximation using earliest inception
        try:
            earliest_inc = min([
                (r if isinstance(r, date) else date.fromisoformat(str(r)))
                for r in df["inception_date"].fillna(str(current_year_val)+"-01-01").tolist()
            ])
        except Exception:
            earliest_inc = date(current_year_val, 1, 1)
        tot_irr = compute_simple_irr(tot_called, tot_nav, tot_dists, earliest_inc, current_year_val)
        total_row = pd.DataFrame([
            {
                "name":"Total (Existing Portfolio)",
                "vehicle":"—",
                "NAV": tot_nav,
                "total_commitment": tot_commit,
                "total_called_capital": tot_called,
                "uncalled_capital": tot_uncalled,
                "total_distributions": tot_dists,
                "DPI": tot_dpi,
                "RVPI": tot_rvpi,
                "TVPI": tot_tvpi,
                "IRR (%)": tot_irr,
            }
        ])
        st.dataframe(
            total_row.style.format({
                "NAV": "$%,.0f",
                "total_commitment": "$%,.0f",
                "total_called_capital": "$%,.0f",
                "uncalled_capital": "$%,.0f",
                "total_distributions": "$%,.0f",
                "DPI": "{:.2f}",
                "RVPI": "{:.2f}",
                "TVPI": "{:.2f}",
                "IRR (%)": "{:.2f}",
            }),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Future Commitments by Substrategy")
    if "future_funds_df" not in st.session_state or st.session_state.future_funds_df.empty:
        st.info("No future funds entered.")
    else:
        fut = st.session_state.future_funds_df.copy()
        fut["planned_commitment"] = pd.to_numeric(fut["planned_commitment"], errors="coerce").fillna(0.0)
        grp = fut.groupby("vehicle", dropna=False)["planned_commitment"].sum().reset_index()
        grp = grp.rename(columns={"vehicle":"Substrategy", "planned_commitment":"Planned Commitment ($)"})
        st.dataframe(grp.style.format({"Planned Commitment ($)":"$%,.0f"}), hide_index=True, use_container_width=True)
