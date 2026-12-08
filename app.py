from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(page_title="Retail Ads Planner", page_icon="📊", layout="wide"); st.markdown("<style>body{background:#f6f8f6;color:#1d2b36}.stApp{background:#f6f8f6}[data-testid=stMainBlockContainer]{max-width:1180px;padding-top:1.1rem}h1{font-size:2rem!important;letter-spacing:-.04em;color:#1d2b36}[data-testid=stVerticalBlockBorderWrapper]{background:#fff;border:1px solid #e3e9e8;border-radius:14px;box-shadow:0 12px 32px rgba(31,54,65,.06)}[data-testid=stMetric]{background:#f0f7f4;border-left:4px solid #23766d;border-radius:8px;padding:.8rem 1rem}[data-baseweb=select]>div{background:white;border-color:#dce3e2;border-radius:8px}div.stDownloadButton>button{background:#23766d;color:white;border:0;border-radius:8px;font-weight:650}</style>",unsafe_allow_html=True)
DATA_PATH = Path(__file__).parent / "tech_advertising_campaigns_dataset.csv"
SMALL_SAMPLE = 30
CLUSTER_INPUTS = [
    "target_audience_age",
    "target_audience_gender",
    "audience_interest_category",
    "income_bracket",
    "purchase_intent_score",
]
AUDIENCE_FILTERS = {
    "Age group": "target_audience_age",
    "Gender": "target_audience_gender",
    "Interest": "audience_interest_category",
    "Income bracket": "income_bracket",
    "Purchase intent": "purchase_intent_score",
    "Retargeting": "retargeting_flag",
}
AUDIENCE_DIMENSIONS = {
    "Age group": "target_audience_age",
    "Gender": "target_audience_gender",
    "Interest category": "audience_interest_category",
    "Income bracket": "income_bracket",
    "Purchase intent": "purchase_intent_score",
}
GOAL_LABELS = {
    "More revenue per ad dollar (ROAS)": "roas",
    "Lower cost per conversion (CPA)": "cpa",
    "Maximize conversions per dollar": "conversions_per_dollar",
}


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    for col in ["ad_spend", "revenue", "conversions", "impressions", "clicks"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data
def cluster_profiles(frame):
    """Reproduce the notebook's audience encoding and K=5 K-Means fit."""
    if len(frame) < 5:
        return pd.DataFrame()
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(frame[CLUSTER_INPUTS])
    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    labeled = frame.assign(cluster=model.fit_predict(encoded))
    profiles = labeled.groupby("cluster", as_index=False).agg(
        campaign_count=("campaign_id", "count"),
        spend=("ad_spend", "sum"),
        conversions=("conversions", "sum"),
        revenue=("revenue", "sum"),
    )
    for column, label in [
        ("target_audience_age", "Most common age"),
        ("target_audience_gender", "Most common gender"),
        ("audience_interest_category", "Most common interest"),
        ("income_bracket", "Most common income"),
    ]:
        modes = labeled.groupby("cluster")[column].agg(
            lambda s: s.mode().iloc[0] if not s.mode().empty else "—"
        )
        profiles[label] = profiles["cluster"].map(modes)
    profiles["CPA ($)"] = np.where(
        profiles["conversions"] > 0, profiles["spend"] / profiles["conversions"], np.nan
    )
    profiles["ROAS"] = profiles["revenue"] / profiles["spend"].replace(0, np.nan)
    return profiles.sort_values("ROAS", ascending=False).reset_index(drop=True)


def rank_platforms(frame, goal_key):
    """Aggregate historical outcomes and order platforms by the selected goal."""
    perf = frame.groupby("platform", as_index=False).agg(
        campaigns=("campaign_id", "count"),
        spend=("ad_spend", "sum"),
        conversions=("conversions", "sum"),
        revenue=("revenue", "sum"),
    )
    perf = perf[perf["spend"] > 0].copy()
    perf["CPA ($)"] = np.where(
        perf["conversions"] > 0, perf["spend"] / perf["conversions"], np.nan
    )
    perf["ROAS"] = perf["revenue"] / perf["spend"]
    perf["conversions_per_dollar"] = perf["conversions"] / perf["spend"]
    perf["campaigns_flag"] = np.where(perf["campaigns"] < SMALL_SAMPLE, "Small sample", "")
    if goal_key == "cpa":
        perf = perf.sort_values(["CPA ($)", "campaigns"], ascending=[True, False], na_position="last")
    else:
        perf = perf.sort_values(["ROAS" if goal_key == "roas" else goal_key, "campaigns"], ascending=[False, False])
    return perf.reset_index(drop=True)


def get_estimates(spend, conversions, revenue, budget):
    estimated_conversions = budget * conversions / spend if spend > 0 else 0.0
    estimated_revenue = budget * revenue / spend if spend > 0 else 0.0
    estimated_cpa = budget / estimated_conversions if estimated_conversions > 0 else np.nan
    estimated_roas = estimated_revenue / budget if budget > 0 else np.nan
    return estimated_conversions, estimated_revenue, estimated_cpa, estimated_roas


def fmt_money(value):
    return "—" if pd.isna(value) else f"${value:,.2f}"


def display_platform_table(perf, budget):
    view = perf[["platform", "campaigns", "spend", "conversions", "revenue", "CPA ($)", "ROAS", "campaigns_flag"]].copy()
    view["Estimated conversions at budget"] = budget * view["conversions"] / view["spend"]
    view["Estimated revenue at budget"] = budget * view["revenue"] / view["spend"]
    return view.rename(columns={
        "platform": "Platform", "campaigns": "Campaigns",
        "spend": "Historical spend ($)", "conversions": "Historical conversions",
        "revenue": "Historical revenue ($)", "campaigns_flag": "Sample",
    })


df = load_data()
st.markdown('<div style="display:flex;align-items:center;gap:11px;font-weight:700;margin:0 0 30px;color:#1d2b36"><span style="display:grid;place-items:center;width:30px;height:30px;border-radius:9px;background:#23766d;color:white">R</span>Retail Ads Planner <span style="margin-left:auto;color:#71808b;font-size:12px;font-weight:400">Historical campaign data · 10,000 campaigns</span></div>', unsafe_allow_html=True); st.markdown('<div style="font-size:.7rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:#23766d">Campaign insights</div>', unsafe_allow_html=True); st.title("Find platforms for your goal")
st.caption("Choose a purpose and budget. Platform recommendations come first; audience traits are optional refinements.")

scope = st.selectbox(
    "Analysis scope",
    ["All industries", "E-commerce only"],

    help="All platform recommendations and audience options below use this scope.",
)
scope_df = df.copy() if scope == "All industries" else df[df["industry_vertical"] == "E-commerce"].copy()
st.info(
    f"**Current analysis scope: {scope}.** "
    + (f"Using all {len(df):,} campaigns." if scope == "All industries"
       else f"Filtering to industry_vertical = 'E-commerce' ({len(scope_df):,} campaigns).")
)

# Start with the user's goal and total budget. These choices drive the platform ranking.
objectives = sorted(scope_df["campaign_objective"].dropna().unique().tolist())
control_cols = st.columns([1.2, 1, 1.2])
with control_cols[0]:
    objective = st.selectbox("Campaign purpose", objectives)
with control_cols[1]:
    budget = st.number_input(
        "Total budget ($)", min_value=100.0, value=10_000.0,
        step=1_000.0, format="%.2f",
    )
with control_cols[2]:
    goal_label = st.selectbox("What matters most?", list(GOAL_LABELS))
goal_key = GOAL_LABELS[goal_label]

with st.expander("Optional: refine the recommendation with audience traits", expanded=False):
    st.caption("Leave a field empty to include all values. These filters narrow the historical platform comparison.")
    filter_cols = st.columns(3)
    selected_filters = {}
    for idx, (label, field) in enumerate(AUDIENCE_FILTERS.items()):
        with filter_cols[idx % 3]:
            options = sorted(scope_df[field].dropna().astype(str).unique().tolist())
            selected_filters[field] = st.multiselect(label, options, default=[], placeholder="Any")

analysis_df = scope_df[scope_df["campaign_objective"] == objective].copy()
for field, values in selected_filters.items():
    if values:
        analysis_df = analysis_df[analysis_df[field].astype(str).isin(values)]

if analysis_df.empty:
    st.warning("No campaigns match this purpose and audience selection. Clear or change an audience filter.")
    st.stop()

platform_perf = rank_platforms(analysis_df, goal_key)
if platform_perf.empty:
    st.warning("No campaigns with positive spend match this selection.")
    st.stop()

st.subheader("Platform recommendations")
metric_explanation = {
    "roas": "Platforms are ranked by highest historical revenue per ad dollar.",
    "cpa": "Platforms are ranked by lowest historical cost per conversion.",
    "conversions_per_dollar": "Platforms are ranked by highest historical conversions per ad dollar.",
}[goal_key]
st.caption(f"Purpose: **{objective}** · {metric_explanation} Rankings use the selected scope and audience filters.")

best = platform_perf.iloc[0]
rec_cols = st.columns([1.2, 1, 1, 1, 1])
rec_cols[0].metric("Top historical match", best["platform"])
rec_cols[1].metric("Historical ROAS", f"{best['ROAS']:.2f}×")
rec_cols[2].metric("Historical CPA", fmt_money(best["CPA ($)"]))
rec_cols[3].metric("Campaigns", f"{int(best['campaigns']):,}")
rec_cols[4].metric("Sample note", "Small" if best["campaigns"] < SMALL_SAMPLE else "OK")
st.caption("This is the strongest historical match for the goal you selected, not a guarantee of future performance.")

# Estimate the same total budget on each eligible platform to make options comparable.
platform_view = display_platform_table(platform_perf, budget)
st.dataframe(
    platform_view,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Historical spend ($)": st.column_config.NumberColumn(format="$%.2f"),
        "Historical revenue ($)": st.column_config.NumberColumn(format="$%.2f"),
        "CPA ($)": st.column_config.NumberColumn(format="$%.2f"),
        "ROAS": st.column_config.NumberColumn(format="%.2f×"),
        "Estimated conversions at budget": st.column_config.NumberColumn(format="%.0f"),
        "Estimated revenue at budget": st.column_config.NumberColumn(format="$%.2f"),
    },
)

st.divider()
st.subheader("Choose an audience option")
st.caption("After choosing a platform, compare audience traits that appeared in its campaigns for the same purpose.")
platform_names = platform_perf["platform"].tolist()
platform_choice = st.selectbox(
    "Platform to explore",
    platform_names,
    index=0,
    help="Defaults to the top platform for your selected goal. You can compare another ranked option.",
)
audience_dimension_label = st.selectbox("Audience characteristic", list(AUDIENCE_DIMENSIONS))
audience_dimension = AUDIENCE_DIMENSIONS[audience_dimension_label]
platform_rows = analysis_df[analysis_df["platform"] == platform_choice]
audience_perf = platform_rows.groupby(audience_dimension, as_index=False).agg(
    campaigns=("campaign_id", "count"),
    spend=("ad_spend", "sum"),
    conversions=("conversions", "sum"),
    revenue=("revenue", "sum"),
)
audience_perf = audience_perf[audience_perf["spend"] > 0].copy()
audience_perf["CPA ($)"] = np.where(
    audience_perf["conversions"] > 0, audience_perf["spend"] / audience_perf["conversions"], np.nan
)
audience_perf["ROAS"] = audience_perf["revenue"] / audience_perf["spend"]
audience_perf["Estimated conversions at budget"] = budget * audience_perf["conversions"] / audience_perf["spend"]
audience_perf["Estimated revenue at budget"] = budget * audience_perf["revenue"] / audience_perf["spend"]
audience_perf["Sample"] = np.where(audience_perf["campaigns"] < SMALL_SAMPLE, "Small sample", "")
if goal_key == "cpa":
    audience_perf = audience_perf.sort_values(["CPA ($)", "campaigns"], ascending=[True, False], na_position="last")
else:
    audience_perf = audience_perf.sort_values(["ROAS" if goal_key == "roas" else goal_key, "campaigns"], ascending=[False, False])
audience_view = audience_perf.rename(columns={
    audience_dimension: "Audience option", "campaigns": "Campaigns",
    "spend": "Historical spend ($)", "conversions": "Historical conversions",
    "revenue": "Historical revenue ($)",
})
st.dataframe(
    audience_view[["Audience option", "Campaigns", "Historical spend ($)", "Historical conversions", "Historical revenue ($)", "CPA ($)", "ROAS", "Estimated conversions at budget", "Estimated revenue at budget", "Sample"]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "Historical spend ($)": st.column_config.NumberColumn(format="$%.2f"),
        "Historical revenue ($)": st.column_config.NumberColumn(format="$%.2f"),
        "CPA ($)": st.column_config.NumberColumn(format="$%.2f"),
        "ROAS": st.column_config.NumberColumn(format="%.2f×"),
        "Estimated conversions at budget": st.column_config.NumberColumn(format="%.0f"),
        "Estimated revenue at budget": st.column_config.NumberColumn(format="$%.2f"),
    },
)

st.divider()
st.subheader("Budget estimate for the selected platform")
st.markdown(
    f"If the full **{fmt_money(budget)}** budget went to **{platform_choice}** for **{objective}**, "
    "this estimate applies that platform's historical averages to the budget."
)
platform_row = platform_perf.loc[platform_perf["platform"] == platform_choice].iloc[0]
platform_estimates = get_estimates(
    platform_row["spend"], platform_row["conversions"], platform_row["revenue"], budget
)
blended = analysis_df[["ad_spend", "conversions", "revenue"]].sum()
baseline_estimates = get_estimates(
    blended["ad_spend"], blended["conversions"], blended["revenue"], budget
)
comparison = pd.DataFrame([
    {
        "Scenario": "Historical platform mix",
        "Budget ($)": budget,
        "Estimated conversions": baseline_estimates[0],
        "Estimated revenue ($)": baseline_estimates[1],
        "Estimated CPA ($)": baseline_estimates[2],
        "Estimated ROAS": baseline_estimates[3],
    },
    {
        "Scenario": f"All budget on {platform_choice}",
        "Budget ($)": budget,
        "Estimated conversions": platform_estimates[0],
        "Estimated revenue ($)": platform_estimates[1],
        "Estimated CPA ($)": platform_estimates[2],
        "Estimated ROAS": platform_estimates[3],
    },
])
st.dataframe(comparison, use_container_width=True, hide_index=True, column_config={
    "Budget ($)": st.column_config.NumberColumn(format="$%.2f"),
    "Estimated conversions": st.column_config.NumberColumn(format="%.0f"),
    "Estimated revenue ($)": st.column_config.NumberColumn(format="$%.2f"),
    "Estimated CPA ($)": st.column_config.NumberColumn(format="$%.2f"),
    "Estimated ROAS": st.column_config.NumberColumn(format="%.2f×"),
})

chart_data = comparison.melt(
    id_vars="Scenario",
    value_vars=["Estimated conversions", "Estimated revenue ($)"],
    var_name="Measure",
    value_name="Estimate",
)
chart = alt.Chart(chart_data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
    x=alt.X("Scenario:N", title=None),
    y=alt.Y("Estimate:Q", title="Historical-rate estimate", axis=alt.Axis(format="~s")),
    color=alt.Color("Scenario:N", scale=alt.Scale(range=["#7393B3", "#D97745"]), legend=None),
    column=alt.Column("Measure:N", title=None),
    tooltip=["Scenario", "Measure", alt.Tooltip("Estimate:Q", format=",.2f")],
).properties(height=250)
st.altair_chart(chart, use_container_width=True)

st.download_button(
    "Download platform recommendations and estimate as CSV",
    data=pd.concat([
        platform_view.assign(row_type="platform_recommendation", scope=scope, objective=objective, goal=goal_label),
        comparison.assign(row_type="budget_estimate", scope=scope, objective=objective, goal=goal_label),
    ], ignore_index=True, sort=False).to_csv(index=False).encode("utf-8"),
    file_name="retail_platform_recommendations.csv",
    mime="text/csv",
)

with st.expander("Audience clusters for this scope"):
    st.caption(
        "The notebook did not include a saved fitted encoder or K-Means model. This view reproduces its one-hot preprocessing "
        "and K=5 settings for the selected scope. Profiles are ranked by measured ROAS; cluster numbers are labels."
    )
    profiles = cluster_profiles(scope_df)
    if profiles.empty:
        st.info("At least five campaigns are needed to fit the audience clusters.")
    else:
        display_profiles = profiles[[
            "cluster", "campaign_count", "Most common age", "Most common gender",
            "Most common interest", "Most common income", "CPA ($)", "ROAS",
        ]].rename(columns={"cluster": "Cluster", "campaign_count": "Campaigns"}).copy()
        display_profiles["CPA ($)"] = display_profiles["CPA ($)"].map(fmt_money)
        display_profiles["ROAS"] = display_profiles["ROAS"].map(lambda value: "—" if pd.isna(value) else f"{value:.2f}×")
        display_profiles["Sample"] = np.where(display_profiles["Campaigns"] < SMALL_SAMPLE, "Small sample", "")
        st.dataframe(display_profiles, use_container_width=True, hide_index=True)

with st.expander("What do CPA and ROAS mean?"):
    st.markdown(
        "- **CPA (cost per acquisition):** ad spend divided by conversions. Lower means fewer ad dollars per recorded conversion.\n"
        "- **ROAS (return on ad spend):** revenue divided by ad spend. A 2× ROAS means $2 of revenue per $1 of ad spend; it is not profit."
    )

st.caption(
    "Estimates use historical averages, not the notebook's unavailable fitted conversion model. Historical associations do not prove causation; "
    "budget shifts can change performance. ROAS is revenue divided by ad spend, not profit. Small samples have fewer than 30 campaigns."
)
