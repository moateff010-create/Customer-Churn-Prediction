import datetime as dt
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📉", layout="wide")
#python -m streamlit run app.py
DARK = "#0b3c49"
TEAL = "#1f7a8c"
LIGHT = "#bfdbf7"
RED = "#d62828"
DEFAULT_FILE = Path(__file__).parent / "Telco_customer_churn.xlsx"

# ---------- Style ----------
st.markdown(
    f"""
    <style>
    #MainMenu, footer, header {{visibility: hidden;}}
    .stApp {{background: #eef4f8;}}
    .block-container {{padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1500px;}}

    [data-testid="stSidebar"] {{background: {DARK};}}
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label p {{color: #ffffff;}}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{color: #cfe8ef;}}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: #ffffff; border-radius: 14px; border: none;
        box-shadow: 0 2px 10px rgba(11, 60, 73, 0.10);
    }}

    .title {{font-size: 30px; font-weight: 800; color: {DARK}; letter-spacing: 1px;}}
    .subtitle {{color: #5b7c88; margin-bottom: 14px;}}

    .kpi {{background: #ffffff; border-radius: 14px; padding: 16px 18px;
           box-shadow: 0 2px 10px rgba(11, 60, 73, 0.10); border-left: 6px solid {TEAL};}}
    .kpi .label {{color: #5b7c88; font-size: 13px; font-weight: 600; text-transform: uppercase;}}
    .kpi .value {{color: {DARK}; font-size: 30px; font-weight: 800; line-height: 1.2;}}
    .kpi.red {{border-left-color: {RED};}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Data ----------
@st.cache_data
def load_data(source):
    df = pd.read_excel(source)
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Tenure Group"] = pd.cut(
        df["Tenure Months"], bins=[-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]
    )
    df["Monthly Group"] = pd.qcut(
        df["Monthly Charges"], q=4, labels=["Low", "Medium", "High", "Very High"]
    )
    df["Churn Status"] = df["Churn Value"].map({0: "Stayed", 1: "Churned"})
    return df


if DEFAULT_FILE.exists():
    df = load_data(DEFAULT_FILE)
else:
    uploaded = st.sidebar.file_uploader("Upload Telco_customer_churn.xlsx", type=["xlsx"])
    if uploaded is None:
        st.info("Upload the dataset from the sidebar to start.")
        st.stop()
    df = load_data(uploaded)


def rate_by(data, col):
    g = data.groupby(col, observed=True)["Churn Value"].agg(["mean", "count"]).reset_index()
    g["Churn Rate %"] = (g["mean"] * 100).round(2)
    return g


def style(fig, height=320):
    fig.update_layout(
        height=height,
        margin=dict(t=45, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font=dict(size=15, color=DARK),
        font=dict(color="#33505c"),
    )
    return fig


def bar_rate(data, col, title, horizontal=False):
    g = rate_by(data, col)
    fig = px.bar(
        g,
        x="Churn Rate %" if horizontal else col,
        y=col if horizontal else "Churn Rate %",
        orientation="h" if horizontal else "v",
        text="Churn Rate %",
        color="Churn Rate %",
        color_continuous_scale=[LIGHT, TEAL],
        hover_data={"count": True},
        title=title,
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(coloraxis_showscale=False)
    return style(fig)


def kpi(col, label, value, red=False):
    col.markdown(
        f'<div class="kpi {"red" if red else ""}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ---------- Sidebar ----------
st.sidebar.title("Filters")

st.sidebar.subheader("Time period")
ref_date = st.sidebar.date_input("Reference date (today)", value=dt.date.today())
period = st.sidebar.radio(
    "Customers who joined in the",
    ["All time", "Last 1 month", "Last 3 months", "Last 6 months", "Last 12 months", "Last 24 months"],
)
st.sidebar.caption(
    "The dataset has no dates, so the join date is estimated as: reference date minus Tenure Months."
)

st.sidebar.subheader("Customer filters")
f = df.copy()

if period != "All time":
    months = int(period.split()[1])
    f = f[f["Tenure Months"] <= months]

for col in ["Contract", "Payment Method", "Gender", "Internet Service"]:
    if col in f.columns:
        options = sorted(df[col].dropna().unique().tolist())
        chosen = st.sidebar.multiselect(col, options, default=options)
        f = f[f[col].isin(chosen)]

t_min, t_max = int(df["Tenure Months"].min()), int(df["Tenure Months"].max())
tenure = st.sidebar.slider("Tenure (months)", t_min, t_max, (t_min, t_max))
f = f[f["Tenure Months"].between(*tenure)]

# ---------- Header ----------
st.markdown('<div class="title">CUSTOMER CHURN DASHBOARD</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="subtitle">{period} · reference date {ref_date:%d %b %Y} · {len(f):,} customers</div>',
    unsafe_allow_html=True,
)

if f.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

churned = f[f["Churn Value"] == 1]

# ---------- KPIs ----------
k1, k2, k3, k4, k5 = st.columns(5)
kpi(k1, "Customers", f"{len(f):,}")
kpi(k2, "Churn Rate", f"{f['Churn Value'].mean() * 100:.2f}%", red=True)
kpi(k3, "Churned Customers", f"{len(churned):,}", red=True)
kpi(k4, "Avg Monthly Charges", f"${f['Monthly Charges'].mean():.2f}")
kpi(k5, "Monthly Revenue Lost", f"${churned['Monthly Charges'].sum():,.0f}", red=True)

st.write("")

# ---------- Row 1 ----------
c1, c2, c3 = st.columns([1, 1.2, 1.3])

with c1.container(border=True):
    if len(churned):
        d = churned["Contract"].value_counts().reset_index()
        d.columns = ["Contract", "Customers"]
        fig = px.pie(
            d, names="Contract", values="Customers", hole=0.55,
            color_discrete_sequence=[DARK, TEAL, LIGHT], title="Churned Customers by Contract",
        )
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), use_container_width=True)
    else:
        st.info("No churned customers in this selection.")

with c2.container(border=True):
    st.plotly_chart(
        bar_rate(f, "Payment Method", "Churn Rate by Payment Method", horizontal=True),
        use_container_width=True,
    )

with c3.container(border=True):
    if "Churn Reason" in churned.columns and churned["Churn Reason"].notna().any():
        r = churned["Churn Reason"].value_counts().head(8).reset_index()
        r.columns = ["Churn Reason", "Customers"]
        fig = px.bar(
            r.sort_values("Customers"), x="Customers", y="Churn Reason", orientation="h",
            text="Customers", color="Customers", color_continuous_scale=[LIGHT, TEAL],
            title="Top Churn Reasons",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style(fig), use_container_width=True)
    else:
        st.info("No churn reasons for this selection.")

# ---------- Row 2 ----------
c4, c5, c6 = st.columns(3)

with c4.container(border=True):
    st.plotly_chart(bar_rate(f, "Tenure Group", "Churn Rate by Tenure Group"), use_container_width=True)

with c5.container(border=True):
    st.plotly_chart(bar_rate(f, "Monthly Group", "Churn Rate by Monthly Charges"), use_container_width=True)

with c6.container(border=True):
    st.plotly_chart(bar_rate(f, "Internet Service", "Churn Rate by Internet Service"), use_container_width=True)

# ---------- Row 3: cohort + map ----------
c7, c8 = st.columns(2)

with c7.container(border=True):
    cohort = f.copy()
    ref_ts = pd.Timestamp(ref_date)
    cohort["Join Month"] = (
        (ref_ts - pd.to_timedelta(cohort["Tenure Months"] * 30.44, unit="D"))
        .dt.to_period("M")
        .dt.to_timestamp()
    )
    g = cohort.groupby("Join Month").agg(
        customers=("Churn Value", "size"), churn_rate=("Churn Value", "mean")
    ).reset_index()
    g["churn_rate"] = (g["churn_rate"] * 100).round(2)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=g["Join Month"], y=g["customers"], name="Customers joined", marker_color=LIGHT),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=g["Join Month"], y=g["churn_rate"], name="Churn rate %",
                   mode="lines+markers", line=dict(color=RED, width=2)),
        secondary_y=True,
    )
    fig.update_layout(title="Customers & Churn Rate by Join Month (estimated)",
                      legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(title_text="Customers", secondary_y=False)
    fig.update_yaxes(title_text="Churn %", secondary_y=True)
    st.plotly_chart(style(fig, 360), use_container_width=True)

with c8.container(border=True):
    if {"Latitude", "Longitude", "City"}.issubset(f.columns):
        city = (
            f.groupby("City")
            .agg(churn_rate=("Churn Value", "mean"), customers=("Churn Value", "size"),
                 lat=("Latitude", "mean"), lon=("Longitude", "mean"))
            .reset_index()
        )
        city["Churn Rate %"] = (city["churn_rate"] * 100).round(2)
        map_fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
        fig = map_fn(
            city, lat="lat", lon="lon", size="customers", color="Churn Rate %",
            hover_name="City", color_continuous_scale=[LIGHT, TEAL, RED],
            size_max=28, zoom=4.5, title="Churn by City",
        )
        fig.update_layout(mapbox_style="open-street-map")
        st.plotly_chart(style(fig, 360), use_container_width=True)
    else:
        st.info("Latitude / Longitude columns not found.")