"""
Page 2: County-Level Inequality Map
Interactive Plotly scatter mapbox + clustering of Kenya counties by poverty & development metrics.
Uses free CartoDB tiles (no Mapbox token required).
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.ml_models import cluster_counties, compute_regional_stats
from utils.chart_config import PLOTLY_CONFIG, dark_layout, get_categorical_colors, get_sequential_colors
from src.design.tokens import get_tokens, inject_theme_css


CLUSTER_COLORS = {
    "🌿 Emerging (Low Poverty)":  "#27AE60",
    "📈 Developing":              "#2ECC71",
    "⚡ Transitioning":           "#F39C12",
    "⚠️ Vulnerable":              "#E67E22",
    "🔴 Critical Need":           "#E74C3C",
}

METRIC_CONFIG = {
    "Poverty_Rate":       {"label": "Poverty Rate (%)",        "colorscale": "Reds",   "icon": "🏚️"},
    "Unemployment_Rate":  {"label": "Unemployment Rate (%)",   "colorscale": "Oranges","icon": "👷"},
    "Mobile_Penetration": {"label": "Mobile Penetration (%)",  "colorscale": "Greens", "icon": "📱"},
    "Electricity_Access": {"label": "Electricity Access (%)",  "colorscale": "YlOrBr", "icon": "⚡"},
    "HDI_Score":          {"label": "HDI Score",               "colorscale": "Blues",  "icon": "🌐"},
}


def create_scatter_mapbox(df: pd.DataFrame, metric: str, cfg: dict, is_dark: bool = True) -> go.Figure:
    """Create an interactive Plotly scatter mapbox using px.scatter_mapbox (free CartoDB tiles)."""
    tokens = dark_layout(is_dark=is_dark)
    bg_color = tokens["plot_bgcolor"]
    text_color = tokens["font"]["color"]
    grid_color = tokens["xaxis"]["gridcolor"]

    # Normalize metric for marker size
    vals = df[metric]
    min_v, max_v = vals.min(), vals.max()
    norm = (vals - min_v) / (max_v - min_v + 1e-9)
    sizes = 12 + norm * 35

    # Color by cluster
    cluster_colors = df["Cluster_Label"].map(CLUSTER_COLORS).fillna("#3498DB")

    # Build hover text
    hover_text = []
    for _, row in df.iterrows():
        c_label = row.get("Cluster_Label", "⚡ Transitioning")
        hover_text.append(
            f"<b>📍 {row['County']}</b><br>"
            f"<span style='color:#AED6F1'>Region:</span> {row['Region']}<br>"
            f"<span style='color:#AED6F1'>Cluster:</span> {c_label}<br>"
            f"<hr style='margin:4px 0; border-color:{grid_color}'>"
            f"🏚️ Poverty: <b>{row['Poverty_Rate']:.1f}%</b><br>"
            f"👷 Unemployment: <b>{row['Unemployment_Rate']:.1f}%</b><br>"
            f"📱 Mobile: <b>{row['Mobile_Penetration']:.1f}%</b><br>"
            f"⚡ Electricity: <b>{row['Electricity_Access']:.1f}%</b><br>"
            f"🌐 HDI: <b>{row['HDI_Score']:.3f}</b><br>"
            f"👥 Population: <b>{row['Population_2019']:,}</b>"
        )

    # Use px.scatter_mapbox with free CartoDB tiles (no token needed)
    fig = px.scatter_mapbox(
        df,
        lat="Latitude",
        lon="Longitude",
        size=sizes,
        color=cluster_colors,
        color_discrete_map="identity",
        hover_data={
            "County": True,
            "Region": True,
            "Cluster_Label": True,
            metric: True,
            "Poverty_Rate": True,
            "Unemployment_Rate": True,
            "Mobile_Penetration": True,
            "Electricity_Access": True,
            "HDI_Score": True,
            "Population_2019": True,
        },
        hover_name="County",
        size_max=45,
        opacity=0.85,
        zoom=5.5,
        center=dict(lat=0.0236, lon=37.9062),
        mapbox_style="carto-darkmatter" if is_dark else "carto-positron",
    )

    fig.update_traces(
        marker=dict(sizemode="diameter", sizemin=8, sizeref=2. * max(sizes) / (45. ** 2)),
        hovertemplate="%{hovertext}<extra></extra>",
        hovertext=hover_text,
    )

    fig.update_layout(
        mapbox=dict(
            style="carto-darkmatter" if is_dark else "carto-positron",
            center=dict(lat=0.0236, lon=37.9062),
            zoom=5.5,
        ),
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font=dict(color=text_color),
        margin=dict(l=0, r=0, t=0, b=0),
        height=550,
        showlegend=False,
        hovermode="closest",
    )

    return fig


def create_choropleth_style_bar(df: pd.DataFrame, metric: str, cfg: dict, is_dark: bool = True) -> go.Figure:
    """Create a horizontal bar chart that mimics choropleth ranking."""
    tokens = dark_layout(is_dark=is_dark)
    bg_color = tokens["plot_bgcolor"]
    text_color = tokens["font"]["color"]
    grid_color = tokens["xaxis"]["gridcolor"]

    # Sort by metric
    df_sorted = df.sort_values(metric, ascending=True).reset_index(drop=True)

    # Get sequential colors
    colors = get_sequential_colors(cfg["colorscale"].lower(), is_dark)
    n = len(df_sorted)
    color_idx = np.linspace(2, len(colors) - 3, n, dtype=int)
    bar_colors = [colors[i] for i in color_idx]

    fig = go.Figure(go.Bar(
        x=df_sorted[metric],
        y=df_sorted["County"],
        orientation="h",
        marker_color=bar_colors,
        text=[f"{v:.1f}" for v in df_sorted[metric]],
        textposition="outside",
        textfont=dict(color=text_color, size=10),
        hovertemplate="<b>%{y}</b><br>" + cfg["label"] + ": %{x:.1f}<extra></extra>",
    ))

    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font=dict(color=text_color, size=11),
        height=max(500, n * 22),
        margin=dict(l=10, r=50, t=30, b=20),
        xaxis=dict(gridcolor=grid_color, title=cfg["label"]),
        yaxis=dict(gridcolor=grid_color, autorange="reversed"),
        title=dict(text=f"All Counties Ranked by {cfg['label']}", font=dict(color=text_color, size=14)),
    )

    return fig


def render(data: dict):
    # Inject theme CSS variables
    theme = st.session_state.get("theme", "dark")
    st.markdown(inject_theme_css(theme), unsafe_allow_html=True)
    is_dark = theme == "dark"

    # Get tokens for current theme
    tokens = get_tokens(theme)
    c = tokens.colors

    st.markdown(f"""
    <div style='
        background: linear-gradient(135deg, var(--color-navy-dark) 0%, var(--color-navy) 50%, var(--color-navy-mid) 100%);
        padding: .8rem 1.5rem; border-radius: 12px; margin-bottom: 1rem;'>
        <h2 style='color:var(--color-text-inverse); margin:0; font-size:1.4rem;'>🗺️ County Inequality & Opportunity Map</h2>
        <p style='color:var(--color-blue-light); margin:.2rem 0 0; font-size:.85rem;'>
            Kenya 47 Counties · KNBS 2019 Census · KMeans Clustering · Interactive Plotly Map
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("ℹ️ Page Guide & Stakeholder Notes", expanded=False):
        st.markdown(f"""
        **What this page shows:**
        Socioeconomic data for all 47 Kenya counties from the KNBS 2019 Census, visualised as:
        - An **interactive Plotly scatter mapbox** with colour-coded county markers (uses free CartoDB tiles)
        - A **KMeans clustering** analysis grouping counties into 5 development tiers
        - **Ranked bar charts** and **scatter analysis** for cross-county comparisons

        **How to read the cluster tiers:**
        | Tier | Counties | Characteristics |
        |------|----------|----------------|
        | 🌿 Emerging | Nairobi, Mombasa, Kisumu | Low poverty, high mobile/electricity |
        | 📈 Developing | Most Central + Rift Valley | Moderate development |
        | ⚡ Transitioning | Western, Nyanza | Mixed indicators |
        | ⚠️ Vulnerable | Coast + parts of Eastern | High unemployment, low HDI |
        | 🔴 Critical Need | Wajir, Mandera, Turkana | Extreme poverty (>70%), low services |

        **For stakeholders:**
        - 🏛️ *Government / CRA*: The 5-tier clustering directly maps to equitable revenue allocation
          priorities. Tier 5 counties need 3–4× per capita transfers to reach baseline services.
        - 🌍 *NGOs / UNICEF / UNHCR*: NE Kenya cluster shows acute humanitarian need —
          Wajir, Mandera, Garissa require emergency development programming.
        - 📈 *County Governors*: Compare your county's HDI, mobile penetration, and electricity
          access against peers. Use the 'County Comparison' page for detailed benchmarking.
        - 💡 *Key insight*: Kenya's Gini coefficient (40.8) understates the **spatial inequality**
          between Nairobi (HDI ~0.75) and Turkana (HDI ~0.35) — a 2× development gap.
        """)

    county_df = data["county"].copy()

    # ── Sidebar ─────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🗂️ Map Controls")
        metric = st.selectbox(
            "Metric to Display",
            list(METRIC_CONFIG.keys()),
            format_func=lambda x: f"{METRIC_CONFIG[x]['icon']} {METRIC_CONFIG[x]['label']}",
            key="county_metric"
        )
        n_clusters = st.slider("Number of Clusters", 3, 6, 5, key="county_clusters")
        region_filter = st.multiselect(
            "Filter by Region",
            sorted(county_df["Region"].unique()),
            default=[],
            key="county_region"
        )
        map_type = st.radio(
            "Map Style",
            ["Scatter Mapbox", "Ranked Bar Chart"],
            key="county_map_type",
            horizontal=True,
        )

    cfg = METRIC_CONFIG[metric]

    # Run clustering
    county_df = cluster_counties(county_df, n_clusters=n_clusters)

    if region_filter:
        display_df = county_df[county_df["Region"].isin(region_filter)]
    else:
        display_df = county_df

    # ── KPI row ─────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🏚️ Avg Poverty", f"{county_df['Poverty_Rate'].mean():.1f}%",
              f"Max: {county_df['Poverty_Rate'].max():.1f}%")
    k2.metric("👷 Avg Unemployment", f"{county_df['Unemployment_Rate'].mean():.1f}%",
              f"Max: {county_df['Unemployment_Rate'].max():.1f}%")
    k3.metric("📱 Avg Mobile", f"{county_df['Mobile_Penetration'].mean():.1f}%",
              f"Min: {county_df['Mobile_Penetration'].min():.1f}%")
    k4.metric("🌐 Avg HDI", f"{county_df['HDI_Score'].mean():.3f}",
              f"Min: {county_df['HDI_Score'].min():.3f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Interactive Map ─────────────────────────────────────────────
    st.markdown(f"### 🗺️ Interactive Map — {cfg['icon']} {cfg['label']}")
    st.caption("🖱️ Hover any marker for detailed county statistics • Use sidebar to switch views")

    if map_type == "Scatter Mapbox":
        fig_map = create_scatter_mapbox(display_df, metric, cfg, is_dark)
        st.plotly_chart(fig_map, use_container_width=True, config=PLOTLY_CONFIG)
    else:
        fig_bar = create_choropleth_style_bar(display_df, metric, cfg, is_dark)
        st.plotly_chart(fig_bar, use_container_width=True, config=PLOTLY_CONFIG)

    # ── Cluster legend ──────────────────────────────────────────────
    st.markdown("#### 🏷️ Cluster Legend")
    legend_cols = st.columns(len(CLUSTER_COLORS))
    for i, (label, color) in enumerate(CLUSTER_COLORS.items()):
        count = len(county_df[county_df["Cluster_Label"] == label])
        legend_cols[i].markdown(f"""
        <div style='background:var(--color-bg-card); border-left:4px solid {color};
                    padding:.6rem .8rem; border-radius:8px; text-align:center;'>
            <div style='color:var(--color-text-primary); font-size:.85rem'>{label}</div>
            <div style='color:{color}; font-weight:bold'>{count} counties</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Bar chart: Top/Bottom 10 ─────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(f"#### 🔝 Top 10 — Highest {cfg['label']}")
        top10 = display_df.nlargest(10, metric)[["County", metric, "Cluster_Label"]].reset_index(drop=True)
        colors = [CLUSTER_COLORS.get(c, "#3498DB") for c in top10["Cluster_Label"]]
        fig_top = go.Figure(go.Bar(
            x=top10[metric], y=top10["County"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}" for v in top10[metric]],
            textposition="outside"
        ))
        fig_top.update_layout(
            **dark_layout(height=360, margin=dict(l=10, r=50, t=20, b=20), is_dark=is_dark)
        )
        fig_top.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_top, use_container_width=True, config=PLOTLY_CONFIG)

    with col_b:
        st.markdown(f"#### 🔻 Top 10 — Lowest {cfg['label']}")
        bot10 = display_df.nsmallest(10, metric)[["County", metric, "Cluster_Label"]].reset_index(drop=True)
        colors_b = [CLUSTER_COLORS.get(c, "#3498DB") for c in bot10["Cluster_Label"]]
        fig_bot = go.Figure(go.Bar(
            x=bot10[metric], y=bot10["County"],
            orientation="h",
            marker_color=colors_b,
            text=[f"{v:.1f}" for v in bot10[metric]],
            textposition="outside"
        ))
        fig_bot.update_layout(
            **dark_layout(height=360, margin=dict(l=10, r=50, t=20, b=20), is_dark=is_dark)
        )
        fig_bot.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_bot, use_container_width=True, config=PLOTLY_CONFIG)

    # ── Regional summary ─────────────────────────────────────────────
    st.markdown("### 🌍 Regional Summary")
    regional = compute_regional_stats(county_df)
    fig_reg = px.bar(
        regional.sort_values("Avg_Poverty", ascending=False),
        x="Region", y=["Avg_Poverty", "Avg_Unemployment"],
        barmode="group",
        color_discrete_sequence=["#E74C3C", "#F39C12"],
        title="Average Poverty & Unemployment by Region",
        labels={"value": "Rate (%)", "variable": "Indicator"}
    )
    fig_reg.update_layout(
        **dark_layout(height=380, is_dark=is_dark)
    )
    st.plotly_chart(fig_reg, use_container_width=True, config=PLOTLY_CONFIG)

    # ── Scatter: Poverty vs Mobile penetration ───────────────────────
    st.markdown("### 📱 Does Mobile Penetration Reduce Poverty?")
    fig_sc = px.scatter(
        display_df, x="Mobile_Penetration", y="Poverty_Rate",
        size="Population_2019", color="Cluster_Label",
        color_discrete_map=CLUSTER_COLORS,
        hover_name="County",
        hover_data={"HDI_Score": True, "Electricity_Access": True,
                    "Population_2019": ":,"},
        trendline="ols",
        title="Mobile Penetration vs Poverty Rate (bubble = population)",
        labels={"Mobile_Penetration": "Mobile Penetration (%)",
                "Poverty_Rate": "Poverty Rate (%)"}
    )
    fig_sc.update_layout(
        **dark_layout(height=420, is_dark=is_dark)
    )
    st.plotly_chart(fig_sc, use_container_width=True, config=PLOTLY_CONFIG)

    # ── Data table ───────────────────────────────────────────────────
    with st.expander("📋 Full County Data Table"):
        show = display_df[["County", "Region", "Cluster_Label", "Poverty_Rate",
                            "Unemployment_Rate", "Mobile_Penetration",
                            "Electricity_Access", "HDI_Score", "Population_2019"]].copy()
        show = show.rename(columns={
            "Cluster_Label": "Cluster", "Poverty_Rate": "Poverty (%)",
            "Unemployment_Rate": "Unemp (%)", "Mobile_Penetration": "Mobile (%)",
            "Electricity_Access": "Electricity (%)", "Population_2019": "Pop (2019)"
        })
        st.dataframe(show.reset_index(drop=True), use_container_width=True)
        csv = show.to_csv(index=False).encode()
        st.download_button("⬇️ Download County CSV", csv, "kenya_county_data.csv", "text/csv")