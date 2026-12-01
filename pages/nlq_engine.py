"""
Page 9: Natural Language Query Engine — Enhanced
Ask plain-English questions about Kenya's economy — answered with data + charts.
Author: Stephen Muema
"""

from __future__ import annotations

import difflib
import re
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.chart_config import PLOTLY_CONFIG, dark_layout
from src.design.tokens import get_theme_colors

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ══════════════════════════════════════════════════════════════════════

@dataclass
class QueryIntent:
    """Classified query intent with metadata."""
    topic: str
    confidence: float
    entities: list[str]
    time_range: str | None
    chart_type: str
    follow_up_context: dict | None = None


@dataclass
class AnswerResult:
    """Standardized answer structure."""
    text: str
    fig: go.Figure | None = None
    df: pd.DataFrame | None = None
    provenance: dict | None = None
    chart_type: str = "auto"
    follow_up_hints: list[str] | None = None


# ══════════════════════════════════════════════════════════════════════
# ENHANCED KEYWORD ROUTING WITH FUZZY MATCHING
# ══════════════════════════════════════════════════════════════════════

QUESTION_PATTERNS = [
    # GDP
    (r"gdp.*growth|growth.*gdp|economy.*grow|economic growth", "gdp_growth"),
    (r"gdp.*capita|income.*per.*person|gdp per person", "gdp_capita"),
    # Poverty
    (r"poor(?:est)?|poverty|destitut|poverty rate", "poverty"),
    # Inflation
    (r"inflat|price.*rise|cost.*living|inflation rate", "inflation"),
    # Unemployment
    (r"unemploy|jobless|job.*market|unemployment rate", "unemployment"),
    (r"youth.*unemploy|unemploy.*youth|young.*job|youth unemployment", "youth_unemp"),
    # Mobile / M-Pesa
    (r"mpesa|mobile.*money|m-pesa|financial.*inclus|mpesa users", "mpesa"),
    (r"mobile.*penetr|phone.*access|sim.*card|mobile penetration", "mobile_pen"),
    # County
    (r"county|count(?:ies)?|region|province|local|which county", "counties"),
    # Gini / inequality
    (r"gini|inequalit|wealth.*gap|rich.*poor|inequality", "gini"),
    # Electricity
    (r"electric|power|energy.*access|electricity access|electrification", "electricity"),
    # Remittances
    (r"remit|diaspora|sent.*home|remittance", "remittances"),
    # Sector
    (r"agric|farm|sector.*employ|employ.*sector|employment.*sector|sector employment", "sector"),
    # Forecast
    (r"forecast|predict|future|next.*year|project|projection", "forecast"),
    # Best / worst county
    (r"best.*county|lowest.*poverty|richest.*county|top county", "best_county"),
    (r"worst.*county|highest.*poverty|poorest.*county|bottom county", "worst_county"),
    # Comparison
    (r"compar|versus|vs\.?|against|difference between", "comparison"),
    # Correlation / drivers
    (r"what drives|what causes|why.*high|why.*low|correlat|factor", "drivers"),
]

EXAMPLE_QUESTIONS = [
    # Core indicators
    "What is Kenya's current GDP growth?",
    "What is Kenya's GDP per capita?",
    "Show me inflation trends over time",
    "What is the unemployment rate?",
    "What is the youth unemployment rate?",
    # Poverty & inequality
    "What is Kenya's poverty rate?",
    "Which county has the highest poverty rate?",
    "Which county has the lowest poverty rate?",
    "What is the Gini coefficient trend?",
    # Mobile money
    "How has M-Pesa reduced poverty?",
    "Show M-Pesa growth over time",
    "What is mobile penetration by county?",
    # Geography
    "Which counties have the best electricity access?",
    "Show all counties ranked by poverty",
    # Money flows
    "What is the remittances contribution to GDP?",
    # Structural
    "Show sector employment breakdown",
    "What drives poverty reduction?",
    # Forecasts
    "Forecast GDP growth for the next 5 years",
    "Forecast inflation for 2028",
    # Comparisons
    "Compare Nairobi vs Turkana poverty",
    "Nairobi vs Mombasa GDP",
]

# Canonical topic list for fuzzy suggestions
ALL_TOPICS = [
    "GDP growth", "GDP per capita", "Poverty", "Inflation", "Unemployment",
    "Youth unemployment", "M-Pesa", "Mobile penetration", "Counties",
    "Gini/Inequality", "Electricity", "Remittances", "Sector employment",
    "Forecast", "Best county", "Worst county", "Comparison", "Drivers"
]


# ══════════════════════════════════════════════════════════════════════
# CLASSIFICATION & INTENT EXTRACTION
# ══════════════════════════════════════════════════════════════════════

def _classify(question: str) -> str:
    """Enhanced classification with fuzzy fallback."""
    q = question.lower().strip()

    # 1. Exact pattern matching (priority order)
    for pattern, topic in QUESTION_PATTERNS:
        if re.search(pattern, q):
            return topic

    # 2. Fuzzy matching against canonical topics
    words = q.split()
    for topic in ALL_TOPICS:
        topic_words = topic.lower().split()
        for tw in topic_words:
            if any(difflib.SequenceMatcher(None, tw, w).ratio() > 0.8 for w in words):
                # Map fuzzy hit to canonical pattern topic
                for pat, t in QUESTION_PATTERNS:
                    if t.replace("_", " ").lower() == topic.lower():
                        return t

    return "general"


def _extract_entities(question: str, data: dict) -> dict:
    """Extract counties, years, metrics mentioned in question."""
    q = question.lower()
    entities = {"counties": [], "years": [], "metrics": []}

    # County names
    county_df = data.get("county")
    if county_df is not None:
        for c in county_df["County"]:
            if c.lower() in q:
                entities["counties"].append(c)

    # Years (2000-2030)
    year_matches = re.findall(r"\b(20\d{2})\b", q)
    entities["years"] = [int(y) for y in year_matches]

    # Metric keywords
    metric_keywords = {
        "gdp": ["gdp", "gross domestic product"],
        "inflation": ["inflation", "price", "cpi"],
        "poverty": ["poverty", "poor"],
        "unemployment": ["unemployment", "jobless", "unemployed"],
        "youth_unemployment": ["youth unemployment", "youth jobless"],
        "mpesa": ["mpesa", "m-pesa", "mobile money"],
        "mobile": ["mobile penetration", "phone access"],
        "electricity": ["electricity", "electrification", "power access"],
        "gini": ["gini", "inequality"],
        "remittances": ["remittance", "diaspora", "sent home"],
    }
    for metric, kws in metric_keywords.items():
        if any(kw in q for kw in kws):
            entities["metrics"].append(metric)

    return entities


def _get_followup_context(topic: str, entities: dict) -> dict:
    """Build context for follow-up questions."""
    return {
        "last_topic": topic,
        "last_entities": entities,
        "last_counties": entities.get("counties", []),
        "last_years": entities.get("years", []),
        "last_metrics": entities.get("metrics", []),
    }


# ══════════════════════════════════════════════════════════════════════
# ANSWER GENERATION WITH PROVENANCE & SMART CHARTS
# ══════════════════════════════════════════════════════════════════════

def _answer(topic: str, data: dict, entities: dict, followup_ctx: dict) -> AnswerResult:
    """Enhanced answer with provenance, smart chart type, follow-up hints."""
    macro = data["macro"]
    county = data["county"]
    mm = data["mobile_money"]
    yu = data["youth_unemp"]
    sector = data["sector_employ"]

    # Determine smart chart type based on topic
    chart_map = {
        "gdp_growth": "bar",
        "gdp_capita": "line",
        "poverty": "bar",
        "inflation": "line",
        "unemployment": "line",
        "youth_unemp": "line",
        "mpesa": "line",
        "mobile_pen": "bar",
        "counties": "bar",
        "gini": "line",
        "electricity": "bar",
        "remittances": "bar",
        "sector": "area",
        "best_county": "bar",
        "worst_county": "bar",
        "forecast": "line",
        "comparison": "bar",
        "drivers": "bar",
    }
    default_chart = chart_map.get(topic, "line")

    provenance = {
        "data_sources": [],
        "model": None,
        "code_ref": None,
    }

    if topic == "gdp_growth":
        col = "GDP Growth (%)"
        if col in macro.columns:
            last = macro[col].dropna().iloc[-1]
            yr = int(macro["Year"].iloc[macro[col].dropna().index[-1]])
            avg = macro[col].dropna().mean()
            text = (f"Kenya's GDP growth in **{yr}** was **{last:.1f}%**. "
                    f"The historical average (2000–2023) is **{avg:.1f}%**. "
                    f"Kenya's economy has grown at ~5% annually, driven by services, ICT, and agriculture.")
            fig = go.Figure(go.Bar(
                x=macro["Year"], y=macro[col].fillna(0),
                marker_color=["#27AE60" if v >= 0 else "#E74C3C" for v in macro[col].fillna(0)],
                name="GDP Growth (%)"
            ))
            fig.update_layout(**_dark_layout("Kenya GDP Growth Rate (%)", "Year", "Growth (%)"))
            provenance["data_sources"] = ["World Bank Open Data API"]
            provenance["code_ref"] = "pages/nlq_engine.py:_answer(gdp_growth)"
            return AnswerResult(text, fig, provenance=provenance, chart_type="bar",
                                follow_up_hints=["Forecast GDP growth for 2028", "Compare with inflation"])

    elif topic == "gdp_capita":
        col = "GDP per Capita (constant USD)"
        if col in macro.columns:
            s = macro[["Year", col]].dropna()
            last = s[col].iloc[-1]; yr = int(s["Year"].iloc[-1])
            text = (f"Kenya's GDP per capita was **USD {last:,.0f}** in **{yr}** (constant 2015 USD). "
                    f"It has grown from ~USD 400 in 2000, reflecting economic transformation.")
            fig = go.Figure(go.Scatter(x=s["Year"], y=s[col], fill="tozeroy",
                                       fillcolor="rgba(52,152,219,0.2)",
                                       line=dict(color="#3498DB", width=2.5), name=col))
            fig.update_layout(**_dark_layout("GDP per Capita (constant USD)", "Year", "USD"))
            provenance["data_sources"] = ["World Bank Open Data API"]
            return AnswerResult(text, fig, provenance=provenance, chart_type="line")

    elif topic == "poverty":
        col_mm = "Poverty_Rate_National"
        col_cty = "Poverty_Rate"
        last_pov = mm[col_mm].iloc[-1]
        poorest = county.nlargest(5, col_cty)[["County", col_cty, "Region"]]
        text = (f"Kenya's national poverty rate is **{last_pov:.1f}%** (2023). "
                f"Down from ~47% in 2007 when M-Pesa launched. "
                f"The 5 poorest counties by headcount ratio are shown below.")
        fig = go.Figure(go.Bar(
            x=poorest["County"], y=poorest[col_cty],
            marker_color="#E74C3C",
            text=[f"{v:.1f}%" for v in poorest[col_cty]], textposition="outside"
        ))
        fig.update_layout(**_dark_layout("Top 5 Poorest Counties", "County", "Poverty Rate (%)"))
        provenance["data_sources"] = ["World Bank", "KNBS 2019 Census"]
        provenance["model"] = "Gradient Boosting R²=0.904"
        return AnswerResult(text, fig, df=poorest, provenance=provenance, chart_type="bar",
                            follow_up_hints=["Which county has lowest poverty?", "How has M-Pesa affected poverty?"])

    elif topic == "inflation":
        col = "Inflation Rate (%)"
        if col in macro.columns:
            last = macro[col].dropna().iloc[-1]; yr = int(macro["Year"].iloc[macro[col].dropna().index[-1]])
            peak = macro[col].max(); peak_yr = int(macro.loc[macro[col].idxmax(), "Year"])
            text = (f"Kenya's inflation rate was **{last:.1f}%** in **{yr}**. "
                    f"The peak was **{peak:.1f}%** in **{peak_yr}** (drought + global commodity prices). "
                    f"CBK targets inflation at 5% ± 2.5 pp.")
            fig = go.Figure(go.Scatter(
                x=macro["Year"], y=macro[col].fillna(0),
                fill="tozeroy", fillcolor="rgba(231,76,60,0.15)",
                line=dict(color="#E74C3C", width=2.5), name=col
            ))
            fig.add_hline(y=5, line_dash="dash", line_color="#27AE60",
                          annotation_text="CBK Target 5%", annotation_font_color="#27AE60")
            fig.update_layout(**_dark_layout("Kenya Inflation Rate (%)", "Year", "Inflation (%)"))
            provenance["data_sources"] = ["World Bank Open Data API"]
            return AnswerResult(text, fig, provenance=provenance, chart_type="line",
                                follow_up_hints=["Forecast inflation for 2028", "Compare with GDP growth"])

    elif topic == "unemployment":
        col = "Unemployment Rate (%)"
        if col in macro.columns:
            last = macro[col].dropna().iloc[-1]
            text = (f"Kenya's unemployment rate is **{last:.1f}%**. "
                    f"However, this underestimates underemployment and informal sector challenges. "
                    f"Youth unemployment (15–24) is a critical challenge at ~{yu['Youth_Unemployment_Pct'].iloc[-1]:.1f}%.")
            fig = go.Figure(go.Scatter(x=macro["Year"], y=macro[col].fillna(0),
                                       fill="tozeroy", fillcolor="rgba(243,156,18,0.15)",
                                       line=dict(color="#F39C12", width=2.5), name=col))
            fig.update_layout(**_dark_layout("Unemployment Rate (%)", "Year", "Rate (%)"))
            provenance["data_sources"] = ["World Bank Open Data API"]
            return AnswerResult(text, fig, provenance=provenance, chart_type="line")

    elif topic == "youth_unemp":
        last = yu["Youth_Unemployment_Pct"].iloc[-1]
        yr = int(yu["Year"].iloc[-1])
        text = (f"Kenya's **youth unemployment rate** (ages 15–24) was **{last:.1f}%** in **{yr}**. "
                f"This is above the global average of ~13.6% and reflects structural challenges in the labour market. "
                f"Key drivers: skills mismatch, population growth, limited formal-sector jobs.")
        fig = go.Figure(go.Scatter(
            x=yu["Year"], y=yu["Youth_Unemployment_Pct"],
            fill="tozeroy", fillcolor="rgba(142,68,173,0.2)",
            line=dict(color="#8E44AD", width=2.5), mode="lines+markers", name="Youth Unemp (%)"
        ))
        fig.add_hline(y=13.6, line_dash="dash", line_color="#27AE60",
                      annotation_text="Global avg 13.6%", annotation_font_color="#27AE60")
        fig.update_layout(**_dark_layout("Youth Unemployment (%) 2005–2023", "Year", "Rate (%)"))
        provenance["data_sources"] = ["World Bank", "ILO ILOSTAT"]
        return AnswerResult(text, fig, provenance=provenance, chart_type="line",
                            follow_up_hints=["Forecast youth unemployment", "What policies reduce youth unemployment?"])

    elif topic == "mpesa":
        last = mm.iloc[-1]
        text = (f"M-Pesa has **{last['MPesa_Users_M']:.0f}M users** and **{int(last['MPesa_Agents']):,} agents** (2023). "
                f"Financial inclusion rose from **26.4% (2007) → {last['Financial_Inclusion_Pct']:.1f}% (2023)**. "
                f"ML models confirm M-Pesa is the **#1 predictor** of poverty reduction in Kenya (R²=0.904).")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mm["Year"], y=mm["MPesa_Users_M"],
                                  fill="tozeroy", fillcolor="rgba(39,174,96,0.2)",
                                  line=dict(color="#27AE60", width=2.5), name="M-Pesa Users (M)"))
        fig.add_trace(go.Scatter(x=mm["Year"], y=mm["Financial_Inclusion_Pct"],
                                  line=dict(color="#F39C12", width=2.5, dash="dot"),
                                  name="Financial Inclusion (%)"))
        fig.update_layout(**_dark_layout("M-Pesa Growth & Financial Inclusion", "Year", "Value"))
        provenance["data_sources"] = ["CBK Annual Reports", "FinAccess Surveys"]
        provenance["model"] = "Gradient Boosting R²=0.904"
        return AnswerResult(text, fig, provenance=provenance, chart_type="line",
                            follow_up_hints=["How does M-Pesa affect poverty?", "Mobile penetration by county"])

    elif topic == "mobile_pen":
        top5 = county.nlargest(5, "Mobile_Penetration")[["County", "Mobile_Penetration"]]
        bot5 = county.nsmallest(5, "Mobile_Penetration")[["County", "Mobile_Penetration"]]
        text = (f"Mobile penetration varies widely across Kenya's 47 counties — from "
                f"**{county['Mobile_Penetration'].min():.1f}%** to **{county['Mobile_Penetration'].max():.1f}%**. "
                f"Urban counties like Nairobi lead at 98.2%.")
        fig = go.Figure(go.Bar(
            x=top5["County"].tolist() + ["…"] + bot5["County"].tolist(),
            y=top5["Mobile_Penetration"].tolist() + [np.nan] + bot5["Mobile_Penetration"].tolist(),
            marker_color=["#27AE60"]*5 + ["gray"] + ["#E74C3C"]*5,
            name="Mobile Penetration (%)"
        ))
        fig.update_layout(**_dark_layout("Mobile Penetration: Top 5 vs Bottom 5 Counties", "County", "%"))
        provenance["data_sources"] = ["KNBS 2019 Census"]
        return AnswerResult(text, fig, provenance=provenance, chart_type="bar")

    elif topic == "counties":
        text = "Kenya has **47 counties**. Here is a ranked overview by poverty rate."
        ranked = county[["County", "Poverty_Rate", "Unemployment_Rate",
                         "Mobile_Penetration", "Electricity_Access", "HDI_Score", "Region"]] \
                    .sort_values("Poverty_Rate").reset_index(drop=True)
        ranked.index += 1
        fig = go.Figure(go.Bar(
            x=county.sort_values("Poverty_Rate")["County"],
            y=county.sort_values("Poverty_Rate")["Poverty_Rate"],
            marker_color=county.sort_values("Poverty_Rate")["Poverty_Rate"],
            marker_colorscale="RdYlGn_r",
            name="Poverty Rate (%)"
        ))
        fig.update_layout(**_dark_layout("All 47 Counties by Poverty Rate", "County", "Poverty Rate (%)"),
                          xaxis_tickangle=-45)
        provenance["data_sources"] = ["KNBS 2019 Census"]
        return AnswerResult(text, fig, df=ranked.head(20), provenance=provenance, chart_type="bar")

    elif topic == "gini":
        col = "Gini Index (Inequality)"
        if col in macro.columns:
            s = macro[["Year", col]].dropna()
            last = float(s[col].iloc[-1]); yr = int(s["Year"].iloc[-1])
            text = (f"Kenya's Gini Index was **{last:.1f}** in **{yr}** — moderately high inequality. "
                    f"For reference, 0 = perfect equality, 100 = maximum inequality. "
                    f"Kenya's inequality is driven by urban–rural gaps and regional disparities.")
            fig = go.Figure(go.Scatter(x=s["Year"], y=s[col], fill="tozeroy",
                                       fillcolor="rgba(231,76,60,0.15)",
                                       line=dict(color="#E74C3C", width=2.5), name=col))
            fig.add_hline(y=40, line_dash="dash", line_color="#F39C12",
                          annotation_text="Sub-Saharan avg ~43",
                          annotation_font_color="#F39C12")
            fig.update_layout(**_dark_layout("Gini Index Trend", "Year", "Gini Index"))
            provenance["data_sources"] = ["World Bank Open Data API"]
            return AnswerResult(text, fig, provenance=provenance, chart_type="line")

    elif topic == "electricity":
        col = "Electricity_Access"
        top5 = county.nlargest(5, col)[["County", col, "Region"]]
        text = (f"Electricity access ranges from **{county[col].min():.1f}%** to "
                f"**{county[col].max():.1f}%** across counties. "
                f"The national target is 100% by 2030 under Kenya's Big 4 Agenda.")
        fig = go.Figure(go.Bar(
            x=county.sort_values(col, ascending=False).head(15)["County"],
            y=county.sort_values(col, ascending=False).head(15)[col],
            marker_color="#F39C12", name="Electricity Access (%)"
        ))
        fig.update_layout(**_dark_layout("Top 15 Counties by Electricity Access", "County", "%"),
                          xaxis_tickangle=-30)
        provenance["data_sources"] = ["KNBS 2019 Census"]
        return AnswerResult(text, fig, provenance=provenance, chart_type="bar",
                            follow_up_hints=["Forecast electricity access", "Compare with mobile penetration"])

    elif topic == "remittances":
        col = "Remittances_B_USD"
        last = mm[col].iloc[-1]; first = mm[col].iloc[0]
        text = (f"Kenyan diaspora remittances reached **USD {last:.1f}B** in 2023 — "
                f"up from USD {first:.1f}B in 2007. Remittances now exceed FDI inflows "
                f"and are a critical buffer against poverty.")
        fig = go.Figure(go.Bar(x=mm["Year"], y=mm[col], marker_color="#3498DB", name="Remittances ($B)"))
        fig.update_layout(**_dark_layout("Kenyan Diaspora Remittances ($B)", "Year", "USD Billions"))
        provenance["data_sources"] = ["CBK Annual Reports"]
        return AnswerResult(text, fig, provenance=provenance, chart_type="bar",
                            follow_up_hints=["Compare remittances vs FDI", "Forecast remittances"])

    elif topic == "sector":
        text = "Kenya's employment is shifting from agriculture towards services and ICT."
        cols = [c for c in sector.columns if c != "Year"]
        fig = go.Figure()
        colors = ["#27AE60","#3498DB","#E74C3C","#F39C12","#8E44AD","#1ABC9C","#E67E22","#95A5A6","#566573"]
        for i, c in enumerate(cols):
            fig.add_trace(go.Scatter(x=sector["Year"], y=sector[c], stackgroup="one",
                                      name=c, line=dict(color=colors[i % len(colors)])))
        fig.update_layout(**_dark_layout("Kenya Sector Employment Share (%) 2010–2023", "Year", "Share (%)"))
        provenance["data_sources"] = ["KNBS Labour Survey"]
        return AnswerResult(text, fig, df=sector.set_index("Year"), provenance=provenance, chart_type="area")

    elif topic in ("best_county", "worst_county"):
        ascending = (topic == "best_county")
        top10 = county.nsmallest(10, "Poverty_Rate") if ascending else county.nlargest(10, "Poverty_Rate")
        label = "Lowest (Best)" if ascending else "Highest (Worst)"
        text = f"The 10 counties with **{label}** poverty rates:"
        fig = go.Figure(go.Bar(
            x=top10["County"], y=top10["Poverty_Rate"],
            marker_color="#27AE60" if ascending else "#E74C3C",
            text=[f"{v:.1f}%" for v in top10["Poverty_Rate"]], textposition="outside"
        ))
        fig.update_layout(**_dark_layout(f"Counties — {label} Poverty Rate", "County", "Poverty Rate (%)"))
        provenance["data_sources"] = ["KNBS 2019 Census"]
        return AnswerResult(text, fig, df=top10[["County","Poverty_Rate","Region"]], provenance=provenance, chart_type="bar")

    elif topic == "forecast":
        from utils.ml_models import forecast_indicator
        col = "GDP Growth (%)"
        if col in macro.columns:
            s = macro.set_index("Year")[col].dropna()
            fc_df = forecast_indicator(s, list(s.index), forecast_years=5)
            fc_part = fc_df[fc_df["Is_Forecast"]] if not fc_df.empty else pd.DataFrame()
            text = (f"Based on Holt-Winters Exponential Smoothing, Kenya's GDP growth is "
                    f"projected to remain around **{fc_part['Value'].mean():.1f}%** over 2024–2028.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(s.index), y=s.values,
                                      line=dict(color="#3498DB", width=2.5), name="Historical"))
            if not fc_part.empty:
                cx = [int(s.index[-1])] + list(fc_part["Year"])
                cy = [float(s.iloc[-1])] + list(fc_part["Value"])
                fig.add_trace(go.Scatter(x=cx, y=cy, line=dict(color="#F39C12", width=2.5, dash="dot"),
                                          name="Forecast", marker=dict(size=7, symbol="diamond")))
            fig.update_layout(**_dark_layout("GDP Growth Forecast (Holt-Winters)", "Year", "Growth (%)"))
            provenance["data_sources"] = ["World Bank Open Data API"]
            provenance["model"] = "Holt-Winters Exponential Smoothing"
            return AnswerResult(text, fig, provenance=provenance, chart_type="line",
                                follow_up_hints=["Forecast inflation", "Forecast poverty rate"])

    elif topic == "comparison" and len(_extract_entities("", {"county": county}).get("counties", [])) >= 2:
        # Handle county comparisons (simplified - would need more context)
        text = "For county comparisons, please use the **County Comparison** page which offers side-by-side radar charts, heatmaps, and bar charts for up to 5 counties."
        provenance["data_sources"] = ["KNBS 2019 Census"]
        return AnswerResult(text, provenance=provenance,
                            follow_up_hints=["Go to County Comparison page", "Compare Nairobi vs Turkana"])

    elif topic == "drivers":
        text = ("**Key drivers of Kenya's economic outcomes:**\n"
                "• **Mobile money (M-Pesa)** — #1 predictor of poverty reduction (R²=0.904)\n"
                "• **Financial inclusion** — 26.4% → 85.1% (2006–2023) correlates with poverty drop\n"
                "• **Youth demographics** — ~1M new labour entrants/year drives unemployment\n"
                "• **Climate shocks** — drought impacts ~21% agriculture GDP share\n"
                "• **Debt levels** — ~70% GDP limits fiscal space for investment\n"
                "• **Diaspora remittances** — $4.2B (2023) exceeds FDI + tea exports")
        provenance["data_sources"] = ["World Bank", "CBK", "KNBS", "ILO"]
        provenance["model"] = "Gradient Boosting R²=0.904 (poverty); GBM (youth unemployment)"
        return AnswerResult(text, provenance=provenance,
                            follow_up_hints=["Show M-Pesa poverty impact", "Forecast youth unemployment"])

    # Fallback
    suggestions = _get_suggestions(topic)
    text = ("I couldn't find a specific answer for that query. "
            "Try asking about: **GDP growth, poverty, inflation, unemployment, M-Pesa, "
            "counties, inequality, electricity, remittances, sector employment**, or **forecast**.")
    if suggestions:
        text += f"\n\n**Did you mean:** {', '.join(suggestions)}?"
    provenance["data_sources"] = ["Multiple — see Data Sources page"]
    return AnswerResult(text, provenance=provenance)


def _get_suggestions(question: str) -> list[str]:
    """Get fuzzy suggestions for unrecognized queries."""
    q = question.lower()
    matches = difflib.get_close_matches(q, [q.lower() for q in EXAMPLE_QUESTIONS], n=3, cutoff=0.4)
    return matches


def _dark_layout(title: str, xtitle: str = "", ytitle: str = "") -> dict:
    return dict(
        title=dict(text=title, font=dict(color="white", size=15)),
        plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
        font=dict(color="white"), height=380,
        legend=dict(bgcolor="#1C2833", font=dict(color="white")),
        hovermode="x unified",
        xaxis=dict(gridcolor="#2C3E50", title=xtitle),
        yaxis=dict(gridcolor="#2C3E50", title=ytitle),
        margin=dict(l=40, r=20, t=50, b=40)
    )


# ═══════════════════════════════════════════════════════════════════════
# RENDER
# ══════════════════════════════════════════════════════════════════════

def render(data: dict):
    # Get theme-aware colors
    theme = st.session_state.get("theme", "dark")
    colors = get_theme_colors(theme == "dark")

    # ── Compact header ────────────────────────────────────────────────
    st.markdown(f"""
    <div style='background: linear-gradient(135deg, var(--color-navy-dark) 0%, var(--color-navy) 50%, var(--color-navy-mid) 100%);
                padding: 1rem 1.5rem; border-radius: 12px; margin-bottom: 1.2rem;
                display:flex; align-items:center; gap:1rem;'>
        <div>
            <h2 style='color:var(--color-text-inverse); margin:0; font-size:1.4rem;'>💬 Natural Language Query Engine</h2>
            <p style='color:var(--color-blue-light); margin:.2rem 0 0; font-size:.85rem;'>
                Ask any question about Kenya's economy in plain English — get instant data-backed answers
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Stakeholder context ───────────────────────────────────────────
    with st.expander("ℹ️ How to use this page", expanded=False):
        st.markdown("""
        **Who is this for?**
        Policy makers, investors, researchers, and journalists who need quick, accurate answers
        about Kenya's economy without writing code or navigating multiple dashboards.

        **How it works:**
        Type any plain-English question. The engine classifies your intent across 18+ topic areas,
        queries the live datasets, and returns a written summary + interactive chart + data sources.

        **New features:**
        • **Follow-up questions** — ask "And for 2020?" after a trend question
        • **Auto-chart selection** — best visualization chosen automatically
        • **Data provenance** — every answer cites sources & models used
        • **Follow-up hints** — suggested next questions after each answer

        **Supported topics:**
        GDP growth · GDP per capita · Poverty · Inflation · Unemployment · Youth unemployment ·
        M-Pesa/Mobile money · Mobile penetration · Counties (47) · Gini/Inequality ·
        Electricity access · Remittances · Sector employment · Economic forecasts ·
        Best/worst counties · County comparisons · Economic drivers
        """)

    # ── Session state ──────────────────────────────────────────────────
    if "nlq_active_question" not in st.session_state:
        st.session_state["nlq_active_question"] = ""
    if "nlq_context" not in st.session_state:
        st.session_state["nlq_context"] = {}

    # ── Search bar with form for Enter key support ─────────────────────
    with st.form("nlq_form", clear_on_submit=False):
        typed = st.text_input(
            "🔍 Ask a question about Kenya's economy:",
            value=st.session_state["nlq_active_question"],
            placeholder="e.g. What is Kenya's poverty rate?  |  Which county is poorest?  |  Show M-Pesa growth",
            key="nlq_text_input",
            label_visibility="collapsed"
        )
        submit = st.form_submit_button("🔍 Search", use_container_width=True)
        
        if typed != st.session_state["nlq_active_question"]:
            st.session_state["nlq_active_question"] = typed
        
        # If form submitted and question exists, process it
        if submit and typed.strip():
            question = typed.strip()
        else:
            question = st.session_state["nlq_active_question"]

    # ── Example question buttons ──────────────────────────────────────
    st.markdown("<p style='color:var(--color-text-muted); font-size:.82rem; margin:.4rem 0 .2rem;'>💡 <b>Quick questions — click to try:</b></p>", unsafe_allow_html=True)

    # Show in 3 rows of 4 for better UX
    for row_start in range(0, len(EXAMPLE_QUESTIONS), 4):
        cols = st.columns(4)
        row_qs = EXAMPLE_QUESTIONS[row_start:row_start + 4]
        for i, (col, q) in enumerate(zip(cols, row_qs)):
            label = q[:28] + "…" if len(q) > 28 else q
            if col.button(label, key=f"nlq_btn_{row_start + i}", use_container_width=True):
                st.session_state["nlq_active_question"] = q
                st.rerun()

    st.markdown("<hr style='border-color:var(--color-border_default); margin:.6rem 0;'>", unsafe_allow_html=True)

    question = st.session_state["nlq_active_question"]

    if not question or question.strip() == "":
        st.markdown(f"""
        <div style='background:var(--color-bg-card); padding:1.5rem; border-radius:12px; text-align:center;
                    border:1px solid var(--color-border_default);'>
            <div style='font-size:2.5rem'>🇰🇪</div>
            <h3 style='color:var(--color-info); margin:.4rem 0 .3rem'>Kenya Economic Intelligence</h3>
            <p style='color:var(--color-text-muted); font-size:.9rem; max-width:600px; margin:0 auto;'>
                Type a question above or click an example button to get instant, data-backed answers
                about Kenya's macro economy, 47 counties, M-Pesa, youth unemployment, and more.
            </p>
            <div style='display:flex; flex-wrap:wrap; gap:.5rem; justify-content:center; margin-top:1rem;'>
                <span style='background:var(--color-bg-primary); color:var(--color-info); padding:.3rem .8rem; border-radius:20px; font-size:.78rem; border:1px solid var(--color-border_default);'>📊 6 Datasets</span>
                <span style='background:var(--color-bg-primary); color:var(--color-success); padding:.3rem .8rem; border-radius:20px; font-size:.78rem; border:1px solid var(--color-border_default);'>🗺️ 47 Counties</span>
                <span style='background:var(--color-bg-primary); color:var(--color-warning); padding:.3rem .8rem; border-radius:20px; font-size:.78rem; border:1px solid var(--color-border_default);'>🤖 18+ Topics</span>
                <span style='background:var(--color-bg-primary); color:var(--color-accent); padding:.3rem .8rem; border-radius:20px; font-size:.78rem; border:1px solid var(--color-border_default);'>⚡ Instant Answers</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Classify & extract entities ───────────────────────────────────
    topic = _classify(question)
    entities = _extract_entities(question, data)

    # Handle follow-up context
    followup_ctx = st.session_state["nlq_context"].copy()
    if followup_ctx.get("last_topic") and topic == "general":
        # Try to use previous context for vague follow-ups
        if any(w in question.lower() for w in ["and", "what about", "how about", "also", "then"]):
            topic = followup_ctx.get("last_topic", topic)

    with st.spinner("🧠 Analysing query..."):
        result = _answer(topic, data, entities, followup_ctx)

    # Update context for follow-ups
    followup_ctx.update(_get_followup_context(topic, entities))
    st.session_state["nlq_context"] = followup_ctx

    # ── Answer box ────────────────────────────────────────────────────
    st.markdown(f"""
    <div style='background:linear-gradient(135deg,var(--color-navy-dark),var(--color-navy)); padding:1.2rem 1.5rem;
                border-radius:12px; border-left:4px solid var(--color-info); margin-bottom:.8rem;'>
        <p style='color:var(--color-blue-light); font-size:.75rem; margin:0 0 .3rem;'>
            🎯 Detected topic: <b style='color:var(--color-text-inverse)'>{topic.replace("_"," ").title()}</b>
        </p>
        <p style='color:var(--color-text-inverse); font-size:1rem; margin:0; line-height:1.7;'>{result.text}</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Chart ─────────────────────────────────────────────────────────
    if result.fig is not None:
        st.plotly_chart(result.fig, use_container_width=True, config=PLOTLY_CONFIG)

    # ── Data table ────────────────────────────────────────────────────
    if result.df is not None:
        with st.expander("📋 View Data Table"):
            st.dataframe(result.df, use_container_width=True)

    # ── Provenance / Sources ──────────────────────────────────────────
    if result.provenance:
        with st.expander("🔍 Data Sources & Methodology"):
            prov = result.provenance
            if prov.get("data_sources"):
                st.markdown("**Data Sources:**")
                for src in prov["data_sources"]:
                    st.markdown(f"• {src}")
            if prov.get("model"):
                st.markdown(f"**Model:** {prov['model']}")
            if prov.get("code_ref"):
                st.markdown(f"**Code:** `{prov['code_ref']}`")

    # ── Follow-up hints ───────────────────────────────────────────────
    if result.follow_up_hints:
        st.markdown("**💡 Suggested follow-ups:**")
        cols = st.columns(min(len(result.follow_up_hints), 3))
        for i, hint in enumerate(result.follow_up_hints):
            if cols[i].button(hint, key=f"followup_{i}", use_container_width=True):
                st.session_state["nlq_active_question"] = hint
                st.rerun()

    # ── Clear button ──────────────────────────────────────────────────
    col_clr, _ = st.columns([1, 4])
    if col_clr.button("🗑️ Clear / New Question", key="nlq_clear"):
        st.session_state["nlq_active_question"] = ""
        st.session_state["nlq_context"] = {}
        st.rerun()

    # ── History ───────────────────────────────────────────────────────
    if "nlq_history" not in st.session_state:
        st.session_state["nlq_history"] = []
    if question and question not in st.session_state["nlq_history"]:
        st.session_state["nlq_history"].insert(0, question)
        st.session_state["nlq_history"] = st.session_state["nlq_history"][:10]

    if len(st.session_state["nlq_history"]) > 1:
        with st.expander("📖 Recent Questions (click to reuse)"):
            for q in st.session_state["nlq_history"][1:]:
                if st.button(f"↩️ {q}", key=f"hist_{hash(q)}", use_container_width=True):
                    st.session_state["nlq_active_question"] = q
                    st.rerun()